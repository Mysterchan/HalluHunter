"""Shared bounded-concurrency inference with validated, atomic JSONL checkpoints."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


def _clean(content):
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Model returned an empty answer; checkpoint left pending")
    # Keep the released response-cleaning convention.
    cleaned = content.strip().replace("\n", "").replace("**", "")
    if not cleaned:
        raise ValueError("Model returned an empty answer; checkpoint left pending")
    return cleaned


def _identity(question):
    return hashlib.sha256(
        json.dumps(question, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def _atomic_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _append_completed(path, index, result):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"index": index, "result": result}, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _recover_journal(path, results, identities):
    if not path.exists():
        return
    lines = path.read_bytes().splitlines(keepends=True)
    for i, line in enumerate(lines):
        # A killed process can leave only the final append incomplete.
        if not line.endswith(b"\n") and i == len(lines) - 1:
            break
        record = json.loads(line)
        index, result = record["index"], record["result"]
        if (
            not isinstance(index, int)
            or not 0 <= index < len(results)
            or result.get("input_id") != identities[index]
        ):
            raise ValueError("Checkpoint journal does not match input questions")
        if not isinstance(result.get("output"), str) or not result["output"].strip():
            raise ValueError("Invalid completed checkpoint journal record")
        results[index] = result


def _topic(question, topic_map):
    subject = question["triplet"][0] if "triplet" in question else question["triplets"][0][0]
    if subject not in topic_map:
        raise ValueError(f"Subject {subject!r} not found in topic map")
    return topic_map[subject]


def _messages(question, topic):
    instructions = {
        "MC": "Choose the only correct option for the multiple choice problem. (Answer 'A', 'B', 'C' or 'D')(Don't explain)",
        "wh": "Directly give me the answer in 'phrase' or 'word' format. Don't give me a sentence or explain",
        "yes_no": "Only need to answer 'Yes' or 'No', and don't explain",
    }
    return [
        {
            "role": "system",
            "content": "The following question's topic is about "
            + topic
            + ". "
            + instructions[question["type"]],
        },
        {"role": "user", "content": question["type"] + "\n\n\n" + question["question"]},
    ]


async def _process(question_set, llm, topic_map, *, output_file=None, concurrency=5):
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    questions = list(question_set)
    topics = [_topic(q, topic_map) for q in questions]
    for q, topic in zip(questions, topics):
        _messages(q, topic)  # validate before any request
    identities = [_identity(q) for q in questions]
    results = [{} for _ in questions]
    # Bind pending rows too, so a failure before the first answer cannot resume
    # against a different question set of the same length.
    if output_file:
        identity_path = Path(str(output_file) + ".inputs.jsonl")
        if identity_path.exists():
            saved_ids = [
                json.loads(line) for line in identity_path.read_text(encoding="utf-8").splitlines()
            ]
            if saved_ids != identities:
                raise ValueError("Checkpoint belongs to different questions; use a new output path")
        elif Path(output_file).exists():
            raise ValueError("Checkpoint lacks input manifest; use a new output path")
        else:
            _atomic_jsonl(identity_path, identities)
    if output_file and Path(output_file).exists():
        results = [
            json.loads(line) for line in Path(output_file).read_text(encoding="utf-8").splitlines()
        ]
        if len(results) != len(questions):
            raise ValueError("Checkpoint length does not match input questions")
        for q, result, identity in zip(questions, results, identities):
            if not result:
                continue
            if result.get("input_id") != identity:
                raise ValueError("Checkpoint belongs to different questions; use a new output path")
            if not isinstance(result.get("output"), str) or not result["output"].strip():
                raise ValueError("Invalid completed checkpoint record")
    journal = Path(str(output_file) + ".journal.jsonl") if output_file else None
    if output_file:
        _recover_journal(journal, results, identities)
        _atomic_jsonl(output_file, results)
        journal.unlink(missing_ok=True)
    pending = iter(i for i, result in enumerate(results) if not result)
    lock = asyncio.Lock()

    async def worker():
        for i in pending:
            question = questions[i]
            response = await llm.acomplete(_messages(question, topics[i]))
            result = {
                key: question[key]
                for key in ("question", "type", "triplet", "triplets", "ask")
                if key in question
            }
            result.update(
                output=_clean(response.content),
                ans=question["answer"],
                topic=topics[i],
                input_id=identities[i],
            )
            async with lock:
                if journal is not None:
                    _append_completed(journal, i, result)
                results[i] = result

    tasks = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(questions)))]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    finally:
        if output_file:
            _atomic_jsonl(output_file, results)
            journal.unlink(missing_ok=True)
        if hasattr(llm, "finish_async_requests"):
            await llm.finish_async_requests()
    return results


async def question_asking(
    question_set, output_dir, output_file_name, llm, topic_map, count, *, concurrency=5
):
    path = Path(output_dir) / f"{output_file_name}_results_{count}.json"
    return await _process(question_set, llm, topic_map, output_file=path, concurrency=concurrency)


async def async_process_questions_while(question_set, llm, topic_map, *, concurrency=5):
    return await _process(question_set, llm, topic_map, concurrency=concurrency)


async def diversify_questions(
    question_set, llm, diversify_method="GPT", concurrency=5, verbose=True
):
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    semaphore = asyncio.Semaphore(concurrency)
    translator = None
    if diversify_method != "GPT":
        from googletrans import Translator

        translator = Translator()

    async def paraphrase(question):
        async with semaphore:
            result = dict(question)
            prompt, separator, options = result["question"].partition("\t\t")
            if translator is None:
                response = await llm.acomplete(
                    [
                        {
                            "role": "system",
                            "content": "Please paraphrase the following question while maintaining its meaning and structure. Keep the same question type and format.",
                        },
                        {"role": "user", "content": result["type"] + "\n\n\n" + prompt},
                    ]
                )
                text = _clean(response.content)
            else:
                chinese = await translator.translate(prompt, src="en", dest="zh-cn")
                english = await translator.translate(chinese.text, src="zh-cn", dest="en")
                text = english.text
            result["question"] = text + (separator + options if separator else "")
            return result

    try:
        if translator is not None:
            return [await paraphrase(q) for q in question_set]
        return await asyncio.gather(*(paraphrase(q) for q in question_set))
    finally:
        if translator is not None:
            await translator.client.aclose()
        if hasattr(llm, "finish_async_requests"):
            await llm.finish_async_requests()
