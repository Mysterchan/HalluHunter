import asyncio
import json
from types import SimpleNamespace

import pytest
from halluhunter.inference import (
    question_asking,
    async_process_questions_while,
    diversify_questions,
)


def question(index=0, multi=False):
    result = dict(question=f"Question {index}?", type="yes_no", answer="Yes", ask="object")
    result["triplets" if multi else "triplet"] = (
        [["Ada", "field", "Math"]] if multi else ["Ada", "field", "Math"]
    )
    return result


class FakeLLM:
    def __init__(self, fail=None):
        self.calls = 0
        self.active = self.peak = 0
        self.fail = fail

    async def acomplete(self, messages):
        self.calls += 1
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(0)
            if self.calls == self.fail:
                raise RuntimeError("simulated failure")
            return SimpleNamespace(content="**Yes**\n", total_tokens=1)
        finally:
            self.active -= 1


def test_concurrency_order_and_both_schemas():
    llm = FakeLLM()
    questions = [question(i, bool(i % 2)) for i in range(17)]
    records = asyncio.run(
        async_process_questions_while(questions, llm, {"Ada": "science"}, concurrency=3)
    )
    assert llm.peak == 3
    assert [r["question"] for r in records] == [q["question"] for q in questions]
    assert all(r["output"] == "Yes" for r in records)
    assert records[1]["triplets"] == questions[1]["triplets"]
    assert records[1]["ask"] == "object"


@pytest.mark.parametrize("questions", [[], [question()]])
def test_completed_checkpoint_can_be_resumed_without_requests(tmp_path, questions):
    llm = FakeLLM()
    asyncio.run(question_asking(questions, tmp_path, "run", llm, {"Ada": "science"}, 1))
    llm.calls = 0
    asyncio.run(question_asking(questions, tmp_path, "run", llm, {"Ada": "science"}, 1))
    assert llm.calls == 0


def test_failed_requests_remain_pending_and_can_resume(tmp_path):
    questions = [question(i) for i in range(4)]
    llm = FakeLLM(fail=2)
    with pytest.raises(RuntimeError, match="simulated"):
        asyncio.run(
            question_asking(questions, tmp_path, "run", llm, {"Ada": "science"}, 1, concurrency=1)
        )
    saved = [
        json.loads(line) for line in (tmp_path / "run_results_1.json").read_text().splitlines()
    ]
    assert saved[0]["output"] == "Yes"
    assert saved[1:] == [{}, {}, {}]
    llm = FakeLLM()
    result = asyncio.run(question_asking(questions, tmp_path, "run", llm, {"Ada": "science"}, 1))
    assert llm.calls == 3
    assert all(record["output"] == "Yes" for record in result)


def test_reject_changed_question_or_length(tmp_path):
    llm = FakeLLM()
    asyncio.run(question_asking([question()], tmp_path, "run", llm, {"Ada": "science"}, 1))
    for questions in [[question(1)], [question(), question(1)]]:
        with pytest.raises(ValueError, match="Checkpoint"):
            asyncio.run(question_asking(questions, tmp_path, "run", llm, {"Ada": "science"}, 1))
    assert llm.calls == 1


def test_topic_validation_happens_before_requests():
    llm = FakeLLM()
    with pytest.raises(ValueError, match="topic map"):
        asyncio.run(async_process_questions_while([question()], llm, {}))
    assert llm.calls == 0


def test_empty_model_output_is_not_saved(tmp_path):
    class EmptyLLM:
        async def acomplete(self, messages):
            return SimpleNamespace(content="  ")

    with pytest.raises(ValueError, match="empty answer"):
        asyncio.run(
            question_asking([question()], tmp_path, "run", EmptyLLM(), {"Ada": "science"}, 1)
        )
    assert (tmp_path / "run_results_1.json").read_text() == "{}\n"


def test_paraphrase_keeps_mc_options():
    q = question()
    q.update(type="MC", question="Original?\t\tA. one B. two")
    result = asyncio.run(diversify_questions([q], FakeLLM(), verbose=False))
    assert result[0]["question"] == "Yes\t\tA. one B. two"
    assert q["question"].startswith("Original")


def test_legacy_checkpoint_rejected_without_overwrite(tmp_path):
    path = tmp_path / "run_results_1.json"
    original = '{"output":"Yes"}\n'
    path.write_text(original)
    with pytest.raises(ValueError, match="input manifest"):
        asyncio.run(
            question_asking([question()], tmp_path, "run", FakeLLM(), {"Ada": "science"}, 1)
        )
    assert path.read_text() == original


def test_pending_rows_are_bound_to_input_after_first_request_failure(tmp_path):
    with pytest.raises(RuntimeError):
        asyncio.run(
            question_asking([question()], tmp_path, "run", FakeLLM(fail=1), {"Ada": "science"}, 1)
        )
    with pytest.raises(ValueError, match="different questions"):
        asyncio.run(
            question_asking([question(99)], tmp_path, "run", FakeLLM(), {"Ada": "science"}, 1)
        )


@pytest.mark.parametrize("tail", [b'{"ind', b'{"output":"\xe2'])
def test_completed_journal_is_recovered_and_partial_tail_ignored(tmp_path, tail):
    from halluhunter.inference import _identity

    q = question()
    path = tmp_path / "run_results_1.json"
    path.write_text("{}\n")
    (tmp_path / "run_results_1.json.inputs.jsonl").write_text(json.dumps(_identity(q)) + "\n")
    record = dict(q, input_id=_identity(q), output="Yes", ans="Yes", topic="science")
    journal = tmp_path / "run_results_1.json.journal.jsonl"
    journal.write_bytes((json.dumps({"index": 0, "result": record}) + "\n").encode() + tail)
    llm = FakeLLM()
    result = asyncio.run(question_asking([q], tmp_path, "run", llm, {"Ada": "science"}, 1))
    assert llm.calls == 0
    assert result[0]["output"] == "Yes"
    assert not journal.exists()
