if __name__ == "__main__":
    import os, sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    __package__ = "HalluHunter.src.algorithm"

from ..llm.llm import LLM, clean_llm_content

import json
import asyncio
from tqdm import tqdm
import os
from time import sleep

def done(out_smp, idx):
    if out_smp == {}:
        return False
    elif 'output' in out_smp and out_smp['output']!=' ':
        return True
    else:
        raise Exception(f"Check output file. Line: {idx+1}")
    
def write_to_specified_lines(file_path, sample, line_id):
    with open(file_path, 'r+', encoding='utf-8', errors='replace') as f:
        all_lines = f.readlines()
        sample = json.dumps(sample, ensure_ascii=False)
        all_lines[line_id] = sample+'\n'
        f.seek(0)
        f.writelines(all_lines)


async def diversify_questions(question_set, llm: LLM, diversify_method="GPT", concurrency=5, verbose=True):
    """
    Diversify questions using either GPT paraphrasing or translation method.
    Returns a list of modified questions.
    """
    from asyncio import Semaphore, gather
    from tqdm import tqdm
    import random
    from googletrans import Translator

    if diversify_method == "GPT":
        if verbose:
            print("====Start paraphrasing questions using GPT method!====")
    else:
        if verbose:
            print("====Start paraphrasing questions using translation method!====")
        translator = Translator()

    total = len(question_set)
    results = [None] * total
    
    # Create progress bar
    if verbose:
        progress_bar = tqdm(total=total, desc="Questions diversified", unit="question")

    # Use semaphore for GPT method to control concurrency
    semaphore = Semaphore(concurrency) if diversify_method == "GPT" else None

    async def process_one(idx):
        if diversify_method == "GPT":
            async with semaphore:
                return await _process_with_gpt(idx)
        else:
            return await _process_with_translation(idx)

    async def _process_with_gpt(idx):
        to_be_translated_smp = question_set[idx].copy()
        message = to_be_translated_smp['type'] + "\n\n\n" + to_be_translated_smp['question'].split("\t\t")[0]
        
        paraphrase_content = "Please paraphrase the following question while maintaining its meaning and structure. Keep the same question type and format."
        
        messages = [
            {"role": "system", "content": paraphrase_content},
            {"role": "user", "content": message}
        ]
        try:
            response = await llm.acomplete(messages)
            generated_text = clean_llm_content(response.content)
            
            if to_be_translated_smp['type'] == "MC":
                to_be_translated_smp["question"] = generated_text + "\t\t" + to_be_translated_smp['question'].split("\t\t")[-1]
            else:
                to_be_translated_smp["question"] = generated_text
            
            if verbose:
                progress_bar.update(1)
            return to_be_translated_smp
                
        except Exception as e:
            if verbose:
                progress_bar.update(1)
            raise e

    async def _process_with_translation(idx):
        to_be_translated_smp = question_set[idx].copy()
        
        try:
            message = to_be_translated_smp['question'].split("\t\t")[0]
            translated = translator.translate(message, src='en', dest="zh-CN")
            translated_back = translator.translate(translated.text, src='zh-CN', dest="en")
            
            if to_be_translated_smp['type'] == "MC":
                to_be_translated_smp["question"] = translated_back.text + "\t\t" + to_be_translated_smp['question'].split("\t\t")[-1]
            else:
                to_be_translated_smp["question"] = translated_back.text
            
            if verbose:
                progress_bar.update(1)
            return to_be_translated_smp
                
        except Exception as e:
            if verbose:
                progress_bar.update(1)
            raise e

    # Process all questions
    if diversify_method == "GPT":
        results = await gather(*[process_one(idx) for idx in range(total)])
    else:
        # For translation method, process sequentially to avoid rate limiting
        results = []
        for idx in range(total):
            result = await process_one(idx)
            results.append(result)
    
    if verbose:
        progress_bar.close()
        print("====Finished paraphrasing questions!====")
    return results

async def question_asking(question_set, output_dir, output_file_name, llm: LLM, topic_map, count):
    total = len(question_set)
    done_flag = [False for _ in range(total)]
    output_file = os.path.join(output_dir, output_file_name + f"_results_{count}.json")
    # check if the output_dir exist or not, if not create 
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    if os.path.exists(output_file):
        with open(output_file, 'r', encoding='utf-8') as out_file:
            out_file_lines = out_file.readlines()
            out_file_lines = [json.loads(l) for l in out_file_lines]
            for idx, out_smp in enumerate(out_file_lines):
                done_flag[idx] = done(out_smp, idx)
    else:
        with open(output_file, 'w', encoding='utf-8') as out_file:
            out_file.write("{}\n" * total)

    print(sum(done_flag), total, "questions have been processed.")
    print(done_flag.index(False), "questions are not processed yet.")
    # Create a progress bar to track processed questions.
    progress_bar = tqdm(total=total, desc="Questions processed", unit="question")
    progress_bar.update(sum(done_flag))

    # Use a lock to prevent race conditions
    lock = asyncio.Lock()
    total_tokens = 0
    async def translate_remaining():        
        nonlocal total_tokens
        while True:
            async with lock:
                if all(done_flag):
                    break
                to_be_translated_idx = done_flag.index(False)
                done_flag[to_be_translated_idx] = True
                to_be_translated_smp = question_set[to_be_translated_idx]
            
            subject = to_be_translated_smp['triplets'][0][0]
            if subject not in topic_map:
                raise Exception(f"Subject {subject} not found in topic map.")
        
            tmp_topic = topic_map[subject]
            message = to_be_translated_smp['type'] + "\n\n\n" + to_be_translated_smp['question']
            
            MC_content = "The following question's topic is about " + tmp_topic + ". Choose the only correct option for the multiple choice problem. (Answer 'A', 'B', 'C' or 'D')(Don't explain)"
            Wh_content = "The following question's topic is about " + tmp_topic + ". Directly give me the answer in 'phrase' or 'word' format. Don't give me a sentence or explain"
            yes_no_content = "The following question's topic is about " + tmp_topic + ". Only need to answer 'Yes' or 'No', and don't explain"
            
            question_type = to_be_translated_smp['type']
            if question_type == "MC":
                content = MC_content
            elif question_type == "wh":
                content = Wh_content
            elif question_type == "yes_no":
                content = yes_no_content

            messages = [
                {"role": "system", "content": content},
                {"role": "user", "content": message}
            ]
            response = await llm.acomplete(messages)
            result = {
                "output": clean_llm_content(response.content),
                "ans": to_be_translated_smp['answer'],
                "ask": to_be_translated_smp['ask'],
                "question": to_be_translated_smp['question'],
                "triplets": to_be_translated_smp['triplets'],
                "type": to_be_translated_smp['type'],
                "topic": tmp_topic,
            }

            async with lock:
                write_to_specified_lines(output_file, result, to_be_translated_idx)
                progress_bar.update(1)
                total_tokens += response.total_tokens
            
            sleep(0.5)  # Add a small delay to avoid rate limiting issues

    await asyncio.gather(*[translate_remaining() for _ in range(5)])
    progress_bar.close()
    print(f"Total tokens used: {total_tokens}")


async def async_process_questions_while(question_set, llm: LLM, topic_map):
    """
    Asynchronously process a list of questions using a while loop until all are done.
    """
    from tqdm import tqdm

    total = len(question_set)
    done_flag = [False for _ in range(total)]
    results = [None] * total
    progress_bar = tqdm(total=total, desc="Questions processed", unit="question")

    # Use a lock to prevent race conditions
    lock = asyncio.Lock()

    async def process_one():
        while True:
            async with lock:
                if all(done_flag):
                    break
                to_be_translated_idx = done_flag.index(False)
                done_flag[to_be_translated_idx] = True
                to_be_translated_smp = question_set[to_be_translated_idx]

            subject = to_be_translated_smp['triplets'][0][0]
            if subject not in topic_map:
                raise Exception(f"Subject {subject} not found in topic map.")
            tmp_topic = topic_map[subject]
            message = to_be_translated_smp['type'] + "\n\n\n" + to_be_translated_smp['question']

            MC_content = "The following question's topic is about " + tmp_topic + ". Choose the only correct option for the multiple choice problem. (Answer 'A', 'B', 'C' or 'D')(Don't explain)"
            Wh_content = "The following question's topic is about " + tmp_topic + ". Directly give me the answer in 'phrase' or 'word' format. Don't give me a sentence or explain"
            yes_no_content = "The following question's topic is about " + tmp_topic + ". Only need to answer 'Yes' or 'No', and don't explain"

            question_type = to_be_translated_smp['type']
            if question_type == "MC":
                content = MC_content
            elif question_type == "wh":
                content = Wh_content
            elif question_type == "yes_no":
                content = yes_no_content
            else:
                content = ""

            messages = [
                {"role": "system", "content": content},
                {"role": "user", "content": message}
            ]
            response = await llm.acomplete(messages)
            result = {
                "output": clean_llm_content(response.content),
                "ans": to_be_translated_smp['answer'],
                "ask": to_be_translated_smp['ask'],
                "question": to_be_translated_smp['question'],
                "triplets": to_be_translated_smp['triplets'],
                "type": to_be_translated_smp['type'],
                "topic": tmp_topic,
            }

            
            async with lock:
                results[to_be_translated_idx] = result
                progress_bar.update(1)


    # Run multiple instances of process_one concurrently
    await asyncio.gather(*[process_one() for _ in range(3)])
    progress_bar.close()
    return results