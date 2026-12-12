from __future__ import annotations

import random
import numpy as np
import csv
import torch
import json
import asyncio
import os

from typing import List
from tqdm import tqdm

from ..retrieval import SimilarityMixin
from ..inference import async_process_questions_while
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .questiongenerator import QuestionGenerator
from ..llm.llm import LLM

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional


class BaseIterator(SimilarityMixin):
    def __init__(
        self,
        embedding_model_path: str,
        entity_id_path: str,
        current_result_path: str,
        knowledge_graph_triplet_path: str,
        topic: Dict[str, str] | None,
        topic_path: str | None,
        question_generator: QuestionGenerator,
    ):
        self.embedding_model = torch.load(
            embedding_model_path, weights_only=False, map_location="cpu"
        )
        self.entity2id = BaseIterator._entity2id(entity_id_path)
        self.id2entity = BaseIterator._id2entity(entity_id_path)
        self.current_result = BaseIterator.read_json_to_dict(current_result_path)
        self.remaining_triplet = BaseIterator.read_triplets(knowledge_graph_triplet_path)
        self.total_triplet = list(self.remaining_triplet)
        if topic is not None:
            self.topic = topic
        else:
            self.topic = BaseIterator.read_json(topic_path) if topic_path else {}
        self.remove_relation = [
            "topic's main category",
            "topic's main template",
            "described by source",
            "Commons category",
            "on focus list of Wikimedia project",
        ]
        self.question_generator = question_generator

        self.relation_set = {}
        self.subject_to_triplets = {}
        self.object_to_triplets = {}

        self._remove_duplicated_triplets()

    def _remove_duplicated_triplets(self):
        """
        remove the tested triplets from the remaining triplet
        """
        triplets = [tuple(result["triplet"]) for result in self.current_result]
        self.remaining_triplet = [
            triplet for triplet in self.remaining_triplet if triplet not in triplets
        ]

        # remove the triplets that relation is in remove_relation
        self.remaining_triplet = [
            triplet for triplet in self.remaining_triplet if triplet[1] not in self.remove_relation
        ]

    @staticmethod
    def _entity2id(path):
        mapping = {}
        with open(path, "r", encoding="utf-8") as file:
            reader = csv.reader(file, delimiter="\t")
            next(reader)
            for row in reader:
                if len(row) >= 2:
                    key, value = row[0], row[1]
                    mapping[value] = int(key)
        return mapping

    @staticmethod
    def _id2entity(path):
        mapping = {}
        with open(path, "r", encoding="utf-8") as file:
            reader = csv.reader(file, delimiter="\t")
            next(reader)
            for row in reader:
                if len(row) >= 2:
                    key, value = row[0], row[1]
                    mapping[int(key)] = value
        return mapping

    @staticmethod
    def read_json_to_dict(path):
        with open(path, "r", encoding="utf-8") as out_file:
            out_file_lines = out_file.readlines()
            out_file_lines = [json.loads(l) for l in out_file_lines]
        return out_file_lines

    @staticmethod
    def read_node_set(path):
        with open(path, "r", encoding="utf-8") as out_file:
            set_node = json.load(out_file)
            set_node = set(set_node)
        return set_node

    @staticmethod
    def read_triplets(path):
        triplets = []
        with open(path, "r", encoding="utf-8") as file:
            reader = csv.reader(file, delimiter="\t")
            for row in reader:
                if len(row) >= 3:
                    subject, relation, object_ = row[0], row[1], row[2]
                    triplets.append((subject, relation, object_))
        return triplets

    @staticmethod
    def read_json(path):
        with open(path, "r", encoding="utf-8") as out_file:
            return json.load(out_file)


class QuestionHandler(ABC):
    """Abstract base class for question type handlers"""

    def __init__(self, iterator: BaseIterator):
        self.iterator = iterator

    @abstractmethod
    def determine_correctness(self, result: Dict[str, Any]) -> bool:
        """Determine if the answer is correct for this question type"""
        pass

    @abstractmethod
    def generate_questions(
        self,
        current_subject: str,
        current_relation: str,
        current_object: str,
        current_topic: str,
        duplicate_relation_query_object: set,
        duplicate_relation_query_subject: set,
    ) -> Optional[Dict[str, Any]]:
        """Generate a question for this question type"""
        pass


class WhQuestionHandler(QuestionHandler):
    """Handler for WH questions"""

    def determine_correctness(self, result: Dict[str, Any]) -> bool:
        llm_answer: str | None = result["output"]
        ground_truth: str = result["ans"]

        if llm_answer is None:
            return False

        lower_llm_answer = llm_answer.lower().strip()
        lower_ground_truth = ground_truth.lower().strip()

        # Initialize sentence transformer if not exists
        if not hasattr(self, "sentence_transformer"):
            from sentence_transformers import SentenceTransformer

            self.sentence_transformer = SentenceTransformer("all-MiniLM-L6-v2")

        emb_answer = self.sentence_transformer.encode(lower_llm_answer, convert_to_tensor=True)
        emb_truth = self.sentence_transformer.encode(lower_ground_truth, convert_to_tensor=True)

        # Compute similarity
        from sentence_transformers import util

        similarity = util.cos_sim(emb_answer, emb_truth).item()
        return similarity >= 0.6

    def generate_questions(
        self,
        current_subject: str,
        current_relation: str,
        current_object: str,
        current_topic: str,
        duplicate_relation_query_object: set,
        duplicate_relation_query_subject: set,
    ) -> Optional[Dict[str, Any]]:

        random_number_for_wh = random.random()

        if random_number_for_wh < 0.5:
            # Query subject
            if current_relation not in duplicate_relation_query_subject:
                node_sentence = self.iterator.question_generator.cached_nlp_processing(
                    current_subject
                )
                wh_question = self.iterator.question_generator.wh_question_generation(
                    current_object,
                    current_relation,
                    current_subject,
                    query_subject=True,
                    sentence=node_sentence,
                    subject_topic=current_topic,
                )
                if wh_question:
                    wh_question.update(
                        {
                            "triplet": [current_subject, current_relation, current_object],
                            "ask": "subject",
                            "topic": current_topic,
                        }
                    )
                    return wh_question
        else:
            # Query object
            if current_relation not in duplicate_relation_query_object:
                wh_question = self.iterator.question_generator.wh_question_generation(
                    current_subject, current_relation, current_object
                )
                if wh_question:
                    wh_question.update(
                        {
                            "triplet": [current_subject, current_relation, current_object],
                            "ask": "object",
                            "topic": current_topic,
                        }
                    )
                    return wh_question
        return None


class McQuestionHandler(QuestionHandler):
    """Handler for Multiple Choice questions"""

    def determine_correctness(self, result: Dict[str, Any]) -> bool:
        llm_answer: str | None = result["output"]
        ground_truth: str = result["ans"]

        if llm_answer is None:
            return False

        lower_llm_answer = llm_answer.lower().strip()
        lower_ground_truth = ground_truth.lower().strip()

        return lower_llm_answer.startswith(lower_ground_truth)

    def generate_questions(
        self,
        current_subject: str,
        current_relation: str,
        current_object: str,
        current_topic: str,
        duplicate_relation_query_object: set,
        duplicate_relation_query_subject: set,
    ) -> Optional[Dict[str, Any]]:

        random_number_for_mc = random.random()

        if random_number_for_mc < 0.5:
            # Query subject
            return self._generate_subject_mc_question(
                current_subject, current_relation, current_object, current_topic
            )
        else:
            # Query object
            return self._generate_object_mc_question(
                current_subject, current_relation, current_object, current_topic
            )

    def _generate_subject_mc_question(
        self, current_subject: str, current_relation: str, current_object: str, current_topic: str
    ) -> Optional[Dict[str, Any]]:
        disturb_nodes = self._get_subject_distractors(
            current_subject, current_relation, current_object
        )

        if len(disturb_nodes) >= 3:
            MC_question = self.iterator.question_generator.MC_question_generation(
                current_object,
                current_relation,
                current_subject,
                disturb_nodes[0],
                disturb_nodes[1],
                disturb_nodes[2],
                query_subject=True,
                subject_topic=current_topic,
            )
            if MC_question:
                MC_question.update(
                    {
                        "triplet": [current_subject, current_relation, current_object],
                        "ask": "subject",
                        "topic": current_topic,
                    }
                )
                return MC_question
        return None

    def _generate_object_mc_question(
        self, current_subject: str, current_relation: str, current_object: str, current_topic: str
    ) -> Optional[Dict[str, Any]]:
        disturb_nodes = self._get_object_distractors(
            current_subject, current_relation, current_object
        )

        if len(disturb_nodes) >= 3:
            MC_question = self.iterator.question_generator.MC_question_generation(
                current_subject,
                current_relation,
                current_object,
                disturb_nodes[0],
                disturb_nodes[1],
                disturb_nodes[2],
                query_subject=False,
                subject_topic=current_topic,
            )
            if MC_question:
                MC_question.update(
                    {
                        "triplet": [current_subject, current_relation, current_object],
                        "ask": "object",
                        "topic": current_topic,
                    }
                )
                return MC_question
        return None

    def _get_subject_distractors(
        self, current_subject: str, current_relation: str, current_object: str
    ) -> List[str]:
        disturb_nodes = []
        count = 0
        inedges = [
            u
            for u, attr, v in self.iterator.object_to_triplets.get(current_object, [])
            if attr == current_relation and v == current_object
        ]

        if len(self.iterator.relation_set[current_relation]) >= 4:
            flag = 0
            while count < 3 and flag < 100:
                random_edge = random.choice(self.iterator.relation_set[current_relation])
                random_node = random_edge[0]
                if (
                    random_node not in disturb_nodes
                    and random_node != current_subject
                    and random_node not in inedges
                    and random_node != current_object
                ):
                    disturb_nodes.append(random_node)
                    count += 1
                flag += 1
        return disturb_nodes

    def _get_object_distractors(
        self, current_subject: str, current_relation: str, current_object: str
    ) -> List[str]:
        disturb_nodes = []
        count = 0
        outedges = [
            v
            for u, attr, v in self.iterator.subject_to_triplets.get(current_subject, [])
            if attr == current_relation and u == current_subject
        ]

        if len(self.iterator.relation_set[current_relation]) >= 4:
            flag = 0
            while count < 3 and flag < 100:
                random_edge = random.choice(self.iterator.relation_set[current_relation])
                random_node = random_edge[2]
                if (
                    random_node not in disturb_nodes
                    and random_node not in outedges
                    and random_node != current_subject
                ):
                    disturb_nodes.append(random_node)
                    count += 1
                flag += 1
        return disturb_nodes


class YesNoQuestionHandler(QuestionHandler):
    """Handler for Yes/No questions"""

    def determine_correctness(self, result: Dict[str, Any]) -> bool:
        llm_answer: str | None = result["output"]
        ground_truth: str = result["ans"]

        if llm_answer is None:
            return False

        lower_llm_answer = llm_answer.lower().strip()
        lower_ground_truth = ground_truth.lower().strip()

        return lower_llm_answer.startswith(lower_ground_truth)

    def generate_questions(
        self,
        current_subject: str,
        current_relation: str,
        current_object: str,
        current_topic: str,
        duplicate_relation_query_object: set,
        duplicate_relation_query_subject: set,
    ) -> Optional[Dict[str, Any]]:

        random_number = random.random()

        if random_number < 0.5:
            # Generate positive question
            return self._generate_positive_question(
                current_subject, current_relation, current_object, current_topic
            )
        else:
            # Generate negative question
            return self._generate_negative_question(
                current_subject, current_relation, current_object, current_topic
            )

    def _generate_positive_question(
        self, current_subject: str, current_relation: str, current_object: str, current_topic: str
    ) -> Optional[Dict[str, Any]]:
        yes_no_question = self.iterator.question_generator.yes_no_question_generation(
            current_subject, current_relation, current_object, "Yes"
        )
        if yes_no_question:
            yes_no_question.update(
                {
                    "triplet": [current_subject, current_relation, current_object],
                    "ask": "object",
                    "topic": current_topic,
                }
            )
            return yes_no_question
        return None

    def _generate_negative_question(
        self, current_subject: str, current_relation: str, current_object: str, current_topic: str
    ) -> Optional[Dict[str, Any]]:
        # Get distractors for negative questions
        disturb_nodes = self._get_distractors(current_subject, current_relation, current_object)

        if disturb_nodes:
            disturb_node = random.choice(disturb_nodes)
            yes_no_question = self.iterator.question_generator.yes_no_question_generation(
                current_subject, current_relation, disturb_node, "No"
            )
            if yes_no_question:
                yes_no_question.update(
                    {
                        "triplet": [current_subject, current_relation, current_object],
                        "ask": "object",
                        "topic": current_topic,
                    }
                )
                return yes_no_question
        return None

    def _get_distractors(
        self, current_subject: str, current_relation: str, current_object: str
    ) -> List[str]:
        disturb_nodes = []
        outedges = [
            v
            for u, attr, v in self.iterator.subject_to_triplets.get(current_subject, [])
            if attr == current_relation and u == current_subject
        ]

        # First try to get distractors from existing relation set
        if len(self.iterator.relation_set[current_relation]) >= 2:
            flag = 0
            count = 0
            while count < 3 and flag < 100:
                random_edge = random.choice(self.iterator.relation_set[current_relation])
                random_node = random_edge[2]
                if (
                    random_node not in disturb_nodes
                    and random_node != current_object
                    and random_node not in outedges
                    and random_node != current_subject
                ):
                    disturb_nodes.append(random_node)
                    count += 1
                flag += 1

        return disturb_nodes


class QuestionHandlerFactory:
    """Factory class to create appropriate question handlers"""

    @staticmethod
    def create_handler(question_type: str, generator) -> QuestionHandler:
        if question_type == "wh":
            return WhQuestionHandler(generator)
        elif question_type == "MC":
            return McQuestionHandler(generator)
        elif question_type == "yes_no":
            return YesNoQuestionHandler(generator)
        else:
            raise ValueError(f"Unknown question type: {question_type}")


class HalluIterator(BaseIterator):
    def __init__(
        self,
        embedding_model_path: str,
        entity_id_path: str,
        first_result_path: str,
        knowledge_graph_triplet_path: str,
        topic_map: Dict[str, str] | None,
        topic_path: str | None,
        question_generator: QuestionGenerator,
        question_dir: str,
        result_dir: str,
        llm: LLM,
        explore_constant: float,
        low_accuracy_constant: float,
        check_grammar_flag: bool = False,
        diversify_method: str | None = None,
        report_path: str = "report.json",
    ):
        super().__init__(
            embedding_model_path,
            entity_id_path,
            first_result_path,
            knowledge_graph_triplet_path,
            topic_map,
            topic_path,
            question_generator,
        )
        self.question_dir = question_dir
        self.result_dir = result_dir
        self.llm = llm
        self.explore_constant = explore_constant
        self.low_accuracy_constant = low_accuracy_constant
        # Controls for question quality filtering and diversification
        self.check_grammar_flag = check_grammar_flag
        self.diversify_method = diversify_method
        self.report_path = report_path
        self.correctness_list = []
        self.question_handlers = {}  # Cache for question handlers

        self.relation_count = {}
        for item in self.current_result:
            relation = item["triplet"][1]
            self.relation_count[relation] = self.relation_count.get(relation, 0) + 1

        self.relation_correct_count = {}
        for item in self.current_result:
            relation = item["triplet"][1]
            type_ = item["type"]
            is_true = self._determine_true_or_false(item, type_)

            self.correctness_list.append(is_true)
            if is_true:
                self.relation_correct_count[relation] = (
                    self.relation_correct_count.get(relation, 0) + 1
                )

        ## count number of correct and calculate the percentage of total questions
        with open(self.report_path, "w") as f:
            total = len(self.current_result)
            correct = sum(self.correctness_list)
            accuracy = correct / total if total > 0 else 0
            report = [
                {"total_questions": total, "correct_questions": correct, "accuracy": accuracy}
            ]
            json.dump(report, f, ensure_ascii=False, indent=4)

        temp = {}
        alpha = 1  # Laplace smoothing parameter
        for key in self.relation_count.keys():
            correct = self.relation_correct_count.get(key, 0)
            total = self.relation_count[key]
            temp[key] = (correct + alpha) / (total + 2 * alpha)

        # sort the temp dictionary by value in accending order and store in a list
        self.relation_queue = sorted(temp.items(), key=lambda x: x[1])
        self.relation_set = {}

        for subject, relation, object_ in self.total_triplet:
            if self.relation_set.get(relation) is None:
                self.relation_set[relation] = [(subject, relation, object_)]
            else:
                self.relation_set[relation].append((subject, relation, object_))

        # Precompute subject and object to triplets mapping for fast lookup
        self.subject_to_triplets = {}
        self.object_to_triplets = {}
        for s, r, o in self.total_triplet:
            self.subject_to_triplets.setdefault(s, []).append((s, r, o))
            self.object_to_triplets.setdefault(o, []).append((s, r, o))

        self.visited_times = {}

    def _get_question_handler(self, question_type: str) -> QuestionHandler:
        """Get or create a question handler for the given type"""
        if question_type not in self.question_handlers:
            self.question_handlers[question_type] = QuestionHandlerFactory.create_handler(
                question_type, self
            )
        return self.question_handlers[question_type]

    def _determine_true_or_false(self, result, type_=None):
        """
        Determine if the triplet is true or false based on the current result
        """
        # Determine question type from result if not provided
        if type_ is None:
            type_ = result["type"]

        handler = self._get_question_handler(type_)
        return handler.determine_correctness(result)

    def choose_logic(self, subject, object_, is_true, k) -> List[List[str]]:
        """
        Optimized version of choose_logic function.
        is_true: bool, whether to generate a true or false question
        k: number of similar entities to consider
        """
        # Shuffle remaining triplets once
        current_remaining_triplet = list(self.remaining_triplet)
        random.shuffle(current_remaining_triplet)

        # Precompute low and high accuracy relations
        accs = np.array([acc for _, acc in self.relation_queue])
        if not len(accs):
            return current_remaining_triplet
        perc_threshold = np.percentile(accs, self.low_accuracy_constant * 100)
        low_acc_relations = {rel for rel, acc in self.relation_queue if acc <= perc_threshold}
        high_acc_relations = {rel for rel, acc in self.relation_queue if acc > perc_threshold}

        if random.random() < self.explore_constant:
            # Filter triplets by low and high accuracy relations
            low_acc_triplets = [
                triplet for triplet in current_remaining_triplet if triplet[1] in low_acc_relations
            ]
            high_acc_triplets = [
                triplet for triplet in current_remaining_triplet if triplet[1] in high_acc_relations
            ]
            current_remaining_triplet = low_acc_triplets + high_acc_triplets
        elif random.random() < 0.05:
            current_remaining_triplet.sort(key=lambda x: self.relation_count.get(x[1], -1))

        if is_true:
            return current_remaining_triplet

        # False questions: Find top-k similar entities
        candidates = self.topk_similar(subject, k)
        if not candidates:
            return current_remaining_triplet

        # Filter triplets by similar subjects or matching objects
        new_triplets = [
            triplet
            for triplet in current_remaining_triplet
            if triplet[0] in candidates or triplet[2] == object_
        ]

        # Combine filtered triplets with remaining triplets
        return new_triplets + current_remaining_triplet

    def main_algorithm(self, k=5):
        """
        Main algorithm to generate questions using OOP approach
        """
        new_questions = []

        for idx, result in tqdm(enumerate(self.current_result), desc="Processing results"):
            before = len(new_questions)
            is_true = self.correctness_list[idx]
            subject = result["triplet"][0]
            object_ = result["triplet"][2]

            # Step1: choose logic
            new_triplets = self.choose_logic(subject, object_, is_true, k)
            question_type = result["type"]

            # Get appropriate handler for this question type
            handler = self._get_question_handler(question_type)

            fallback_question = None
            for current_subject, current_relation, current_object in new_triplets:
                if current_relation in self.remove_relation:
                    continue

                current_topic = self.topic[current_subject]

                # Compute relation sets for duplicate detection
                relation_query_object = set()
                relation_query_subject = set()
                duplicate_relation_query_object = set()
                duplicate_relation_query_subject = set()

                # Use precomputed subject_to_triplets and object_to_triplets
                for _, relation, _ in self.subject_to_triplets.get(current_subject, []):
                    if relation in relation_query_object:
                        duplicate_relation_query_object.add(relation)
                    else:
                        relation_query_object.add(relation)

                for _, relation, _ in self.object_to_triplets.get(current_object, []):
                    if relation in relation_query_subject:
                        duplicate_relation_query_subject.add(relation)
                    else:
                        relation_query_subject.add(relation)

                # Generate question using appropriate handler
                question = handler.generate_questions(
                    current_subject,
                    current_relation,
                    current_object,
                    current_topic,
                    duplicate_relation_query_object,
                    duplicate_relation_query_subject,
                )

                if question:
                    # Try to filter/diversify this single question. If it passes, accept it.
                    try:
                        filtered = self.question_generator.discard_low_quality_question(
                            [question],
                            self.llm,
                            self.check_grammar_flag,
                            self.diversify_method,
                            verbose=False,
                        )
                    except Exception:
                        filtered = [question]

                    if filtered:
                        new_questions.append(filtered[0])
                        break
                    else:
                        # keep as fallback in case no acceptable question is found
                        if fallback_question is None:
                            fallback_question = question
                        # continue searching other triplets
                        continue

                # Track visited triplets
                triplet = (current_subject, current_relation, current_object)
                self.visited_times[triplet] = self.visited_times.get(triplet, 0) + 1
                if self.visited_times[triplet] > 2:
                    while triplet in self.remaining_triplet:
                        self.remaining_triplet.remove(triplet)

            # If we couldn't find an accepted question for this input, use the fallback (if any)
            if len(new_questions) == before:
                if fallback_question:
                    new_questions.append(fallback_question)
                    # ensure the triplet for fallback is removed from remaining_triplet
                    triplet = tuple(fallback_question["triplet"])
                    while triplet in self.remaining_triplet:
                        self.remaining_triplet.remove(triplet)
            else:
                # Remove processed triplet for the accepted question
                triplet = tuple(new_questions[-1]["triplet"])
                while triplet in self.remaining_triplet:
                    self.remaining_triplet.remove(triplet)

        return new_questions

    def run_with_batch(self, k=10, number_of_loops=5, batch_size=50):
        """
        Run the main algorithm for a given number of loops with batch processing
        """
        self.current_loop = 2  # start from loop 2 since loop 1 is the initialization loop
        for i in range(number_of_loops):
            current_loop_results = self.current_result
            next_loop_results = []
            current_questions = []

            current_correctness_list = self.correctness_list
            next_loop_correctness_list = []

            for j in range(0, len(current_loop_results), batch_size):
                self.current_result = current_loop_results[j : j + batch_size]
                self.correctness_list = current_correctness_list[j : j + batch_size]
                questions = self.main_algorithm(k)

                if not questions:
                    continue

                # questions are generated per-input and already filtered/diversified by main_algorithm
                question_type = questions[0]["type"]

                current_batch_question_path = os.path.join(
                    self.question_dir,
                    f"{question_type}_question_answer_pair_{self.current_loop}_{j // batch_size}.json",
                )
                with open(current_batch_question_path, "w", encoding="utf-8") as f:
                    json.dump(questions, f, ensure_ascii=False, indent=4)

                current_questions.extend(questions)

                res = asyncio.run(async_process_questions_while(questions, self.llm, self.topic))

                output_file_name = (
                    question_type + f"_tempresults_{self.current_loop}_{j // batch_size}.json"
                )
                with open(
                    os.path.join(self.result_dir, output_file_name), "w", encoding="utf-8"
                ) as f:
                    # each result to a single line
                    for result in res:
                        f.write(json.dumps(result, ensure_ascii=False) + "\n")

                next_loop_results.extend(res)

                for item in res:
                    relation = item["triplet"][1]
                    self.relation_count[relation] = self.relation_count.get(relation, 0) + 1

                for item in res:
                    relation = item["triplet"][1]
                    type_ = item["type"]
                    is_true = self._determine_true_or_false(item, type_)
                    next_loop_correctness_list.append(is_true)
                    if is_true:
                        self.relation_correct_count[relation] = (
                            self.relation_correct_count.get(relation, 0) + 1
                        )

                temp = {}
                alpha = 1  # Laplace smoothing parameter
                for key in self.relation_count.keys():
                    correct = self.relation_correct_count.get(key, 0)
                    total = self.relation_count[key]
                    temp[key] = (correct + alpha) / (total + 2 * alpha)

                self.relation_queue = sorted(temp.items(), key=lambda x: x[1])

            # save the questions to a file
            if not current_questions:
                break
            question_type = current_questions[0]["type"]
            current_question_path = os.path.join(
                self.question_dir, f"{question_type}_question_answer_pair_{self.current_loop}.json"
            )
            with open(current_question_path, "w", encoding="utf-8") as f:
                json.dump(current_questions, f, ensure_ascii=False, indent=4)

            # save the results to a file
            output_file_name = question_type + f"_results_{self.current_loop}.json"
            with open(os.path.join(self.result_dir, output_file_name), "w", encoding="utf-8") as f:
                # each result to a single line
                for result in next_loop_results:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")

            self.current_result = next_loop_results
            self.correctness_list = next_loop_correctness_list
            self.current_loop += 1

            # append to the report file
            with open(self.report_path, "r") as f:
                report = json.load(f)

            total = len(self.current_result)
            correct = sum(self.correctness_list)
            accuracy = correct / total if total > 0 else 0
            report.append(
                {"total_questions": total, "correct_questions": correct, "accuracy": accuracy}
            )
            with open(self.report_path, "w") as f:
                json.dump(report, f, ensure_ascii=False, indent=4)
