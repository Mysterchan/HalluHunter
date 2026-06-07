if __name__ == "__main__":
    import os, sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    __package__ = "HalluHunter.src.algorithm"

import random
import numpy as np
import csv
import torch
import torch.nn.functional as F
import json
import asyncio
import os
import pickle

from sentence_transformers import util
from typing import List
from tqdm import tqdm

from .inference import async_process_questions_while
from .questiongenerator import QuestionGenerator
from ..llm.llm import LLM

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import networkx as nx


class BaseIterator:

    def __init__(self):
        raise NotImplementedError("BaseIterator is an abstract class and cannot be instantiated directly.")
    
    def topk_similar(self, entity_name, k=5):
        entity_index = int(self.entity2id[entity_name])
        weight = self.embedding_model.entity_representations[0]._embeddings.weight
        entity_embedding = weight[entity_index]
        cosine_similarities = F.cosine_similarity(entity_embedding.unsqueeze(0), weight, dim=1)
        top_k_indices = torch.topk(cosine_similarities, k + 1).indices
        top_k_indices = top_k_indices[top_k_indices != entity_index][:k]
        top_k_entities = [self.id2entity[idx.item()] for idx in top_k_indices]
        return top_k_entities
    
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
    def read_graph(path):
        with open(path, 'rb') as f:
            directed_graph = pickle.load(f)
        return directed_graph
    
    @staticmethod
    def read_json_to_dict(path):
        with open(path, 'r', encoding='utf-8') as out_file:
            out_file_lines = out_file.readlines()
            out_file_lines = [json.loads(l) for l in out_file_lines]
        return out_file_lines
    
    @staticmethod
    def read_node_set(path):
        with open(path, 'r', encoding='utf-8') as out_file:
            set_node = json.load(out_file)
            set_node = set(set_node)
        return set_node

    @staticmethod
    def read_triplets(path):
        triplets = []
        with open(path, 'r', encoding='utf-8') as file:
            reader = csv.reader(file, delimiter="\t")
            for row in reader:
                if len(row) >= 3:
                    subject, relation, object_ = row[0], row[1], row[2]
                    triplets.append((subject, relation, object_))
        return triplets

    @staticmethod
    def read_json(path):
        with open(path, 'r', encoding='utf-8') as out_file:
            return json.load(out_file)

class BaseIteratorMC(BaseIterator):
    def __init__(self, 
                 embedding_model_path, 
                 entity_id_path, 
                 current_result_path, 
                 knowledge_graph_triplet_path, 
                 topic, 
                 topic_path,
                 graph_path,
                 possible_hop_triplets_list_path_subject,
                 possible_hop_triplets_list_path_object,
                 question_generator):
        self.embedding_model = torch.load(embedding_model_path, weights_only=False)
        self.entity2id = BaseIterator._entity2id(entity_id_path)
        self.id2entity = BaseIterator._id2entity(entity_id_path)
        self.current_result = BaseIterator.read_json_to_dict(current_result_path)
        self.total_triplet = BaseIterator.read_triplets(knowledge_graph_triplet_path)
        self.graph = BaseIterator.read_graph(graph_path)
        self.set_relation()

        if topic is not None:
            self.topic = topic
        else:
            self.topic = BaseIterator.read_json(topic_path) if topic_path else {}

        self.question_generator = question_generator

        self.remaining_triplets_subject = BaseIterator.read_json(possible_hop_triplets_list_path_subject)
        self.remaining_triplets_object = BaseIterator.read_json(possible_hop_triplets_list_path_object)


        self._remove_duplicated_triplets()

    def set_relation(self):
        self.relation_set = {}
        for subject, relation, object_ in self.total_triplet:
            if self.relation_set.get(relation) is None:
                self.relation_set[relation] = [(subject, relation, object_)]
            else:
                self.relation_set[relation].append((subject, relation, object_))
            
        del self.total_triplet

    def topk_similar(self, entity_name, k=5):
        entity_index = int(self.entity2id[entity_name])
        weight = self.embedding_model.entity_representations[0]._embeddings.weight
        entity_embedding = weight[entity_index]
        cosine_similarities = F.cosine_similarity(entity_embedding.unsqueeze(0), weight, dim=1)
        top_k_indices = torch.topk(cosine_similarities, k + 1).indices
        top_k_indices = top_k_indices[top_k_indices != entity_index][:k]
        top_k_entities = [self.id2entity[idx.item()] for idx in top_k_indices]
        return top_k_entities
    
    def _remove_duplicated_triplets(self):
        """
        remove the tested triplets from the remaining triplet
        """
        used_triplets_subject = [result['triplets'] for result in self.current_result if result['ask'] == 'subject']
        used_triplets_object = [result['triplets'] for result in self.current_result if result['ask'] == 'object']
        self.remaining_triplets_subject = [triplets for triplets in self.remaining_triplets_subject if triplets not in used_triplets_subject]
        self.remaining_triplets_object = [triplets for triplets in self.remaining_triplets_object if triplets not in used_triplets_object]
    
class BaseIteratorYesNo(BaseIterator):
    def __init__(self, 
                 embedding_model_path, 
                 entity_id_path, 
                 current_result_path, 
                 knowledge_graph_triplet_path, 
                 topic, 
                 topic_path,
                 graph_path, 
                 possible_hop_triplets_list_path,
                 question_generator):
        self.embedding_model = torch.load(embedding_model_path, weights_only=False)
        self.entity2id = BaseIterator._entity2id(entity_id_path)
        self.id2entity = BaseIterator._id2entity(entity_id_path)
        self.current_result = BaseIterator.read_json_to_dict(current_result_path)
        self.total_triplet = BaseIterator.read_triplets(knowledge_graph_triplet_path)
        self.graph = BaseIterator.read_graph(graph_path)
        self.set_relation()

        if topic is not None:
            self.topic = topic
        else:
            self.topic = BaseIterator.read_json(topic_path) if topic_path else {}

        self.question_generator = question_generator

        self.remaining_triplets = BaseIterator.read_json(possible_hop_triplets_list_path)


        self._remove_duplicated_triplets()

    def set_relation(self):
        self.relation_set = {}
        for subject, relation, object_ in self.total_triplet:
            if self.relation_set.get(relation) is None:
                self.relation_set[relation] = [(subject, relation, object_)]
            else:
                self.relation_set[relation].append((subject, relation, object_))
            
        del self.total_triplet

    def topk_similar(self, entity_name, k=5):
        entity_index = int(self.entity2id[entity_name])
        weight = self.embedding_model.entity_representations[0]._embeddings.weight
        entity_embedding = weight[entity_index]
        cosine_similarities = F.cosine_similarity(entity_embedding.unsqueeze(0), weight, dim=1)
        top_k_indices = torch.topk(cosine_similarities, k + 1).indices
        top_k_indices = top_k_indices[top_k_indices != entity_index][:k]
        top_k_entities = [self.id2entity[idx.item()] for idx in top_k_indices]
        return top_k_entities
    
    def _remove_duplicated_triplets(self):
        """
        remove the tested triplets from the remaining triplet
        """
        used_triplets = [result['triplets'] for result in self.current_result]
        self.remaining_triplets = [triplets for triplets in self.remaining_triplets if triplets not in used_triplets]
    


class QuestionHandler(ABC):
    """Abstract base class for question type handlers"""

    def __init__(self, iterator: BaseIteratorMC):
        self.iterator = iterator

    @abstractmethod
    def determine_correctness(self, result: Dict[str, Any]) -> bool:
        """Determine if the answer is correct for this question type"""
        pass
    
    @abstractmethod
    def generate_questions(self, current_subject: str, current_relation: str, current_object: str, 
                          current_topic: str) -> Optional[Dict[str, Any]]:
        """Generate a question for this question type"""
        pass


class McQuestionHandler(QuestionHandler):
    """Handler for Multiple Choice questions"""
    
    def determine_correctness(self, result: Dict[str, Any]) -> bool:
        llm_answer: str | None = result['output']
        ground_truth: str = result['ans']

        if llm_answer is None:
            return False

        lower_llm_answer = llm_answer.lower().strip()
        lower_ground_truth = ground_truth.lower().strip()
        
        return lower_llm_answer.startswith(lower_ground_truth)

    def generate_questions(self, 
                           triplets: list,
                           current_topic: str,
                           hops: int,
                           object_flag: bool) -> Optional[Dict[str, Any]]:
        first_subject = triplets[0][0]
        relation_lists = [triplet[1] for triplet in triplets]
        first_object = triplets[0][2]
        last_object = triplets[-1][2]

        if object_flag:
            return self._generate_object_mc_question(triplets, first_subject, relation_lists, first_object, last_object, current_topic, hops)
        else:
            return self._generate_subject_mc_question(triplets, first_subject, relation_lists, first_object, last_object, current_topic, hops)

    def _generate_object_mc_question(self, 
                                     triplets: list,
                                     first_subject: str, 
                                     relation_lists: list, 
                                     first_object: str, 
                                     last_object: str, 
                                     current_topic: str,
                                     hops: int
                                     ) -> Optional[Dict[str, Any]]:
        disturb_nodes = self._get_object_distractors(first_subject, relation_lists, first_object, last_object, hops)
        print("parameters for object MC question generation:", first_subject, relation_lists, first_object)
        if len(disturb_nodes) >= 3:
            MC_question = self.iterator.question_generator.MC_question_generation(first_subject, relation_lists, first_object,
                                                                               disturb_nodes[0], disturb_nodes[1], disturb_nodes[2],
                                                                               query_subject=False)
            if MC_question:
                MC_question.update({
                    "triplets": triplets,
                    "ask": 'object',
                    "topic": current_topic,
                    "hops": hops
                })
                return MC_question
        return None
    
    def _generate_subject_mc_question(self, 
                                      triplets: list,
                                      first_subject: str, 
                                      relation_lists: list, 
                                      first_object: str, 
                                      last_object: str,
                                      current_topic: str,
                                      hops: int) -> Optional[Dict[str, Any]]:
        disturb_nodes = self._get_subject_distractors(first_subject, relation_lists, first_object, last_object, hops)
        
        if len(disturb_nodes) >= 3:
            MC_question = self.iterator.question_generator.MC_question_generation(first_object, relation_lists, first_subject,
                                                                               disturb_nodes[0], disturb_nodes[1], disturb_nodes[2],
                                                                               query_subject=True, subject_topic=current_topic)
            if MC_question:
                MC_question.update({
                    "triplets": triplets,
                    "ask": 'subject',
                    "topic": current_topic,
                    "hops": hops
                })
                return MC_question
        return None

    def _get_object_distractors(self, 
                                first_subject: str, 
                                relation_lists: list, 
                                first_object: str, 
                                last_object: str,
                                hops: int) -> List[str]:
        forward_paths = nx.single_source_shortest_path(self.iterator.graph, first_object, cutoff=hops-1).items()
        reachable_nodes = [node for node, _ in forward_paths if node != first_subject]

        last_relation = relation_lists[-1]
        if last_relation in self.iterator.relation_set and len(self.iterator.relation_set[last_relation]) >= 4:
            disturb_nodes = []
            count_disturb = 0
            flag = 0
            
            while count_disturb < 3 and flag < 100:
                random_edge = random.choice(self.iterator.relation_set[last_relation])
                random_node = random_edge[2]  # target node
                if (random_node not in reachable_nodes and
                    random_node != first_subject and
                    random_node != last_object):
                    disturb_nodes.append(random_node)
                    count_disturb += 1
                flag += 1

        return disturb_nodes
    
    def _get_subject_distractors(self, 
                                 first_subject: str, 
                                 relation_lists: list, 
                                 first_object: str, 
                                 last_object: str,
                                 hops: int) -> List[str]:
        forward_paths = nx.single_source_shortest_path(self.iterator.back_directed_graph, first_object, cutoff=hops-1).items()
        reachable_nodes = [node for node, _ in forward_paths if node != first_subject]

        last_relation = relation_lists[-1]
        if last_relation in self.iterator.relation_set and len(self.iterator.relation_set[last_relation]) >= 4:
            disturb_nodes = []
            count_disturb = 0
            flag = 0
            
            while count_disturb < 3 and flag < 100:
                random_edge = random.choice(self.iterator.relation_set[last_relation])
                random_node = random_edge[2]  # target node
                if (random_node not in reachable_nodes and
                    random_node != first_subject and
                    random_node != last_object):
                    disturb_nodes.append(random_node)
                    count_disturb += 1
                flag += 1

        return disturb_nodes
    

class YesNoQuestionHandler(QuestionHandler):
    """Handler for Yes/No questions"""
    
    def determine_correctness(self, result: Dict[str, Any]) -> bool:
        llm_answer: str | None = result['output']
        ground_truth: str = result['ans']

        if llm_answer is None:
            return False

        lower_llm_answer = llm_answer.lower().strip()
        lower_ground_truth = ground_truth.lower().strip()
        
        return lower_llm_answer.startswith(lower_ground_truth)


    def generate_questions(self, triplets, current_topic, hops, object_flag):
        random_number = random.random()

        first_subject = triplets[0][0]
        relation_lists = [triplet[1] for triplet in triplets]
        first_object = triplets[0][2]
        last_object = triplets[-1][2]


        if random_number <= 0.5:
            return self._generate_positive_question(triplets, first_subject, relation_lists, first_object, last_object, current_topic, hops)
        else:
            return self._generate_negative_question(triplets, first_subject, relation_lists, first_object, last_object, current_topic, hops)

    def _generate_positive_question(self, 
                                   triplets, 
                                   first_subject, 
                                   relation_lists, 
                                   first_object, 
                                   last_object, 
                                   current_topic, 
                                   hops):
        yesno_question = self.iterator.question_generator.yes_no_question_generation(first_subject, relation_lists, last_object,
                                                                         'Yes', hops)
        if yesno_question:
            yesno_question.update({
                "triplets": triplets,
                "ask": 'object',
                "topic": current_topic,
                "hops": hops
            })
            return yesno_question
        return None

    def _generate_negative_question(self, 
                                    triplets, 
                                    first_subject, 
                                    relation_lists, 
                                    first_object, 
                                    last_object, 
                                    current_topic, 
                                    hops):
        disturb_nodes = self._get_distractors(first_subject, 
                                              relation_lists, 
                                              first_object, 
                                              last_object, 
                                              hops)
        
        if len(disturb_nodes) >= 0:
            yesno_question = self.iterator.question_generator.yes_no_question_generation(first_subject, relation_lists,
                                                                               disturb_nodes[0], 'No', hops)
            if yesno_question:
                yesno_question.update({
                    "triplets": triplets,
                    "ask": 'object',
                    "topic": current_topic,
                    "hops": hops
                })
                return yesno_question
        return None

    def _get_distractors(self, 
                         first_subject, 
                         relation_lists, 
                         first_object, 
                         last_object, 
                         hops):
        try:
            forward_paths = nx.single_source_shortest_path(self.iterator.graph, first_object, cutoff=hops-1).items()
        except:
            forward_paths = []

        reachable_nodes = [node for node, _ in forward_paths if node != first_subject]

        last_relation = relation_lists[-1]
        if last_relation in self.iterator.relation_set and len(self.iterator.relation_set[last_relation]) >= 2:
            disturb_nodes = []
            count_disturb = 0
            flag = 0
            
            while count_disturb < 3 and flag < 100:
                random_edge = random.choice(self.iterator.relation_set[last_relation])
                random_node = random_edge[2]  # target node
                if (random_node not in reachable_nodes and
                    random_node != first_subject and
                    random_node != last_object):
                    disturb_nodes.append(random_node)
                    count_disturb += 1
                flag += 1

            return disturb_nodes
        
        return []



class QuestionHandlerFactory:
    """Factory class to create appropriate question handlers"""
    
    @staticmethod
    def create_handler(question_type: str, generator) -> QuestionHandler:
        if question_type == "MC":
            return McQuestionHandler(generator)
        elif question_type == "yes_no":
            return YesNoQuestionHandler(generator)
        else:
            raise ValueError(f"Unknown question type: {question_type}")

class HalluIteratorMC(BaseIteratorMC):
    def __init__(self, 
                 embedding_model_path: str, 
                 entity_id_path: str, 
                 first_result_path: str, 
                 knowledge_graph_triplet_path: str, 
                 topic_map: Dict[str, str] | None,
                 topic_path: str | None, 
                 graph_path: str,
                 possible_hop_triplets_list_path_subject: str,
                 possible_hop_triplets_list_path_object: str,
                 question_generator: QuestionGenerator, 
                 question_dir: str, 
                 result_dir: str, 
                 llm: LLM, 
                 explore_constant: float,
                 low_accuracy_constant: float,
                 hops: int = 2,
                 check_grammar_flag: bool = False,
                 diversify_method: str | None = None,
                 report_path: str = "report.json"
                 ):
        super().__init__(embedding_model_path, 
                         entity_id_path, 
                         first_result_path, 
                         knowledge_graph_triplet_path, 
                         topic_map, 
                         topic_path,
                         graph_path,
                         possible_hop_triplets_list_path_subject,
                         possible_hop_triplets_list_path_object,
                         question_generator)
        

        self.back_directed_graph = self.graph.reverse()
        self.question_dir = question_dir
        self.result_dir = result_dir
        self.llm = llm
        self.explore_constant = explore_constant
        self.low_accuracy_constant = low_accuracy_constant
        # Controls for question quality filtering and diversification
        self.check_grammar_flag = check_grammar_flag
        self.diversify_method = diversify_method
        self.hops = hops
        self.report_path = report_path

        self.correctness_list = []
        self.question_handlers = {}  # Cache for question handlers
    
        self.relation_count = [{} for _ in range(self.hops)]
        self.relation_correct_count = [{} for _ in range(self.hops)]

        self.relation_count_subject = [{} for _ in range(self.hops)]
        self.relation_correct_count_subject = [{} for _ in range(self.hops)]

        for item in self.current_result:
            triplets = item["triplets"]
            triplets = (tuple(triplet) for triplet in triplets)
            relations = [triplet[1] for triplet in triplets]

            ask_type = item['ask']
            if ask_type == 'object':
                for index, relation in enumerate(relations):
                    if index == 0:
                        # First level: simple count
                        self.relation_count[index][relation] = self.relation_count[index].get(relation, 0) + 1
                    else:
                        # Nested levels: build path structure
                        current_dict = self.relation_count[index]
                        
                        # Navigate/create the nested path up to current index
                        for path_index in range(index):
                            path_relation = relations[path_index]
                            if path_relation not in current_dict:
                                current_dict[path_relation] = {}
                            current_dict = current_dict[path_relation]
                        
                        # Increment count at the final relation
                        current_dict[relation] = current_dict.get(relation, 0) + 1
                
            else:
                for index, relation in enumerate(relations):
                    if index == 0:
                        # First level: simple count
                        self.relation_count_subject[index][relation] = self.relation_count_subject[index].get(relation, 0) + 1
                    else:
                        # Nested levels: build path structure
                        current_dict = self.relation_count_subject[index]
                        
                        # Navigate/create the nested path up to current index
                        for path_index in range(index):
                            path_relation = relations[path_index]
                            if path_relation not in current_dict:
                                current_dict[path_relation] = {}
                            current_dict = current_dict[path_relation]
                        
                        # Increment count at the final relation
                        current_dict[relation] = current_dict.get(relation, 0) + 1
                
        for item in self.current_result:
            ask_type = item['ask']
            if ask_type == 'object':
                triplets = item["triplets"]
                relations = [triplet[1] for triplet in triplets]
                type_ = "wh" if item['ans'] not in ['Yes', 'No', 'A', 'B', 'C', 'D'] else None
                is_true = self._determine_true_or_false(item, type_)

                self.correctness_list.append(is_true)
                if is_true:
                    for index, triplet in enumerate(relations):
                        if index == 0:
                            # First level: simple count
                            self.relation_correct_count[index][triplet] = self.relation_correct_count[index].get(triplet, 0) + 1
                        else:
                            # Nested levels: build path structure
                            current_dict = self.relation_correct_count[index]
                            # Navigate/create the nested path up to current index
                            for path_index in range(index):
                                path_relation = relations[path_index]
                                if path_relation not in current_dict:
                                    current_dict[path_relation] = {}
                                current_dict = current_dict[path_relation]
                            
                            # Increment count at the final relation
                            current_dict[triplet] = current_dict.get(triplet, 0) + 1
            
            else:
                triplets = item["triplets"]
                relations = [triplet[1] for triplet in triplets]
                type_ = "wh" if item['ans'] not in ['Yes', 'No', 'A', 'B', 'C', 'D'] else None
                is_true = self._determine_true_or_false(item, type_)

                self.correctness_list.append(is_true)
                if is_true:
                    for index, triplet in enumerate(relations):
                        if index == 0:
                            # First level: simple count
                            self.relation_correct_count_subject[index][triplet] = self.relation_correct_count_subject[index].get(triplet, 0) + 1
                        else:
                            # Nested levels: build path structure
                            current_dict = self.relation_correct_count_subject[index]
                            
                            # Navigate/create the nested path up to current index
                            for path_index in range(index):
                                path_relation = relations[path_index]
                                if path_relation not in current_dict:
                                    current_dict[path_relation] = {}
                                current_dict = current_dict[path_relation]
                            current_dict[triplet] = current_dict.get(triplet, 0) + 1
                        


        temp = [{} for _ in range(self.hops)]
        alpha = 1  # Laplace smoothing parameter
        for i in range(self.hops):
            if i == 0:
                # First level: simple calculation
                for key in self.relation_count[i].keys():
                    correct = self.relation_correct_count[i].get(key, 0)
                    total = self.relation_count[i][key]
                    temp[i][key] = (correct + alpha) / (total + 2 * alpha)
            else:
                # Nested levels: use recursive function
                temp[i] = self._calculate_nested_accuracy(
                    self.relation_count[i], 
                    self.relation_correct_count[i], 
                    alpha
                )
        # iterate through the temp dictionary and flatten it
        # sort the temp dictionary by value in accending order and store in a list
        self.relation_queue = []
        self.relation_queue.append(sorted(temp[0].items(), key=lambda x: x[1]))
        flattened = self._flatten_nested_dict(temp[-1])
        self.relation_queue.append(sorted(flattened, key=lambda x: x[1]))

        temp = [{} for _ in range(self.hops)]
        for i in range(self.hops):
            if i == 0:
                # First level: simple calculation
                for key in self.relation_count_subject[i].keys():
                    correct = self.relation_correct_count_subject[i].get(key, 0)
                    total = self.relation_count_subject[i][key]
                    temp[i][key] = (correct + alpha) / (total + 2 * alpha)
            else:
                # Nested levels: use recursive function
                temp[i] = self._calculate_nested_accuracy(
                    self.relation_count_subject[i], 
                    self.relation_correct_count_subject[i], 
                    alpha
                )
        
        self.relation_queue_subject = []
        self.relation_queue_subject.append(sorted(temp[0].items(), key=lambda x: x[1]))
        flattened_subject = self._flatten_nested_dict(temp[-1])
        self.relation_queue_subject.append(sorted(flattened_subject, key=lambda x: x[1]))

        
        ## count number of correct and calculate the percentage of total questions
        with open(self.report_path, "w") as f:
            total = len(self.current_result)
            correct = sum(self.correctness_list)
            accuracy = correct / total if total > 0 else 0
            report = [{
                "total_questions": total,
                "correct_questions": correct,
                "accuracy": accuracy
            }]
            json.dump(report, f, ensure_ascii=False, indent=4)

    def _calculate_nested_accuracy(self, relation_dict, correct_dict, alpha=1):
        """
        Recursively calculate accuracy for nested relation dictionaries
        """
        temp_dict = {}
        
        for key in relation_dict.keys():
            if isinstance(relation_dict[key], dict):
                # Nested dictionary - recurse
                temp_dict[key] = self._calculate_nested_accuracy(
                    relation_dict[key], 
                    correct_dict.get(key, {}), 
                    alpha
                )
            else:
                # Leaf node - calculate accuracy
                correct = correct_dict.get(key, 0)
                total = relation_dict[key]
                temp_dict[key] = (correct + alpha) / (total + 2 * alpha)
        
        return temp_dict

    def _flatten_nested_dict(self, nested_dict, path=[]):
        """
        Flatten nested dictionary for sorting
        Returns list of (path_tuple, accuracy) pairs
        """
        items = []
        for key, value in nested_dict.items():
            current_path = path + [key]
            if isinstance(value, dict):
                items.extend(self._flatten_nested_dict(value, current_path))
            else:
                items.append((tuple(current_path), value))
        return items

    def _get_question_handler(self, question_type: str) -> QuestionHandler:
        """Get or create a question handler for the given type"""
        if question_type not in self.question_handlers:
            self.question_handlers[question_type] = QuestionHandlerFactory.create_handler(question_type, self)
        return self.question_handlers[question_type]

    def _determine_true_or_false(self, result, type_=None):
        """
        Determine if the triplet is true or false based on the current result
        """
        # Determine question type from result if not provided
        if type_ is None:
            type_ = "wh" if result['ans'] not in ['Yes', 'No', 'A', 'B', 'C', 'D'] else "yes_no"
            if result['ans'] in ['A', 'B', 'C', 'D']:
                type_ = "MC"

        print(f"Determining correctness for question type: {type_}")
        
        handler = self._get_question_handler(type_)
        return handler.determine_correctness(result)

    def choose_logic_mc_object(self, subject, object_, is_true, k) -> List[List[str]]:
        """
        is_true: bool, whether to generate a true or false question
        k: number of similar entities to consider
        """
        # Precompute low and high accuracy relations

        current_remaining_triplet = list(self.remaining_triplets_object)
        random.shuffle(current_remaining_triplet)

        random_num = random.random()


        if random_num < self.explore_constant:
            low_acc_relations = {rel for rel, acc in self.relation_queue[0] if acc <= self.low_accuracy_constant}
            current_remaining_triplet = [triplets for triplets in self.remaining_triplets_object if triplets[0][1] in low_acc_relations]

        elif random_num < 0.05:
            # sort the remaining triplets based on the accuracy of their first relation
            relation_accuracy = {rel: acc for rel, acc in self.relation_queue[0]}
            current_remaining_triplet = sorted(self.remaining_triplets_object, key=lambda triplet: relation_accuracy.get(triplet[0][1], 1))


        if is_true:
            return current_remaining_triplet + self.remaining_triplets_subject
        
        candidates = self.topk_similar(subject, k)
        if not candidates:
            return current_remaining_triplet + self.remaining_triplets_subject

        # Filter triplets by similar subjects or matching objects
        new_triplets = [
            triplets for triplets in current_remaining_triplet
            if triplets[0][0] in candidates or triplets[-1][2] == object_
        ]

        return new_triplets + current_remaining_triplet + self.remaining_triplets_subject

    def choose_logic_mc_subject(self, subject, object_, is_true, k) -> List[List[str]]:
        current_remaining_triplet = list(self.remaining_triplets_subject)
        random.shuffle(current_remaining_triplet)

        random_num = random.random()

        if random_num < self.explore_constant:
            low_acc_relations = {rel for rel, acc in self.relation_queue_subject[0] if acc <= self.low_accuracy_constant}
            current_remaining_triplet = [triplets for triplets in self.remaining_triplets_subject if triplets[0][1] in low_acc_relations]

        elif random_num < 0.05:
            # sort the remaining triplets based on the accuracy of their first relation
            relation_accuracy = {rel: acc for rel, acc in self.relation_queue_subject[0]}
            current_remaining_triplet = sorted(self.remaining_triplets_subject, key=lambda triplet: relation_accuracy.get(triplet[0][1], 1))

        if is_true:
            return current_remaining_triplet + self.remaining_triplets_subject

        candidates = self.topk_similar(subject, k)
        if not candidates:
            return current_remaining_triplet + self.remaining_triplets_subject
        
        # Filter triplets by similar subjects or matching objects
        new_triplets = [
            triplets for triplets in current_remaining_triplet
            if triplets[0][0] in candidates or triplets[-1][2] == object_
        ]

        return new_triplets + current_remaining_triplet + self.remaining_triplets_subject




    def main_algorithm(self, k=5):
        """
        Main algorithm to generate multi-hop questions based on graph structure
        Modified to use single_source_shortest_path starting from triplet endpoints
        """
        new_questions = []
        for idx, result in tqdm(enumerate(self.current_result), desc="Processing results"):
            is_true = self.correctness_list[idx]
            subject = result["triplets"][0][0]
            object_ = result["triplets"][-1][-1]
            
            question_type = result["type"]
            ask_type = result['ask']
            handler = self._get_question_handler(question_type)
            object_flag = False
            fallback_question = None
            filtered = None

            print("Generating question for triplet:", result["triplets"])

            if ask_type == 'object':
                object_flag = True
                new_triplets = self.choose_logic_mc_object(subject, object_, is_true, k)
            else:
                new_triplets = self.choose_logic_mc_subject(subject, object_, is_true, k)

            print("number of candidate triplets for question generation:", len(new_triplets))

            for triplets in new_triplets:
                first_subject = triplets[0][0]
                current_topic = self.topic[first_subject]


                question = handler.generate_questions(triplets, current_topic, self.hops, object_flag)

                if question:
                    try:
                        filtered = self.question_generator.discard_low_quality_question(
                            [question], self.llm, self.check_grammar_flag, self.diversify_method, verbose=False
                        )
                    except Exception:
                        print(f"Error occurred while filtering question: {question}")
                        filtered = [question]
                    
                    if filtered:
                        new_questions.append(filtered[0])
                        break
                    else:
                        if fallback_question is None:
                            fallback_question = question
                        continue

            if len(new_questions) <= idx and fallback_question is not None:
                new_questions.append(fallback_question)

                triplets = fallback_question["triplets"]


        return new_questions
    
    def run_with_batch(self, k=5, number_of_loops=1, batch_size=20):
        """
        Run the main algorithm for a given number of loops with batch processing
        """
        self.current_loop = 2 # start from loop 2 since loop 1 is the initialization loop
        for i in range(number_of_loops):
            current_loop_results = self.current_result
            next_loop_results = []
            current_questions = []

            current_correctness_list = self.correctness_list
            next_loop_correctness_list = []
            
            for j in range(0, len(current_loop_results), batch_size):
                self.current_result = current_loop_results[j:j + batch_size]
                self.correctness_list = current_correctness_list[j:j + batch_size]
                questions = self.main_algorithm(k)

                if not questions:
                    print("No questions generated for current batch, skipping to next batch.")
                    continue

                # questions are generated per-input and already filtered/diversified by main_algorithm
                question_type = questions[0]["type"]

                current_batch_question_path = os.path.join(self.question_dir, f"{question_type}_question_answer_pair_{self.current_loop}_{j // batch_size}.json")
                with open(current_batch_question_path, "w", encoding='utf-8') as f:
                    json.dump(questions, f, ensure_ascii=False, indent=4)

                current_questions.extend(questions)

                res = asyncio.run(async_process_questions_while(questions, self.llm, self.topic))

                output_file_name = question_type + f"_tempresults_{self.current_loop}_{j // batch_size}.json"
                with open(os.path.join(self.result_dir, output_file_name), "w", encoding='utf-8') as f:
                    # each result to a single line
                    for result in res:
                        f.write(json.dumps(result, ensure_ascii=False) + "\n")
                
                next_loop_results.extend(res)

                for item in res:
                    ask_type = item['ask']
                    if ask_type == "object":
                        triplets = item["triplets"]
                        relations = [triplet[1] for triplet in triplets]
                        for index, relation in enumerate(relations):
                            
                            if index == 0:
                                # First level: simple count
                                self.relation_count[index][relation] = self.relation_count[index].get(relation, 0) + 1
                            else:
                                # Nested levels: build path structure
                                current_dict = self.relation_count[index]
                                
                                # Navigate/create the nested path up to current index
                                for path_index in range(index):
                                    path_relation = relations[path_index]
                                    if path_relation not in current_dict:
                                        current_dict[path_relation] = {}
                                    current_dict = current_dict[path_relation]
                                
                                # Increment count at the final relation
                                current_dict[relation] = current_dict.get(relation, 0) + 1
                    else:
                        triplets = item["triplets"]
                        relations = [triplet[1] for triplet in triplets]
                        for index, relation in enumerate(relations):
                            
                            if index == 0:
                                # First level: simple count
                                self.relation_count_subject[index][relation] = self.relation_count_subject[index].get(relation, 0) + 1
                            else:
                                # Nested levels: build path structure
                                current_dict = self.relation_count_subject[index]
                                
                                # Navigate/create the nested path up to current index
                                for path_index in range(index):
                                    path_relation = relations[path_index]
                                    if path_relation not in current_dict:
                                        current_dict[path_relation] = {}
                                    current_dict = current_dict[path_relation]
                                
                                # Increment count at the final relation
                                current_dict[relation] = current_dict.get(relation, 0) + 1

                for item in res:
                    ask_type = item['ask']
                    if ask_type == "object":
                        triplets = item["triplets"]
                        relations = [triplet[1] for triplet in triplets]
                        type_ = "wh" if item['ans'] not in ['Yes', 'No', 'A', 'B', 'C', 'D'] else None
                        is_true = self._determine_true_or_false(item, type_)
                        next_loop_correctness_list.append(is_true)
                        if is_true:
                            for index, triplet in enumerate(relations):
                                if index == 0:
                                    # First level: simple count
                                    self.relation_correct_count[index][triplet] = self.relation_correct_count[index].get(triplet, 0) + 1
                                else:
                                    # Nested levels: build path structure
                                    current_dict = self.relation_correct_count[index]
                                    
                                    # Navigate/create the nested path up to current index
                                    for path_index in range(index):
                                        path_relation = relations[path_index]
                                        if path_relation not in current_dict:
                                            current_dict[path_relation] = {}
                                        current_dict = current_dict[path_relation]
                                    
                                    # Increment count at the final relation
                                    current_dict[triplet] = current_dict.get(triplet, 0) + 1
                    else:
                        triplets = item["triplets"]
                        relations = [triplet[1] for triplet in triplets]
                        type_ = "wh" if item['ans'] not in ['Yes', 'No', 'A', 'B', 'C', 'D'] else None
                        is_true = self._determine_true_or_false(item, type_)
                        next_loop_correctness_list.append(is_true)
                        if is_true:
                            for index, triplet in enumerate(relations):
                                if index == 0:
                                    # First level: simple count
                                    self.relation_correct_count_subject[index][triplet] = self.relation_correct_count_subject[index].get(triplet, 0) + 1
                                else:
                                    # Nested levels: build path structure
                                    current_dict = self.relation_correct_count_subject[index]
                                    
                                    # Navigate/create the nested path up to current index
                                    for path_index in range(index):
                                        path_relation = relations[path_index]
                                        if path_relation not in current_dict:
                                            current_dict[path_relation] = {}
                                        current_dict = current_dict[path_relation]
                                    
                                    # Increment count at the final relation
                                    current_dict[triplet] = current_dict.get(triplet, 0) + 1


                temp = [{} for _ in range(self.hops)]
                alpha = 1  # Laplace smoothing parameter
                for i in range(self.hops):
                    if i == 0:
                        # First level: simple calculation
                        for key in self.relation_count[i].keys():
                            correct = self.relation_correct_count[i].get(key, 0)
                            total = self.relation_count[i][key]
                            temp[i][key] = (correct + alpha) / (total + 2 * alpha)
                    else:
                        # Nested levels: use recursive function
                        temp[i] = self._calculate_nested_accuracy(
                            self.relation_count[i], 
                            self.relation_correct_count[i], 
                            alpha
                        )

                # sort the temp dictionary by value in accending order and store in a list
                self.relation_queue = []
                self.relation_queue.append(sorted(temp[0].items(), key=lambda x: x[1]))
                flattened = self._flatten_nested_dict(temp[-1])
                self.relation_queue.append(sorted(flattened, key=lambda x: x[1]))

                

                # consider the subject part
                temp = [{} for _ in range(self.hops)]
                alpha = 1  # Laplace smoothing parameter
                for i in range(self.hops):
                    if i == 0:
                        # First level: simple calculation
                        for key in self.relation_count_subject[i].keys():
                            correct = self.relation_correct_count_subject[i].get(key, 0)
                            total = self.relation_count_subject[i][key]
                            temp[i][key] = (correct + alpha) / (total + 2 * alpha)
                    else:
                        # Nested levels: use recursive function
                        temp[i] = self._calculate_nested_accuracy(
                            self.relation_count_subject[i], 
                            self.relation_correct_count_subject[i], 
                            alpha
                        )
                
                # sort the temp dictionary by value in accending order and store in a list
                self.relation_queue_subject = []
                self.relation_queue_subject.append(sorted(temp[0].items(), key=lambda x: x[1]))
                flattened_subject = self._flatten_nested_dict(temp[-1])
                self.relation_queue_subject.append(flattened_subject)

                

            # save the questions to a file
            question_type = current_questions[0]["type"]
            current_question_path = os.path.join(self.question_dir, f"{question_type}_question_answer_pair_{self.current_loop}.json")
            with open(current_question_path, "w", encoding='utf-8') as f:
                json.dump(current_questions, f, ensure_ascii=False, indent=4)

            # save the results to a file
            output_file_name = question_type + f"_results_{self.current_loop}.json"
            with open(os.path.join(self.result_dir, output_file_name), "w", encoding='utf-8') as f:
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
            report.append({
                "total_questions": total,
                "correct_questions": correct,
                "accuracy": accuracy
            })
            with open(self.report_path, "w") as f:
                json.dump(report, f, ensure_ascii=False, indent=4)




class HalluIteratorYesNo(BaseIteratorYesNo):
    def __init__(self, 
                 embedding_model_path: str, 
                 entity_id_path: str, 
                 first_result_path: str, 
                 knowledge_graph_triplet_path: str, 
                 topic_map: Dict[str, str] | None,
                 topic_path: str | None, 
                 graph_path: str,
                 possible_hop_triplets_list_path: str,
                 question_generator: QuestionGenerator, 
                 question_dir: str, 
                 result_dir: str, 
                 llm: LLM, 
                 explore_constant: float,
                 low_accuracy_constant: float,
                 hops: int = 2,
                 check_grammar_flag: bool = False,
                 diversify_method: str | None = None,
                 report_path: str = "report.json"
                 ):
        super().__init__(embedding_model_path, 
                         entity_id_path, 
                         first_result_path, 
                         knowledge_graph_triplet_path, 
                         topic_map, 
                         topic_path,
                         graph_path,
                         possible_hop_triplets_list_path,
                         question_generator)
        

        self.question_dir = question_dir
        self.result_dir = result_dir
        self.llm = llm
        self.explore_constant = explore_constant
        self.low_accuracy_constant = low_accuracy_constant
        # Controls for question quality filtering and diversification
        self.check_grammar_flag = check_grammar_flag
        self.diversify_method = diversify_method
        self.hops = hops
        self.report_path = report_path

        self.correctness_list = []
        self.question_handlers = {}  # Cache for question handlers

        self.relation_count = [{} for _ in range(self.hops)]
        self.relation_correct_count = [{} for _ in range(self.hops)]


        for item in self.current_result:
            triplets = item["triplets"]
            triplets = (tuple(triplet) for triplet in triplets)
            relations = [triplet[1] for triplet in triplets]

            for index, relation in enumerate(relations):
                if index == 0:
                    # First level: simple count
                    self.relation_count[index][relation] = self.relation_count[index].get(relation, 0) + 1
                else:
                    # Nested levels: build path structure
                    current_dict = self.relation_count[index]
                    
                    # Navigate/create the nested path up to current index
                    for path_index in range(index):
                        path_relation = relations[path_index]
                        if path_relation not in current_dict:
                            current_dict[path_relation] = {}
                        current_dict = current_dict[path_relation]
                    
                    # Increment count at the final relation
                    current_dict[relation] = current_dict.get(relation, 0) + 1
                
           
        for item in self.current_result:
            triplets = item["triplets"]
            relations = [triplet[1] for triplet in triplets]
            type_ = "wh" if item['ans'] not in ['Yes', 'No', 'A', 'B', 'C', 'D'] else None
            is_true = self._determine_true_or_false(item, type_)

            self.correctness_list.append(is_true)
            if is_true:
                for index, triplet in enumerate(relations):
                    if index == 0:
                        # First level: simple count
                        self.relation_correct_count[index][triplet] = self.relation_correct_count[index].get(triplet, 0) + 1
                    else:
                        # Nested levels: build path structure
                        current_dict = self.relation_correct_count[index]
                        # Navigate/create the nested path up to current index
                        for path_index in range(index):
                            path_relation = relations[path_index]
                            if path_relation not in current_dict:
                                current_dict[path_relation] = {}
                            current_dict = current_dict[path_relation]
                        
                        # Increment count at the final relation
                        current_dict[triplet] = current_dict.get(triplet, 0) + 1
            
            

        temp = [{} for _ in range(self.hops)]
        alpha = 1  # Laplace smoothing parameter
        for i in range(self.hops):
            if i == 0:
                # First level: simple calculation
                for key in self.relation_count[i].keys():
                    correct = self.relation_correct_count[i].get(key, 0)
                    total = self.relation_count[i][key]
                    temp[i][key] = (correct + alpha) / (total + 2 * alpha)
            else:
                # Nested levels: use recursive function
                temp[i] = self._calculate_nested_accuracy(
                    self.relation_count[i], 
                    self.relation_correct_count[i], 
                    alpha
                )
        # iterate through the temp dictionary and flatten it
        # sort the temp dictionary by value in accending order and store in a list
        self.relation_queue = []
        self.relation_queue.append(sorted(temp[0].items(), key=lambda x: x[1]))
        flattened = self._flatten_nested_dict(temp[-1])
        self.relation_queue.append(sorted(flattened, key=lambda x: x[1]))

        ## count number of correct and calculate the percentage of total questions
        with open(self.report_path, "w") as f:
            total = len(self.current_result)
            correct = sum(self.correctness_list)
            accuracy = correct / total if total > 0 else 0
            report = [{
                "total_questions": total,
                "correct_questions": correct,
                "accuracy": accuracy
            }]
            json.dump(report, f, ensure_ascii=False, indent=4)


    def _calculate_nested_accuracy(self, relation_dict, correct_dict, alpha=1):
        """
        Recursively calculate accuracy for nested relation dictionaries
        """
        temp_dict = {}
        
        for key in relation_dict.keys():
            if isinstance(relation_dict[key], dict):
                # Nested dictionary - recurse
                temp_dict[key] = self._calculate_nested_accuracy(
                    relation_dict[key], 
                    correct_dict.get(key, {}), 
                    alpha
                )
            else:
                # Leaf node - calculate accuracy
                correct = correct_dict.get(key, 0)
                total = relation_dict[key]
                temp_dict[key] = (correct + alpha) / (total + 2 * alpha)
        
        return temp_dict

    def _flatten_nested_dict(self, nested_dict, path=[]):
        """
        Flatten nested dictionary for sorting
        Returns list of (path_tuple, accuracy) pairs
        """
        items = []
        for key, value in nested_dict.items():
            current_path = path + [key]
            if isinstance(value, dict):
                items.extend(self._flatten_nested_dict(value, current_path))
            else:
                items.append((tuple(current_path), value))
        return items

    def _get_question_handler(self, question_type: str) -> QuestionHandler:
        """Get or create a question handler for the given type"""
        if question_type not in self.question_handlers:
            self.question_handlers[question_type] = QuestionHandlerFactory.create_handler(question_type, self)
        return self.question_handlers[question_type]

    def _determine_true_or_false(self, result, type_=None):
        """
        Determine if the triplet is true or false based on the current result
        """
        # Determine question type from result if not provided
        if type_ is None:
            type_ = "wh" if result['ans'] not in ['Yes', 'No', 'A', 'B', 'C', 'D'] else "yes_no"
            if result['ans'] in ['A', 'B', 'C', 'D']:
                type_ = "MC"

        print(f"Determining correctness for question type: {type_}")
        
        handler = self._get_question_handler(type_)
        return handler.determine_correctness(result)

    def choose_logic_yesno(self, subject, object_, is_true, k) -> List[List[str]]:
        """
        is_true: bool, whether to generate a true or false question
        k: number of similar entities to consider
        """
        # Precompute low and high accuracy relations

        current_remaining_triplet = list(self.remaining_triplets)
        random.shuffle(current_remaining_triplet)

        random_num = random.random()


        if random_num < self.explore_constant:
            low_acc_relations = {rel for rel, acc in self.relation_queue[0] if acc <= self.low_accuracy_constant}
            current_remaining_triplet = [triplets for triplets in self.remaining_triplets if triplets[0][1] in low_acc_relations]

        elif random_num < 0.05:
            # sort the remaining triplets based on the accuracy of their first relation
            relation_accuracy = {rel: acc for rel, acc in self.relation_queue[0]}
            current_remaining_triplet = sorted(self.remaining_triplets, key=lambda triplet: relation_accuracy.get(triplet[0][1], 1))


        if is_true:
            return current_remaining_triplet + self.remaining_triplets
        
        candidates = self.topk_similar(subject, k)
        if not candidates:
            return current_remaining_triplet + self.remaining_triplets

        # Filter triplets by similar subjects or matching objects
        new_triplets = [
            triplets for triplets in current_remaining_triplet
            if triplets[0][0] in candidates or triplets[-1][2] == object_
        ]

        return new_triplets + current_remaining_triplet + self.remaining_triplets

    def main_algorithm(self, k=5):
        """
        Main algorithm to generate multi-hop questions based on graph structure
        Modified to use single_source_shortest_path starting from triplet endpoints
        """
        new_questions = []
        for idx, result in tqdm(enumerate(self.current_result), desc="Processing results"):
            is_true = self.correctness_list[idx]
            subject = result["triplets"][0][0]
            object_ = result["triplets"][-1][-1]
            
            question_type = result["type"]
            ask_type = result['ask']
            handler = self._get_question_handler(question_type)
            object_flag = False
            fallback_question = None
            filtered = None

            print("Generating question for triplet:", result["triplets"])

            new_triplets = self.choose_logic_yesno(subject, object_, is_true, k)

            print("number of candidate triplets for question generation:", len(new_triplets))

            for triplets in new_triplets:
                first_subject = triplets[0][0]
                current_topic = self.topic[first_subject]


                question = handler.generate_questions(triplets, current_topic, self.hops, object_flag)

                if question:
                    try:
                        filtered = self.question_generator.discard_low_quality_question(
                            [question], self.llm, self.check_grammar_flag, self.diversify_method, verbose=False
                        )
                    except Exception:
                        print(f"Error occurred while filtering question: {question}")
                        filtered = [question]
                    
                    if filtered:
                        new_questions.append(filtered[0])
                        break
                    else:
                        if fallback_question is None:
                            fallback_question = question
                        continue

            if len(new_questions) <= idx and fallback_question is not None:
                new_questions.append(fallback_question)

                triplets = fallback_question["triplets"]


        return new_questions
    
    def run_with_batch(self, k=5, number_of_loops=1, batch_size=20):
        """
        Run the main algorithm for a given number of loops with batch processing
        """
        self.current_loop = 2 # start from loop 2 since loop 1 is the initialization loop
        for i in range(number_of_loops):
            current_loop_results = self.current_result
            next_loop_results = []
            current_questions = []

            current_correctness_list = self.correctness_list
            next_loop_correctness_list = []
            
            for j in range(0, len(current_loop_results), batch_size):
                self.current_result = current_loop_results[j:j + batch_size]
                self.correctness_list = current_correctness_list[j:j + batch_size]
                questions = self.main_algorithm(k)

                if not questions:
                    print("No questions generated for current batch, skipping to next batch.")
                    continue

                # questions are generated per-input and already filtered/diversified by main_algorithm
                question_type = questions[0]["type"]

                current_batch_question_path = os.path.join(self.question_dir, f"{question_type}_question_answer_pair_{self.current_loop}_{j // batch_size}.json")
                with open(current_batch_question_path, "w", encoding='utf-8') as f:
                    json.dump(questions, f, ensure_ascii=False, indent=4)

                current_questions.extend(questions)

                res = asyncio.run(async_process_questions_while(questions, self.llm, self.topic))

                output_file_name = question_type + f"_tempresults_{self.current_loop}_{j // batch_size}.json"
                with open(os.path.join(self.result_dir, output_file_name), "w", encoding='utf-8') as f:
                    # each result to a single line
                    for result in res:
                        f.write(json.dumps(result, ensure_ascii=False) + "\n")
                
                next_loop_results.extend(res)

                for item in res:
                    ask_type = item['ask']
                    triplets = item["triplets"]
                    relations = [triplet[1] for triplet in triplets]
                    for index, relation in enumerate(relations):
                        
                        if index == 0:
                            # First level: simple count
                            self.relation_count[index][relation] = self.relation_count[index].get(relation, 0) + 1
                        else:
                            # Nested levels: build path structure
                            current_dict = self.relation_count[index]
                            
                            # Navigate/create the nested path up to current index
                            for path_index in range(index):
                                path_relation = relations[path_index]
                                if path_relation not in current_dict:
                                    current_dict[path_relation] = {}
                                current_dict = current_dict[path_relation]
                            
                            # Increment count at the final relation
                            current_dict[relation] = current_dict.get(relation, 0) + 1
                    
                for item in res:
                    triplets = item["triplets"]
                    relations = [triplet[1] for triplet in triplets]
                    type_ = "wh" if item['ans'] not in ['Yes', 'No', 'A', 'B', 'C', 'D'] else None
                    is_true = self._determine_true_or_false(item, type_)
                    next_loop_correctness_list.append(is_true)
                    if is_true:
                        for index, triplet in enumerate(relations):
                            if index == 0:
                                # First level: simple count
                                self.relation_correct_count[index][triplet] = self.relation_correct_count[index].get(triplet, 0) + 1
                            else:
                                # Nested levels: build path structure
                                current_dict = self.relation_correct_count[index]
                                
                                # Navigate/create the nested path up to current index
                                for path_index in range(index):
                                    path_relation = relations[path_index]
                                    if path_relation not in current_dict:
                                        current_dict[path_relation] = {}
                                    current_dict = current_dict[path_relation]
                                
                                # Increment count at the final relation
                                current_dict[triplet] = current_dict.get(triplet, 0) + 1
        

                temp = [{} for _ in range(self.hops)]
                alpha = 1  # Laplace smoothing parameter
                for i in range(self.hops):
                    if i == 0:
                        # First level: simple calculation
                        for key in self.relation_count[i].keys():
                            correct = self.relation_correct_count[i].get(key, 0)
                            total = self.relation_count[i][key]
                            temp[i][key] = (correct + alpha) / (total + 2 * alpha)
                    else:
                        # Nested levels: use recursive function
                        temp[i] = self._calculate_nested_accuracy(
                            self.relation_count[i], 
                            self.relation_correct_count[i], 
                            alpha
                        )

                # sort the temp dictionary by value in accending order and store in a list
                self.relation_queue = []
                self.relation_queue.append(sorted(temp[0].items(), key=lambda x: x[1]))
                flattened = self._flatten_nested_dict(temp[-1])
                self.relation_queue.append(sorted(flattened, key=lambda x: x[1]))

            # save the questions to a file
            question_type = current_questions[0]["type"]
            current_question_path = os.path.join(self.question_dir, f"{question_type}_question_answer_pair_{self.current_loop}.json")
            with open(current_question_path, "w", encoding='utf-8') as f:
                json.dump(current_questions, f, ensure_ascii=False, indent=4)

            # save the results to a file
            output_file_name = question_type + f"_results_{self.current_loop}.json"
            with open(os.path.join(self.result_dir, output_file_name), "w", encoding='utf-8') as f:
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
            report.append({
                "total_questions": total,
                "correct_questions": correct,
                "accuracy": accuracy
            })
            with open(self.report_path, "w") as f:
                json.dump(report, f, ensure_ascii=False, indent=4)