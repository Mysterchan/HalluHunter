from __future__ import annotations
import os
import json
import random
import asyncio
import pickle
from math import ceil
from ..inference import question_asking
from ..pipeline import PipelineBase
from .generation import GenerationMixin


class HalluHunterMH(GenerationMixin, PipelineBase):
    mode = "multi-hop"

    def _run(self):
        from ..preprocess import Preprocessor
        from .questiongenerator import QuestionGenerator
        from .iterator import HalluIteratorYesNo, HalluIteratorMC

        if self.embedding_training:
            # activate the training process
            self.initializer = Preprocessor(
                self.out_file_name,
                self.topics_path,
                self.graph_dir,
                self.text_dir,
                self.neo4j_url,
                self.neo4j_username,
                self.neo4j_password,
                self.show_graph,
            )

            self.initializer.run(self.embedding_training)

            self.topic_map = self.initializer.topic_mapping
            self.text_path = self.initializer.text_path
            self.embedding_model_path = self.initializer.embedding_model_path
            self.embedding_map_path = self.initializer.embedding_map_path
            self.graph_path = self.initializer.graph_path

            with open(self.graph_path, "rb") as f:
                self.directed_graph = pickle.load(f)

            del self.initializer

        else:
            # waive the training process, directly load the four components
            with open(self.topic_map_path, "r", encoding="utf-8") as f:
                self.topic_map = json.load(f)

            if not self.graph_path:
                self._graph_creating()
            else:
                with open(self.graph_path, "rb") as f:
                    self.directed_graph = pickle.load(f)

        if self.question_generate_flag:
            if not os.path.exists(self.question_dir):
                os.makedirs(self.question_dir)

            if not os.path.exists(self.res_dir):
                os.makedirs(self.res_dir)

            creator = QuestionGenerator()
            yes_no_number = MC_number = 0
            if self.question_type == "yes_no":
                yes_no_number = self.number_of_questions_per_loop * 100
            elif self.question_type == "MC":
                MC_number = self.number_of_questions_per_loop * 100

            question_set = self.generate_multi_hops_question_by_graph(
                creator, yes_no_number, MC_number
            )

            if not question_set:
                raise RuntimeError(
                    "No eligible questions were generated; inspect the triples and question type"
                )

            number_of_questions_per_loop = min(self.number_of_questions_per_loop, len(question_set))
            question_set = random.sample(question_set, number_of_questions_per_loop)

            res_filename = self.out_file_name + f"_{self.question_type}"
            asyncio.run(
                question_asking(
                    question_set, self.res_dir, res_filename, self.llm, self.topic_map, 1
                )
            )

            if not self.number_of_loops:
                return question_set

            if self.question_type == "yes_no":
                iterator = HalluIteratorYesNo(
                    embedding_model_path=self.embedding_model_path,
                    entity_id_path=self.embedding_map_path,
                    first_result_path=os.path.join(self.res_dir, res_filename + "_results_1.json"),
                    knowledge_graph_triplet_path=self.text_path,
                    topic_map=self.topic_map,
                    topic_path=self.topic_map_path,
                    graph_path=self.graph_path,
                    possible_hop_triplets_list_path=os.path.join(
                        self.question_dir,
                        self.out_file_name + f"_yes_no_triplets_{self.hops}hop.json",
                    ),
                    question_generator=creator,
                    question_dir=self.question_dir,
                    result_dir=self.res_dir,
                    llm=self.llm,
                    explore_constant=self.explore_constant,
                    low_accuracy_constant=self.low_accuracy_constant,
                    check_grammar_flag=self.check_grammar_flag,
                    diversify_method=self.diversify_method,
                    hops=self.hops,
                    report_path=self.report_path,
                )

            else:
                iterator = HalluIteratorMC(
                    embedding_model_path=self.embedding_model_path,
                    entity_id_path=self.embedding_map_path,
                    first_result_path=os.path.join(self.res_dir, res_filename + "_results_1.json"),
                    knowledge_graph_triplet_path=self.text_path,
                    topic_map=self.topic_map,
                    topic_path=self.topic_map_path,
                    graph_path=self.graph_path,
                    possible_hop_triplets_list_path=os.path.join(
                        self.question_dir,
                        self.out_file_name + f"_mc_subject_triplets_{self.hops}hop.json",
                    ),
                    possible_mc_object_triplets_list_path=os.path.join(
                        self.question_dir,
                        self.out_file_name + f"_mc_object_triplets_{self.hops}hop.json",
                    ),
                    question_generator=creator,
                    question_dir=self.question_dir,
                    result_dir=self.res_dir,
                    llm=self.llm,
                    explore_constant=self.explore_constant,
                    low_accuracy_constant=self.low_accuracy_constant,
                    check_grammar_flag=self.check_grammar_flag,
                    diversify_method=self.diversify_method,
                    hops=self.hops,
                    report_path=self.report_path,
                )

            iterator.run_with_batch(
                k=self.top_k,
                number_of_loops=self.number_of_loops,
                batch_size=self.batch_size or ceil(self.number_of_questions_per_loop / 20),
            )
