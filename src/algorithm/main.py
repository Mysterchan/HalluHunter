if __name__ == "__main__":
    import os, sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    __package__ = "HalluHunter.src.algorithm"

import csv
import random
import json
from tqdm import tqdm
import asyncio
from datetime import datetime
from math import ceil

from .preprocess import Preprocessor
from .questiongenerator import QuestionGenerator
from .iterator import HalluIterator

from .inference import question_asking
from ..llm.llm import LLM



class HalluHunter:
    def __init__(self,  
                 out_file_name: str,  
                 topics_path: str, 
                 graph_dir: str = "graph",
                 text_dir: str = "text",
                 neo4j_url: str | None = None, 
                 neo4j_username: str | None = None, 
                 neo4j_password: str | None = None,  
                 show_graph: bool = False, 
                 embedding_training: bool = True, 
                 text_path: str = "", 
                 topic_map_path: str = "", 
                 embedding_model_path: str = "", 
                 embedding_map_path: str = "",
                 question_generate_flag: bool = True,
                 res_dir: str = "result", 
                 question_dir: str = "question",
                 question_type: str = "wh",
                 number_of_questions_per_loop: int = 1000,
                 limit_nodes: int = 20000,
                 check_grammar_flag: bool = False, 
                 diversify_method: str | None = None, 
                 model: str = "gpt-4o",
                 provider: str = "openai",
                 temperature: float = 0.0,
                 top_k: int = 10, 
                 number_of_loops: int = 5,
                 batch_size: int| None = None,
                 explore_constant: float = 0.2,
                 low_accuracy_constant: float = 0.4,
                 report_path: str = "report.json",
                 seed: int = 42):
        
        """
        A pipeline class to orchestrate the entire process of Preprocessing, Question Generation, and Iterative QA process.
        From the Preprocessor:
            it will utilize the wikidata SPARQL endpoint to retrieve relevant triples for the given topics, 
            store them in a Neo4j graph database, and optionally visualize the graph. 
            It also handles text preprocessing and embedding generation for the entities in the graph.
        From the Question Generator:
            it will generate WH questions, Yes/No questions, and Multiple Choice questions based on the triples retrieved from the Preprocessor.
        From the HalluIterator:
            it will iteratively ask the generated questions and evaluate the responses.

        Args:
            Preprocessor:
                out_file_name (str): Name of the output file, e.g. stem / humanity. It will append the current timestamp to distinguish different runs.
                topics_path (str): Path to the topics file
                graph_dir (str): Directory to save the graph file. Default is "graph".
                text_dir (str): Directory to save the text file. Default is "text".
                neo4j_url (str | None): Optional Neo4j database connection url
                neo4j_username (str | None): Optional Neo4j database username
                neo4j_password (str | None): Optional Neo4j database password
                show_graph (bool): Flag to display the graph. Default is False.
                embedding_training (bool): Flag to indicate whether to perform embedding training. Default is True.
                                           Training is needed when we want to run the entire pipeline.
                                           Or you can provide the four components to waive the trianing
                
            Waive Preprocessor (activate when embedding_training is False, which leverage other training):
                text_path (str): Path to the text file containing triples (lines by "\t" in the format of subject, relation, object)
                topic_map_path (str): Path to the file containing the topic mapping (json format, mapping subject to topic)
                embedding_model_path (str): Path to the trained embedding model
                embedding_map_path (str): Path to the entity-to-embedding mapping file

            Question Generator:
                question_generate_flag (bool): Flag to indicate whether to generate questions. Default is True.
                                               Pipeline stop here if set to False.
                res_dir (str): Directory to save the generated questions and their corresponding answers
                question_dir (str): Directory to save the generated questions without answers
                question_type ["wh", "yes_no", "MC"]: Type of questions to generate. Default is "wh".
                number_of_questions_per_loop (int): Number of questions to generate per loop. Default is 1000.
                limit_nodes (int): Limit the number of nodes to generate questions for. Default is 20000.
                check_grammar_flag (bool): Flag to indicate whether to check grammar of generated questions. Default is False.
                diversify_method (str| None): indicate which method to used to diversify the generated questions. 
                                              if 'GPT' is specified, it will utilize the specificed model below to diversify the questions
                                              else, it will utilize a translator.

            
            model (str): Language model to use for question answering. Default is "gpt-4o".
            provider (str): LLM provider to use for question answering. Default is "openai".
            temperature (float): Temperature setting for the LLM. Default is 0.

            HalluIterator:
                top_k (int): The number of top k retrieved entities by embedding model . Default is 10.
                number_of_loops (int): The number of iterations to run the HalluIterator. Default is 5.
                batch_size (int | None): The batch size for processing questions in the HalluIterator. 
                                         If None, it will process number_of_questions_per_loop questions/20 in each batch. Default is None.
                explore_constant: float: The constant used to balance exploration and exploitation in the HalluIterator. Default is 0.2.
                low_accuracy_constant: float: The constant used to determine when to consider a question as low accuracy in the HalluIterator. Default is 0.4.
                report_path (str): The path to save the performance report of each iteration in the HalluIterator. Default is "report.json".

            seed (int): Random seed for reproducibility. Default is 42.
        """

        ## Initialize parameters for Preprocessor
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.out_file_name = out_file_name + "_" + str(current_time)
        self.topics_path = topics_path
        self.graph_dir = graph_dir
        self.text_dir = text_dir
        self.neo4j_url = neo4j_url
        self.neo4j_username = neo4j_username
        self.neo4j_password = neo4j_password
        self.show_graph = show_graph
        self.embedding_training = embedding_training


        ## Initialize parameters for waiving Preprocessor
        self.text_path = text_path
        self.topic_map_path = topic_map_path
        self.embedding_model_path = embedding_model_path
        self.embedding_map_path = embedding_map_path

        
        ## Parameters for Question Generator
        self.question_generate_flag = question_generate_flag
        self.res_dir = res_dir
        self.question_dir = question_dir
        self.question_type = question_type
        self.number_of_questions_per_loop = number_of_questions_per_loop
        self.limit_nodes = limit_nodes
        self.check_grammar_flag = check_grammar_flag
        self.diversify_method = diversify_method

        self.model = model
        self.provider = provider
        self.llm = LLM(model=model, provider=provider)
        self.temperature = temperature


        ## Parameters for HalluIterator
        self.top_k = top_k
        self.number_of_loops = number_of_loops
        self.batch_size = batch_size
        self.explore_constant = explore_constant
        self.low_accuracy_constant = low_accuracy_constant
        self.report_path = report_path

        random.seed(seed)

    def generate_original_question_sets(self, creator: QuestionGenerator, wh_number: int = 10000000, yes_no_number: int = 10000000, MC_number: int = 10000000):
        print("====Start generating questions!====")
        triplets = []
        with open(self.text_path, 'r', encoding='utf-8') as file:
            reader = csv.reader(file, delimiter="\t")
            for row in reader:
                if len(row) >= 3:
                    subject, relation, object_ = row[0], row[1], row[2]
                    triplets.append((subject, relation, object_))


        relation_set = {} # collect relation => edge mapping

        for subject, relation, object_ in triplets:

            if relation_set.get(relation) is None:
                relation_set[relation] = [(subject, relation, object_)]
            else:
                relation_set[relation].append((subject, relation, object_))

        question_set = []
        yes_no_question_set = []
        MC_question_set = []
        wh_question_set = []
        remove_relation = ["topic's main category", "topic's main template", "described by source", "Commons category", "on focus list of Wikimedia project"]
        tmp_list = list(set([subject for subject, relation, object_ in triplets] + [object_ for subject, relation, object_ in triplets]))

        random.shuffle(tmp_list)
        wh_flag = False
        MC_flag = False
        YN_flag = False
        for node in tqdm(tmp_list[:self.limit_nodes]): 
            if len(wh_question_set) >= wh_number:
                wh_flag = True

            if len(yes_no_question_set) >= yes_no_number:
                YN_flag = True

            if len(MC_question_set) >= MC_number:
                MC_flag = True
                
            if wh_flag and MC_flag and YN_flag:  # If all types of questions have been generated, 
                break
            relation_query_object = [] # collect unique relation that current node is the subject (current node, relation, object)
            relation_query_subject = [] # collect unique relation that current node is the object (subject, relation, current node)
            duplicate_relation_query_object = [] # if duplicated instances, which mean the current node having mulitple (current node, relation, ...)
            duplicate_relation_query_subject = [] # if duplicated instances, which mean the current node having multiple (..., relation, current node)
            current_outedges = [(_, label, target) for _, label, target in triplets if _ == node]
            current_inedges = [(_, label, target) for _, label, target in triplets if target == node]
            for _, label, target in current_outedges:
                if label in relation_query_object:
                    duplicate_relation_query_object.append(label)
                else:
                    relation_query_object.append(label)

            for _, label, target in current_inedges:
                if label in relation_query_subject:
                    duplicate_relation_query_subject.append(label)
                else:
                    relation_query_subject.append(label)

            outedges_relation_set = set()
            disturb_outedges_relation_set = set()
            for _, label, target in current_outedges:
                
                subject_topic = self.topic_map.get(node, None)
                if label in remove_relation:
                    continue

                if label not in duplicate_relation_query_object: # unique question with (current node, relation, target)
                    if not wh_flag:
                        wh_question = creator.wh_question_generation(node, label, target)
                        if wh_question:
                            wh_question["triplet"] = [node, label, target]
                            wh_question["ask"] = 'object'
                            wh_question['topic'] = subject_topic
                            wh_question_set.append(wh_question)


                if not YN_flag:
                    if label not in outedges_relation_set:
                        outedges_relation_set.add(label)
                    
                        yes_no_question = creator.yes_no_question_generation(node, label, target, "Yes")
                        if yes_no_question:
                            yes_no_question["triplet"] = [node, label, target]
                            yes_no_question["ask"] = 'object'
                            yes_no_question['topic'] = subject_topic
                            yes_no_question_set.append(yes_no_question)

                disturb_nodes = []
                count = 0
                outedges = [v for u,attr, v  in current_outedges if attr == label]  # find all possible x such that (current_node, x , relation) in the set

                if len(relation_set[label]) >= 4:
                    flag = 0
                    while count < 3 and flag < 100:
                        random_edge = random.choice(relation_set[label])
                        random_node = random_edge[2]
                        if random_node not in disturb_nodes and random_node not in outedges and random_node != node:
                            disturb_nodes.append(random_node)
                            count += 1
                        flag += 1

                    if count > 0:
                        disturb_node = random.choice(disturb_nodes)
                        if not YN_flag:
                            if disturb_node not in disturb_outedges_relation_set:
                                disturb_outedges_relation_set.add(disturb_node)
                                yes_no_question = creator.yes_no_question_generation(node, label, disturb_node, "No")
                                if yes_no_question:
                                    yes_no_question["triplet"] = [node, label, target]
                                    yes_no_question["ask"] = 'object'
                                    yes_no_question["topic"] = subject_topic
                                    yes_no_question_set.append(yes_no_question)
                
                    if count >= 3:
                        if not MC_flag:
                            MC_question = creator.MC_question_generation(node, label, target, disturb_nodes[0], disturb_nodes[1], disturb_nodes[2])
                            if MC_question:
                                MC_question["triplet"] = [node, label, target]
                                MC_question["ask"] = 'object'
                                MC_question["topic"] = subject_topic
                                MC_question_set.append(MC_question)

                elif len(relation_set[label]) >=2:
                    flag = 0
                    while count < 1 and flag < 100:
                        random_edge = random.choice(relation_set[label])
                        random_node = random_edge[2]
                        if random_node not in outedges:
                            disturb_nodes.append(random_node)
                            count += 1
                        flag += 1
                    if count > 0:
                        disturb_node = disturb_nodes[0]
                        if not YN_flag:
                            if disturb_node not in disturb_outedges_relation_set:
                                disturb_outedges_relation_set.add(disturb_node)

                                yes_no_question = creator.yes_no_question_generation(node, label, disturb_node, "No")
                                if yes_no_question:
                                    yes_no_question["triplet"] = [node, label, target]
                                    yes_no_question["ask"] = 'object'
                                    yes_no_question["topic"] = subject_topic
                                    yes_no_question_set.append(yes_no_question)

            node_sentence = creator.cached_nlp_processing(node)

            for target, label, _ in current_inedges:
                subject_topic = self.topic_map.get(target, None)
                if label in remove_relation:
                    continue
                if label not in duplicate_relation_query_subject:
                    if not wh_flag:
                        wh_question = creator.wh_question_generation(node, label, target, query_subject=True, sentence=node_sentence, subject_topic=subject_topic)
                        if wh_question:
                            wh_question["triplet"] = [target, label, node]
                            wh_question["ask"] = 'subject'
                            wh_question["topic"] = subject_topic
                            wh_question_set.append(wh_question)

                disturb_nodes = []
                count = 0
                
                inedges = [u for u,attr, v  in current_inedges if attr == label]  # find all possible x such that (x, current_node , relation) in the set
                
                if len(relation_set[label]) >= 4:
                    flag = 0
                    while count < 3 and flag < 100:
                        random_edge = random.choice(relation_set[label])
                        random_node = random_edge[0]
                        if random_node not in disturb_nodes and random_node != target and random_node not in inedges and random_node != node:
                            disturb_nodes.append(random_node)
                            count += 1
                        flag += 1
                    if count >= 3:
                        if not MC_flag:
                            MC_question = creator.MC_question_generation(node, label, target, disturb_nodes[0], disturb_nodes[1], disturb_nodes[2], query_subject=True, subject_topic=subject_topic)
                            if MC_question:
                                MC_question["triplet"] = [target, label, node]
                                MC_question["ask"] = 'subject'
                                MC_question["topic"] = subject_topic
                                MC_question_set.append(MC_question)


        question_set = yes_no_question_set + MC_question_set + wh_question_set

        question_set = creator.discard_low_quality_question(question_set, self.llm, self.check_grammar_flag, self.diversify_method)

        file_name = self.out_file_name
        file_name = file_name + "_question_answer_pair_1.json"
        file = os.path.join(self.question_dir, file_name)
        for record in tqdm(question_set, desc="Saving questions", unit="question"):
            if record['type'] == "MC":
                record["question"] = record['question'].split("\t\t")[0] + "        " + record['question'].split("\t\t")[-1]
        with open(file, "w", encoding='utf-8') as json_file:
            json.dump(question_set, json_file, indent=4, ensure_ascii=False)
        print("====Finished generating questions!====")
        return question_set

    def run(self):
        if self.embedding_training:
            # activate the training process
            self.initializer = Preprocessor(self.out_file_name, 
                                            self.topics_path, 
                                            self.graph_dir,
                                            self.text_dir,
                                            self.neo4j_url, 
                                            self.neo4j_username, 
                                            self.neo4j_password, 
                                            self.show_graph)

            self.initializer.run(self.embedding_training)

            self.topic_map = self.initializer.topic_mapping
            self.text_path = self.initializer.text_path
            self.embedding_model_path = self.initializer.embedding_model_path
            self.embedding_map_path = self.initializer.embedding_map_path

            del self.initializer

        else:
            # waive the training process, directly load the four components
            with open(self.topic_map_path, 'r', encoding='utf-8') as f:
                self.topic_map = json.load(f)


        if self.question_generate_flag:

            if not os.path.exists(self.question_dir):
                os.makedirs(self.question_dir)

            if not os.path.exists(self.res_dir):
                os.makedirs(self.res_dir)


            creator = QuestionGenerator()
            wh_number = yes_no_number = MC_number = 0
            if self.question_type == "wh":
                wh_number = self.number_of_questions_per_loop*100
            elif self.question_type == "yes_no":
                yes_no_number = self.number_of_questions_per_loop*100
            elif self.question_type == "MC":
                MC_number = self.number_of_questions_per_loop*100
                

            question_set = self.generate_original_question_sets(creator, wh_number, yes_no_number, MC_number)

            number_of_questions_per_loop = min(self.number_of_questions_per_loop, len(question_set))
            question_set = random.sample(question_set, number_of_questions_per_loop)

            res_filename = self.out_file_name + f"_{self.question_type}"
            asyncio.run(question_asking(question_set, self.res_dir, res_filename, self.llm, self.topic_map, 1))

            iterator = HalluIterator(
                embedding_model_path=self.embedding_model_path,
                entity_id_path = self.embedding_map_path,
                first_result_path= os.path.join(self.res_dir, res_filename + "_results_1.json"),
                knowledge_graph_triplet_path= self.text_path,
                topic_map= self.topic_map,
                topic_path=self.topic_map_path,
                question_generator=creator,
                question_dir=self.question_dir,
                result_dir=self.res_dir,
                llm = self.llm,
                explore_constant=self.explore_constant,
                low_accuracy_constant=self.low_accuracy_constant,
                check_grammar_flag=self.check_grammar_flag,
                diversify_method=self.diversify_method,
                report_path = self.report_path,
            )

            iterator.run_with_batch(
                k = self.top_k,
                number_of_loops=self.number_of_loops,
                batch_size= ceil(self.number_of_questions_per_loop/20),
            )




if __name__ == "__main__":
    fact_checker = HalluHunter(
        out_file_name="stem",
        topics_path="/Users/jackychan/Downloads/HalluHunter/data/new/STEM/computer_science/theory_related.json",
        neo4j_url="bolt://localhost:7687",
        neo4j_username="neo4j",
        neo4j_password="password",
        show_graph=False,
        embedding_training=True,
        question_generate_flag=True,
        res_dir="result_0604",
        question_dir="question_0604",
        question_type="wh",
        number_of_questions_per_loop=20,
        limit_nodes=20000,
        check_grammar_flag=False,
        diversify_method="GPT",
        model="deepseek-chat",
        provider="deepseek",
    )

    fact_checker.run()