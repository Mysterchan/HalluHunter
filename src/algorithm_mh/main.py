if __name__ == "__main__":
    import os, sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    __package__ = "HalluHunter.src.algorithm_mh"

import csv
import random
import json
from datetime import datetime
from tqdm import tqdm
import asyncio
from math import ceil
import networkx as nx
import pickle

from .preprocess import Preprocessor
from .questiongenerator import QuestionGenerator
from .iterator import HalluIteratorMC, HalluIteratorYesNo

from .inference import question_asking
from ..llm.llm import LLM

class HalluHunterMH:
    def __init__(self,  
                 out_file_name: str,  
                 topics_path: str, 
                 graph_dir: str = "graph",
                 text_dir: str = "text",
                 neo4j_url: str | None = None, 
                 neo4j_username: str | None = None, 
                 neo4j_password: str | None = None,  
                 show_graph: bool = False, \
                 embedding_training: bool = True, \
                 text_path: str = "", 
                 topic_map_path: str = "", 
                 embedding_model_path: str = "", 
                 embedding_map_path: str = "",
                 graph_path: str | None = None,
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
                 hops: int = 2,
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
                topics_path (str): Path to the topics file.
                graph_dir (str): Directory to save the graph file. Default is "graph".
                text_dir (str): Directory to save the text file. Default is "text".
                neo4j_url (str | None): Optional Neo4j database connection url
                neo4j_username (str | None): Optional Neo4j database username
                neo4j_password (str | None): Optional Neo4j database password
                show_graph (bool): Flag to display the graph. Default is False.
                embedding_training (bool): Flag to indicate whether to perform embedding training. Default is True.
                                           Training is needed when we want to run the entire pipeline.
                                           Or you can provide the four components to waive the trianing
                
            Waive Preprocessor (activate when embedding_training is False, which can leverage other training):
                text_path (str): Path to the text file containing triples (lines by "\t" in the format of subject, relation, object)
                topic_map_path (str): Path to the file containing the topic mapping (json format, mapping subject to topic)
                embedding_model_path (str): Path to the trained embedding model
                embedding_map_path (str): Path to the entity-to-embedding mapping file

                graph_path (str | None): Optional path to the graph file. 
                                         If not provided, it will be generated from the text file.

            QuestionGenerator:
                question_generate_flag (bool): Flag to indicate whether to generate questions. Default is True.
                                               Pipeline stop here if set to False.
                res_dir (str): Directory to save the generated questions and their corresponding answers
                question_dir (str): Directory to save the generated questions without answers
                question_type ["yes_no", "MC"]: Type of questions to generate. Default is "yes_no".
                number_of_questions_per_loop (int): Number of questions to generate per loop. Default is 1000.
                limit_nodes (int): Limit the number of nodes to generate questions for. Default is 20000.
                hops (int): The number of hops in the graph to consider for question generation. Default is 2.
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
                hops (int): The number of hops to consider in the HalluIterator. Default is 2.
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
        self.graph_path = graph_path

        
        ## Parameters for Question Generator
        self.question_generate_flag = question_generate_flag
        self.res_dir = res_dir
        self.question_dir = question_dir
        self.question_type = question_type
        self.number_of_questions_per_loop = number_of_questions_per_loop
        self.hops = hops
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
        self.hops = hops

        random.seed(seed)

    def _graph_creating(self):
        # Create a directed graph
        self.directed_graph = nx.DiGraph()
        with open(self.text_path, 'r', encoding='utf-8') as file:
            reader = csv.reader(file, delimiter="\t")
            for row in reader:
                if len(row) >= 3:
                    subject, relation, object_ = row[0], row[1], row[2]
                    self.directed_graph.add_node(subject)
                    self.directed_graph.add_node(object_)
                    self.directed_graph.add_edge(subject, object_, label=relation)

        file_name = self.out_file_name
        folder_name = self.graph_dir
        # Check if the folder exists
        if not os.path.exists(folder_name):
            # Create the folder
            os.makedirs(folder_name)
            print(f"Folder '{folder_name}' created successfully.")
        
        # nx.write_gpickle(self.directed_graph, folder_name + '/' + file_name + '.gpickle')
        with open(f"{folder_name}/{file_name}.gpickle", "wb") as f:
            pickle.dump(self.directed_graph, f, protocol=pickle.HIGHEST_PROTOCOL)

        self.graph_path = f"{folder_name}/{file_name}.gpickle"
        print("====Finished creating graph!====")

    def generate_multi_hops_question_by_graph(self, creator: QuestionGenerator, yes_no_number=1000000, MC_number=1000000):
        """
        Generate multi-hop questions based on a graph structure using NetworkX.
        """
        print("====Start generating multi-hop questions by graph!====")
        

        back_directed_graph = self.directed_graph.reverse()

        # Get all unique nodes
        all_nodes = list(self.directed_graph.nodes())
        random.shuffle(all_nodes)
        
        # Build relation set for distractor generation
        relation_set = {}    
        for u, v, data in self.directed_graph.edges(data=True):
            relation = data.get('label', '')
            if relation not in relation_set:
                relation_set[relation] = []
            relation_set[relation].append((u, v))
        
        question_set = []
        yes_no_question_set = []
        MC_question_set = []


        mc_subject_triplet_set = set()
        mc_object_triplet_set = set()
        yes_no_triplets = set()
        
        MC_flag = False
        YN_flag = False
        
        for source_node in tqdm(all_nodes[:self.limit_nodes]):
            if MC_flag and YN_flag:
                break

            if len(yes_no_question_set) >= yes_no_number:
                YN_flag = True

            if len(MC_question_set) >= MC_number:
                MC_flag = True
            

            # Forward paths
            source_topic = self.topic_map.get(source_node, None)
            # select top 1000 from this dict_items object
            res = nx.single_source_shortest_path(self.directed_graph, source_node, cutoff=self.hops).items()
            res = list(res)
            back_res = nx.single_source_shortest_path(back_directed_graph, source_node, cutoff=self.hops).items()
            back_res = list(back_res)
            for node, path in res:
                if len(path) == self.hops + 1:
                    # Retrieve the edge labels based on the path
                    edge_labels = [self.directed_graph[path[i]][path[i+1]]['label'] for i in range(len(path)-1)]
                    nodes_less_than_or_equal_to_dist_hops = [my_node for my_node, my_path in res]
                    label = edge_labels[self.hops-1]
                    
                    # Build triplets for this path
                    lists_of_triplets = []
                    for i in range(len(path) - 1):
                        subject = path[i]
                        object_ = path[i + 1]
                        relation = edge_labels[i]
                        lists_of_triplets.append([subject, relation, object_])
                    
                    disturb_count = 0
                    disturb_nodes = []

                    # Generate positive Yes/No question
                    if not YN_flag:
                        yes_no_question = creator.yes_no_question_generation(source_node, edge_labels, node, "Yes", self.hops)
                        if yes_no_question:
                            yes_no_question["triplets"] = lists_of_triplets
                            yes_no_question["ask"] = 'object'
                            yes_no_question["topic"] = source_topic
                            yes_no_question['hops'] = self.hops
                            yes_no_question_set.append(yes_no_question)
                            current_triplets = tuple(tuple(triplet) for triplet in lists_of_triplets)
                            yes_no_triplets.add(current_triplets)
                    
                    if len(yes_no_question_set) >= yes_no_number:
                        YN_flag = True
                    
                    # Generate distractor nodes
                    if label in relation_set:
                        if len(relation_set[label]) >= 4:
                            count = 0
                            while disturb_count < 3 and count < 100:
                                random_edge = random.choice(relation_set[label])
                                random_node = random_edge[1]  # target node
                                if (random_node not in nodes_less_than_or_equal_to_dist_hops and 
                                    random_node not in disturb_nodes and 
                                    random_node != source_node):
                                    disturb_count += 1
                                    disturb_nodes.append(random_node)
                                count += 1
                            
                            # Generate negative Yes/No question
                            if disturb_count > 0 and not YN_flag:
                                disturb_node = random.choice(disturb_nodes)
                                neg_yes_no = creator.yes_no_question_generation(source_node, edge_labels, disturb_node, "No", self.hops)
                                if neg_yes_no:
                                    neg_yes_no["triplets"] = lists_of_triplets
                                    neg_yes_no["ask"] = 'object'
                                    neg_yes_no["topic"] = source_topic
                                    neg_yes_no['hops'] = self.hops
                                    yes_no_question_set.append(neg_yes_no)
                                    current_triplets = tuple(tuple(triplet) for triplet in lists_of_triplets)
                                    yes_no_triplets.add(current_triplets)

                            if len(yes_no_question_set) >= yes_no_number:
                                YN_flag = True
                            
                            # Generate MC question
                            if disturb_count >= 3 and not MC_flag:
                                MC_question = creator.MC_question_generation(source_node, edge_labels, node, 
                                                                disturb_nodes[0], disturb_nodes[1], disturb_nodes[2], 
                                                                self.hops, query_subject=False)
                                if MC_question:
                                    MC_question["triplets"] = lists_of_triplets
                                    MC_question["ask"] = 'object'
                                    MC_question["topic"] = source_topic
                                    MC_question['hops'] = self.hops
                                    MC_question_set.append(MC_question)
                                    current_triplets = tuple(tuple(triplet) for triplet in lists_of_triplets)
                                    mc_object_triplet_set.add(current_triplets)

                            if len(MC_question_set) >= MC_number:
                                MC_flag = True
                        
                        elif len(relation_set[label]) >= 2:
                            count = 0
                            while disturb_count < 1 and count < 100:
                                random_edge = random.choice(relation_set[label])
                                random_node = random_edge[1]
                                if (random_node not in nodes_less_than_or_equal_to_dist_hops and
                                    random_node != source_node):
                                    disturb_count += 1
                                    disturb_nodes.append(random_node)
                                count += 1
                            
                            if disturb_count > 0 and not YN_flag:
                                disturb_node = disturb_nodes[0]
                                neg_yes_no = creator.yes_no_question_generation(source_node, edge_labels, disturb_node, "No", self.hops)
                                if neg_yes_no:
                                    neg_yes_no["triplets"] = lists_of_triplets
                                    neg_yes_no["ask"] = 'object'
                                    neg_yes_no["topic"] = source_topic
                                    neg_yes_no['hops'] = self.hops
                                    yes_no_question_set.append(neg_yes_no)
                                    current_triplets = tuple(tuple(triplet) for triplet in lists_of_triplets)
                                    yes_no_triplets.add(current_triplets)
                            
                            if len(yes_no_question_set) >= yes_no_number:
                                YN_flag = True
            
            # Backward paths (reverse graph)
            for node, path in back_res:
                if len(path) == self.hops + 1:
                    # Retrieve the edge labels based on the path (reversed)
                    edge_labels = [back_directed_graph[path[i]][path[i+1]]['label'] for i in range(len(path)-1)]
                    nodes_less_than_or_equal_to_dist_hops = [my_node for my_node, my_path in back_res]
                    label = edge_labels[self.hops-1]
                
                    # Build triplets for this backward path
                    lists_of_triplets = []
                    reversed_path = path[::-1]  # Reverse the path
                    reversed_edge_labels = edge_labels[::-1]  # Reverse the edge labels
                    for i in range(len(reversed_path) - 1):
                        subject = reversed_path[i]
                        object_ = reversed_path[i + 1]
                        relation = reversed_edge_labels[i]
                        lists_of_triplets.append([subject, relation, object_])
                    
                    disturb_count = 0
                    disturb_nodes = []

                    
                    # Generate distractor nodes for backward path
                    if label in relation_set and len(relation_set[label]) >= 4:
                        count = 0
                        while disturb_count < 3 and count < 100:
                            random_edge = random.choice(relation_set[label])
                            random_node = random_edge[0]  # source node for backward
                            if (random_node not in nodes_less_than_or_equal_to_dist_hops and 
                                random_node not in disturb_nodes and 
                                random_node != source_node):
                                disturb_count += 1
                                disturb_nodes.append(random_node)
                            count += 1
                        
                        # Generate MC question for backward path
                        if disturb_count >= 3 and not MC_flag:
                            MC_question = creator.MC_question_generation(source_node, edge_labels, node, 
                                                            disturb_nodes[0], disturb_nodes[1], disturb_nodes[2], 
                                                            self.hops, query_subject=True, subject_topic=self.topic_map.get(node, None))
                            if MC_question:
                                MC_question["triplets"] = lists_of_triplets
                                MC_question["ask"] = 'subject'
                                MC_question["topic"] = self.topic_map.get(node, None)
                                MC_question['hops'] = self.hops
                                MC_question_set.append(MC_question)
                                current_triplets = tuple(tuple(triplet) for triplet in lists_of_triplets)
                                mc_subject_triplet_set.add(current_triplets)
                        
                        if len(MC_question_set) >= MC_number:
                            MC_flag = True
        
        # Combine all question sets
        question_set = yes_no_question_set + MC_question_set
        file_name = self.out_file_name + f"_question_answer_pair_{self.hops}hop.json"
        file = os.path.join(self.question_dir, file_name)
        
        # Format MC questions
        for record in tqdm(question_set, desc="Saving questions", unit="question"):
            if record['type'] == "MC":
                record["question"] = record['question'].split("\t\t")[0] + "        " + record['question'].split("\t\t")[-1]
        
        # Save to file
        with open(file, "w", encoding='utf-8') as json_file:
            json.dump(question_set, json_file, indent=4, ensure_ascii=False)

        file_name_mc_subject_triplets = self.out_file_name + f"_mc_subject_triplets_{self.hops}hop.json"
        file_name_mc_object_triplets = self.out_file_name + f"_mc_object_triplets_{self.hops}hop.json"
        file_name_yes_no_triplets = self.out_file_name + f"_yes_no_triplets_{self.hops}hop.json"



        with open(os.path.join(self.question_dir, file_name_mc_subject_triplets), "w", encoding='utf-8') as json_file:
            json.dump(list(mc_subject_triplet_set), json_file, indent=4, ensure_ascii=False)

        with open(os.path.join(self.question_dir, file_name_mc_object_triplets), "w", encoding='utf-8') as json_file:
            json.dump(list(mc_object_triplet_set), json_file, indent=4, ensure_ascii=False)

        with open(os.path.join(self.question_dir, file_name_yes_no_triplets), "w", encoding='utf-8') as json_file:
            json.dump(list(yes_no_triplets), json_file, indent=4, ensure_ascii=False)
        print("====Finished generating multi-hop questions by graph!====")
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
            self.graph_path = self.initializer.graph_path

            with open(self.graph_path, "rb") as f:
                self.directed_graph = pickle.load(f)

            del self.initializer

        else:
            # waive the training process, directly load the four components
            with open(self.topic_map_path, 'r', encoding='utf-8') as f:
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
                yes_no_number = self.number_of_questions_per_loop*100
            elif self.question_type == "MC":
                MC_number = self.number_of_questions_per_loop*100
                

            question_set = self.generate_multi_hops_question_by_graph(creator, yes_no_number, MC_number)

            number_of_questions_per_loop = min(self.number_of_questions_per_loop, len(question_set))
            question_set = random.sample(question_set, number_of_questions_per_loop)

            res_filename = self.out_file_name + f"_{self.question_type}"
            asyncio.run(question_asking(question_set, self.res_dir, res_filename, self.llm, self.topic_map, 1))

            if self.question_type == "yes_no":

                iterator = HalluIteratorYesNo(
                    embedding_model_path=self.embedding_model_path,
                    entity_id_path = self.embedding_map_path,
                    first_result_path= os.path.join(self.res_dir, res_filename + "_results_1.json"),
                    knowledge_graph_triplet_path= self.text_path,
                    topic_map= self.topic_map,
                    topic_path=self.topic_map_path,
                    graph_path=self.graph_path,
                    possible_hop_triplets_list_path= os.path.join(self.question_dir, self.out_file_name + f"_yes_no_triplets_{self.hops}hop.json"),
                    question_generator=creator,
                    question_dir=self.question_dir,
                    result_dir=self.res_dir,
                    llm = self.llm,
                    explore_constant=self.explore_constant,
                    low_accuracy_constant=self.low_accuracy_constant,
                    check_grammar_flag=self.check_grammar_flag,
                    diversify_method=self.diversify_method,
                    hops=self.hops,
                    report_path=self.report_path
                )

            else:

                iterator = HalluIteratorMC(
                    embedding_model_path=self.embedding_model_path,
                    entity_id_path = self.embedding_map_path,
                    first_result_path= os.path.join(self.res_dir, res_filename + "_results_1.json"),
                    knowledge_graph_triplet_path= self.text_path,
                    topic_map= self.topic_map,
                    topic_path=self.topic_map_path,
                    graph_path=self.graph_path,
                    possible_hop_triplets_list_path= os.path.join(self.question_dir, self.out_file_name + f"_mc_subject_triplets_{self.hops}hop.json"),
                    possible_mc_object_triplets_list_path= os.path.join(self.question_dir, self.out_file_name + f"_mc_object_triplets_{self.hops}hop.json"),
                    question_generator=creator,
                    question_dir=self.question_dir,
                    result_dir=self.res_dir,
                    llm = self.llm,
                    explore_constant=self.explore_constant,
                    low_accuracy_constant=self.low_accuracy_constant,
                    check_grammar_flag=self.check_grammar_flag,
                    diversify_method=self.diversify_method,
                    hops=self.hops,
                    report_path=self.report_path
                )

            iterator.run_with_batch(
                k = self.top_k,
                number_of_loops=self.number_of_loops,
                batch_size= ceil(self.number_of_questions_per_loop/20),
            )




if __name__ == "__main__":
    fact_checker = HalluHunterMH(
        out_file_name="stem",
        topics_path="/Users/jackychan/Downloads/HalluHunter/data/new/STEM/computer_science/theory_related.json",
        neo4j_url="bolt://localhost:7687",
        neo4j_username="neo4j",
        neo4j_password="password",
        show_graph=False,
        embedding_training=True,
        text_path = "/Users/jackychan/Downloads/HalluHunter/text/stem_triplets.txt",
        topic_map_path = "/Users/jackychan/Downloads/HalluHunter/text/stem_topic_mapping.json",
        embedding_model_path = "/Users/jackychan/Downloads/HalluHunter/embedding_model/stem/trained_model.pkl",
        embedding_map_path = "/Users/jackychan/Downloads/HalluHunter/embedding_model/stem/training_triples/entity_to_id.tsv",
        question_generate_flag=True,
        res_dir="result_0604v2",
        question_dir="question_0604v2",
        question_type="yes_no",
        number_of_questions_per_loop=20,
        limit_nodes=20000,
        check_grammar_flag=False,
        diversify_method="GPT",
        model="deepseek-chat",
        provider="deepseek",
    )

    fact_checker.run()