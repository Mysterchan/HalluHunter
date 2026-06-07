if __name__ == "__main__":
    import os, sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    __package__ = "HalluHunter.src.algorithm"

import pandas as pd
from bs4 import BeautifulSoup
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import os
from tqdm import tqdm
import re
import random
import json
import os
import requests
import networkx as nx
import pickle
from SPARQLWrapper import SPARQLWrapper, JSON
from neo4j import GraphDatabase
import sys
import pickle
from pykeen.pipeline import pipeline
import random
import csv
import torch
import gc
import gzip
import shutil

class Preprocessor:
    def __init__(self, 
                 out_file_name: str,
                 topics_path: str, 
                 graph_dir: str = "graph",
                 text_dir: str = "text",
                 neo4j_url: str | None = None, 
                 neo4j_username: str | None = None, 
                 neo4j_password: str | None = None, \
                 show_graph: bool = False) -> None:
        """
        A comprehensive class for initializing and preprocessing question-answer pairs 
        from knowledge graph data for fact-checking applications.
        
        This class handles the complete pipeline from data retrieval to question generation,
        including SPARQL queries to Wikidata, graph construction, text preprocessing,
        and quality evaluation of generated questions.
        
        args:
            out_file_name (str): Name of the output file, e.g. stem / humanity / ...
            topics_path (str): Path to the topics file
            neo4j_url (str | None): Neo4j database connection url
            neo4j_username (str | None): Neo4j database username
            neo4j_password (str | None): Neo4j database password
            show_graph (bool): Flag to display the graph. Default is False.
        """
        self.out_file_name = out_file_name
        self.sparql = SPARQLWrapper("https://query.wikidata.org/sparql")
        self.graph_dir = graph_dir
        self.text_dir = text_dir
        self.neo4j_url = neo4j_url
        self.neo4j_username = neo4j_username
        self.neo4j_password = neo4j_password
        with open(topics_path, 'r', encoding='utf-8') as topics_file:
            self.topics = json.load(topics_file)
        self.show_graph = show_graph

        self.uri_cache = {}


    def _remove_additional_spaces(self, text):
        pattern = r'\s{3,}'  
        modified_text = re.sub(pattern, ' ', text)
        return modified_text
    

    def _identifier_conversion(self, entity, property=False):
        time.sleep(70)
        if not property:
            query = f"""
                SELECT ?identifier WHERE {{
                    ?identifier rdfs:label "{entity}"@en.
                }}
                """
        else:
            query = f"""
                SELECT ?identifier WHERE {{
                    ?property rdf:type wikibase:Property .
                    ?identifier rdfs:label "{entity}"@en.
                }}
                """
        property_pattern = r'^P\d+'
        node_pattern = r'^Q\d+'
        try:
            self.sparql.setQuery(query)
            self.sparql.setReturnFormat(JSON)
            results = self.sparql.query().convert()

        except Exception as e:
            print(f"Error occurred during SPARQL query: {e}. Retrying in 120 seconds...")
            time.sleep(120)
            try:
                self.sparql.setQuery(query)
                self.sparql.setReturnFormat(JSON)
                results = self.sparql.query().convert()
            except Exception as e:
                print(f"Failed again after retrying: {e}")
                return self._identifier_conversion(entity, property)

        if "results" in results and "bindings" in results["results"]:
            if not property:
                for result in results["results"]["bindings"]:
                    identifier = result["identifier"]["value"].split("/")[-1]
                    if re.match(node_pattern, identifier):
                        return identifier
            else:
                for result in results["results"]["bindings"]:
                    identifier = result["identifier"]["value"].split("/")[-1]
                    if re.match(property_pattern, identifier):
                        return identifier
        return 


    def _convert_topic_to_symbol(self, topic_dict):
        try:
            relation_object_pairs = []
            for key, value in topic_dict.items():
                key = self._identifier_conversion(key, True)
                value = self._identifier_conversion(value)
                if key and value:
                    relation_object_pairs.append([key, value])
                else:
                    raise Exception(f"'{key}: {value}' cannot be converted to identifier!")
            return relation_object_pairs
        except Exception as e:
            print("Error:", e)
            sys.exit(1)


    def _process_result(self, result):
        subject_label = result["subjectLabel"]["value"]
        relation_uri = result["relation"]["value"]

        headers = {
            "User-Agent": "HalluHunter/0.1 (research; +https://github.com/Mysterchan)",
            "Accept-Encoding": "gzip, deflate",
            "Accept": "text/html"
        }

        if relation_uri not in self.uri_cache:
            try:
                # polite short delay to reduce load on remote servers
                time.sleep(0.4)
                reference_response = requests.get(relation_uri, headers=headers, timeout=10)
                if reference_response.status_code == 403:
                    print(f"Access forbidden (403) for relation '{relation_uri}': please set proper User-Agent and respect robot policy.")
                    return None
                reference_soup = BeautifulSoup(reference_response.content, 'html.parser')
                title_span = reference_soup.find("span", class_="wikibase-title-label")
                if title_span:
                    relation_label = title_span.text.strip()
                    self.uri_cache[relation_uri] = relation_label
                else:
                    print("Warning: Could not find title span for relation URI, using fallback.")
                    print("content:", reference_response.content)
                    # fallback to last path segment of the URI
                    relation_label = relation_uri.split('/')[-1]
            except requests.exceptions.RequestException as e:
                print(f"Connection error occurred for relation '{relation_uri}': {e}")
                return None
        else:
            relation_label = self.uri_cache[relation_uri]

        object_label = result["objectLabel"]["value"]

        return {
            "subjectLabel": self._remove_additional_spaces(subject_label.replace('\n', '')),
            "relation": self._remove_additional_spaces(relation_label.replace('\n', '')),
            "objectLabel": self._remove_additional_spaces(object_label.replace('\n', ''))
        }
    
    def _querying(self, query):
        time.sleep(100)
        try:
            self.sparql.setQuery(query)
            self.sparql.setReturnFormat(JSON)
            results = self.sparql.query().convert()
            return results
        except Exception as e:
            return self._querying(query)


    def _fact_triplets_retrival(self):
        data = []
        print("====Start retrieving fact triplets!====")
        self.topic_mapping = {}
        for topic in self.topics:

            # get the first key value
            value = list(topic.values())[0]
            query_part1 = "SELECT ?subjectLabel ?relation ?objectLabel WHERE {"
            query_part2 = ""
            relation_object_pairs = self._convert_topic_to_symbol(topic)
            for pair in relation_object_pairs:
                query_part2 += f"\n?subject wdt:{pair[0]} wd:{pair[1]} ."

            query_part3 = """
                ?subject  ?relation  ?object.
                ?subject wikibase:identifiers ?subject_identifierCount.
                ?object wikibase:identifiers ?object_identifierCount.
                """

            query_part5 = """ 
                FILTER (?subject_identifierCount >= 8 && ?object_identifierCount >= 5) .  
                SERVICE wikibase:label { bd:serviceParam wikibase:language "[AUTO_LANGUAGE],en". }
            }
            LIMIT 50000
            """
            query = query_part1 + query_part2 + query_part3 + query_part5
            # Set the SPARQL query and response format

            try:
                time.sleep(70)
                self.sparql.setQuery(query)
                self.sparql.setReturnFormat(JSON)
                # Execute the SPARQL query
                results = self.sparql.query().convert()

            except Exception as e:
                results = self._querying(query)

            if "results" in results:    
                # Create a list to store the data
                with ThreadPoolExecutor() as executor:
                    futures = [executor.submit(self._process_result, result) for result in results["results"]["bindings"]]
                    # Use tqdm to show the progress bar while waiting for all tasks to complete
                    for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
                        result_data = future.result()
                        if result_data:
                            data.append(result_data)

                            subject = result_data["subjectLabel"]
                            if not subject.startswith('Q') or not subject[1:].isdigit():
                                self.topic_mapping[subject] = value

                            

        self.fact_triplets = pd.DataFrame(data)
        self.fact_triplets.dropna(inplace=True)
        condition1 = self.fact_triplets.apply(lambda row: any(val.startswith('Q') and val[1:].isdigit() for val in row.values), axis=1)
        condition2 = self.fact_triplets.apply(lambda row: any(val.startswith('http') for val in row.values), axis=1)
        
        self.fact_triplets = self.fact_triplets[~(condition1 | condition2)]
        print(self.fact_triplets.head())
        print("====Finished retrieving fact triplets!====")


    def _graph_creating(self):
        # Create a directed graph
        self.directed_graph = nx.DiGraph()
        for index, row in self.fact_triplets.iterrows():
            node = row['subjectLabel']
            self.directed_graph.add_node(node)
            edge = row['relation']
            adjacent_node =  row['objectLabel']
            self.directed_graph.add_node(adjacent_node)
            self.directed_graph.add_edge(node, adjacent_node, label=edge)   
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

    def _triplet_text_creating(self):
        file_name = self.out_file_name
        folder_name = self.text_dir
        # Check if the folder exists
        if not os.path.exists(folder_name):
            # Create the folder
            os.makedirs(folder_name)
            print(f"Folder '{folder_name}' created successfully.")

        with open(f"{folder_name}/{file_name}_triplets.txt", "w", encoding="utf-8") as f:
            for index, row in self.fact_triplets.iterrows():
                f.write(f"{row['subjectLabel']}\t{row['relation']}\t{row['objectLabel']}\n")

        self.text_path = f"{folder_name}/{file_name}_triplets.txt"

        # select randomly 1000 triplets from self.fact_triplets and then save into a random_triplets.txt file
        sample_size = min(1000, len(self.fact_triplets))
        self.fact_triplets = self.fact_triplets.sample(n=sample_size, random_state=42,)

        with open(f"{folder_name}/{file_name}_random_triplets.txt", "w", encoding="utf-8") as f:
            for index, row in self.fact_triplets.iterrows():
                f.write(f"{row['subjectLabel']}\t{row['relation']}\t{row['objectLabel']}\n")

        # store the topic_mapping into a json file
        with open(f"{folder_name}/{file_name}_topic_mapping.json", "w", encoding="utf-8") as f:
            json.dump(self.topic_mapping, f, ensure_ascii=False, indent=4)

    def _visualise_fact_graph(self):        
        # Connect to Neo4j
        driver = GraphDatabase.driver(self.neo4j_url, auth=(self.neo4j_username, self.neo4j_password))
        with driver.session() as session:
            # Delete existing graph
            session.run("MATCH (n) DETACH DELETE n")
            
            # Import nodes           
            for node in self.directed_graph.nodes():
                session.run("CREATE (:Node {id: $id})", id=node)
            
            # Import relationships
            for edge in self.directed_graph.edges(data=True):
                source = edge[0]
                target = edge[1]
                label = edge[2]['label']
                session.run("MATCH (src:Node {id: $source}), (tgt:Node {id: $target}) "
                            "CREATE (src)-[:RELATIONSHIP_TYPE {label: $label}]->(tgt)",
                            source=source, target=target, label=label)
        driver.close()
        print("Graph data imported into Neo4j successfully!")

    def _decompress_gz_file(self, gz_filepath, output_filepath):
        """Decompress a .gz file to a regular file"""
        with gzip.open(gz_filepath, 'rb') as f_in:
            with open(output_filepath, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)

    def _embedding_model_training(self, train_path: str| None = None, test_path: str| None = None):

        print("====Start training embedding model!====")
        file_name = self.out_file_name
        # set the triplet path
        if train_path is None:
            train_path = f"text/{file_name}_triplets.txt"

        # set the random triplet path as test path
        if test_path is None:
            test_path = f"text/{file_name}_random_triplets.txt"

        output_path = f"embedding_model/{file_name}"
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        pipeline_result = pipeline(
            training=train_path,
            testing=test_path,
            model="QuatE",
            model_kwargs=dict(embedding_dim=150),
            epochs=25,
            random_seed=42,
            optimizer='Adam',
            training_loop='sLCWA',
            negative_sampler='basic',
        )
        pipeline_result.save_to_directory(output_path)
        print("====Finished training embedding model!====")

        del pipeline_result
    
        # Clean GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        # Force garbage collection
        gc.collect()

        original_map_path = output_path + "/training_triples/entity_to_id.tsv.gz"
        unzipped_map_path = output_path + "/training_triples/entity_to_id.tsv"
        if os.path.exists(original_map_path):
            self._decompress_gz_file(original_map_path, unzipped_map_path)
        else:
            raise FileNotFoundError(f"The file {original_map_path} does not exist.")

        self.embedding_model_path = output_path + "/trained_model.pkl"
        self.embedding_map_path = unzipped_map_path

    def run(self, 
            embedding_training: bool = False,
            train_path: str| None = None,
            test_path: str| None = None):
        self._fact_triplets_retrival()
        self._graph_creating()

        if self.show_graph:
            self._visualise_fact_graph()

        self._triplet_text_creating()


        if embedding_training:
            self._embedding_model_training(train_path=train_path, test_path=test_path)



if __name__ == "__main__":
    preprocess = Preprocessor(
        out_file_name="stem",
        topics_path="/Users/jackychan/Downloads/HalluHunter/data/new/STEM/computer_science/theory_related.json",
        neo4j_url="bolt://localhost:7687",
        neo4j_username="neo4j",
        neo4j_password="password",
        show_graph=False,
    )
    preprocess.run(embedding_training=False)