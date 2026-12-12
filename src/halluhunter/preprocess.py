"""Wikidata acquisition and the released QuatE artifact workflow."""

from __future__ import annotations
import gc
import gzip
import json
import os
import pickle
import re
import shutil
import time
import networkx as nx
import requests


class Preprocessor:
    def __init__(
        self,
        out_file_name,
        topics_path,
        graph_dir="graph",
        text_dir="text",
        neo4j_url=None,
        neo4j_username=None,
        neo4j_password=None,
        show_graph=False,
    ):
        self.out_file_name = out_file_name
        self.graph_dir, self.text_dir = graph_dir, text_dir
        self.neo4j_url, self.neo4j_username, self.neo4j_password = (
            neo4j_url,
            neo4j_username,
            neo4j_password,
        )
        self.show_graph = show_graph
        with open(topics_path, encoding="utf-8") as stream:
            self.topics = json.load(stream)
        if not isinstance(self.topics, list) or not self.topics:
            raise ValueError("Topics must be a nonempty list of property/entity mappings")
        self.topic_mapping = {}

    def _querying(self, query):
        for attempt in range(4):
            response = requests.get(
                "https://query.wikidata.org/sparql",
                params={"query": query, "format": "json"},
                headers={
                    "User-Agent": "HalluHunter/0.2 (https://github.com/Mysterchan/HalluHunter)",
                    "Accept": "application/sparql-results+json",
                },
                timeout=90,
            )
            if response.status_code in {429, 500, 502, 503, 504} and attempt < 3:
                time.sleep(
                    min(60, max(1, int(response.headers.get("Retry-After", 2 ** (attempt + 1)))))
                )
                continue
            response.raise_for_status()
            return response.json()
        raise RuntimeError("Wikidata request exhausted retries")

    def _identifier_conversion(self, entity, property=False):
        pattern = r"P[0-9]+" if property else r"Q[0-9]+"
        if re.fullmatch(pattern, entity):
            return entity
        restriction = "?identifier rdf:type wikibase:Property ." if property else ""
        query = (
            "SELECT ?identifier WHERE { "
            + restriction
            + " ?identifier rdfs:label "
            + json.dumps(entity, ensure_ascii=False)
            + "@en . } ORDER BY ?identifier"
        )
        for binding in self._querying(query)["results"]["bindings"]:
            identifier = binding["identifier"]["value"].rsplit("/", 1)[-1]
            if re.fullmatch(pattern, identifier):
                return identifier
        raise ValueError(f"Cannot resolve Wikidata identifier: {entity!r}")

    def _fact_triplets_retrival(self):
        import pandas as pd

        rows = []
        for topic in self.topics:
            if not isinstance(topic, dict) or not topic:
                raise ValueError("Each topic must be a nonempty property/entity mapping")
            constraints = []
            for relation, entity in topic.items():
                constraints.append(
                    f"?subject wdt:{self._identifier_conversion(relation, True)} wd:{self._identifier_conversion(entity)} ."
                )
            query = (
                'SELECT ?subjectLabel ?propertyLabel ?objectLabel WHERE {\n                %s\n                ?subject ?relation ?object .\n                ?property wikibase:directClaim ?relation .\n                ?subject wikibase:identifiers ?subject_identifierCount .\n                ?object wikibase:identifiers ?object_identifierCount .\n                FILTER (?subject_identifierCount >= 8 && ?object_identifierCount >= 5)\n                SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }\n            } LIMIT 50000'
                % "\n".join(constraints)
            )
            for binding in self._querying(query)["results"]["bindings"]:
                values = [
                    re.sub(r"\s+", " ", binding[key]["value"]).strip()
                    for key in ("subjectLabel", "propertyLabel", "objectLabel")
                ]
                if any(
                    re.fullmatch(r"[QP][0-9]+", value) or value.startswith("http") or "\t" in value
                    for value in values
                ):
                    continue
                rows.append(values)
                self.topic_mapping[values[0]] = str(next(iter(topic.values())))
        self.fact_triplets = (
            pd.DataFrame(rows, columns=["subjectLabel", "relation", "objectLabel"])
            .drop_duplicates()
            .sort_values(["subjectLabel", "relation", "objectLabel"])
            .reset_index(drop=True)
        )
        if self.fact_triplets.empty:
            raise ValueError("Wikidata returned no usable triples for the supplied topics")

    def _visualise_fact_graph(self):
        from neo4j import GraphDatabase

        with GraphDatabase.driver(
            self.neo4j_url, auth=(self.neo4j_username, self.neo4j_password)
        ) as driver:
            with driver.session() as session:
                for source, target, data in self.directed_graph.edges(data=True):
                    session.run(
                        "MERGE (src:HalluHunterEntity {run: $run, id: $source}) MERGE (tgt:HalluHunterEntity {run: $run, id: $target}) MERGE (src)-[:HALLUHUNTER_RELATION {label: $label}]->(tgt)",
                        run=self.out_file_name,
                        source=source,
                        target=target,
                        label=data["label"],
                    ).consume()

    def _graph_creating(self):
        # Create a directed graph
        self.directed_graph = nx.DiGraph()
        for index, row in self.fact_triplets.iterrows():
            node = row["subjectLabel"]
            self.directed_graph.add_node(node)
            edge = row["relation"]
            adjacent_node = row["objectLabel"]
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
        sampled = self.fact_triplets.sample(
            n=sample_size,
            random_state=42,
        )

        with open(f"{folder_name}/{file_name}_random_triplets.txt", "w", encoding="utf-8") as f:
            for index, row in sampled.iterrows():
                f.write(f"{row['subjectLabel']}\t{row['relation']}\t{row['objectLabel']}\n")

        # store the topic_mapping into a json file
        with open(f"{folder_name}/{file_name}_topic_mapping.json", "w", encoding="utf-8") as f:
            json.dump(self.topic_mapping, f, ensure_ascii=False, indent=4)
        self.topic_map_path = f"{folder_name}/{file_name}_topic_mapping.json"

    def _decompress_gz_file(self, gz_filepath, output_filepath):
        """Decompress a .gz file to a regular file"""
        with gzip.open(gz_filepath, "rb") as f_in:
            with open(output_filepath, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)

    def _embedding_model_training(
        self, train_path: str | None = None, test_path: str | None = None
    ):

        from pykeen.pipeline import pipeline
        import torch

        print("====Start training embedding model!====")
        file_name = self.out_file_name
        # set the triplet path
        if train_path is None:
            train_path = self.text_path

        # set the random triplet path as test path
        if test_path is None:
            test_path = os.path.join(self.text_dir, f"{file_name}_random_triplets.txt")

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
            optimizer="Adam",
            training_loop="sLCWA",
            negative_sampler="basic",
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

    def run(
        self,
        embedding_training: bool = False,
        train_path: str | None = None,
        test_path: str | None = None,
    ):
        self._fact_triplets_retrival()
        self._graph_creating()

        if self.show_graph:
            self._visualise_fact_graph()

        self._triplet_text_creating()

        if embedding_training:
            self._embedding_model_training(train_path=train_path, test_path=test_path)
