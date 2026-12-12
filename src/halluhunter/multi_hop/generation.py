from __future__ import annotations

import csv
import json
import os
import random
import pickle
from tqdm import tqdm
import networkx as nx


class GenerationMixin:
    def _graph_creating(self):
        # Create a directed graph
        self.directed_graph = nx.DiGraph()
        with open(self.text_path, "r", encoding="utf-8") as file:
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

    def generate_multi_hops_question_by_graph(
        self, creator, yes_no_number=1000000, MC_number=1000000
    ):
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
            relation = data.get("label", "")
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

        for source_node in tqdm(all_nodes[: self.limit_nodes]):
            if MC_flag and YN_flag:
                break

            if len(yes_no_question_set) >= yes_no_number:
                YN_flag = True

            if len(MC_question_set) >= MC_number:
                MC_flag = True

            # Forward paths
            source_topic = self.topic_map.get(source_node, None)
            # select top 1000 from this dict_items object
            res = nx.single_source_shortest_path(
                self.directed_graph, source_node, cutoff=self.hops
            ).items()
            res = list(res)
            back_res = nx.single_source_shortest_path(
                back_directed_graph, source_node, cutoff=self.hops
            ).items()
            back_res = list(back_res)
            for node, path in res:
                if len(path) == self.hops + 1:
                    # Retrieve the edge labels based on the path
                    edge_labels = [
                        self.directed_graph[path[i]][path[i + 1]]["label"]
                        for i in range(len(path) - 1)
                    ]
                    nodes_less_than_or_equal_to_dist_hops = [my_node for my_node, my_path in res]
                    label = edge_labels[self.hops - 1]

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
                        yes_no_question = creator.yes_no_question_generation(
                            source_node, edge_labels, node, "Yes", self.hops
                        )
                        if yes_no_question:
                            yes_no_question["triplets"] = lists_of_triplets
                            yes_no_question["ask"] = "object"
                            yes_no_question["topic"] = source_topic
                            yes_no_question["hops"] = self.hops
                            yes_no_question_set.append(yes_no_question)
                            current_triplets = tuple(
                                tuple(triplet) for triplet in lists_of_triplets
                            )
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
                                if (
                                    random_node not in nodes_less_than_or_equal_to_dist_hops
                                    and random_node not in disturb_nodes
                                    and random_node != source_node
                                ):
                                    disturb_count += 1
                                    disturb_nodes.append(random_node)
                                count += 1

                            # Generate negative Yes/No question
                            if disturb_count > 0 and not YN_flag:
                                disturb_node = random.choice(disturb_nodes)
                                neg_yes_no = creator.yes_no_question_generation(
                                    source_node, edge_labels, disturb_node, "No", self.hops
                                )
                                if neg_yes_no:
                                    neg_yes_no["triplets"] = lists_of_triplets
                                    neg_yes_no["ask"] = "object"
                                    neg_yes_no["topic"] = source_topic
                                    neg_yes_no["hops"] = self.hops
                                    yes_no_question_set.append(neg_yes_no)
                                    current_triplets = tuple(
                                        tuple(triplet) for triplet in lists_of_triplets
                                    )
                                    yes_no_triplets.add(current_triplets)

                            if len(yes_no_question_set) >= yes_no_number:
                                YN_flag = True

                            # Generate MC question
                            if disturb_count >= 3 and not MC_flag:
                                MC_question = creator.MC_question_generation(
                                    source_node,
                                    edge_labels,
                                    node,
                                    disturb_nodes[0],
                                    disturb_nodes[1],
                                    disturb_nodes[2],
                                    self.hops,
                                    query_subject=False,
                                )
                                if MC_question:
                                    MC_question["triplets"] = lists_of_triplets
                                    MC_question["ask"] = "object"
                                    MC_question["topic"] = source_topic
                                    MC_question["hops"] = self.hops
                                    MC_question_set.append(MC_question)
                                    current_triplets = tuple(
                                        tuple(triplet) for triplet in lists_of_triplets
                                    )
                                    mc_object_triplet_set.add(current_triplets)

                            if len(MC_question_set) >= MC_number:
                                MC_flag = True

                        elif len(relation_set[label]) >= 2:
                            count = 0
                            while disturb_count < 1 and count < 100:
                                random_edge = random.choice(relation_set[label])
                                random_node = random_edge[1]
                                if (
                                    random_node not in nodes_less_than_or_equal_to_dist_hops
                                    and random_node != source_node
                                ):
                                    disturb_count += 1
                                    disturb_nodes.append(random_node)
                                count += 1

                            if disturb_count > 0 and not YN_flag:
                                disturb_node = disturb_nodes[0]
                                neg_yes_no = creator.yes_no_question_generation(
                                    source_node, edge_labels, disturb_node, "No", self.hops
                                )
                                if neg_yes_no:
                                    neg_yes_no["triplets"] = lists_of_triplets
                                    neg_yes_no["ask"] = "object"
                                    neg_yes_no["topic"] = source_topic
                                    neg_yes_no["hops"] = self.hops
                                    yes_no_question_set.append(neg_yes_no)
                                    current_triplets = tuple(
                                        tuple(triplet) for triplet in lists_of_triplets
                                    )
                                    yes_no_triplets.add(current_triplets)

                            if len(yes_no_question_set) >= yes_no_number:
                                YN_flag = True

            # Backward paths (reverse graph)
            for node, path in back_res:
                if len(path) == self.hops + 1:
                    # Retrieve the edge labels based on the path (reversed)
                    edge_labels = [
                        back_directed_graph[path[i]][path[i + 1]]["label"]
                        for i in range(len(path) - 1)
                    ]
                    nodes_less_than_or_equal_to_dist_hops = [
                        my_node for my_node, my_path in back_res
                    ]
                    label = edge_labels[self.hops - 1]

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
                            if (
                                random_node not in nodes_less_than_or_equal_to_dist_hops
                                and random_node not in disturb_nodes
                                and random_node != source_node
                            ):
                                disturb_count += 1
                                disturb_nodes.append(random_node)
                            count += 1

                        # Generate MC question for backward path
                        if disturb_count >= 3 and not MC_flag:
                            MC_question = creator.MC_question_generation(
                                source_node,
                                edge_labels,
                                node,
                                disturb_nodes[0],
                                disturb_nodes[1],
                                disturb_nodes[2],
                                self.hops,
                                query_subject=True,
                                subject_topic=self.topic_map.get(node, None),
                            )
                            if MC_question:
                                MC_question["triplets"] = lists_of_triplets
                                MC_question["ask"] = "subject"
                                MC_question["topic"] = self.topic_map.get(node, None)
                                MC_question["hops"] = self.hops
                                MC_question_set.append(MC_question)
                                current_triplets = tuple(
                                    tuple(triplet) for triplet in lists_of_triplets
                                )
                                mc_subject_triplet_set.add(current_triplets)

                        if len(MC_question_set) >= MC_number:
                            MC_flag = True

        # Combine all question sets
        question_set = yes_no_question_set + MC_question_set
        file_name = self.out_file_name + f"_question_answer_pair_{self.hops}hop.json"
        file = os.path.join(self.question_dir, file_name)

        # Format MC questions
        for record in tqdm(question_set, desc="Saving questions", unit="question"):
            if record["type"] == "MC":
                record["question"] = (
                    record["question"].split("\t\t")[0]
                    + "        "
                    + record["question"].split("\t\t")[-1]
                )

        # Save to file
        with open(file, "w", encoding="utf-8") as json_file:
            json.dump(question_set, json_file, indent=4, ensure_ascii=False)

        file_name_mc_subject_triplets = (
            self.out_file_name + f"_mc_subject_triplets_{self.hops}hop.json"
        )
        file_name_mc_object_triplets = (
            self.out_file_name + f"_mc_object_triplets_{self.hops}hop.json"
        )
        file_name_yes_no_triplets = self.out_file_name + f"_yes_no_triplets_{self.hops}hop.json"

        with open(
            os.path.join(self.question_dir, file_name_mc_subject_triplets), "w", encoding="utf-8"
        ) as json_file:
            json.dump(sorted(mc_subject_triplet_set), json_file, indent=4, ensure_ascii=False)

        with open(
            os.path.join(self.question_dir, file_name_mc_object_triplets), "w", encoding="utf-8"
        ) as json_file:
            json.dump(sorted(mc_object_triplet_set), json_file, indent=4, ensure_ascii=False)

        with open(
            os.path.join(self.question_dir, file_name_yes_no_triplets), "w", encoding="utf-8"
        ) as json_file:
            json.dump(sorted(yes_no_triplets), json_file, indent=4, ensure_ascii=False)
        print("====Finished generating multi-hop questions by graph!====")
        return question_set
