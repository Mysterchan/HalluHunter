from __future__ import annotations

import csv
import json
import os
import random
from tqdm import tqdm


class GenerationMixin:
    def generate_original_question_sets(
        self,
        creator,
        wh_number: int = 10000000,
        yes_no_number: int = 10000000,
        MC_number: int = 10000000,
    ):
        print("====Start generating questions!====")
        triplets = []
        with open(self.text_path, "r", encoding="utf-8") as file:
            reader = csv.reader(file, delimiter="\t")
            for row in reader:
                if len(row) >= 3:
                    subject, relation, object_ = row[0], row[1], row[2]
                    triplets.append((subject, relation, object_))

        relation_set = {}  # collect relation => edge mapping

        for subject, relation, object_ in triplets:
            if relation_set.get(relation) is None:
                relation_set[relation] = [(subject, relation, object_)]
            else:
                relation_set[relation].append((subject, relation, object_))

        question_set = []
        yes_no_question_set = []
        MC_question_set = []
        wh_question_set = []
        remove_relation = [
            "topic's main category",
            "topic's main template",
            "described by source",
            "Commons category",
            "on focus list of Wikimedia project",
        ]
        tmp_list = sorted(
            set(
                [subject for subject, relation, object_ in triplets]
                + [object_ for subject, relation, object_ in triplets]
            )
        )

        random.shuffle(tmp_list)
        wh_flag = False
        MC_flag = False
        YN_flag = False
        for node in tqdm(tmp_list[: self.limit_nodes]):
            if len(wh_question_set) >= wh_number:
                wh_flag = True

            if len(yes_no_question_set) >= yes_no_number:
                YN_flag = True

            if len(MC_question_set) >= MC_number:
                MC_flag = True

            if wh_flag and MC_flag and YN_flag:  # If all types of questions have been generated,
                break
            relation_query_object = []  # collect unique relation that current node is the subject (current node, relation, object)
            relation_query_subject = []  # collect unique relation that current node is the object (subject, relation, current node)
            duplicate_relation_query_object = []  # if duplicated instances, which mean the current node having mulitple (current node, relation, ...)
            duplicate_relation_query_subject = []  # if duplicated instances, which mean the current node having multiple (..., relation, current node)
            current_outedges = [(_, label, target) for _, label, target in triplets if _ == node]
            current_inedges = [
                (_, label, target) for _, label, target in triplets if target == node
            ]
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

                if (
                    label not in duplicate_relation_query_object
                ):  # unique question with (current node, relation, target)
                    if not wh_flag:
                        wh_question = creator.wh_question_generation(node, label, target)
                        if wh_question:
                            wh_question["triplet"] = [node, label, target]
                            wh_question["ask"] = "object"
                            wh_question["topic"] = subject_topic
                            wh_question_set.append(wh_question)

                if not YN_flag:
                    if label not in outedges_relation_set:
                        outedges_relation_set.add(label)

                        yes_no_question = creator.yes_no_question_generation(
                            node, label, target, "Yes"
                        )
                        if yes_no_question:
                            yes_no_question["triplet"] = [node, label, target]
                            yes_no_question["ask"] = "object"
                            yes_no_question["topic"] = subject_topic
                            yes_no_question_set.append(yes_no_question)

                disturb_nodes = []
                count = 0
                outedges = [
                    v for u, attr, v in current_outedges if attr == label
                ]  # find all possible x such that (current_node, x , relation) in the set

                if len(relation_set[label]) >= 4:
                    flag = 0
                    while count < 3 and flag < 100:
                        random_edge = random.choice(relation_set[label])
                        random_node = random_edge[2]
                        if (
                            random_node not in disturb_nodes
                            and random_node not in outedges
                            and random_node != node
                        ):
                            disturb_nodes.append(random_node)
                            count += 1
                        flag += 1

                    if count > 0:
                        disturb_node = random.choice(disturb_nodes)
                        if not YN_flag:
                            if disturb_node not in disturb_outedges_relation_set:
                                disturb_outedges_relation_set.add(disturb_node)
                                yes_no_question = creator.yes_no_question_generation(
                                    node, label, disturb_node, "No"
                                )
                                if yes_no_question:
                                    yes_no_question["triplet"] = [node, label, target]
                                    yes_no_question["ask"] = "object"
                                    yes_no_question["topic"] = subject_topic
                                    yes_no_question_set.append(yes_no_question)

                    if count >= 3:
                        if not MC_flag:
                            MC_question = creator.MC_question_generation(
                                node,
                                label,
                                target,
                                disturb_nodes[0],
                                disturb_nodes[1],
                                disturb_nodes[2],
                            )
                            if MC_question:
                                MC_question["triplet"] = [node, label, target]
                                MC_question["ask"] = "object"
                                MC_question["topic"] = subject_topic
                                MC_question_set.append(MC_question)

                elif len(relation_set[label]) >= 2:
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

                                yes_no_question = creator.yes_no_question_generation(
                                    node, label, disturb_node, "No"
                                )
                                if yes_no_question:
                                    yes_no_question["triplet"] = [node, label, target]
                                    yes_no_question["ask"] = "object"
                                    yes_no_question["topic"] = subject_topic
                                    yes_no_question_set.append(yes_no_question)

            node_sentence = creator.cached_nlp_processing(node)

            for target, label, _ in current_inedges:
                subject_topic = self.topic_map.get(target, None)
                if label in remove_relation:
                    continue
                if label not in duplicate_relation_query_subject:
                    if not wh_flag:
                        wh_question = creator.wh_question_generation(
                            node,
                            label,
                            target,
                            query_subject=True,
                            sentence=node_sentence,
                            subject_topic=subject_topic,
                        )
                        if wh_question:
                            wh_question["triplet"] = [target, label, node]
                            wh_question["ask"] = "subject"
                            wh_question["topic"] = subject_topic
                            wh_question_set.append(wh_question)

                disturb_nodes = []
                count = 0

                inedges = [
                    u for u, attr, v in current_inedges if attr == label
                ]  # find all possible x such that (x, current_node , relation) in the set

                if len(relation_set[label]) >= 4:
                    flag = 0
                    while count < 3 and flag < 100:
                        random_edge = random.choice(relation_set[label])
                        random_node = random_edge[0]
                        if (
                            random_node not in disturb_nodes
                            and random_node != target
                            and random_node not in inedges
                            and random_node != node
                        ):
                            disturb_nodes.append(random_node)
                            count += 1
                        flag += 1
                    if count >= 3:
                        if not MC_flag:
                            MC_question = creator.MC_question_generation(
                                node,
                                label,
                                target,
                                disturb_nodes[0],
                                disturb_nodes[1],
                                disturb_nodes[2],
                                query_subject=True,
                                subject_topic=subject_topic,
                            )
                            if MC_question:
                                MC_question["triplet"] = [target, label, node]
                                MC_question["ask"] = "subject"
                                MC_question["topic"] = subject_topic
                                MC_question_set.append(MC_question)

        question_set = yes_no_question_set + MC_question_set + wh_question_set

        question_set = creator.discard_low_quality_question(
            question_set, self.llm, self.check_grammar_flag, self.diversify_method
        )

        file_name = self.out_file_name
        file_name = file_name + "_question_answer_pair_1.json"
        file = os.path.join(self.question_dir, file_name)
        for record in tqdm(question_set, desc="Saving questions", unit="question"):
            if record["type"] == "MC":
                record["question"] = (
                    record["question"].split("\t\t")[0]
                    + "        "
                    + record["question"].split("\t\t")[-1]
                )
        with open(file, "w", encoding="utf-8") as json_file:
            json.dump(question_set, json_file, indent=4, ensure_ascii=False)
        print("====Finished generating questions!====")
        return question_set
