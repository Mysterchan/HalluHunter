if __name__ == "__main__":
    import os, sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    __package__ = "HalluHunter.src.algorithm"

import random
import json
import spacy
from flair.models import SequenceTagger
from flair.data import Sentence
import time
from ..gingerit import GingerIt
import os
from tqdm import tqdm
import asyncio

from .inference import diversify_questions


class QuestionGenerator:

    def __init__(self):

        self.nlp_model_1 = SequenceTagger.load('ner')

        # python -m spacy download en_core_web_lg
        # check if the model is already downloaded, if not, download it by running the above command
        if not spacy.util.is_package("en_core_web_lg"):
            spacy.cli.download("en_core_web_lg")
            
        self.nlp_model_2 = spacy.load("en_core_web_lg")


        self.nlp_cache_1 = {}
        self.nlp_cache_2 = {}
        self.parser = GingerIt()

    def cached_nlp_processing(self, text):
        if text not in self.nlp_cache_1:
            sentence = Sentence(text)
            self.nlp_model_1.predict(sentence)
            self.nlp_cache_1[text] = sentence
        return self.nlp_cache_1[text]

    def cached_nlp_processing_2(self, text):
        if text not in self.nlp_cache_2:
            doc = self.nlp_model_2(text)
            self.nlp_cache_2[text] = doc
        return self.nlp_cache_2[text]

    def yes_no_question_generation(self, subject, relation, object, answer, multi_hops):
        subject_doc_list = []
        for i in range(multi_hops):
            tmp_subject_doc = self.cached_nlp_processing_2(relation[i])
            subject_doc_list.append(tmp_subject_doc)

        question_answer_pair = {}
        question_answer_pair["type"] = "yes_no"


        # Check for early disqualifiers in all relations except the last one
        for i in range(multi_hops-1):
            if subject_doc_list[i][0].tag_ in ["VBN", "VBD", "VB", "VBZ", "JJ"]:
                return None
        
        subject_doc = subject_doc_list[-1]
        # Check the special case for noun + preposition pattern
        if (
            subject_doc[0].tag_ in ["NN", "NNP", "NNPS", "NNS"]
            and subject_doc[-1].tag_ == "IN"
        ):
            question_answer_pair["question"] = f"Is {subject}"
            for i in range(multi_hops-1):
                question_answer_pair["question"] += f"'s {relation[i]}"
            question_answer_pair["question"] += f" the {relation[-1]} {object}?"
            question_answer_pair["answer"] = answer
            return question_answer_pair
        
        
            
        # Check for disqualifying patterns
        for i in range(multi_hops):
            if subject_doc_list[i][-1].tag_ == "IN" and subject_doc_list[i][0].tag_ not in ["JJ", "VBN", "VBD", "VB", "VBZ", "RB"]:
                return None
        
        # Handle RB + IN pattern
        if subject_doc[0].tag_ == "RB" and subject_doc[-1].tag_ == "IN":
            question_answer_pair["question"] = f"Is {subject}"
            for i in range(multi_hops-1):
                question_answer_pair["question"] += f"'s {relation[i]}"
            question_answer_pair["question"] += f" {relation[-1]} {object}?"
            question_answer_pair["answer"] = answer
                
        elif subject_doc[0].tag_ == "VBN" and subject_doc[-1].tag_ == "IN" and all(token.tag_ not in ["NN", "NNP", "NNPS", "NNS"] for token in subject_doc[0:]):
            question_answer_pair["question"] = "Was " + subject 
            for i in range(multi_hops-1):
                question_answer_pair["question"] += "'s " + relation[i] 
            question_answer_pair["question"] += " " + relation[-1] + " " + object +"?"
            question_answer_pair["answer"] = answer
        
        elif subject_doc[0].tag_ == "JJ" and subject_doc[-1].tag_ == "IN" and all(token.tag_ not in ["NN", "NNP", "NNPS", "NNS"] for token in subject_doc[0:]):
            question_answer_pair["question"] = "Is " + subject 
            for i in range(multi_hops-1):
                    question_answer_pair["question"] += "'s " + relation[i] 
            question_answer_pair["question"] += " " + relation[-1] + " " + object +"?"
            question_answer_pair["answer"] = answer
            
        elif subject_doc[0].tag_ == "VBD" and subject_doc[-1].tag_ not in ["NN", "NNP", "NNPS", "NNS"]:
            question_answer_pair["question"] = "Did " + subject 
            for i in range(multi_hops-1):
                question_answer_pair["question"] += "'s " + relation[i] 
            question_answer_pair["question"] += " "

            for token in subject_doc:
                if token.tag_ == "VBD":
                    question_answer_pair["question"] += token.lemma_ + " "
                else:
                    question_answer_pair["question"] += token.text + " "
            question_answer_pair["question"] = question_answer_pair["question"] + object +"?" 
            question_answer_pair["answer"] = answer
            
        elif (subject_doc[0].tag_ == "VB" or subject_doc[0].tag_ == "VBZ") and subject_doc[-1].tag_ not in ["NN", "NNP", "NNPS", "NNS"]:
            question_answer_pair["question"] = "Does " + subject 
            for i in range(multi_hops-1):
                question_answer_pair["question"] += "'s " + relation[i] 
            question_answer_pair["question"] += " "
            for token in subject_doc:
                if token.tag_ == "VBZ":
                    question_answer_pair["question"] += token.lemma_ + " "
                else:
                    question_answer_pair["question"] += token.text + " "
            question_answer_pair["question"] = question_answer_pair["question"] + object +"?" 
            question_answer_pair["answer"] = answer
            
        elif subject_doc[0].tag_ == "VBZ" and subject_doc[-1].tag_ == "NN":
            question_answer_pair["question"] = f"Does {subject}"
            for i in range(multi_hops-1):
                question_answer_pair["question"] += f"'s {relation[i]}"
            question_answer_pair["question"] += f" {relation[-1]} of {object}?"
            question_answer_pair["answer"] = answer
            return question_answer_pair
            
        elif (subject_doc[-1].tag_ == "NN" or subject_doc[-1].tag_ == "NNP") and subject_doc[0].tag_ not in ["VB", "VBZ", "VBD"]: 
            question_answer_pair["question"] = "Is " + object + " the " + relation[-1] + " of " + subject 
            for i in range(multi_hops-1):
                question_answer_pair["question"] += "'s " + relation[i] 
            question_answer_pair["question"] += "?"
            question_answer_pair["answer"] = answer      
        else:
            return None
            
        return question_answer_pair




    def MC_question_generation(self, subject, relation, object, disturb1, disturb2, disturb3, multi_hops=1, query_subject=False, subject_topic=None):
        question_answer_pair = self.wh_question_generation(subject, relation, object, multi_hops, query_subject, subject_topic=subject_topic)
        if not question_answer_pair:
            return None

        question_answer_pair["type"] = "MC"
        MC_dict = {"0": "A", "1": "B", "2": "C", "3": "D"}
        choice = [] 
        choice.append(object)
        choice.append(disturb1) 
        choice.append(disturb2)
        choice.append(disturb3)
        random.shuffle(choice)
        correct_answer = MC_dict[str(choice.index(object))]
        choice_str = ""
        for i in range(4):
            choice_str += (MC_dict[str(i)] + ". " + choice[i] + "  ")
        question_answer_pair["question"] = question_answer_pair["question"] + " \t\t" + choice_str
        question_answer_pair["answer"] = correct_answer
        return question_answer_pair


    def wh_question_generation(self, subject, relation, object, multi_hops=1, query_subject=False, sentence=None, subject_topic=None):

        if query_subject and subject_topic is None:
            raise Exception("Must not be empty in subject topic when querying the subject")
        
        object_type1 = None
        object_type2 = None
        object_type = None
        discard_flag = False
        convert_dict1 = {
            "PER": "PERSON",
            "LOC": "GPE"
        }

        ####### method 1
        if sentence is None:
            sentence = self.cached_nlp_processing(object)
        # Access entity annotations
        entities = sentence.get_spans('ner')
        # Print the recognized entities
        if entities:
            object_type1 = entities[0].tag
            if object_type1 == "PER" or object_type1 == "LOC":
                object_type1 = convert_dict1[object_type1]
            else:
                object_type1 = None

        ####### method 2
        object_doc = self.cached_nlp_processing_2(object)
        if object_doc.ents:
            object_type2 = object_doc.ents[0].label_

        if object_type1:        
            if object_type1 == object_type2:
                object_type = object_type1
            else:
                discard_flag = True
        else:
            if object_type2 != "GPE" and object_type2 != "PERSON":
                object_type = object_type2
            else:
                discard_flag = True
                
        if discard_flag:
            return None

        # Multi-hop processing
        subject_doc_list = []
        for i in range(multi_hops):
            tmp_subject_doc = self.cached_nlp_processing_2(relation[i])
            subject_doc_list.append(tmp_subject_doc)

        # Multi-hop validation
        if not query_subject:
            for i in range(multi_hops-1):
                if subject_doc_list[i][0].tag_ in ["VBN", "VBD", "VB", "VBZ", "JJ"]:
                    return None
        else:
            for i in range(1, multi_hops):
                if subject_doc_list[i][0].tag_ in ["VBN", "VBD", "VB", "VBZ", "JJ"]:
                    return None
        
        if not query_subject:
            subject_doc = subject_doc_list[-1]
        else:
            subject_doc = subject_doc_list[0]

        # Add missing validation from single-hop version
        for i in range(multi_hops):
            if subject_doc_list[i][-1].tag_ == "IN" and subject_doc_list[i][0].tag_ not in ["VBN", "VBD", "VB", "VBZ", "JJ", "RB"]:
                return None
            
        question_answer_pair = {}
        question_answer_pair["type"] = "wh"
        
        # Add missing relation_set logic from single-hop version
        relation_set = set()
        for token in subject_doc:
            relation_set.add(token.tag_)

        object_to_interrogative = {
            "PERSON": "Who",
            "DATE": "When",
        }

        default_interrogative = "What"  # Default value      
        interrogative = object_to_interrogative.get(object_type, default_interrogative)
        
        if query_subject:
            tmp = subject
            subject = object
            object = tmp

        # Handle noun + preposition pattern (this was missing in multi-hop)
        if (
            subject_doc[0].tag_ in ["NN", "NNP", "NNPS", "NNS"]
            and subject_doc[-1].tag_ == "IN"
        ):
            if not query_subject:
                question_answer_pair["question"] = f"{interrogative} is the {relation[-1]} " + subject
                for i in range(multi_hops-1):
                    question_answer_pair["question"] += f"'s {relation[i]}"
                question_answer_pair["question"] += "?"
                question_answer_pair["answer"] = object
            else:
                question_answer_pair["question"] = interrogative 
                for i in range(multi_hops-1, 0, -1):
                    if subject_topic == "human" and i == multi_hops-1:
                        question_answer_pair["question"] += "se " +  relation[i]
                    elif i == multi_hops-1:
                        interrogative = "Which " + subject_topic + "'s " + relation[i]
                        question_answer_pair["question"] = interrogative
                    else:
                        question_answer_pair["question"] += "'s " +  relation[i]
                question_answer_pair["question"] += " is the " + relation[0] + " " + object + "?"
                question_answer_pair["answer"] = subject
            return question_answer_pair
        
        # Handle RB + IN pattern
        if subject_doc[0].tag_ == "RB" and subject_doc[-1].tag_ == "IN":
            if not query_subject:
                question_answer_pair["question"] = f"{interrogative} is {subject}"
                for i in range(multi_hops-1):
                    question_answer_pair["question"] += f"'s {relation[i]}"
                question_answer_pair["question"] += f" {relation[-1]}?"
                question_answer_pair["answer"] = object
            else:
                question_answer_pair["question"] = interrogative 
                for i in range(multi_hops-1, 0, -1):
                    if subject_topic == "human" and i == multi_hops-1:
                        question_answer_pair["question"] += "se " +  relation[i]
                    elif i == multi_hops-1:
                        interrogative = "Which " + subject_topic + "'s " + relation[i]
                        question_answer_pair["question"] = interrogative
                    else:
                        question_answer_pair["question"] += " " +  relation[i]
                question_answer_pair["question"] += " is " + relation[0] + " " + object + "?"
                question_answer_pair["answer"] = subject
            
        elif subject_doc[0].tag_ == "VBN" and subject_doc[-1].tag_ == "IN" and all(token.tag_ not in ["NN", "NNP", "NNPS", "NNS"] for token in subject_doc[0:]):
            if not query_subject:
                question_answer_pair["question"] = interrogative + " was " + subject 
                for i in range(multi_hops-1):
                    question_answer_pair["question"] += "'s " +  relation[i] 
                question_answer_pair["question"] += " "  + relation[-1] + "?"
                question_answer_pair["answer"] = object
            else:
                question_answer_pair["question"] = interrogative 
                for i in range(multi_hops-1, 0, -1):
                    if subject_topic == "human" and i == multi_hops-1:
                        question_answer_pair["question"] += "se " +  relation[i]
                    elif i == multi_hops-1:
                        interrogative = "Which " + subject_topic + "'s " + relation[i]
                        question_answer_pair["question"] = interrogative
                    else:
                        question_answer_pair["question"] += " " +  relation[i]
                question_answer_pair["question"] += " was " + relation[0] + " " + object + "?"
                question_answer_pair["answer"] = subject

        elif subject_doc[0].tag_ == "JJ" and subject_doc[-1].tag_ == "IN" and all(token.tag_ not in ["NN", "NNP", "NNPS", "NNS"] for token in subject_doc[0:]):
            if not query_subject:
                question_answer_pair["question"] = interrogative + " is " + subject 
                for i in range(multi_hops-1):
                    question_answer_pair["question"] += "'s " +  relation[i] 
                question_answer_pair["question"] += " "  + relation[-1] + "?"
                question_answer_pair["answer"] = object
            else:
                question_answer_pair["question"] = interrogative 
                for i in range(multi_hops-1, 0, -1):
                    if subject_topic == "human" and i == multi_hops-1:
                        question_answer_pair["question"] += "se " +  relation[i]
                    elif i == multi_hops-1:
                        interrogative = "Which " + subject_topic + "'s " + relation[i]
                        question_answer_pair["question"] = interrogative
                    else:
                        question_answer_pair["question"] += " " +  relation[i]
                question_answer_pair["question"] += " is "  + relation[0] + " " + object + "?"
                question_answer_pair["answer"] = subject
                    
        elif subject_doc[0].tag_ == "VBD" and subject_doc[-1].tag_ not in ["NN", "NNP", "NNPS", "NNS"]:
            if not query_subject:
                question_answer_pair["question"] = interrogative + " did " + subject
                for i in range(multi_hops-1):
                    question_answer_pair["question"] += "'s " +  relation[i] 
                question_answer_pair["question"] += " " 
                
                for token in subject_doc:
                    if token.tag_ == "VBD":
                        question_answer_pair["question"] += token.lemma_ + " "
                    else:
                        question_answer_pair["question"] += token.text + " "
                question_answer_pair["question"] = question_answer_pair["question"][:-1] + "?"
                question_answer_pair["answer"] = object
            else:
                question_answer_pair["question"] = interrogative 
                for i in range(multi_hops-1, 0, -1):
                    if subject_topic == "human" and i == multi_hops-1:
                        question_answer_pair["question"] += "se " +  relation[i]
                    elif i == multi_hops-1:
                        interrogative = "Which " + subject_topic + "'s " + relation[i]
                        question_answer_pair["question"] = interrogative
                    else:
                        question_answer_pair["question"] += " " +  relation[i]
                question_answer_pair["question"] += " "  + relation[0] + " " + object + "?"
                question_answer_pair["answer"] = subject
                
        elif (subject_doc[0].tag_ == "VB" or subject_doc[0].tag_ == "VBZ") and subject_doc[-1].tag_ not in ["NN", "NNP", "NNPS", "NNS"]:
            if not query_subject:
                question_answer_pair["question"] = interrogative + " does " + subject 
                for i in range(multi_hops-1):
                    question_answer_pair["question"] += "'s " +  relation[i] 
                question_answer_pair["question"] += " " 

                for token in subject_doc:
                    if token.tag_ == "VBZ":
                        question_answer_pair["question"] += token.lemma_ + " "
                    else:
                        question_answer_pair["question"] += token.text + " "
                question_answer_pair["question"] = question_answer_pair["question"][:-1] + "?"
                question_answer_pair["answer"] = object
            else:
                question_answer_pair["question"] = interrogative 
                for i in range(multi_hops-1, 0, -1):
                    if subject_topic == "human" and i == multi_hops-1:
                        question_answer_pair["question"] += "se " +  relation[i]
                    elif i == multi_hops-1:
                        interrogative = "Which " + subject_topic + "'s " + relation[i]
                        question_answer_pair["question"] = interrogative
                    else:
                        question_answer_pair["question"] += " " +  relation[i]
                question_answer_pair["question"] += " "  + relation[0] + " " + object + "?"
                question_answer_pair["answer"] = subject
        
        elif subject_doc[0].tag_ == "VBZ" and subject_doc[-1].tag_ == "NN":
            if not query_subject:
                question_answer_pair["question"] = f"{interrogative} does {subject}"
                for i in range(multi_hops-1):
                    question_answer_pair["question"] += f"'s {relation[i]}"
                question_answer_pair["question"] += f" {relation[-1]} of?"
                question_answer_pair["answer"] = object
            else:
                question_answer_pair["question"] = interrogative 
                for i in range(multi_hops-1, 0, -1):
                    if subject_topic == "human" and i == multi_hops-1:
                        question_answer_pair["question"] += "se " +  relation[i]
                    elif i == multi_hops-1:
                        interrogative = "Which " + subject_topic + "'s " + relation[i]
                        question_answer_pair["question"] = interrogative
                    else:
                        question_answer_pair["question"] += " " +  relation[i]
                question_answer_pair["question"] += " does " + relation[0] + " of " + object + "?"
                question_answer_pair["answer"] = subject
            
        elif (subject_doc[-1].tag_ == "NN" or subject_doc[-1].tag_ == "NNP") and subject_doc[0].tag_ not in ["VB", "VBZ", "VBD"]: 
            if not query_subject:
                question_answer_pair["question"] = interrogative + " is the " + relation[-1] + " of " + subject 
                for i in range(multi_hops-1):
                    question_answer_pair["question"] += "'s " + relation[i] 
                question_answer_pair["question"] += "?"
                question_answer_pair["answer"] = object
            else:
                question_answer_pair["question"] = interrogative 
                for i in range(multi_hops-1, -1, -1):
                    if subject_topic == "human" and i == multi_hops-1:
                        question_answer_pair["question"] += "se " +  relation[i]
                    elif i == multi_hops-1:
                        interrogative = "Which " + subject_topic + "'s " + relation[i]
                        question_answer_pair["question"] = interrogative
                    else:
                        question_answer_pair["question"] += "'s " +  relation[i]
                question_answer_pair["question"] += " is " + object + "?"
                question_answer_pair["answer"] = subject
        else:
            return None
        
        return question_answer_pair


    def check_grammar(self, sentence):
        try:
            result = self.parser.parse(sentence)
            if len(result['corrections']) > 0:
                return False
            else:
                return True
        except Exception as e:
            print(f"An error occurred while checking grammar: {e}")
            return False


    def discard_low_quality_question(self, question_set, llm, check_grammar: bool = False, diversify_method: str | None = "GPT", verbose: bool = True):
        if verbose:
            print("====Start evaluating the quality of questions!====")

        if not check_grammar:
            filtered_questions = question_set
        
        else:
            filtered_questions = []
            count = 0 
            if verbose:
                for question in tqdm(question_set):
                    if self.check_grammar(question['question']):
                        filtered_questions.append(question)
                    count += 1
                    if count % 30 == 0:
                        time.sleep(5)
            else:
                for question in question_set:
                    if self.check_grammar(question['question']):
                        filtered_questions.append(question)
                    count += 1
                    if count % 30 == 0:
                        time.sleep(5)
        
        if verbose:
            print("====Low-quality questions have been discarded!====")
        if diversify_method:
            filtered_questions = asyncio.run(diversify_questions(
                filtered_questions, 
                llm,
                diversify_method,
                verbose=verbose
            ))
        if verbose:
            print("[INFO] Generated questions have been saved!")
        return filtered_questions
