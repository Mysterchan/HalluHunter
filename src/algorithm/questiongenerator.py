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

    def yes_no_question_generation(self, subject, relation, object, answer):
        if relation == "instance of" or relation == "different from":
            return None
        subject_doc = self.cached_nlp_processing_2(relation)

        question_answer_pair = {}
        question_answer_pair["type"] = "yes_no"

        if (
            subject_doc[0].tag_ in ["NN", "NNP", "NNPS", "NNS"]
            and subject_doc[-1].tag_ == "IN"
        ):
            question_answer_pair["question"] = f"Is {subject} the {relation} {object}?"
            question_answer_pair["answer"] = answer
            return question_answer_pair

        if subject_doc[-1].tag_ == "IN" and subject_doc[0].tag_ not in ["JJ", "VBN", "VBD", "VB", "VBZ", "RB"]:
            return None
        
        if subject_doc[0].tag_ == "RB" and subject_doc[-1].tag_ == "IN":
            question_answer_pair["question"] = f"Is {subject} {relation} {object}?"
            question_answer_pair["answer"] = answer
            
        elif subject_doc[0].tag_ == "VBN" and subject_doc[-1].tag_ == "IN" and all(token.tag_ not in ["NN", "NNP", "NNPS", "NNS"] for token in subject_doc[0:]):
            question_answer_pair["question"] = "Was " + subject + " " + relation + " " + object +"?"
            question_answer_pair["answer"] = answer
            
        elif subject_doc[0].tag_ == "JJ" and subject_doc[-1].tag_ == "IN" and all(token.tag_ not in ["NN", "NNP", "NNPS", "NNS"] for token in subject_doc[0:]):
            question_answer_pair["question"] = "Is " + subject + " " + relation + " " + object +"?"
            question_answer_pair["answer"] = answer
            
        elif subject_doc[0].tag_ == "VBD" and subject_doc[-1].tag_ not in ["NN", "NNP", "NNPS", "NNS"]:
            question_answer_pair["question"] = "Did " + subject + " "
            
            for token in subject_doc:
                if token.tag_ == "VBD":
                    question_answer_pair["question"] += token.lemma_ + " "
                else:
                    question_answer_pair["question"] += token.text + " "
            question_answer_pair["question"] = question_answer_pair["question"] + object +"?"
            question_answer_pair["answer"] = answer
        elif (subject_doc[0].tag_ == "VB" or subject_doc[0].tag_ == "VBZ") and subject_doc[-1].tag_ not in ["NN", "NNP", "NNPS", "NNS"]:
            question_answer_pair["question"] = "Does " + subject + " "
            
            for token in subject_doc:
                if token.tag_ == "VBZ":
                    question_answer_pair["question"] += token.lemma_ + " "
                else:
                    question_answer_pair["question"] += token.text + " "
            question_answer_pair["question"] = question_answer_pair["question"] + object +"?" 
            question_answer_pair["answer"] = answer
        elif subject_doc[0].tag_ == "VBZ" and subject_doc[-1].tag_ == "NN":
            question_answer_pair["question"] = f"Does {subject} {relation} of {object}?"
            question_answer_pair["answer"] = answer
            return question_answer_pair
        elif (subject_doc[-1].tag_ == "NN" or subject_doc[-1].tag_ == "NNP") and subject_doc[0].tag_ not in ["VB", "VBZ", "VBD"]: 
            question_answer_pair["question"] = "Is " + object + " the " + relation + " of " + subject + "?"
            question_answer_pair["answer"] = answer   
        else:
            return None
        return question_answer_pair



    def MC_question_generation(self, subject, relation, object, disturb1, disturb2, disturb3, query_subject=False, subject_topic=None):
        question_answer_pair = self.wh_question_generation(self, subject, relation, object, query_subject, subject_topic=subject_topic)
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


    def wh_question_generation(self, subject, relation, object, query_subject=False, sentence=None, subject_topic=None):
        if relation == "instance of" and object == "human":
            return None
        if relation == "different from":
            return None
        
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

        subject_doc = self.cached_nlp_processing_2(relation)

        question_answer_pair = {}
        question_answer_pair["type"] = "wh"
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

        if (
            subject_doc[0].tag_ in ["NN", "NNP", "NNPS", "NNS"]
            and subject_doc[-1].tag_ == "IN"
        ):
            if not query_subject:
                question_answer_pair["question"] = f"{interrogative} is the {relation} {subject}?"
                question_answer_pair["answer"] = object
            else:
                if subject_topic == "human":
                    interrogative = "Who"
                else:
                    interrogative = "Which " + subject_topic
                question_answer_pair["question"] = f"{interrogative} is the {relation} {object}?"
                question_answer_pair["answer"] = subject
            return question_answer_pair
        
        if subject_doc[-1].tag_ == "IN" and subject_doc[0].tag_ not in ["VBN", "VBD", "VB", "VBZ", "JJ", "RB"]:
            return None
            
        
        if subject_doc[0].tag_ == "RB" and subject_doc[-1].tag_ == "IN":
            if not query_subject:
                question_answer_pair["question"] = f"{interrogative} is {subject} {relation}?"
                question_answer_pair["answer"] = object
            else:
                if subject_topic == "human":
                    interrogative = "Who"
                else:
                    interrogative = "Which " + subject_topic
                question_answer_pair["question"] = f"{interrogative} is {relation} {object}?"
                question_answer_pair["answer"] = subject
        
        elif subject_doc[0].tag_ == "VBN" and subject_doc[-1].tag_ == "IN" and all(token.tag_ not in ["NN", "NNP", "NNPS", "NNS"] for token in subject_doc[0:]):
            if not query_subject:
                question_answer_pair["question"] = interrogative + " was " + subject + " " + relation + "?"
                question_answer_pair["answer"] = object
            else:
                if subject_topic == "human":
                    interrogative = "Who"
                else:
                    interrogative = "Which " + subject_topic

                question_answer_pair["question"] = interrogative + " was " + relation + " " + object + "?"
                question_answer_pair["answer"] = subject


        elif subject_doc[0].tag_ == "JJ" and subject_doc[-1].tag_ == "IN" and all(token.tag_ not in ["NN", "NNP", "NNPS", "NNS"] for token in subject_doc[0:]):
            if not query_subject:
                question_answer_pair["question"] = interrogative + " is " + subject + " "+ relation + "?"
                question_answer_pair["answer"] = object
            else:
                if subject_topic == "human":
                    interrogative = "Who"
                else:
                    interrogative = "Which " + subject_topic

                question_answer_pair["question"] = interrogative + " is " + relation + " " + object + "?"
                question_answer_pair["answer"] = subject
                    
        elif subject_doc[0].tag_ == "VBD" and subject_doc[-1].tag_ not in ["NN", "NNP", "NNPS", "NNS"]:
            if not query_subject:
                question_answer_pair["question"] = interrogative + " did " + subject + " " 
                
                for token in subject_doc:
                    if token.tag_ == "VBD":
                        question_answer_pair["question"] += token.lemma_ + " "
                    else:
                        question_answer_pair["question"] += token.text + " "
                question_answer_pair["question"] = question_answer_pair["question"][:-1] + "?"
                question_answer_pair["answer"] = object
            else:
                if subject_topic == "human":
                    interrogative = "Who"
                else:
                    interrogative = "Which " + subject_topic

                question_answer_pair["question"] = interrogative + " " + relation + " " + object + "?"
                question_answer_pair["answer"] = subject
                
        elif (subject_doc[0].tag_ == "VB" or subject_doc[0].tag_ == "VBZ") and subject_doc[-1].tag_ not in ["NN", "NNP", "NNPS", "NNS"]:
            if not query_subject:
                question_answer_pair["question"] = interrogative + " does " + subject + " "

                for token in subject_doc:
                    if token.tag_ == "VBZ":
                        question_answer_pair["question"] += token.lemma_ + " "
                    else:
                        question_answer_pair["question"] += token.text + " "
                question_answer_pair["question"] = question_answer_pair["question"][:-1] + "?"
                question_answer_pair["answer"] = object
            else:
                if subject_topic == "human":
                    interrogative = "Who"
                else:
                    interrogative = "Which " + subject_topic

                question_answer_pair["question"] = interrogative + " " + relation + " " + object + "?"
                question_answer_pair["answer"] = subject
        
        elif subject_doc[0].tag_ == "VBZ" and subject_doc[-1].tag_ == "NN":
            if not query_subject:
                question_answer_pair["question"] = f"{interrogative} does {subject} {relation} of?"
                question_answer_pair["answer"] = object
            else:
                if subject_topic == "human":
                    interrogative = "Who"
                else:
                    interrogative = "Which " + subject_topic
                question_answer_pair["question"] = f"{interrogative} does {relation} of {object}?"
                question_answer_pair["answer"] = subject
            
        elif (subject_doc[-1].tag_ == "NN" or subject_doc[-1].tag_ == "NNP") and subject_doc[0].tag_ not in ["VB", "VBZ", "VBD"]: 
            if not query_subject:
                question_answer_pair["question"] = interrogative + " is the " + relation + " of " + subject + "?"
                question_answer_pair["answer"] = object

            else:
                if subject_topic == "human":
                    interrogative = "Who"
                    question_answer_pair["question"] = interrogative + "se " + relation + " is " + object + "?"
                else:
                    interrogative = "Which " + subject_topic
                    question_answer_pair["question"] = interrogative + "'s " + relation + " is " + object + "?"
                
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
