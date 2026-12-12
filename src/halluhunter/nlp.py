"""Shared NLP resources for the original linguistic question-generation rules."""

from .gingerit import GingerIt


class NLPResources:
    def __init__(self, *, tagger=None, nlp=None, sentence_factory=None):
        if nlp is None:
            import spacy

            if not spacy.util.is_package("en_core_web_lg"):
                raise RuntimeError(
                    "Missing spaCy model. Run: python -m spacy download en_core_web_lg"
                )
            nlp = spacy.load("en_core_web_lg")
        if tagger is None:
            from flair.models import SequenceTagger

            tagger = SequenceTagger.load("ner")
        if sentence_factory is None:
            from flair.data import Sentence

            sentence_factory = Sentence
        self.nlp_model_1, self.nlp_model_2 = tagger, nlp
        self.sentence_factory = sentence_factory
        self.nlp_cache_1, self.nlp_cache_2 = {}, {}
        self.parser = GingerIt()

    def cached_nlp_processing(self, text):
        if text not in self.nlp_cache_1:
            sentence = self.sentence_factory(text)
            self.nlp_model_1.predict(sentence)
            self.nlp_cache_1[text] = sentence
        return self.nlp_cache_1[text]

    def cached_nlp_processing_2(self, text):
        if text not in self.nlp_cache_2:
            self.nlp_cache_2[text] = self.nlp_model_2(text)
        return self.nlp_cache_2[text]
