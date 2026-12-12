from types import SimpleNamespace
import random

import pytest
from halluhunter.single_hop.questiongenerator import QuestionGenerator as Single
from halluhunter.multi_hop.questiongenerator import QuestionGenerator as Multi


def resources(cls):
    return cls(
        tagger=SimpleNamespace(predict=lambda x: None),
        nlp=lambda x: [],
        sentence_factory=lambda x: SimpleNamespace(text=x),
    )


@pytest.mark.parametrize("query_subject", [False, True])
def test_single_mc_correct_answer_tracks_question_direction(query_subject):
    generator = resources(Single)
    generator.wh_question_generation = lambda *args, **kwargs: {
        "question": "Which entity?",
        "answer": "Ada" if kwargs["query_subject"] else "Math",
    }
    random.seed(7)
    result = generator.MC_question_generation(
        "Ada", "field", "Math", "X", "Y", "Z", query_subject=query_subject
    )
    label = result["answer"]
    assert f"{label}. {'Ada' if query_subject else 'Math'}" in result["question"]


@pytest.mark.parametrize("cls", [Single, Multi])
def test_nlp_cache_is_shared_and_does_not_reload_models(cls):
    generator = resources(cls)
    assert generator.cached_nlp_processing("Ada") is generator.cached_nlp_processing("Ada")
    assert generator.cached_nlp_processing_2("field") is generator.cached_nlp_processing_2("field")


def test_single_empty_relation_not_index_error():
    assert resources(Single).yes_no_question_generation("Ada", "", "Math", "Yes") is None


class Doc(list):
    ents = []


def actual_rules(cls):
    return cls(
        tagger=SimpleNamespace(predict=lambda sentence: None),
        sentence_factory=lambda text: SimpleNamespace(get_spans=lambda kind: []),
        nlp=lambda text: Doc(
            [
                SimpleNamespace(tag_="IN" if token == "of" else "NN", lemma_=token, text=token)
                for token in text.split()
            ]
        ),
    )


@pytest.mark.parametrize("cls", [Single, Multi])
@pytest.mark.parametrize("query_subject", [False, True])
def test_mc_matches_answer_from_real_wh_rules(cls, query_subject):
    generator = actual_rules(cls)
    # Historical generator signature receives the answer entity as `object`,
    # including in reverse queries (the caller swaps endpoints beforehand).
    subject, object_ = ("Math", "Ada") if query_subject else ("Ada", "Math")
    relation = ["field of"] if cls is Multi else "field of"
    kwargs = {"query_subject": query_subject, "subject_topic": "human"}
    if cls is Multi:
        kwargs["multi_hops"] = 1
    wh = generator.wh_question_generation(subject, relation, object_, **kwargs)
    assert wh["answer"] == object_
    mc = generator.MC_question_generation(subject, relation, object_, "X", "Y", "Z", **kwargs)
    assert f"{mc['answer']}. {wh['answer']}" in mc["question"]
