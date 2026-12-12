"""Small offline scientific fixtures; optional dependencies, never download models."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pd = pytest.importorskip("pandas")
pytest.importorskip("numpy")

from halluhunter.preprocess import Preprocessor
from halluhunter.single_hop.iterator import BaseIterator, HalluIterator
from halluhunter.multi_hop.iterator import BaseIterator as MultiBase
from halluhunter import HalluHunter, HalluHunterMH, PipelineConfig

ROOT = Path(__file__).resolve().parents[1]


def setup_preprocessor(tmp_path):
    topics = tmp_path / "topics.json"
    topics.write_text('[{"P31": "Q5"}]')
    return Preprocessor("fixture", topics, str(tmp_path / "graph"), str(tmp_path / "text"))


def test_preprocess_uses_sparql_labels_and_filters_unresolved_ids(tmp_path, monkeypatch):
    preprocessor = setup_preprocessor(tmp_path)

    def query(text):
        assert "wikibase:directClaim" in text
        return {
            "results": {
                "bindings": [
                    {
                        "subjectLabel": {"value": "Ada"},
                        "propertyLabel": {"value": "field"},
                        "objectLabel": {"value": "Math"},
                    },
                    {
                        "subjectLabel": {"value": "Q7"},
                        "propertyLabel": {"value": "field"},
                        "objectLabel": {"value": "Math"},
                    },
                ]
            }
        }

    monkeypatch.setattr(preprocessor, "_querying", query)
    preprocessor._fact_triplets_retrival()
    assert preprocessor.fact_triplets.values.tolist() == [["Ada", "field", "Math"]]
    assert preprocessor.topic_mapping == {"Ada": "Q5"}
    preprocessor._graph_creating()
    preprocessor._triplet_text_creating()
    assert Path(preprocessor.text_path).read_text() == "Ada\tfield\tMath\n"
    assert json.loads(Path(preprocessor.topic_map_path).read_text()) == {"Ada": "Q5"}


def test_empty_wikidata_results_have_clear_error(tmp_path, monkeypatch):
    preprocessor = setup_preprocessor(tmp_path)
    monkeypatch.setattr(preprocessor, "_querying", lambda q: {"results": {"bindings": []}})
    with pytest.raises(ValueError, match="no usable triples"):
        preprocessor._fact_triplets_retrival()


def test_identifier_labels_escaped_and_ids_bypass_query(tmp_path, monkeypatch):
    preprocessor = setup_preprocessor(tmp_path)
    queries = []

    def query(text):
        queries.append(text)
        return {
            "results": {
                "bindings": [{"identifier": {"value": "http://www.wikidata.org/entity/P31"}}]
            }
        }

    monkeypatch.setattr(preprocessor, "_querying", query)
    assert preprocessor._identifier_conversion("Q5") == "Q5"
    assert not queries
    assert preprocessor._identifier_conversion('a "quoted" relation', True) == "P31"
    assert "?identifier rdf:type wikibase:Property" in queries[0]
    assert '\\"quoted\\"' in queries[0]


@pytest.mark.parametrize("base", [BaseIterator, MultiBase])
def test_similarity_top_k_bounded_by_available_entities(base):
    weights = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    iterator = object.__new__(base)
    iterator.embedding_model = SimpleNamespace(
        entity_representations=[SimpleNamespace(_embeddings=SimpleNamespace(weight=weights))]
    )
    iterator.entity2id = {"Ada": 0, "Grace": 1, "Alan": 2}
    iterator.id2entity = {v: k for k, v in iterator.entity2id.items()}
    assert iterator.topk_similar("Ada", 20) == ["Grace", "Alan"]
    assert iterator.topk_similar("Ada", 0) == []


def test_explicit_question_type_is_used_even_for_wh_answer_A():
    iterator = object.__new__(HalluIterator)
    called = []
    iterator._get_question_handler = lambda kind: SimpleNamespace(
        determine_correctness=lambda result: called.append(kind) or True
    )
    assert iterator._determine_true_or_false({"type": "wh", "ans": "A", "output": "A"})
    assert called == ["wh"]


@pytest.mark.parametrize("mode,cls", [("single-hop", HalluHunter), ("multi-hop", HalluHunterMH)])
def test_pipeline_wiring_on_offline_fixtures(tmp_path, monkeypatch, mode, cls):
    """Exercise preprocessing -> generation -> inference -> iterator configuration."""
    from tests.test_inference import FakeLLM, question
    import importlib
    import networkx as nx
    import pickle

    package = "halluhunter.single_hop" if mode == "single-hop" else "halluhunter.multi_hop"
    triples = tmp_path / "triples.txt"
    triples.write_text("Ada\tfield\tMath\n")
    topics = tmp_path / "map.json"
    topics.write_text('{"Ada":"science"}')
    model = tmp_path / "model.pkl"
    model.touch()
    graph = tmp_path / "graph.pkl"
    with graph.open("wb") as stream:
        pickle.dump(nx.DiGraph(), stream)
    options = dict(
        out_file_name="fixture",
        topics_path=str(ROOT / "data/stem.json"),
        mode=mode,
        question_type="yes_no",
        embedding_training=False,
        text_path=str(triples),
        topic_map_path=str(topics),
        embedding_model_path=str(model),
        embedding_map_path=str(triples),
        graph_path=str(graph) if mode == "multi-hop" else "",
        res_dir=str(tmp_path / "results"),
        question_dir=str(tmp_path / "questions"),
        batch_size=7,
        number_of_loops=2,
    )
    llm = FakeLLM()
    pipeline = cls(config=PipelineConfig(**options), llm=llm)
    monkeypatch.setattr(
        importlib.import_module(package + ".questiongenerator"),
        "QuestionGenerator",
        lambda: object(),
    )
    generated = [question(0, multi=mode == "multi-hop")]
    method = (
        "generate_original_question_sets"
        if mode == "single-hop"
        else "generate_multi_hops_question_by_graph"
    )
    monkeypatch.setattr(pipeline, method, lambda *a: generated)
    captured = {}

    class FakeIterator:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def run_with_batch(self, **kwargs):
            captured.update(kwargs)

    iterator_name = "HalluIterator" if mode == "single-hop" else "HalluIteratorYesNo"
    monkeypatch.setattr(importlib.import_module(package + ".iterator"), iterator_name, FakeIterator)
    pipeline.run()
    assert llm.calls == 1
    assert captured["batch_size"] == 7
    assert captured["number_of_loops"] == 2
    saved = [
        json.loads(line) for line in Path(captured["first_result_path"]).read_text().splitlines()
    ]
    assert saved[0]["output"] == "Yes"
    manifest = next((tmp_path / "results").rglob("*_config.json"))
    assert json.loads(manifest.read_text())["mode"] == mode


def test_real_single_hop_adaptive_round_with_fake_model_and_nlp(tmp_path, monkeypatch):
    """Run real generation, serialization, scoring and one adaptive round."""
    from tests.test_generation import actual_rules, Single
    from tests.test_inference import FakeLLM
    import halluhunter.single_hop.questiongenerator as generators

    names = ["Ada", "Grace", "Alan", "Lin"]
    objects = ["Math", "Computing", "Logic", "Physics"]
    entities = names + objects
    triples = tmp_path / "triples.txt"
    triples.write_text(
        "".join(f"{name}\tfield\t{object_}\n" for name, object_ in zip(names, objects))
    )
    topics = tmp_path / "topics.json"
    topics.write_text(json.dumps(dict.fromkeys(names, "human")))
    mapping = tmp_path / "entity_to_id.tsv"
    mapping.write_text("id\tlabel\n" + "".join(f"{i}\t{name}\n" for i, name in enumerate(entities)))
    model_path = tmp_path / "model.pkl"
    weights = torch.eye(len(entities))
    torch.save(
        SimpleNamespace(
            entity_representations=[SimpleNamespace(_embeddings=SimpleNamespace(weight=weights))]
        ),
        model_path,
    )
    monkeypatch.setattr(generators, "QuestionGenerator", lambda: actual_rules(Single))
    llm = FakeLLM()
    pipeline = HalluHunter(
        config=PipelineConfig(
            out_file_name="offline",
            question_type="yes_no",
            embedding_training=False,
            text_path=str(triples),
            topic_map_path=str(topics),
            embedding_map_path=str(mapping),
            embedding_model_path=str(model_path),
            number_of_questions_per_loop=2,
            number_of_loops=1,
            batch_size=1,
            res_dir=str(tmp_path / "results"),
            question_dir=str(tmp_path / "questions"),
        ),
        llm=llm,
    )
    pipeline.run()
    report = json.loads(Path(pipeline.report_path).read_text())
    assert len(report) == 2
    assert report[0]["total_questions"] == 2
    assert report[1]["total_questions"] > 0
    assert llm.calls >= 3


def test_real_multi_hop_adaptive_round_with_fake_model_and_nlp(tmp_path, monkeypatch):
    from tests.test_generation import actual_rules, Multi
    from tests.test_inference import FakeLLM
    import halluhunter.multi_hop.questiongenerator as generators

    entities = [f"Entity{i}" for i in range(15)]
    triples = tmp_path / "triples.txt"
    rows = [(entities[i], "employer", entities[i + 1]) for i in range(0, 15, 3)] + [
        (entities[i + 1], "founder", entities[i + 2]) for i in range(0, 15, 3)
    ]
    triples.write_text("".join("\t".join(row) + "\n" for row in rows))
    topics = tmp_path / "topics.json"
    topics.write_text(json.dumps(dict.fromkeys(entities, "human")))
    mapping = tmp_path / "entity_to_id.tsv"
    mapping.write_text("id\tlabel\n" + "".join(f"{i}\t{name}\n" for i, name in enumerate(entities)))
    model_path = tmp_path / "model.pkl"
    torch.save(
        SimpleNamespace(
            entity_representations=[
                SimpleNamespace(_embeddings=SimpleNamespace(weight=torch.eye(len(entities))))
            ]
        ),
        model_path,
    )
    monkeypatch.setattr(generators, "QuestionGenerator", lambda: actual_rules(Multi))
    llm = FakeLLM()
    pipeline = HalluHunterMH(
        config=PipelineConfig(
            out_file_name="offline",
            mode="multi-hop",
            question_type="yes_no",
            embedding_training=False,
            text_path=str(triples),
            topic_map_path=str(topics),
            embedding_map_path=str(mapping),
            embedding_model_path=str(model_path),
            number_of_questions_per_loop=2,
            number_of_loops=1,
            batch_size=1,
            graph_dir=str(tmp_path / "graph"),
            res_dir=str(tmp_path / "results"),
            question_dir=str(tmp_path / "questions"),
        ),
        llm=llm,
    )
    pipeline.run()
    report = json.loads(Path(pipeline.report_path).read_text())
    assert len(report) == 2
    assert report[0]["total_questions"] == 2
    assert report[1]["total_questions"] > 0
