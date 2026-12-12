"""Validated configuration, independent of optional models and API credentials."""

from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class PipelineConfig:
    out_file_name: str
    topics_path: str = ""
    graph_dir: str = "graph"
    text_dir: str = "text"
    neo4j_url: str | None = None
    neo4j_username: str | None = None
    neo4j_password: str | None = None
    show_graph: bool = False
    embedding_training: bool = True
    text_path: str = ""
    topic_map_path: str = ""
    embedding_model_path: str = ""
    embedding_map_path: str = ""
    question_generate_flag: bool = True
    res_dir: str = "result"
    question_dir: str = "question"
    question_type: str = "wh"
    number_of_questions_per_loop: int = 1000
    limit_nodes: int = 20000
    check_grammar_flag: bool = False
    diversify_method: str | None = None
    model: str = "gpt-4o"
    provider: str = "openai"
    temperature: float = 0.0
    top_k: int = 10
    number_of_loops: int = 5
    batch_size: int | None = None
    explore_constant: float = 0.2
    low_accuracy_constant: float = 0.4
    report_path: str = "report.json"
    seed: int = 42
    mode: str = "single-hop"
    hops: int = 2
    graph_path: str = ""

    def validate(self):
        if self.mode not in {"single-hop", "multi-hop"}:
            raise ValueError("mode must be single-hop or multi-hop")
        if self.question_type not in {"wh", "yes_no", "MC"}:
            raise ValueError("question_type must be wh, yes_no or MC")
        if self.mode == "multi-hop" and self.question_type == "wh":
            raise ValueError("multi-hop supports yes_no and MC questions")
        for name in ("number_of_questions_per_loop", "limit_nodes", "top_k", "hops"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.number_of_loops < 0:
            raise ValueError("number_of_loops must be nonnegative")
        if self.batch_size is not None and self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        for name in ("explore_constant", "low_accuracy_constant"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if not self.out_file_name or Path(self.out_file_name).name != self.out_file_name:
            raise ValueError("out_file_name must be a plain filename")
        if self.embedding_training:
            paths = (self.topics_path,)
        else:
            paths = (
                self.text_path,
                self.topic_map_path,
                self.embedding_model_path,
                self.embedding_map_path,
            )
        for path in paths:
            if not path or not Path(path).is_file():
                raise ValueError(f"Required input file not found: {path!r}")
        if self.graph_path and not Path(self.graph_path).is_file():
            raise ValueError(f"Graph not found: {self.graph_path}")
        if self.show_graph and not all((self.neo4j_url, self.neo4j_username, self.neo4j_password)):
            raise ValueError("Neo4j credentials are required for show_graph")
        return self

    def public_dict(self):
        result = asdict(self)
        result["neo4j_password"] = "***" if self.neo4j_password else None
        return result
