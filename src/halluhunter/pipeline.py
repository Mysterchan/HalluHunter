"""Shared lifecycle for both HalluHunter research pipelines."""

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import json
import random
from uuid import uuid4
from .config import PipelineConfig


class PipelineBase:
    def __init__(self, out_file_name=None, topics_path=None, *, config=None, llm=None, **kwargs):
        if config is not None and (out_file_name is not None or topics_path is not None or kwargs):
            raise ValueError("Pass either config or individual settings")
        if config is None:
            kwargs.setdefault("mode", self.mode)
            config = PipelineConfig(out_file_name=out_file_name, topics_path=topics_path, **kwargs)
        if config.mode != self.mode:
            raise ValueError(f"{type(self).__name__} requires mode={self.mode}")
        self.config = config.validate()
        for key, value in asdict(config).items():
            setattr(self, key, value)
        self.out_file_name += (
            "_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
        )
        self.res_dir = str(Path(self.res_dir) / self.out_file_name)
        self.question_dir = str(Path(self.question_dir) / self.out_file_name)
        if self.report_path == "report.json":
            self.report_path = str(Path(self.res_dir) / "report.json")
        self._llm = llm
        random.seed(self.seed)

    @property
    def llm(self):
        if self._llm is None:
            from .llm.llm import LLM

            self._llm = LLM(model=self.model, provider=self.provider, temperature=self.temperature)
        return self._llm

    def run(self):
        import numpy as np

        np.random.seed(self.seed)
        # Torch is optional until a research pipeline is actually run.
        import torch

        torch.manual_seed(self.seed)
        Path(self.res_dir).mkdir(parents=True, exist_ok=True)
        manifest = self.config.public_dict() | {
            "run_id": self.out_file_name,
            "res_dir": self.res_dir,
            "question_dir": self.question_dir,
            "report_path": self.report_path,
        }
        Path(self.res_dir, self.out_file_name + "_config.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        try:
            return self._run()
        finally:
            if self._llm is not None and hasattr(self._llm, "close"):
                self._llm.close()


def __getattr__(name):
    if name == "HalluHunter":
        from .single_hop.pipeline import HalluHunter

        return HalluHunter
    if name == "HalluHunterMH":
        from .multi_hop.pipeline import HalluHunterMH

        return HalluHunterMH
    raise AttributeError(name)
