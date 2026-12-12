"""HalluHunter: adaptive knowledge-graph probing of language models."""

from .config import PipelineConfig

__version__ = "0.2.0"
__all__ = ["PipelineConfig", "HalluHunter", "HalluHunterMH"]


def __getattr__(name):
    if name in {"HalluHunter", "HalluHunterMH"}:
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(name)
