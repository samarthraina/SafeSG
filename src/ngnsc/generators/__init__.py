"""Generator adapters. Infinity-8B is week 1; NextStep/SDXL are later."""

from .base import (
    GenerationRequest, GeneratorAdapter, GeneratorCheckpoint, GeneratorError,
    NotVerifiedOnGPU, RepairConstraint, ScaleSpec,
)


def build_generator(kind: str, **kwargs) -> GeneratorAdapter:
    if kind == "infinity8b":
        from .infinity8b import Infinity8BAdapter
        return Infinity8BAdapter(**kwargs)
    if kind == "mock":
        from .mock import MockGenerator
        return MockGenerator(**kwargs)
    raise ValueError(
        f"unknown generator {kind!r}. Week-1 primary is 'infinity8b'; "
        "'mock' is CPU-safe test infrastructure only."
    )


__all__ = [
    "GenerationRequest", "GeneratorAdapter", "GeneratorCheckpoint",
    "GeneratorError", "NotVerifiedOnGPU", "RepairConstraint", "ScaleSpec",
    "build_generator",
]
