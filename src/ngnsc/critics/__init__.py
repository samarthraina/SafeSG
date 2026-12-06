"""Critic adapters. Qwen/Qwen3.5-27B is the week-1 primary graph extractor."""

from .base import CriticAdapter, CriticError, ExtractionPass, ExtractionResult, PassResult
from .prompts import PROMPT_SET_VERSION, get_prompt_set


def build_critic(kind: str, **kwargs) -> CriticAdapter:
    if kind in ("qwen35_27b", "qwen3.5-27b"):
        from .qwen35_27b import Qwen35Critic
        return Qwen35Critic(**kwargs)
    if kind == "mock":
        from .mock import MockCritic
        return MockCritic(**kwargs)
    raise ValueError(
        f"unknown critic {kind!r}. Week-1 primary is 'qwen35_27b'; "
        "'mock' is CPU-safe test infrastructure only."
    )


__all__ = [
    "CriticAdapter", "CriticError", "ExtractionPass", "ExtractionResult",
    "PassResult", "PROMPT_SET_VERSION", "get_prompt_set", "build_critic",
]
