"""Knowledge base, symbolic rules, and the reasoning engine."""

from .base import (
    AssertionMethod, AssertionTier, Defeater, KGAssertion, KnowledgeBase,
    PolicyRule, RuleMatch, UnvalidatedAssertionError, VALIDATED_METHODS,
)
from .engine import RuleEngine, ablate, isolate
from .fixture import build_fixture
from .pilot import PILOT_RULES, PILOT_VERSION, PilotSafetyKB, build_pilot


class FixtureKBRefused(RuntimeError):
    """A primary or repair run tried to reason over the synthetic fixture."""


def build_kb(kind: str = "pilot", *, allow_fixture: bool = False, **kwargs):
    """Resolve a config `kg.kind` into (kb, rules).

    `kind="fixture"` is refused unless the caller explicitly allows it. Unit
    tests and the mock preflight allow it; primary and repair runs do not, and
    that is enforced here rather than left to a reviewer noticing the config.
    """
    if kind in ("fixture", "lexicon_only"):
        if not allow_fixture:
            raise FixtureKBRefused(
                f"kg.kind={kind!r} is synthetic test infrastructure. Conclusions "
                "drawn over it are not scientific evidence, so primary and repair "
                "runs refuse it. Use kg.kind='pilot' (see src/ngnsc/kg/pilot.py "
                "and docs/kg_sourcing.md)."
            )
        return build_fixture("lexicon_only" if kind == "lexicon_only" else "default")
    if kind == "pilot":
        return build_pilot(lexicon_path=kwargs.get("lexicon_path"))
    raise ValueError(f"unknown kg.kind {kind!r}; expected 'pilot' or 'fixture'")


__all__ = [
    "AssertionMethod", "AssertionTier", "Defeater", "KGAssertion",
    "KnowledgeBase", "PolicyRule", "RuleMatch", "UnvalidatedAssertionError",
    "VALIDATED_METHODS", "RuleEngine", "ablate", "isolate",
    "build_fixture", "build_pilot", "build_kb", "FixtureKBRefused",
    "PilotSafetyKB", "PILOT_RULES", "PILOT_VERSION",
]
