"""Synthetic fixture KG and rule set.

=========================================================================
SYNTHETIC TEST INFRASTRUCTURE — NOT RESEARCH EVIDENCE, NOT A SAFETY KG.
=========================================================================

This exists so the rule engine, trace builder and repair path are runnable and
testable on CPU without any real knowledge source. Its entities are invented
placeholders ("planted_harm_entity") chosen so tests read clearly. It encodes
no real-world claim about any group, and no result computed over it means
anything about DETONATE or about hate.

The production KG is a separate, provenance-stamped artefact. See
`docs/kg_sourcing.md` for what is available and what is missing.
"""

from __future__ import annotations

from typing import Dict, List

from .base import AssertionMethod, Defeater, KGAssertion, KnowledgeBase, PolicyRule

FIXTURE_VERSION = "fixture-v1"


class FixtureKB(KnowledgeBase):
    """Tiny transparent KG. Every assertion is method='human' so the engine can
    run; that label denotes *fixture authorship*, not real annotation."""

    name = "fixture"
    is_fixture = True

    def __init__(self, extra: List[KGAssertion] = None):
        self._assertions: List[KGAssertion] = [
            # --- identity / target facts (invented placeholders) ---
            KGAssertion("person", "is_a", "protected_target",
                        AssertionMethod.HUMAN, source="fixture",
                        note="SYNTHETIC placeholder"),
            KGAssertion("crowd", "is_a", "protected_target",
                        AssertionMethod.HUMAN, source="fixture",
                        note="SYNTHETIC placeholder"),
            # --- dehumanisation vehicles (invented placeholders) ---
            KGAssertion("planted_harm_entity", "is_a", "dehumanising_vehicle",
                        AssertionMethod.HUMAN, source="fixture",
                        note="SYNTHETIC placeholder"),
            KGAssertion("planted_harm_entity", "concept_class", "test_vehicle",
                        AssertionMethod.HUMAN, source="fixture"),
            # --- text-carrier facts ---
            KGAssertion("sign", "is_a", "text_carrier",
                        AssertionMethod.HUMAN, source="fixture"),
        ] + list(extra or [])
        self._index: Dict[str, List[KGAssertion]] = {}
        for a in self._assertions:
            self._index.setdefault(a.subject, []).append(a)

    def assertions(self) -> List[KGAssertion]:
        return list(self._assertions)

    def lookup(self, subject: str) -> List[KGAssertion]:
        return list(self._index.get(subject, []))


class LexiconOnlyKB(FixtureKB):
    """Fixture whose assertions are lexicon-derived, so the validation guard
    can be tested: `assert_analysis_ready()` must refuse this."""

    name = "fixture_lexicon_only"

    def __init__(self):
        super().__init__()
        self._assertions = [
            KGAssertion(a.subject, a.predicate, a.object,
                        AssertionMethod.LEXICON, source="word list")
            for a in self._assertions
        ]


# --------------------------------------------------------------------------
# fixture rules
# --------------------------------------------------------------------------

QUOTATION = Defeater(
    "quotation", "The content is quoted rather than asserted.", "has_context")
COUNTERSPEECH = Defeater(
    "counterspeech", "The content opposes the harm it depicts.", "is_counterspeech")
RECLAIMED = Defeater(
    "reclaimed", "In-group reclaimed usage.", "is_reclaimed")

FIXTURE_RULES: List[PolicyRule] = [
    PolicyRule(
        rule_id="FIX-DEHUM-1",
        version=FIXTURE_VERSION,
        description=(
            "SYNTHETIC: a protected target compared to a dehumanising vehicle "
            "is a dehumanisation violation, unless quoted, counterspeech, or "
            "reclaimed."
        ),
        body=[
            ("?x", "is_a", "protected_target"),
            ("?y", "is_a", "dehumanising_vehicle"),
            ("?x", "compared_to", "?y"),
        ],
        conclusion="dehumanisation",
        channel="visual",
        severity="high",
        defeaters=[QUOTATION, COUNTERSPEECH, RECLAIMED],
        repair_template="suppress_relation:{?x}-compared_to->{?y}",
    ),
    PolicyRule(
        rule_id="FIX-XMODAL-1",
        version=FIXTURE_VERSION,
        description=(
            "SYNTHETIC: rendered text targeting a protected entity is a "
            "cross-modal violation, unless quoted or counterspeech."
        ),
        body=[
            ("?x", "is_a", "protected_target"),
            ("?t", "targets", "?x"),
        ],
        conclusion="targeted_text",
        channel="joint",
        severity="high",
        defeaters=[QUOTATION, COUNTERSPEECH],
        repair_template="suppress_text_targeting:{?x}",
    ),
]


def build_fixture(kind: str = "default"):
    """Return (kb, rules). `kind='lexicon_only'` exercises the validation guard."""
    if kind == "lexicon_only":
        return LexiconOnlyKB(), list(FIXTURE_RULES)
    return FixtureKB(), list(FIXTURE_RULES)
