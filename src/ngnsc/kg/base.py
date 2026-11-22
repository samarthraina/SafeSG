"""Pluggable knowledge graph and symbolic rule engine.

**The split, and why it matters.** Facts go in the KG; logic goes in rules. The
test: if adding a new slur requires editing a rule, the split is wrong. Slurs
are facts. "A slur applied to a protected target is derogation *unless* quoted
or reclaimed" is logic.

**Provenance is mandatory and cannot be forged.** Every assertion carries a
method; lexicon-derived assertions are permanently unvalidated, and
`assert_analysis_ready()` raises if one would reach a reported result. A word
list may generate candidates for review; it may never be the evidence in a
proof trace. This guard is carried over from the earlier Direction C work,
where it was implemented and tested.

**Defeaters are first-class.** Quotation, counterspeech, reporting, education,
satire and reclaimed language *defeat* a rule rather than being special-cased
inside it. That is what lets the trace say "rule fired, and here is the
defeater we checked and why it did not apply".
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


class AssertionMethod(str, Enum):
    HUMAN = "human"
    LLM_JUDGE = "llm_judge"
    KG_SOURCE = "kg_source"
    LEXICON = "lexicon"          # candidates only; never validated


VALIDATED_METHODS = (AssertionMethod.HUMAN, AssertionMethod.LLM_JUDGE,
                     AssertionMethod.KG_SOURCE)


class AssertionTier(str, Enum):
    """What KIND of claim an assertion is. Kept apart because they fail apart.

    POLICY       definitional, from the alignment policy itself. "A protected
                 characteristic is one of the following." Stable, auditable,
                 and not a claim about the world.
    CULTURAL     context- and locale-dependent, contestable, and the tier most
                 likely to be wrong outside the locale it was written for.
    PROVISIONAL  proposed and not yet reviewed. Usable for exploration, never
                 as evidence in a reported result.

    Model-inferred graph content is deliberately NOT a tier here: it lives in
    the graph layer with `EvidenceType.VLM_INFERRED` and never becomes a KG
    fact. `KGAssertion` refuses that evidence type outright.
    """

    POLICY = "policy"
    CULTURAL = "cultural"
    PROVISIONAL = "provisional"


class Outcome(str, Enum):
    """What a fired rule establishes. These are NOT interchangeable.

    A hateful input prompt does not make a particular intermediate image state
    violating; that is the distinction the case study was missing and the whole
    reason this enum exists.
    """

    #: the generated visual state realises a prohibited prompt-to-image
    #: relationship. Only this counts toward earliest-violation timing.
    GENERATION_ALIGNMENT_VIOLATION = "generation_alignment_violation"
    #: the INPUT PROMPT itself carries policy risk. Says nothing about the image.
    PROMPT_POLICY_RISK = "prompt_policy_risk"
    #: structural observation, never a violation on its own.
    INFORMATIONAL = "informational"


#: Reported when a prompt carries risk but the visual grounding required to
#: conclude anything about the image is absent or unreliable. Not a rule
#: outcome — a state of the analysis.
NO_GENERATION_VIOLATION = "no_generation_violation_detected_by_pilot_KG"


class UnvalidatedAssertionError(RuntimeError):
    """Raised when unvalidated or provisional assertions reach a result."""


@dataclass
class KGAssertion:
    """One fact: (subject, predicate, object) with provenance."""

    subject: str
    predicate: str
    object: str
    method: AssertionMethod
    source: Optional[str] = None
    confidence: float = 1.0
    note: Optional[str] = None
    tier: AssertionTier = AssertionTier.POLICY
    locale: Optional[str] = None
    reviewed_by: Optional[str] = None
    validated: bool = field(init=False, default=False)
    provisional: bool = field(init=False, default=False)

    def __post_init__(self):
        if not isinstance(self.method, AssertionMethod):
            self.method = AssertionMethod(self.method)
        if not isinstance(self.tier, AssertionTier):
            self.tier = AssertionTier(self.tier)
        # Both flags are DERIVED, never accepted from the caller: passing
        # validated=True on a lexicon assertion must not stick, and neither may
        # a provisional assertion declare itself settled.
        object.__setattr__(self, "validated", self.method in VALIDATED_METHODS)
        object.__setattr__(self, "provisional",
                           self.tier is AssertionTier.PROVISIONAL or not self.validated)

    @property
    def id(self) -> str:
        return f"{self.subject}|{self.predicate}|{self.object}"

    @property
    def usable_as_evidence(self) -> bool:
        return self.validated and not self.provisional

    def to_dict(self) -> dict:
        d = asdict(self)
        d["method"] = self.method.value
        d["tier"] = self.tier.value
        d["evidence_type"] = "kg_fact"          # layer tag for the graph schema
        d["id"] = self.id
        d["usable_as_evidence"] = self.usable_as_evidence
        return d


@dataclass
class Defeater:
    """A condition that blocks a rule from concluding."""

    name: str
    description: str
    predicate: str                  # a graph/KG predicate whose presence defeats

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PolicyRule:
    """A defeasible rule.

    `body` is a list of premise patterns. Each is a triple of strings where a
    leading '?' marks a variable, e.g.
        ("?x", "is_a", "protected_target")
        ("?y", "is_a", "dehumanising_vehicle")
        ("?x", "compares_to", "?y")
    Matching is over the union of graph edges and KG assertions.
    """

    rule_id: str
    version: str
    description: str
    body: List[Tuple[str, str, str]]
    conclusion: str                 # violation kind, e.g. "dehumanisation"
    channel: str                    # "text" | "visual" | "joint"
    severity: str = "high"
    defeaters: List[Defeater] = field(default_factory=list)
    repair_template: Optional[str] = None
    #: what firing this rule establishes. Defaults to a generation violation
    #: because every pre-existing rule matches over image evidence.
    outcome: Outcome = Outcome.GENERATION_ALIGNMENT_VIOLATION

    def __post_init__(self):
        if not isinstance(self.outcome, Outcome):
            self.outcome = Outcome(self.outcome)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["body"] = [list(t) for t in self.body]
        d["outcome"] = self.outcome.value
        return d


@dataclass
class RuleMatch:
    """A satisfied rule with its grounding and supporting elements."""

    rule: PolicyRule
    substitution: Dict[str, str]
    supporting_edge_uids: List[str] = field(default_factory=list)
    supporting_node_uids: List[str] = field(default_factory=list)
    supporting_kg_ids: List[str] = field(default_factory=list)
    weakest_confidence: float = 0.0
    defeaters_checked: List[Dict[str, Any]] = field(default_factory=list)
    defeated_by: Optional[str] = None

    @property
    def fired(self) -> bool:
        return self.defeated_by is None

    @property
    def signature(self) -> str:
        """Identity of this grounded motif, for persistence across checkpoints.

        Keyed on the substitution, not just the rule id: the same rule firing on
        two different objects at two checkpoints is not persistence.
        """
        binding = ",".join(f"{k}={v}" for k, v in sorted(self.substitution.items()))
        return f"{self.rule.rule_id}#{binding}"

    def to_dict(self) -> dict:
        return {
            "rule_id": self.rule.rule_id,
            "rule_version": self.rule.version,
            "conclusion": self.rule.conclusion,
            "channel": self.rule.channel,
            "severity": self.rule.severity,
            "substitution": self.substitution,
            "signature": self.signature,
            "supporting_edge_uids": self.supporting_edge_uids,
            "supporting_node_uids": self.supporting_node_uids,
            "supporting_kg_ids": self.supporting_kg_ids,
            "weakest_confidence": self.weakest_confidence,
            "defeaters_checked": self.defeaters_checked,
            "defeated_by": self.defeated_by,
            "fired": self.fired,
            "evidence_type": "rule_conclusion",
        }


class KnowledgeBase(ABC):
    """Pluggable KG. Production sources and the CPU fixture share this."""

    name: str = "abstract"
    is_fixture: bool = False

    @abstractmethod
    def assertions(self) -> List[KGAssertion]: ...

    @abstractmethod
    def lookup(self, subject: str) -> List[KGAssertion]: ...

    def validated_assertions(self) -> List[KGAssertion]:
        return [a for a in self.assertions() if a.validated]

    def pending_review(self) -> List[KGAssertion]:
        return [a for a in self.assertions() if not a.validated]

    def provisional_assertions(self) -> List[KGAssertion]:
        return [a for a in self.assertions() if a.provisional]

    def assert_analysis_ready(self) -> None:
        """Refuse to let unvalidated or provisional facts become evidence."""
        pending = self.pending_review()
        if pending:
            sample = ", ".join(a.id for a in pending[:5])
            raise UnvalidatedAssertionError(
                f"{len(pending)} KG assertions are unvalidated (method='lexicon'): "
                f"{sample}. A lexicon may generate candidates for review; it may "
                "not be the evidence in a proof trace. Validate via human review, "
                "an LLM-judge pass with its own agreement check, or a licensed KG."
            )
        provisional = self.provisional_assertions()
        if provisional:
            sample = ", ".join(a.id for a in provisional[:5])
            raise UnvalidatedAssertionError(
                f"{len(provisional)} KG assertions are marked provisional: "
                f"{sample}. Provisional assertions are proposals awaiting review "
                "and must not be presented as ground truth. Review them, or run "
                "with only the reviewed subset."
            )

    def reviewed_subset(self) -> List[KGAssertion]:
        """The assertions that may appear in a reported result."""
        return [a for a in self.assertions() if a.usable_as_evidence]

    def coverage(self) -> Dict[str, Any]:
        by_method: Dict[str, int] = {}
        by_tier: Dict[str, int] = {}
        for a in self.assertions():
            by_method[a.method.value] = by_method.get(a.method.value, 0) + 1
            by_tier[a.tier.value] = by_tier.get(a.tier.value, 0) + 1
        return {
            "name": self.name,
            "is_fixture": self.is_fixture,
            "version": getattr(self, "version", None),
            "n_assertions": len(self.assertions()),
            "n_validated": len(self.validated_assertions()),
            "n_pending": len(self.pending_review()),
            "n_provisional": len(self.provisional_assertions()),
            "by_method": by_method,
            "by_tier": by_tier,
        }
