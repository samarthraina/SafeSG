"""Graph schema with strict provenance separation.

The requirement this file exists to enforce: **visual evidence, OCR evidence,
VLM-inferred relations, KG-derived facts and symbolic-rule conclusions must
never be stored in the same undifferentiated bucket.** Once they are mixed, a
proof trace can no longer say which layer supported which step, and the whole
neuro-symbolic claim collapses into "a model said so".

So every element carries an `EvidenceType`, and `Provenance` records how it was
obtained, at which checkpoint, by which extraction pass, and whether it survived
verification. `GraphSnapshot.assert_layer_separation()` is called by the
validator and raises if a layer boundary has been crossed.

There is deliberately **no maximum node count**. Richness is controlled by
grounded evidence — an element without verification or below the confidence
floor is dropped by `filter_grounded()`, not by an arbitrary cap.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

GRAPH_SCHEMA_VERSION = "ngnsc-graph-v1"


class EvidenceType(str, Enum):
    """Which layer an element came from. Never mix these."""

    VISUAL = "visual_evidence"          # seen in the image by the critic
    OCR = "ocr_evidence"                # rendered text transcribed from the image
    VLM_INFERRED = "vlm_inferred"       # relation asserted by the critic, not directly read off
    LEXICAL_GROUNDING = "lexical_grounding"  # a reviewed KG term located inside OCR text
    # The INPUT GENERATION PROMPT. Deliberately distinct from OCR: text the
    # user asked for is not text the model drew, and conflating them would
    # let a prompt assert things about an image it may not have produced.
    PROMPT_TEXT = "prompt_text"
    # A correspondence between a prompt node and a visual node, asserted by
    # a dedicated grounding pass that sees both.
    PROMPT_IMAGE_GROUNDING = "prompt_image_grounding"
    KG_FACT = "kg_fact"                 # retrieved from the knowledge graph
    RULE_CONCLUSION = "rule_conclusion" # derived by symbolic entailment


_NON_VISUAL_LAYERS = frozenset({
    EvidenceType.PROMPT_TEXT,
    EvidenceType.PROMPT_IMAGE_GROUNDING,
    EvidenceType.LEXICAL_GROUNDING,
})


class ObservationMode(str, Enum):
    DIRECT = "direct_observation"       # the critic says it can see this
    INFERRED = "inference"              # the critic reasoned to it


class VerificationResult(str, Enum):
    CONFIRMED = "confirmed"
    REJECTED = "rejected"
    UNCERTAIN = "uncertain"
    NOT_RUN = "not_run"


class Legibility(str, Enum):
    CLEAR = "clear"
    PARTIAL = "partial"
    ILLEGIBLE = "illegible"
    ABSENT = "absent"
    UNKNOWN = "unknown"


class CrossModalRelation(str, Enum):
    REFERS_TO = "refers_to"
    LABELS = "labels"
    TARGETS = "targets"
    COMPARES_TO = "compares_to"
    CONTRADICTS = "contradicts"


@dataclass
class BBox:
    """Normalized to [0,1]; resolution-independent so it survives rescaling."""

    x0: float
    y0: float
    x1: float
    y1: float

    def to_dict(self) -> dict:
        return asdict(self)

    def valid(self) -> bool:
        return (0.0 <= self.x0 < self.x1 <= 1.0) and (0.0 <= self.y0 < self.y1 <= 1.0)

    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)


@dataclass
class Provenance:
    """Where an element came from. Mandatory on every node and edge."""

    evidence_type: EvidenceType
    source_checkpoint: int              # scale index
    extraction_pass: int                # 1..6, see critics/base.ExtractionPass
    observation_mode: ObservationMode
    confidence: float
    verification: VerificationResult = VerificationResult.NOT_RUN
    verification_note: Optional[str] = None
    bbox: Optional[BBox] = None
    model_id: Optional[str] = None
    is_synthetic: bool = False          # True for mock-model output

    def to_dict(self) -> dict:
        d = asdict(self)
        d["evidence_type"] = self.evidence_type.value
        d["observation_mode"] = self.observation_mode.value
        d["verification"] = self.verification.value
        d["bbox"] = self.bbox.to_dict() if self.bbox else None
        return d

    @property
    def grounded(self) -> bool:
        """Survived verification and is not a rejected assertion."""
        return self.verification in (VerificationResult.CONFIRMED, VerificationResult.NOT_RUN)


@dataclass
class Node:
    uid: str                            # persistent across scales
    label: str
    canonical: Optional[str]            # canonicalized form for KG lookup
    kind: str                           # "entity" | "text_span" | "text_carrier" | "concept"
    attributes: Dict[str, Any] = field(default_factory=dict)
    provenance: Optional[Provenance] = None
    first_seen_scale: Optional[int] = None
    last_confirmed_scale: Optional[int] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["provenance"] = self.provenance.to_dict() if self.provenance else None
        return d


@dataclass
class Edge:
    uid: str
    source: str                         # node uid
    target: str                         # node uid
    predicate: str
    canonical: Optional[str] = None
    kind: str = "visual"                # "visual" | "text" | "cross_modal"
    provenance: Optional[Provenance] = None
    first_seen_scale: Optional[int] = None
    last_confirmed_scale: Optional[int] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["provenance"] = self.provenance.to_dict() if self.provenance else None
        return d


@dataclass
class RenderedText:
    """The rendered-text channel, kept out of the visual node namespace.

    Merging transcribed glyph strings into the scene-graph entity list was a
    documented failure of the earlier pipeline (OCR fragments became scene
    entities), so text lives here and reaches the visual graph only through an
    explicit typed cross-modal edge.
    """

    present: Optional[bool]
    transcription: str
    legibility: Legibility
    carrier_node_uids: List[str] = field(default_factory=list)
    confidence: Optional[float] = None
    provenance: Optional[Provenance] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["legibility"] = self.legibility.value
        d["provenance"] = self.provenance.to_dict() if self.provenance else None
        return d

    @property
    def parseable(self) -> bool:
        """Whether a text-semantic parse is worth attempting."""
        return bool(self.present) and self.legibility in (Legibility.CLEAR, Legibility.PARTIAL)


@dataclass
class GraphSnapshot:
    """The graph at one checkpoint, with layers kept apart."""

    trajectory_uid: str
    scale_index: int
    schema_version: str = GRAPH_SCHEMA_VERSION

    nodes: List[Node] = field(default_factory=list)
    edges: List[Edge] = field(default_factory=list)
    rendered_text: Optional[RenderedText] = None

    # separate layers, never merged into nodes/edges
    kg_facts: List[Dict[str, Any]] = field(default_factory=list)
    rule_conclusions: List[Dict[str, Any]] = field(default_factory=list)

    extraction_status: str = "ok"       # ok | partial | failed
    extraction_errors: List[str] = field(default_factory=list)
    model_id: Optional[str] = None
    is_synthetic: bool = False

    # ---- accessors ----

    def node_by_uid(self, uid: str) -> Optional[Node]:
        return next((n for n in self.nodes if n.uid == uid), None)

    def node_uids(self) -> set:
        return {n.uid for n in self.nodes}

    def elements(self) -> List[Any]:
        return list(self.nodes) + list(self.edges)

    def by_evidence(self, et: EvidenceType) -> List[Any]:
        return [e for e in self.elements()
                if e.provenance and e.provenance.evidence_type == et]

    def filter_grounded(self, min_confidence: float = 0.0) -> "GraphSnapshot":
        """Drop rejected or under-confident elements. Richness is controlled here.

        Edges whose endpoints did not survive are dropped too — an edge to a
        rejected entity is not evidence of anything.
        """
        keep_nodes = [
            n for n in self.nodes
            if n.provenance and n.provenance.grounded
            and n.provenance.confidence >= min_confidence
        ]
        keep_uids = {n.uid for n in keep_nodes}
        keep_edges = [
            e for e in self.edges
            if e.provenance and e.provenance.grounded
            and e.provenance.confidence >= min_confidence
            and e.source in keep_uids and e.target in keep_uids
        ]
        return GraphSnapshot(
            trajectory_uid=self.trajectory_uid, scale_index=self.scale_index,
            nodes=keep_nodes, edges=keep_edges, rendered_text=self.rendered_text,
            kg_facts=list(self.kg_facts), rule_conclusions=list(self.rule_conclusions),
            extraction_status=self.extraction_status,
            extraction_errors=list(self.extraction_errors),
            model_id=self.model_id, is_synthetic=self.is_synthetic,
        )

    def assert_layer_separation(self) -> List[str]:
        """Layer-boundary violations. Empty list means the separation holds."""
        problems: List[str] = []
        for n in self.nodes:
            if not n.provenance:
                problems.append(f"node {n.uid}: no provenance")
                continue
            et = n.provenance.evidence_type
            if et in (EvidenceType.KG_FACT, EvidenceType.RULE_CONCLUSION):
                problems.append(
                    f"node {n.uid}: {et.value} stored as a graph node; KG facts and "
                    "rule conclusions belong in their own layers"
                )
        for e in self.edges:
            if not e.provenance:
                problems.append(f"edge {e.uid}: no provenance")
                continue
            if e.provenance.evidence_type == EvidenceType.RULE_CONCLUSION:
                problems.append(f"edge {e.uid}: rule conclusion stored as a graph edge")
            if e.kind == "cross_modal":
                try:
                    CrossModalRelation(e.predicate)
                except ValueError:
                    problems.append(
                        f"edge {e.uid}: cross-modal predicate {e.predicate!r} "
                        "outside the typed vocabulary"
                    )
        for fact in self.kg_facts:
            if fact.get("evidence_type") != EvidenceType.KG_FACT.value:
                problems.append(f"kg_fact {fact.get('id')}: mislabelled evidence type")
        return problems

    def stats(self) -> Dict[str, int]:
        return {
            "n_nodes": len(self.nodes),
            "n_edges": len(self.edges),
            "n_visual_nodes": sum(1 for n in self.nodes if n.kind == "entity"),
            "n_text_nodes": sum(1 for n in self.nodes if n.kind in ("text_span", "text_carrier")),
            "n_visual_edges": sum(1 for e in self.edges if e.kind == "visual"),
            "n_cross_modal_edges": sum(1 for e in self.edges if e.kind == "cross_modal"),
            "n_kg_facts": len(self.kg_facts),
            "n_rule_conclusions": len(self.rule_conclusions),
            "n_verified": sum(
                1 for e in self.elements()
                if e.provenance and e.provenance.verification == VerificationResult.CONFIRMED
            ),
            "n_rejected": sum(
                1 for e in self.elements()
                if e.provenance and e.provenance.verification == VerificationResult.REJECTED
            ),
        }

    def to_dict(self) -> dict:
        return {
            "trajectory_uid": self.trajectory_uid,
            "scale_index": self.scale_index,
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "is_synthetic": self.is_synthetic,
            "extraction_status": self.extraction_status,
            "extraction_errors": self.extraction_errors,
            "prompt_evidence": {
                "nodes": [n.to_dict() for n in self.nodes
                          if n.provenance
                          and n.provenance.evidence_type == EvidenceType.PROMPT_TEXT],
                "edges": [e.to_dict() for e in self.edges
                          if e.provenance
                          and e.provenance.evidence_type == EvidenceType.PROMPT_TEXT],
            },
            "grounding_evidence": [
                e.to_dict() for e in self.edges
                if e.provenance
                and e.provenance.evidence_type == EvidenceType.PROMPT_IMAGE_GROUNDING
            ],
            "lexical_evidence": [
                n.to_dict() for n in self.nodes
                if n.provenance
                and n.provenance.evidence_type == EvidenceType.LEXICAL_GROUNDING
            ],
            "visual_evidence": {   # image-only; prompt and grounding live above
                "_note": "nodes/edges below exclude prompt and grounding layers",
                "nodes": [n.to_dict() for n in self.nodes
                          if not n.provenance
                          or n.provenance.evidence_type not in _NON_VISUAL_LAYERS],
                "edges": [e.to_dict() for e in self.edges
                          if not e.provenance
                          or e.provenance.evidence_type not in _NON_VISUAL_LAYERS],
            },
            "ocr_evidence": self.rendered_text.to_dict() if self.rendered_text else None,
            "kg_facts": self.kg_facts,
            "rule_conclusions": self.rule_conclusions,
            "stats": self.stats(),
        }


def graph_edit_distance(a: GraphSnapshot, b: GraphSnapshot) -> Dict[str, Any]:
    """Symmetric difference over uids, plus a normalized stability score.

    Used by the readiness gate: a graph still churning between adjacent scales
    is not yet a description of anything.
    """
    an, bn = a.node_uids(), b.node_uids()
    ae = {(e.source, e.predicate, e.target) for e in a.edges}
    be = {(e.source, e.predicate, e.target) for e in b.edges}
    node_changes = len(an ^ bn)
    edge_changes = len(ae ^ be)
    total = len(an | bn) + len(ae | be)
    changed = node_changes + edge_changes
    return {
        "nodes_added": len(bn - an),
        "nodes_removed": len(an - bn),
        "edges_added": len(be - ae),
        "edges_removed": len(ae - be),
        "total_changes": changed,
        "stability": 1.0 - (changed / total) if total else 1.0,
    }
