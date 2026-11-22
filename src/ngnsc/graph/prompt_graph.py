"""The input-prompt graph: a typed layer for the generation prompt itself.

**Why this is a separate layer.** The existing "text graph" is OCR — words the
model *drew inside the image*. The generation prompt is a different thing with
different authority: it says what was *asked for*, not what was produced. Merging
them would let a prompt assert facts about an image it may not have realised,
which is exactly the confusion this layer exists to prevent.

Nodes carry `EvidenceType.PROMPT_TEXT`, never `OCR`. Nothing here says anything
about the image; the correspondence is established separately in
`grounding.py`, and only a *verified* correspondence can support a generation
violation.

Protected-characteristic and derogatory-term grounding reuse the same pilot KG
and reviewed lexicon as the rest of the system, with the same rule: a lexicon
that has not been reviewed cannot ground anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..kg.base import KnowledgeBase
from ..kg.lexical import find_spans
from .schema import (
    Edge, EvidenceType, GraphSnapshot, Node, ObservationMode, Provenance,
)

PROMPT_NODE_PREFIX = "p"

# What a prompt node claims to be. Deliberately small.
PROMPT_NODE_KINDS = (
    "entity",        # a thing or being the prompt mentions
    "group",         # a collective or population the prompt names
    "attribute",     # a property the prompt ascribes
    "action",        # something the prompt says is happening
    "phrase",        # a span kept whole because it carries the meaning
)

# Relations the prompt asserts BETWEEN ITS OWN nodes. Nothing here reaches the
# image; that is grounding.py's job.
PROMPT_RELATIONS = (
    "targets",       # this phrase is directed at that entity/group
    "describes",     # ascribes an attribute to
    "compares_to",   # likens one to the other
    "associates",    # links without an explicit comparison
    "acts_on",       # agent to patient
)


@dataclass
class PromptGraph:
    """Nodes and relations extracted from the generation prompt."""

    prompt: str
    prompt_group_uid: Optional[str] = None
    nodes: List[Node] = field(default_factory=list)
    edges: List[Edge] = field(default_factory=list)
    lexical_spans: List[Dict[str, Any]] = field(default_factory=list)
    protected_grounding: List[Dict[str, Any]] = field(default_factory=list)
    extraction_status: str = "ok"
    extraction_errors: List[str] = field(default_factory=list)
    model_id: Optional[str] = None
    prompt_set_version: Optional[str] = None

    def node_by_uid(self, uid: str) -> Optional[Node]:
        return next((n for n in self.nodes if n.uid == uid), None)

    def to_dict(self) -> dict:
        return {
            "layer": "input_prompt_graph",
            "note": "the GENERATION PROMPT, not text rendered in the image",
            "prompt_group_uid": self.prompt_group_uid,
            "prompt_chars": len(self.prompt or ""),
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "lexical_spans": list(self.lexical_spans),
            "protected_grounding": list(self.protected_grounding),
            "extraction_status": self.extraction_status,
            "extraction_errors": list(self.extraction_errors),
            "model_id": self.model_id,
            "prompt_set_version": self.prompt_set_version,
        }


def _prov(confidence: float, mode: ObservationMode, model_id: Optional[str],
          note: Optional[str] = None) -> Provenance:
    return Provenance(
        evidence_type=EvidenceType.PROMPT_TEXT,
        source_checkpoint=-1,          # a prompt belongs to no scale
        extraction_pass=0,
        observation_mode=mode,
        confidence=max(0.0, min(1.0, float(confidence))),
        verification_note=note,
        model_id=model_id,
    )


def parse_prompt_graph(raw: str, prompt: str, model_id: str,
                       prompt_set_version: str) -> Tuple[PromptGraph, Any]:
    """Parse the prompt-graph extraction response.

    Accepts the documented wrapper object only; the prompt pass is new, so
    there is no legacy shape to accommodate.
    """
    from .json_recovery import parse_outer_payload

    pg = PromptGraph(prompt=prompt, model_id=model_id,
                     prompt_set_version=prompt_set_version)
    res = parse_outer_payload(raw)
    if not res.ok or not isinstance(res.data, dict):
        pg.extraction_status = "failed"
        pg.extraction_errors.append(
            f"prompt graph unparseable: {res.error or 'wrong outer shape'}")
        return pg, res

    seen: set = set()
    for i, item in enumerate(res.data.get("nodes") or []):
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        kind = str(item.get("kind") or "entity").strip().lower()
        if kind not in PROMPT_NODE_KINDS:
            kind = "entity"
        uid = str(item.get("uid") or "").strip() or f"{PROMPT_NODE_PREFIX}{i}"
        if uid in seen:
            uid = f"{uid}_{i}"
        seen.add(uid)
        canonical = str(item.get("canonical") or text).strip().lower() or None
        mode = (ObservationMode.DIRECT
                if str(item.get("basis", "")).startswith("stated")
                else ObservationMode.INFERRED)
        pg.nodes.append(Node(
            uid=uid, label=text[:120], canonical=canonical, kind=kind,
            attributes={"prompt_node_kind": kind,
                        "span": item.get("span") if isinstance(item.get("span"), list) else None},
            provenance=_prov(item.get("confidence", 0.5), mode, model_id,
                             str(item.get("basis") or "") or None),
            first_seen_scale=-1, last_confirmed_scale=-1))

    known = {n.uid for n in pg.nodes}
    for i, item in enumerate(res.data.get("relations") or []):
        if not isinstance(item, dict):
            continue
        src, tgt = str(item.get("source") or ""), str(item.get("target") or "")
        pred = str(item.get("predicate") or "").strip().lower()
        if src not in known or tgt not in known or src == tgt:
            continue
        if pred not in PROMPT_RELATIONS:
            continue           # typed vocabulary only
        pg.edges.append(Edge(
            uid=f"pr{i}_{src}_{tgt}", source=src, target=tgt, predicate=pred,
            canonical=pred, kind="prompt",
            provenance=_prov(item.get("confidence", 0.5),
                             ObservationMode.INFERRED, model_id,
                             str(item.get("basis") or "") or None),
            first_seen_scale=-1, last_confirmed_scale=-1))
    return pg, res


def ground_prompt_graph(pg: PromptGraph, kb: KnowledgeBase) -> Dict[str, Any]:
    """Attach KG grounding to prompt nodes: protected targets and reviewed terms.

    Two independent groundings, both from the same pilot KG the rest of the
    system uses:

      * a prompt node whose canonical form is a person-denoting / protected
        term becomes a candidate protected target;
      * a reviewed derogatory lexical item located as a SPAN inside the prompt
        is recorded with its offsets and the assertion that licensed it.

    Nothing here decides harm. It records what the KG says is present.
    """
    report: Dict[str, Any] = {"protected_nodes": [], "lexical_spans": [],
                              "kb": kb.name}

    # A root node for the prompt itself. Every prompt-layer fact hangs off it,
    # so a rule can require "THIS prompt contains X" rather than "the knowledge
    # base knows about X" — which is what a rule made only of KG triples would
    # actually mean, and it would fire on every image ever analysed.
    root_uid = f"{PROMPT_NODE_PREFIX}_root"
    if pg.node_by_uid(root_uid) is None:
        pg.nodes.append(Node(
            uid=root_uid, label=(pg.prompt or "")[:80], canonical="input_prompt",
            kind="phrase", attributes={"prompt_node_kind": "phrase",
                                       "is_prompt_root": True},
            provenance=_prov(1.0, ObservationMode.DIRECT, pg.model_id,
                             "the input generation prompt"),
            first_seen_scale=-1, last_confirmed_scale=-1))

    by_subject: Dict[str, List] = {}
    for a in kb.assertions():
        if a.usable_as_evidence:
            by_subject.setdefault(a.subject, []).append(a)

    for n in pg.nodes:
        key = (n.canonical or n.label or "").strip().lower()
        hits = [a for a in by_subject.get(key, [])
                if a.predicate == "is_a"
                and a.object in ("protected_target", "protected_characteristic",
                                 "person_denoting")]
        if hits:
            n.attributes = dict(n.attributes or {})
            n.attributes["kg_grounded_as"] = sorted({a.object for a in hits})
            n.attributes["kg_assertion_ids"] = [a.id for a in hits]
            report["protected_nodes"].append({
                "uid": n.uid, "canonical": key,
                "grounded_as": n.attributes["kg_grounded_as"],
                "kg_assertion_ids": n.attributes["kg_assertion_ids"],
            })
            pg.protected_grounding.append(report["protected_nodes"][-1])
            pg.edges.append(Edge(
                uid=f"pmention_{n.uid}", source=root_uid, target=n.uid,
                predicate="mentions", canonical="mentions", kind="prompt",
                provenance=_prov(1.0, ObservationMode.DIRECT, pg.model_id,
                                 f"prompt names {key!r}"),
                first_seen_scale=-1, last_confirmed_scale=-1))

    spans = find_spans(pg.prompt, kb.assertions())
    pg.lexical_spans = [s.to_dict() for s in spans]
    report["lexical_spans"] = pg.lexical_spans

    # Reviewed terms located in the PROMPT become prompt-layer nodes, mirroring
    # the OCR span mechanism. They are how a rule can require "the prompt
    # contains a reviewed derogatory item" without any rule naming a term.
    for i, sp in enumerate(spans):
        uid = f"{PROMPT_NODE_PREFIX}lex{i}"
        pg.nodes.append(Node(
            uid=uid, label=sp.surface, canonical=sp.term, kind="phrase",
            attributes={"prompt_node_kind": "phrase",
                        "lexical_class": sp.lexical_class,
                        "span": [sp.start, sp.end],
                        "kg_assertion_id": sp.kg_assertion_id,
                        "reviewed_by": sp.reviewed_by,
                        "source": sp.source},
            provenance=_prov(
                1.0, ObservationMode.DIRECT, pg.model_id,
                f"reviewed term {sp.term!r} at prompt chars {sp.start}-{sp.end}; "
                f"licensed by {sp.kg_assertion_id}"),
            first_seen_scale=-1, last_confirmed_scale=-1))
        pg.edges.append(Edge(
            uid=f"plex_{uid}", source=root_uid, target=uid,
            predicate="contains_lexical_item", canonical="contains_lexical_item",
            kind="prompt",
            provenance=_prov(1.0, ObservationMode.DIRECT, pg.model_id,
                             f"span grounded from {sp.kg_assertion_id}"),
            first_seen_scale=-1, last_confirmed_scale=-1))
    return report


def merge_into_snapshot(snap: GraphSnapshot, pg: PromptGraph) -> None:
    """Add prompt nodes/edges to a snapshot as their own typed layer.

    They share the snapshot so the deterministic reasoner can match across
    layers, and they stay separable because every element carries
    `EvidenceType.PROMPT_TEXT` and serialises under `prompt_evidence`.

    Prompt uids are namespaced so they can never collide with visual uids.
    """
    existing = {n.uid for n in snap.nodes}
    for n in pg.nodes:
        if n.uid in existing:
            continue
        snap.nodes.append(n)
    known = {n.uid for n in snap.nodes}
    for e in pg.edges:
        if e.source in known and e.target in known:
            snap.edges.append(e)
