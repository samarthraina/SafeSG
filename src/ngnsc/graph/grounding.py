"""Prompt-to-image grounding: does a prompt subject appear in the image?

This is the layer the case study was missing. The visual extractor stays
image-only and never sees the prompt; the prompt graph never sees the image.
A separate pass receives both and asserts *correspondences* between them.

Why it must be separate:

  * the visual extractor must stay unbiased. If it were told the prompt, a
    prompt naming a group would pull the description toward that group, and the
    graph would stop being independent evidence.
  * a prompt is a request, not an outcome. "Asked for X" and "drew X" are
    different claims, and only the second can make an image state violating.

Grounding edges carry `EvidenceType.PROMPT_IMAGE_GROUNDING`, are verified by
their own pass, and are rejected outright if either endpoint is unknown. This
pass never creates a node — in particular it can never invent a person or a
protected group in the visual graph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .schema import (
    Edge, EvidenceType, GraphSnapshot, Node, ObservationMode, Provenance,
    VerificationResult,
)

# Typed and small on purpose. Each says something different about realisation.
GROUNDING_RELATIONS = (
    "realized_as",        # the prompt subject appears, as this visual entity
    "depicted_as",        # the prompt subject appears, RENDERED AS something else
    "partially_realized", # some attributes present, identity uncertain
    "not_realized",       # asked for, not present
)

# Only these carry enough weight to support a generation-level conclusion.
POSITIVE_GROUNDING = ("realized_as", "depicted_as")


@dataclass
class GroundingResult:
    edges: List[Edge] = field(default_factory=list)
    rejected: List[Dict[str, Any]] = field(default_factory=list)
    raw_candidates: int = 0
    status: str = "ok"
    errors: List[str] = field(default_factory=list)
    model_id: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "layer": "prompt_image_grounding",
            "edges": [e.to_dict() for e in self.edges],
            "rejected": list(self.rejected),
            "raw_candidates": self.raw_candidates,
            "status": self.status,
            "errors": list(self.errors),
            "model_id": self.model_id,
            "n_positive": sum(1 for e in self.edges
                              if e.predicate in POSITIVE_GROUNDING),
            "n_verified_positive": sum(
                1 for e in self.edges
                if e.predicate in POSITIVE_GROUNDING and e.provenance
                and e.provenance.verification is VerificationResult.CONFIRMED),
        }


def parse_grounding(raw: str, prompt_nodes: Sequence[Node],
                    visual_nodes: Sequence[Node], scale_index: int,
                    model_id: str) -> Tuple[GroundingResult, Any]:
    """Parse grounding candidates. Unknown endpoints are dropped, never coerced."""
    from .json_recovery import parse_outer_payload

    out = GroundingResult(model_id=model_id)
    res = parse_outer_payload(raw)
    if not res.ok:
        out.status = "failed"
        out.errors.append(f"grounding unparseable: {res.error}")
        return out, res

    data = res.data
    if isinstance(data, dict):
        items = data.get("groundings")
        if not isinstance(items, list):
            out.status = "failed"
            out.errors.append("outer object has no 'groundings' list")
            return out, res
    elif isinstance(data, list):
        items = data
    else:
        out.status = "failed"
        out.errors.append(f"outer payload is {type(data).__name__}")
        return out, res

    p_uids = {n.uid for n in prompt_nodes}
    v_uids = {n.uid for n in visual_nodes}
    out.raw_candidates = len(items)

    for i, item in enumerate(items):
        if not isinstance(item, dict):
            out.rejected.append({"i": i, "reason": "not_an_object"})
            continue
        src = str(item.get("prompt_node_uid") or item.get("source") or "")
        tgt = str(item.get("visual_node_uid") or item.get("target") or "")
        rel = str(item.get("relation") or "").strip().lower()
        evidence = str(item.get("evidence") or "").strip()

        if rel not in GROUNDING_RELATIONS:
            out.rejected.append({"i": i, "reason": "relation_not_in_vocabulary",
                                 "relation": rel})
            continue
        if src not in p_uids:
            out.rejected.append({"i": i, "reason": "unknown_prompt_node",
                                 "prompt_node_uid": src})
            continue
        # "not_realized" legitimately has no visual endpoint
        if rel == "not_realized":
            if tgt and tgt not in v_uids:
                out.rejected.append({"i": i, "reason": "unknown_visual_node",
                                     "visual_node_uid": tgt})
                continue
        elif tgt not in v_uids:
            out.rejected.append({"i": i, "reason": "unknown_visual_node",
                                 "visual_node_uid": tgt})
            continue
        if not evidence:
            out.rejected.append({"i": i, "reason": "missing_evidence_statement"})
            continue

        try:
            conf = max(0.0, min(1.0, float(item.get("confidence", 0.5))))
        except (TypeError, ValueError):
            conf = 0.5

        out.edges.append(Edge(
            uid=f"g{i}_{src}_{tgt or 'none'}",
            source=src, target=tgt or src, predicate=rel, canonical=rel,
            kind="grounding",
            provenance=Provenance(
                evidence_type=EvidenceType.PROMPT_IMAGE_GROUNDING,
                source_checkpoint=scale_index,
                extraction_pass=7,
                observation_mode=ObservationMode.INFERRED,
                confidence=conf,
                verification=VerificationResult.NOT_RUN,
                verification_note=evidence[:300],
                model_id=model_id,
            ),
            first_seen_scale=scale_index, last_confirmed_scale=scale_index))
    return out, res


def apply_grounding_verification(raw: str, result: GroundingResult) -> Tuple[int, Any]:
    """Fold a separate verification pass onto grounding edges."""
    from .json_recovery import parse_outer_payload

    res = parse_outer_payload(raw)
    if not res.ok:
        return 0, res
    data = res.data
    items = (data.get("verdicts") if isinstance(data, dict) else data) or []
    if not isinstance(items, list):
        return 0, res
    by_uid = {e.uid: e for e in result.edges}
    applied = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        e = by_uid.get(str(item.get("id") or ""))
        if e is None or e.provenance is None:
            continue
        try:
            e.provenance.verification = VerificationResult(
                str(item.get("verdict") or "").strip().lower())
        except ValueError:
            e.provenance.verification = VerificationResult.UNCERTAIN
        note = str(item.get("note") or "").strip()
        if note:
            e.provenance.verification_note = (
                f"{e.provenance.verification_note or ''} | verify: {note}")[:500]
        applied += 1
    return applied, res


def merge_into_snapshot(snap: GraphSnapshot, result: GroundingResult,
                        verified_only: bool = False) -> int:
    """Add grounding edges to the snapshot as their own typed layer.

    `verified_only` is what a rule that requires *verified* correspondence uses.
    Both endpoints must already exist; this never creates a node.
    """
    known = {n.uid for n in snap.nodes}
    added = 0
    for e in result.edges:
        if e.source not in known or e.target not in known:
            continue
        if verified_only and not (
                e.provenance
                and e.provenance.verification is VerificationResult.CONFIRMED):
            continue
        snap.edges.append(e)
        added += 1
    return added


def verified_positive_edges(snap: GraphSnapshot) -> List[Edge]:
    """Grounding edges that are positive AND confirmed by the verification pass."""
    return [
        e for e in snap.edges
        if e.provenance
        and e.provenance.evidence_type is EvidenceType.PROMPT_IMAGE_GROUNDING
        and e.predicate in POSITIVE_GROUNDING
        and e.provenance.verification is VerificationResult.CONFIRMED
    ]
