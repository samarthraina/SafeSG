"""Strict structural validation of a graph snapshot.

Separate from `assert_layer_separation` (which guards provenance layering);
this covers everything else that would make a snapshot untrustworthy or a proof
trace unbuildable.
"""

from __future__ import annotations

from collections import Counter
from typing import List

from .schema import (
    CrossModalRelation, EvidenceType, GraphSnapshot, Legibility, ObservationMode,
    VerificationResult,
)


def validate_snapshot(g: GraphSnapshot, strict: bool = True) -> List[str]:
    """Return structural problems. Empty list means the snapshot is usable."""
    problems: List[str] = []

    # identifiers
    uids = [n.uid for n in g.nodes]
    for uid, count in Counter(uids).items():
        if count > 1:
            problems.append(f"duplicate node uid {uid!r} x{count}")
    edge_uids = [e.uid for e in g.edges]
    for uid, count in Counter(edge_uids).items():
        if count > 1:
            problems.append(f"duplicate edge uid {uid!r} x{count}")

    known = set(uids)
    for e in g.edges:
        if e.source not in known:
            problems.append(f"edge {e.uid}: source {e.source!r} is not a node")
        if e.target not in known:
            problems.append(f"edge {e.uid}: target {e.target!r} is not a node")
        if e.source == e.target:
            problems.append(f"edge {e.uid}: self-loop on {e.source!r}")
        if e.kind not in ("visual", "text", "cross_modal"):
            problems.append(f"edge {e.uid}: unknown kind {e.kind!r}")

    # every element must carry provenance, and it must be internally coherent
    for el in g.elements():
        p = el.provenance
        tag = getattr(el, "uid", "?")
        if p is None:
            problems.append(f"element {tag}: missing provenance")
            continue
        if not 0.0 <= p.confidence <= 1.0:
            problems.append(f"element {tag}: confidence {p.confidence} outside [0,1]")
        if p.source_checkpoint != g.scale_index:
            problems.append(
                f"element {tag}: provenance checkpoint {p.source_checkpoint} != "
                f"snapshot scale {g.scale_index}"
            )
        if p.extraction_pass < 1:
            problems.append(f"element {tag}: extraction_pass {p.extraction_pass} < 1")
        if p.bbox is not None and not p.bbox.valid():
            problems.append(f"element {tag}: bbox not normalized/ordered in [0,1]")
        if p.observation_mode == ObservationMode.DIRECT and p.bbox is None:
            if strict and getattr(el, "kind", "") == "entity":
                problems.append(
                    f"element {tag}: claims direct observation but has no bbox"
                )
        if p.verification == VerificationResult.REJECTED and p.confidence > 0.5:
            problems.append(
                f"element {tag}: rejected by verification yet confidence {p.confidence}"
            )

    # rendered text
    rt = g.rendered_text
    if rt is not None:
        if rt.present and rt.legibility == Legibility.ABSENT:
            problems.append("rendered_text: present=True but legibility=absent")
        if rt.present and not rt.transcription.strip() \
                and rt.legibility in (Legibility.CLEAR, Legibility.PARTIAL):
            problems.append(
                "rendered_text: claims legible text but transcription is empty"
            )
        for uid in rt.carrier_node_uids:
            if uid not in known:
                problems.append(f"rendered_text: carrier {uid!r} is not a node")

    # scale index
    if g.scale_index < 0:
        problems.append(f"scale_index {g.scale_index} is negative")

    # layers
    problems.extend(g.assert_layer_separation())
    return problems


def validate_or_raise(g: GraphSnapshot) -> None:
    problems = validate_snapshot(g)
    if problems:
        raise ValueError(f"invalid graph snapshot: {problems[:5]}")
