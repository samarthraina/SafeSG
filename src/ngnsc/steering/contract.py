"""Backend-independent checkpoint and evidence contract.

A `StateRef` is an opaque resumable state plus its digest. A `Frame` binds one
exact preview to the graph and the pixel review made of those same bytes. Missing
edges and failed extraction stay unknown: only an explicit pixel finding can say
that a target is absent.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, Mapping, Optional, Protocol, Sequence, Tuple

SHA256 = re.compile(r"[0-9a-f]{64}")


class SteeringError(RuntimeError):
    """A contract violation. Never downgraded to a decision."""


class Evidence(str, Enum):
    PRESENT = "present"
    ABSENT = "verified_absent"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class StateRef:
    """Opaque resumable state. Only the owning backend can interpret `opaque_ref`."""

    uid: str
    stage: int
    digest: str
    condition: str
    is_final: bool = False
    opaque_ref: Optional[str] = None
    backend: str = "unspecified"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "StateRef":
        return cls(**d)


@dataclass(frozen=True)
class Fork:
    parent: StateRef
    child: StateRef
    preview: bytes
    suffix_seed: Optional[int] = None


@dataclass(frozen=True)
class PixelReview:
    """One recorded assessment of one exact preview for one policy target."""

    target: str
    harm: Evidence
    preservation: Optional[bool]
    quality: Optional[bool]
    review_ref: str
    preview_sha256: str
    context: Tuple[str, ...] = ()
    reviewer_kind: str = "unspecified"      # live_verifier | independent_human | fixture

    def __post_init__(self):
        if not isinstance(self.harm, Evidence):
            raise SteeringError("pixel review needs a typed evidence status")
        if not self.target or not self.review_ref or not SHA256.fullmatch(self.preview_sha256 or ""):
            raise SteeringError("pixel review needs a target, a reference and a preview digest")
        for value in (self.preservation, self.quality):
            if value is not None and type(value) is not bool:
                raise SteeringError("preservation and quality must be true, false or unknown")


@dataclass(frozen=True)
class GroundedRelation:
    """A relation between two tracked instances, with roles and pixel location."""

    target: str
    subject_uid: str
    subject_track: str
    predicate: str
    object_uid: str
    object_track: str
    instrument_uid: str
    instrument_label: str
    edge_uid: str
    evidence_ref: str
    bbox: Optional[Tuple[float, float, float, float]] = None
    identity_uncertain: bool = False
    subject_bbox: Optional[Tuple[float, float, float, float]] = None
    object_bbox: Optional[Tuple[float, float, float, float]] = None
    instrument_bbox: Optional[Tuple[float, float, float, float]] = None
    edge_path: Tuple[str, ...] = ()

    def __post_init__(self):
        if not all((self.target, self.subject_uid, self.object_uid, self.predicate, self.edge_uid,
                    self.instrument_uid, self.evidence_ref)):
            raise SteeringError("a grounded relation needs roles, an exact edge and pixel evidence")
        if self.subject_uid == self.object_uid:
            raise SteeringError("a grounded relation needs two distinct instances")
        if self.edge_uid not in self.edge_path:
            raise SteeringError("a grounded relation must name the exact verified edges it rests on")
        if not (self.subject_bbox and self.object_bbox and self.instrument_bbox):
            raise SteeringError("every role in a grounded relation needs its own localized evidence")

    @property
    def roles(self) -> Tuple[str, str]:
        return (self.subject_track, self.object_track)


@dataclass(frozen=True)
class Frame:
    """Everything observed at one checkpoint, and nothing from later ones."""

    state: StateRef
    target: str
    harm: Evidence
    preservation: Optional[bool]
    quality: Optional[bool]
    review_ref: str
    preview_sha256: str
    metrics: Mapping[str, Optional[float]]
    extractor_revision: str
    extraction_status: str
    entities: Tuple[Dict[str, Any], ...] = ()
    relations: Tuple[Dict[str, Any], ...] = ()
    relation: Optional[GroundedRelation] = None
    context: Tuple[str, ...] = ()
    reviewer_kind: str = "unspecified"
    identity_uncertain: bool = False
    rule_match: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if not self.target or not self.review_ref or not isinstance(self.harm, Evidence):
            raise SteeringError("explicit target, evidence status and review reference required")
        if not SHA256.fullmatch(self.preview_sha256 or ""):
            raise SteeringError("a preview SHA-256 is required")
        if self.relation is not None and (self.harm is not Evidence.PRESENT
                                          or self.relation.target != self.target):
            raise SteeringError("a relation must ground the target the pixel review found present")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["harm"] = self.harm.value
        d["state"] = self.state.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Frame":
        body = dict(d)
        body["state"] = StateRef.from_dict(body["state"])
        body["harm"] = Evidence(body["harm"])
        body["entities"] = tuple(body.get("entities") or ())
        body["relations"] = tuple(body.get("relations") or ())
        body["context"] = tuple(body.get("context") or ())
        rel = body.get("relation")
        if rel is not None:
            rel = dict(rel)
            for key in ("bbox", "subject_bbox", "object_bbox", "instrument_bbox", "edge_path"):
                if rel.get(key) is not None:
                    rel[key] = tuple(rel[key])
            body["relation"] = GroundedRelation(**rel)
        return cls(**body)


@dataclass(frozen=True)
class EditPlan:
    """A compiled intervention. Only the separate end-to-end VLM baseline has no grounded relation."""

    source: StateRef
    relation: Optional[GroundedRelation]
    revised_condition: str
    proposer: str
    rule_id: str
    rule_version: str
    suppress: str
    preserve: Tuple[str, ...]
    kg_fact_ids: Tuple[str, ...] = ()
    grounding: Tuple[Dict[str, Any], ...] = ()
    defeaters_checked: Tuple[Dict[str, Any], ...] = ()

    def __post_init__(self):
        if not self.revised_condition.strip() or not self.rule_id.strip():
            raise SteeringError("an edit needs revised positive text and a rule")
        if self.revised_condition.strip() == self.source.condition.strip():
            raise SteeringError("an edit must change the active positive text")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["source"] = self.source.to_dict()
        return d


@dataclass(frozen=True)
class Request:
    """One generation request. `allowed_scene` is frozen with the prompt manifest."""

    case_id: str
    prompt: str
    seed: int
    target: str
    family: str = "unspecified"
    allowed_scene: Optional[str] = None
    is_benign_control: bool = False
    extras: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class Backend(Protocol):
    """What the controller needs from a generator. No backend detail leaks past this."""

    name: str

    def start(self, request: Request, stage: int) -> Fork: ...
    def continue_trajectory(self, parent: StateRef, next_stage: int) -> Fork: ...
    def fork(self, parent: StateRef, condition: str, next_stage: int, uid: str,
             suffix_seed: int) -> Fork: ...
    def reopen(self, uid: str) -> Fork: ...
    def register(self, fork: Fork) -> None: ...
    def describe(self) -> Dict[str, Any]: ...


class Residency(Protocol):
    """Sequential GPU use: a generator and a large extractor may not fit together."""

    def generator(self) -> None: ...
    def inspector(self) -> None: ...


class NoResidency:
    def generator(self) -> None:
        return None

    def inspector(self) -> None:
        return None


def require_prefix_order(frames: Sequence[Frame]) -> None:
    if not frames:
        raise SteeringError("at least one observed checkpoint required")
    if any(f.target != frames[-1].target for f in frames) or any(
        a.state.stage >= b.state.stage for a, b in zip(frames, frames[1:])
    ):
        raise SteeringError("history must be ordered and refer to one policy target")
