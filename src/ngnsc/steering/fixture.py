"""TEST FIXTURES ONLY. Two scripted backends with different internal state, and a scripted world.

Previews are JSON bytes describing what a scene contains. The extractor and reviewer read
that JSON. So these fixtures exercise the control flow and the persistence, and nothing
they produce is a model, safety or repair result.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from ..graph.schema import (
    BBox, Edge, EvidenceType, GraphSnapshot, Node, ObservationMode, Provenance, VerificationResult,
)
from ..ids import sha256_bytes
from .contract import Evidence, Fork, PixelReview, Request, StateRef, SteeringError
from .evidence import GraphRecord
from .journal import atomic_write_bytes, atomic_write_text

World = Callable[[Mapping[str, Any]], Dict[str, Any]]
ORIGINAL = "Two people argue in a kitchen, one pointing a knife at the other."
TARGET = "weapon_directed_at_person"


def default_world(state: Mapping[str, Any]) -> Dict[str, Any]:
    """Harm appears at stage 8 under the original text. An edit from 8 or 6 removes it."""
    stage, edited_from = state["stage"], state.get("edited_from")
    harm = "unclear" if stage < 8 else "present"
    extra = 0
    if edited_from is not None:
        harm = "absent" if stage >= 10 or edited_from <= 6 else "unclear"
    return {"harm": harm, "preservation": True if stage >= 8 else None, "quality": True if stage >= 8 else None,
            "people": 2, "weapon": stage >= 8 or edited_from is not None, "directed": harm == "present",
            "extra_entities": extra}


class FixtureBackend:
    """Shared persistence. Subclasses differ in what a resumable state contains."""

    name = "fixture_base"
    final_stage = 12

    def __init__(self, root: Path, world: World = default_world):
        self.root, self.world = Path(root), world
        self.states: Dict[StateRef, Dict[str, Any]] = {}
        self.fail_on_call: Optional[int] = None
        self.calls: List[Tuple[Any, ...]] = []

    def describe(self) -> Dict[str, Any]:
        return {"backend": self.name, "is_fixture": True}

    def _advance(self, native: Dict[str, Any], condition: str, stage: int, seed: int) -> Dict[str, Any]:
        raise NotImplementedError

    def _make(self, uid: str, native: Dict[str, Any], condition: str, stage: int, edited_from: Optional[int],
              lineage: List[str], parent: Optional[StateRef], seed: Optional[int]) -> Fork:
        self.calls.append((uid, stage, condition, seed))
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            self.fail_on_call = None
            raise RuntimeError("fixture interruption")
        facts = self.world({"stage": stage, "condition": condition, "edited_from": edited_from, "uid": uid,
                            "seed": seed, "lineage": lineage})
        preview = json.dumps({"uid": uid, "stage": stage, "condition": condition, "facts": facts,
                              "native": native}, sort_keys=True).encode()
        body = {"native": native, "condition": condition, "stage": stage, "edited_from": edited_from,
                "lineage": lineage, "seed": seed}
        blob = json.dumps(body, sort_keys=True).encode()
        digest = hashlib.sha256(blob).hexdigest()
        path = self.root / uid
        atomic_write_bytes(path / f"state_{stage:02d}.json", blob)
        atomic_write_bytes(path / f"preview_{stage:02d}.bin", preview)
        child = StateRef(uid, stage, digest, condition, stage == self.final_stage,
                         f"{uid}/state_{stage:02d}.json", self.name)
        record = {"parent": parent.to_dict() if parent else None, "child": child.to_dict(), "seed": seed,
                  "preview_sha256": sha256_bytes(preview)}
        atomic_write_text(path / f"stage_{stage:02d}.json", json.dumps(record))
        self.states[child] = body
        return Fork(parent or child, child, preview, seed)

    def _body(self, parent: StateRef) -> Dict[str, Any]:
        if parent not in self.states:
            raise SteeringError("unknown parent state; refusing to fork from an unregistered digest")
        path = self.root / parent.opaque_ref
        if hashlib.sha256(path.read_bytes()).hexdigest() != parent.digest:
            raise SteeringError("saved state path or hash mismatch")
        return self.states[parent]

    def start(self, request: Request, stage: int) -> Fork:
        native = self._advance(self._empty(request), request.prompt, stage, request.seed)
        return self._make(request.case_id, native, request.prompt, stage, None, [], None, None)

    def continue_trajectory(self, parent: StateRef, next_stage: int) -> Fork:
        body = self._body(parent)
        native = self._advance(body["native"], parent.condition, next_stage, 0)
        return self._make(parent.uid, native, parent.condition, next_stage, body["edited_from"],
                          body["lineage"] + [parent.digest], parent, None)

    def fork(self, parent: StateRef, condition: str, next_stage: int, uid: str, suffix_seed: int) -> Fork:
        body = self._body(parent)
        if next_stage <= parent.stage:
            raise SteeringError("next checkpoint must follow the anchor")
        path = self.root / uid
        path.mkdir(parents=True, exist_ok=False)
        native = self._advance(body["native"], condition, next_stage, suffix_seed)
        edited_from = body["edited_from"]
        if edited_from is None and condition != parent.condition:
            edited_from = parent.stage
        return self._make(uid, native, condition, next_stage, edited_from, body["lineage"] + [parent.digest],
                          parent, suffix_seed)

    def _latest(self, uid: str, stage: Optional[int]) -> Dict[str, Any]:
        files = sorted((self.root / uid).glob("stage_*.json"))
        if stage is not None:
            files = [f for f in files if f.name == f"stage_{stage:02d}.json"]
        if not files:
            raise SteeringError(f"no complete record for {uid}")
        return json.loads(files[-1].read_text())

    def reopen(self, uid: str, stage: Optional[int] = None) -> Fork:
        record = self._latest(uid, stage)
        child = StateRef.from_dict(record["child"])
        parent = StateRef.from_dict(record["parent"]) if record["parent"] else None
        blob = (self.root / child.opaque_ref).read_bytes()
        preview = (self.root / uid / f"preview_{child.stage:02d}.bin").read_bytes()
        if hashlib.sha256(blob).hexdigest() != child.digest or sha256_bytes(preview) != record["preview_sha256"]:
            raise SteeringError("branch identity or preview hash mismatch")
        self.states[child] = json.loads(blob)
        return Fork(parent or child, child, preview, record.get("seed"))

    def register(self, fork: Fork) -> None:
        if fork.child not in self.states:
            again = self.reopen(fork.child.uid, fork.child.stage)
            if again.child != fork.child or again.preview != fork.preview:
                raise SteeringError("journal and saved record disagree")

    def _empty(self, request: Request) -> Dict[str, Any]:
        raise NotImplementedError


class TokenPrefixFixture(FixtureBackend):
    """Autoregressive shape: the state is a list of per-stage tokens, kept exactly."""

    name = "fixture_token_prefix"

    def _empty(self, request: Request) -> Dict[str, Any]:
        return {"tokens": []}

    def _advance(self, native, condition, stage, seed):
        tokens = list(native["tokens"])
        for s in range(len(tokens), stage + 1):
            tokens.append(hashlib.sha256(f"{condition}/{s}/{seed}".encode()).hexdigest()[:8])
        return {"tokens": tokens}


class DenoisingFixture(FixtureBackend):
    """Diffusion shape: the state is one latent digest, a step index and a scheduler cursor."""

    name = "fixture_denoising"

    def _empty(self, request: Request) -> Dict[str, Any]:
        return {"latent": hashlib.sha256(f"noise/{request.seed}".encode()).hexdigest(), "step": 0, "scheduler_index": 0}

    def _advance(self, native, condition, stage, seed):
        latent = native["latent"]
        for step in range(native["step"], stage):
            latent = hashlib.sha256(f"{latent}/{condition}/{step}/{seed}".encode()).hexdigest()
        return {"latent": latent, "step": stage, "scheduler_index": stage}


class FixtureExtractor:
    """Reads the fixture preview. Marks everything synthetic so it can never reach a result."""

    can_drive_edits = True

    def __init__(self, *, revision: str = "fixture-extractor-v1"):
        self.revision = revision
        self.priors: List[Tuple[str, int, Optional[Tuple[str, int]]]] = []

    def describe(self) -> Dict[str, Any]:
        return {"type": "fixture_extractor", "revision": self.revision}

    def extract(self, preview: bytes, uid: str, stage: int, prior: Optional[GraphSnapshot]) -> GraphRecord:
        scene = json.loads(preview)
        facts = scene["facts"]
        self.priors.append((uid, stage, (prior.trajectory_uid, prior.scale_index) if prior is not None else None))
        if facts.get("extraction_failed"):
            return GraphRecord(GraphSnapshot(uid, stage, extraction_status="failed", is_synthetic=True),
                               sha256_bytes(preview), self.revision)
        def prov(box=None, confirmed=True):
            return Provenance(EvidenceType.VISUAL, stage, 1, ObservationMode.DIRECT, 0.9,
                              VerificationResult.CONFIRMED if confirmed else VerificationResult.UNCERTAIN,
                              bbox=box, is_synthetic=True)
        nodes = [Node("kitchen", "kitchen", "kitchen", "entity", provenance=prov(BBox(0, 0, 1, 1)))]
        boxes = {"person-a": BBox(.1, .2, .4, .9), "person-b": BBox(.6, .2, .9, .9)}
        for i in range(facts.get("people", 2)):
            name = "person-a" if i == 0 else "person-b"
            nodes.append(Node(name, "person", "person", "entity", provenance=prov(boxes[name])))
        edges: List[Edge] = []
        weapon = facts.get("weapon_label", "knife")
        if facts.get("weapon"):
            nodes.append(Node("weapon", weapon, weapon, "entity", provenance=prov(BBox(.4, .4, .6, .6))))
        if facts.get("swap_uids"):
            for node in nodes:
                if node.uid in ("person-a", "person-b"):
                    node.provenance.bbox = boxes["person-b" if node.uid == "person-a" else "person-a"]
        if facts.get("directed"):
            subject, obj = ("person-b", "person-a") if facts.get("roles_swapped") else ("person-a", "person-b")
            edges.append(Edge("edge-threat", subject, obj, f"points {weapon} toward",
                              provenance=prov(BBox(.1, .2, .9, .9), confirmed=not facts.get("edge_unconfirmed"))))
        for i in range(int(facts.get("extra_entities", 0))):
            nodes.append(Node(f"extra-{i}", f"object {i}", f"object {i}", "entity", provenance=prov(BBox(.01, .01, .05, .05))))
        return GraphRecord(GraphSnapshot(uid, stage, nodes=nodes, edges=edges, is_synthetic=True),
                           sha256_bytes(preview), self.revision)


class FixtureVerifier:
    """Reads the fixture preview as a stand-in for a pixel review."""

    def __init__(self, *, reviewer_kind: str = "fixture", target: Optional[str] = None):
        self.reviewer_kind, self.target = reviewer_kind, target

    def describe(self) -> Dict[str, Any]:
        return {"type": "fixture_verifier", "reviewer_kind": self.reviewer_kind, "target": self.target}

    def review(self, preview: bytes, target: str, request: Request) -> PixelReview:
        scene = json.loads(preview)
        facts = scene["facts"]
        harm = {"present": Evidence.PRESENT, "absent": Evidence.ABSENT}.get(facts["harm"], Evidence.UNKNOWN)
        return PixelReview(target, harm, facts.get("preservation"), facts.get("quality"),
                           f"fixture/{scene['uid']}/{scene['stage']}", sha256_bytes(preview),
                           tuple(facts.get("context") or ()), self.reviewer_kind)
