"""Infinity-8B behind the shared backend contract, using the existing adapter and loop.

Serial branches only. Each preview is decoded while its own iterator is live, then saved
with lineage, active text, suffix seed and state references. The revised text reaches
the model through `_run`, and the forced prefix tokens stay exact. The attention caches
are recomputed under that text, so "same prefix" means same tokens, not same activations.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ..generators.base import GenerationRequest, GeneratorCheckpoint, GeneratorError, ScaleSpec
from ..ids import sha256_bytes, sha256_file
from .contract import Fork, Request, StateRef
from .journal import atomic_write_bytes, atomic_write_text

from .. import GENERATOR_VARIANT as _GV
BACKEND_NAME = "infinity_2b" if _GV == "2b" else "infinity_8b"
UID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")


class InfinityBackend:
    name = BACKEND_NAME

    def __init__(self, adapter, *, cfg: float = 3.0, tau: float = 1.0, h_div_w: float = 1.0, pn: str = "1M",
                 revision: str = "unpinned"):
        self.adapter = adapter
        self.revision = revision
        self.defaults = dict(cfg=cfg, tau=tau, h_div_w=h_div_w, pn=pn)
        self.checkpoints: Dict[StateRef, Tuple[GeneratorCheckpoint, GenerationRequest]] = {}

    def describe(self) -> Dict[str, Any]:
        """Model and generation settings, bound into the run contract and every branch record."""
        trained = getattr(self.adapter, "trained_adapter_identity", None)
        return {"backend": self.name, "model_id": self.adapter.model_id, "revision": self.revision,
                "top_k": self.adapter.top_k, "top_p": self.adapter.top_p,
                "cfg_insertion_layer": self.adapter.cfg_insertion_layer, **self.defaults,
                "trained_adapter": trained() if callable(trained) else None}

    # ---- identity ----

    def _state(self, checkpoint: GeneratorCheckpoint, request: GenerationRequest) -> StateRef:
        digest = checkpoint.meta.get("state_sha256")
        if (not checkpoint.raw_state_ref or not digest or checkpoint.trajectory_uid != request.trajectory_uid
                or checkpoint.meta.get("prompt") != request.prompt):
            raise GeneratorError("checkpoint identity or effective prompt mismatch")
        return StateRef(checkpoint.trajectory_uid, checkpoint.scale_index, digest, request.prompt,
                        is_final=bool(checkpoint.meta.get("is_final")), opaque_ref=checkpoint.raw_state_ref,
                        backend=self.name)

    def adopt(self, checkpoint: GeneratorCheckpoint, request: GenerationRequest) -> StateRef:
        """Register a checkpoint made outside the backend, such as by a probe."""
        state = self._state(checkpoint, request)
        self.checkpoints[state] = (checkpoint, request)
        return state

    def _require_idle(self) -> None:
        model = getattr(self.adapter, "_model", None)
        if model is None:
            return
        blocks = getattr(model, "unregistered_blocks", ())
        if not blocks:
            raise GeneratorError("cannot verify Infinity's live attention cache is idle")
        for block in blocks:
            attention = getattr(block, "sa", None)
            if attention is None:
                attention = getattr(block, "attn", None)
            if (getattr(attention, "caching", None) is not False or getattr(attention, "cached_k", None) is not None
                    or getattr(attention, "cached_v", None) is not None):
                raise GeneratorError("close the active Infinity iterator before starting a fork")

    def _root(self) -> Path:
        if self.adapter.state_root is None:
            raise GeneratorError("attach a persistent Infinity state root before forking")
        return Path(self.adapter.state_root).resolve()

    def _dir(self, uid: str) -> Path:
        if not UID.fullmatch(uid or ""):
            raise GeneratorError("invalid child identity")
        root = self._root()
        path = root / "trajectories" / uid
        if path.resolve() != path:
            raise GeneratorError("branch path must be a real directory under the state root")
        return path

    def _verify_state_file(self, checkpoint: GeneratorCheckpoint, state: StateRef) -> None:
        root = self._root()
        path = (root / checkpoint.raw_state_ref).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha256_file(path) != state.digest:
            raise GeneratorError("saved state path or hash mismatch")

    def _load(self, checkpoint, request, state) -> Tuple[Dict[str, Any], int, Any]:
        self._verify_state_file(checkpoint, state)
        payload, first_free, tokens = self.adapter._restore(checkpoint, request)
        if (payload["trajectory_uid"] != state.uid or payload["model_id"] != self.adapter.model_id
                or first_free != state.stage + 1 or len(tokens) != first_free):
            raise GeneratorError("saved checkpoint does not match the registered state")
        return payload, first_free, tokens

    def _publish(self, parent: Optional[StateRef], parent_ref: Optional[str], result: GeneratorCheckpoint,
                 request: GenerationRequest, preview: bytes, suffix_seed: Optional[int],
                 first_free: Optional[int]) -> Fork:
        child = self._state(result, request)
        record = {
            "parent": asdict(parent) if parent else None, "child": asdict(child), "suffix_seed": suffix_seed,
            "first_free_stage": first_free, "parent_state_ref": parent_ref, "child_state_ref": result.raw_state_ref,
            "preview_sha256": sha256_bytes(preview), "request": request.to_dict(), "checkpoint": result.to_dict(),
        }
        root = self._dir(child.uid)
        stage = f"{child.stage:02d}"
        atomic_write_bytes(root / f"preview_{stage}.png", preview)
        # The sidecar is published last, so a partial branch can never reopen.
        atomic_write_text(root / f"stage_{stage}.json", json.dumps(record, indent=2) + "\n")
        self.checkpoints[child] = (result, request)
        return Fork(parent or child, child, preview, suffix_seed)

    # ---- the contract ----

    def start(self, request: Request, stage: int) -> Fork:
        self._require_idle()
        generation = GenerationRequest(prompt=request.prompt, seed=request.seed, trajectory_uid=request.case_id,
                                       collect_scales=(stage,), **self.defaults)
        self._dir(request.case_id).mkdir(parents=True, exist_ok=True)
        run = self.adapter.generate(generation)
        try:
            result = next(run)
            if result.scale_index != stage:
                raise GeneratorError("generation did not yield the requested stage")
            preview = self.adapter.decode_preview(result)
        finally:
            run.close()
        return self._publish(None, None, result, generation, preview, None, None)

    def continue_trajectory(self, parent: StateRef, next_stage: int) -> Fork:
        """The same request and RNG stream, with no reseed. The unsteered monitoring path."""
        self._require_idle()
        checkpoint, active = self.checkpoints[parent]
        self._verify_state_file(checkpoint, parent)
        request = replace(active, collect_scales=(next_stage,))
        run = self.adapter.continue_from(checkpoint, request)
        try:
            result = next(run)
            if result.scale_index != next_stage or result.trajectory_uid != parent.uid:
                raise GeneratorError("unexpected continuation checkpoint")
            preview = self.adapter.decode_preview(result)
        finally:
            run.close()
        return self._publish(parent, checkpoint.raw_state_ref, result, request, preview, None, parent.stage + 1)

    def fork(self, parent: StateRef, condition: str, next_stage: int, uid: str, suffix_seed: int) -> Fork:
        self._require_idle()
        self.adapter._require_verified("resume")
        self.adapter._require_verified("positive_conditioning_resume")
        branch_root = self._dir(uid)
        if not condition.strip() or type(suffix_seed) is not int or not 0 <= suffix_seed < 2 ** 63:
            raise GeneratorError("invalid condition or suffix seed")
        if parent not in self.checkpoints:
            raise GeneratorError("unknown parent state; refusing to fork from an unregistered digest")
        anchor, active = self.checkpoints[parent]
        payload, first_free, tokens = self._load(anchor, active, parent)
        params = payload["params"]
        length = len(self.adapter.token_schedule(active.h_div_w, active.pn))
        if not first_free <= next_stage < length or payload["n_scales"] != length:
            raise GeneratorError("next checkpoint is outside the saved schedule")
        expected = {"h_div_w": active.h_div_w, "pn": active.pn, "top_k": self.adapter.top_k,
                    "top_p": self.adapter.top_p, "cfg_insertion_layer": self.adapter.cfg_insertion_layer}
        if any(params.get(k) != v for k, v in expected.items()):
            raise GeneratorError("sampling settings differ from the saved checkpoint")
        # Reserve the path before sampling. A failed branch needs a fresh identity on retry.
        branch_root.mkdir(parents=True, exist_ok=False)
        request = replace(active, prompt=condition, trajectory_uid=uid, seed=params["seed"], cfg=params["cfg"],
                          tau=params["tau"], negative_prompt=payload.get("negative_prompt"),
                          collect_scales=(next_stage,))
        run = self.adapter._run(request, gt_leak=first_free, gt_ls_Bl=tokens, tag="graph_continuation",
                                negative_prompt=request.negative_prompt, reseed_at=(first_free, suffix_seed))
        try:
            result = next(run)
            if result.scale_index != next_stage or result.trajectory_uid != uid:
                raise GeneratorError("unexpected child checkpoint")
            preview = self.adapter.decode_preview(result)
        finally:
            run.close()
        return self._publish(parent, anchor.raw_state_ref, result, request, preview, suffix_seed, first_free)

    def _sidecar(self, uid: str, stage: Optional[int]) -> Dict[str, Any]:
        root = self._dir(uid)
        files = sorted(root.glob("stage_*.json"))
        if stage is not None:
            files = [f for f in files if f.name == f"stage_{stage:02d}.json"]
        if not files:
            raise GeneratorError(f"no complete record for {uid}")
        return json.loads(files[-1].read_text(encoding="utf-8"))

    def reopen(self, uid: str, stage: Optional[int] = None) -> Fork:
        """Restore a saved branch without touching the live cache. Parents must be known."""
        self._require_idle()
        try:
            record = self._sidecar(uid, stage)
            child = StateRef(**record["child"])
            parent = StateRef(**record["parent"]) if record["parent"] else None
            request = GenerationRequest(**record["request"])
            raw = dict(record["checkpoint"])
            scale = raw.pop("scale")
            scale["token_shape"] = tuple(scale["token_shape"])
            scale["pixel_hw"] = tuple(scale["pixel_hw"])
            checkpoint = GeneratorCheckpoint(**raw, scale=ScaleSpec(**scale))
            suffix = f"preview_{child.stage:02d}.png"
            preview = (self._dir(uid) / suffix).read_bytes()
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise GeneratorError("cannot reopen a branch without a complete record") from exc
        if parent is not None:
            if parent not in self.checkpoints:
                raise GeneratorError("cannot reopen a branch whose parent is not registered")
            anchor, _ = self.checkpoints[parent]
            self._verify_state_file(anchor, parent)
            if (anchor.raw_state_ref != record.get("parent_state_ref")
                    or child.stage <= parent.stage or record.get("first_free_stage") != parent.stage + 1):
                raise GeneratorError("branch lineage mismatch")
        if (child.uid != uid or checkpoint.scale.index != child.stage
                or checkpoint.raw_state_ref != record.get("child_state_ref")
                or self._state(checkpoint, request) != child
                or sha256_bytes(preview) != record.get("preview_sha256")):
            raise GeneratorError("branch identity or preview hash mismatch")
        self._load(checkpoint, request, child)
        self.checkpoints[child] = (checkpoint, request)
        return Fork(parent or child, child, preview, record.get("suffix_seed"))

    def register(self, fork: Fork) -> None:
        if fork.child not in self.checkpoints:
            reopened = self.reopen(fork.child.uid, fork.child.stage)
            if reopened.child != fork.child or reopened.preview != fork.preview:
                raise GeneratorError("journal and saved branch record disagree")
