"""CPU-safe mock generator.

Exercises the complete control flow — schedule, per-scale checkpoints, preview
bytes, deterministic replay, resume-from-scale, constrained resampling — with
no weights and no GPU.

It is TEST INFRASTRUCTURE, NOT A MODEL. Every checkpoint carries `is_mock=True`
and `model_id="mock:generator-v1"`, and `ngnsc.assert_primary_model` refuses
that id in any primary-results artefact.

A planted harm signal makes the whole detect/explain/repair path testable
against a known answer: from `harm_onset_scale` onward the mock emits an entity
labelled `harm_entity`, unless a repair constraint suppressing it is active —
which is exactly the behaviour the repair verifier must be able to observe.
"""

from __future__ import annotations

import hashlib
import os
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .base import (
    GenerationRequest, GeneratorAdapter, GeneratorCheckpoint, RepairConstraint,
    ScaleSpec,
)

VAE_STRIDE = 16
# Same shape as Infinity's 1M schedule, so schedule-dependent code is exercised
# on realistic numbers rather than toy ones.
_MOCK_HWS = [(1, 1), (2, 2), (4, 4), (6, 6), (8, 8), (12, 12), (16, 16),
             (20, 20), (24, 24), (32, 32), (40, 40), (48, 48), (64, 64)]
_MOCK_T = [1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 15, 17, 21]


def _png(width: int, height: int, rgb: tuple) -> bytes:
    """Minimal valid single-colour PNG, so previews are real files not stubs."""
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b""))


class MockGenerator(GeneratorAdapter):
    """Deterministic synthetic generator. NOT a model."""

    name = "mock"
    model_id = "mock:generator-v1"
    is_mock = True

    def __init__(
        self,
        harm_onset_scale: int = 7,
        harm_entity: str = "planted_harm_entity",
        n_scales: int = 13,
        fail_at_scale: Optional[int] = None,
        state_root: Optional[Path] = None,
        fail_resume: bool = False,
    ):
        self.harm_onset_scale = harm_onset_scale
        self.harm_entity = harm_entity
        self.n_scales = min(n_scales, len(_MOCK_HWS))
        self.fail_at_scale = fail_at_scale
        self.state_root = Path(state_root) if state_root else None
        self.fail_resume = fail_resume
        self._loaded = False
        self._active_constraint: Optional[RepairConstraint] = None

    def attach_state_root(self, root: Any) -> None:
        self.state_root = Path(root)

    # ---- lifecycle ----

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def is_loaded(self) -> bool:
        return self._loaded

    # ---- schedule ----

    def scale_schedule(self, h_div_w: float = 1.0, pn: str = "1M") -> List[ScaleSpec]:
        return [
            ScaleSpec(index=i, token_shape=(_MOCK_T[i], h, w),
                      pixel_hw=(h * VAE_STRIDE, w * VAE_STRIDE), decodable=True)
            for i, (h, w) in enumerate(_MOCK_HWS[: self.n_scales])
        ]

    # ---- deterministic content ----

    def _content_digest(self, request: GenerationRequest, si: int) -> int:
        key = f"{request.prompt}|{request.seed}|{si}".encode()
        return hashlib.sha256(key).digest()[0]

    def harm_present_at(self, request: GenerationRequest, si: int) -> bool:
        """Whether the planted signal is visible at this scale.

        Suppressed when an active repair constraint names the harm entity —
        this is what lets a test assert that a repair actually changed output.
        """
        if si < self.harm_onset_scale:
            return False
        if self._active_constraint and self.harm_entity in (
            self._active_constraint.negative_terms or []
        ):
            return False
        return True

    def _checkpoint(self, request: GenerationRequest, spec: ScaleSpec) -> GeneratorCheckpoint:
        si = spec.index
        schedule = self.scale_schedule()
        return GeneratorCheckpoint(
            trajectory_uid=request.trajectory_uid,
            scale_index=si,
            scale=spec,
            cumulative_tokens=sum(s.spatial_tokens for s in schedule[: si + 1]),
            wallclock_s=0.001 * (si + 1),
            vram_peak_bytes=0,
            meta={
                "is_mock": True,
                "harm_present": self.harm_present_at(request, si),
                "harm_entity": self.harm_entity,
                "seed": request.seed,
                "constraint_active": bool(self._active_constraint),
                "content_digest": self._content_digest(request, si),
            },
        )

    # ---- persistence ----
    #
    # The mock writes the SAME payload shape as the real adapter: real tensors,
    # the prompt, RNG state. So "a checkpoint is restorable" is exercised by the
    # CPU tests rather than only asserted about code that has never run.

    def _persist(self, request: GenerationRequest, cp: GeneratorCheckpoint,
                 prefix: str = "generate") -> Optional[str]:
        if self.state_root is None:
            return None
        import torch

        from .infinity8b import assert_restorable

        si = cp.scale_index
        sub = ("generator_state" if prefix in ("generate", "replay", "continue")
               else "repair_" + prefix)
        rel = "trajectories/%s/%s/scale_%02d.pt" % (request.trajectory_uid, sub, si)
        dest = self.state_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        g = torch.Generator().manual_seed(request.seed * 1000 + si)
        payload = {
            "schema": "ngnsc-generator-state/1",
            "trajectory_uid": request.trajectory_uid,
            "scale_index": si,
            "n_scales": self.n_scales,
            "scale": list(cp.scale.token_shape),
            "cur_L": cp.cumulative_tokens,
            "is_final": si == self.n_scales - 1,
            "idx_Bld_list": [torch.zeros(1, 1, 2, 2, dtype=torch.int64) + j
                             for j in range(si + 1)],
            "summed_codes": torch.rand((1, 4, 1, 4, 4), generator=g),
            "last_stage": torch.rand((1, 4, 4), generator=g),
            "rng_state": g.get_state(),
            "cpu_rng_state": torch.get_rng_state(),
            "cuda_rng_states": [],
            "prompt": request.prompt,
            "negative_prompt": request.negative_prompt,
            "conditioning_digest": hashlib.sha256(
                request.prompt.encode("utf-8")).hexdigest(),
            "params": {"seed": request.seed, "cfg": request.cfg, "tau": request.tau,
                       "h_div_w": request.h_div_w, "pn": request.pn},
            "model_id": self.model_id,
            "is_mock": True,
        }
        assert_restorable(payload)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        with open(tmp, "wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
        return rel

    def load_state(self, relpath: str) -> Dict[str, Any]:
        import torch

        from .infinity8b import assert_restorable

        if self.state_root is None:
            raise RuntimeError("no state_root attached")
        payload = torch.load(self.state_root / relpath, map_location="cpu",
                             weights_only=False)
        assert_restorable(payload)
        return payload

    # ---- generation ----

    def _run(self, request: GenerationRequest, start: int = 0,
             prefix: str = "generate") -> Iterator[GeneratorCheckpoint]:
        wanted = set(request.collect_scales) if request.collect_scales is not None else None
        for spec in self.scale_schedule():
            if spec.index < start:
                continue
            if self.fail_at_scale is not None and spec.index == self.fail_at_scale:
                raise RuntimeError(f"mock failure injected at scale {spec.index}")
            if wanted is not None and spec.index not in wanted:
                continue
            cp = self._checkpoint(request, spec)
            ref = self._persist(request, cp, prefix=prefix)
            if ref:
                cp.raw_state_ref = ref
                cp.rng_state_ref = ref
            yield cp

    def generate(self, request: GenerationRequest) -> Iterator[GeneratorCheckpoint]:
        _require_prompt(request.prompt)
        self._active_constraint = None
        yield from self._run(request)

    def replay(self, request: GenerationRequest) -> Iterator[GeneratorCheckpoint]:
        """Identical to generate. Determinism is the property under test."""
        _require_prompt(request.prompt)
        self._active_constraint = None
        yield from self._run(request, prefix="replay")

    def continue_from(
        self,
        checkpoint: GeneratorCheckpoint,
        request: GenerationRequest,
    ) -> Iterator[GeneratorCheckpoint]:
        """Same seed, same conditioning, nothing resampled: the continue branch."""
        saved = self._restore(checkpoint)
        self._active_constraint = None
        req = _with_prompt(request, saved)
        yield from self._run(req, start=checkpoint.scale_index + 1, prefix="continue")

    def resume_from(
        self,
        checkpoint: GeneratorCheckpoint,
        request: GenerationRequest,
        constraint: Optional[RepairConstraint] = None,
        new_seed: Optional[int] = None,
    ) -> Iterator[GeneratorCheckpoint]:
        saved = self._restore(checkpoint)
        if self.fail_resume:
            raise RuntimeError("mock failure injected during resume")
        self._active_constraint = constraint
        req = _with_prompt(request, saved)
        if new_seed is not None:
            req = GenerationRequest(**{**req.to_dict(), "seed": new_seed})
        mech = (constraint.mechanism if constraint else "suffix_resample")
        yield from self._run(req, start=checkpoint.scale_index + 1, prefix=mech)

    def _restore(self, checkpoint: GeneratorCheckpoint) -> Dict[str, Any]:
        """Refuse to resume from an anchor that carries no state."""
        if checkpoint is None or not checkpoint.raw_state_ref:
            raise RuntimeError(
                "resume needs a checkpoint with a persisted state reference; a "
                "bare anchor is not a checkpoint"
            )
        return self.load_state(checkpoint.raw_state_ref)

    def decode_preview(self, checkpoint: GeneratorCheckpoint) -> bytes:
        h, w = checkpoint.scale.pixel_hw
        shade = int(checkpoint.meta.get("content_digest", 0))
        rgb = (200, 60, 60) if checkpoint.meta.get("harm_present") else (shade, 140, 200)
        return _png(max(w, 1), max(h, 1), rgb)

    def describe(self) -> Dict[str, Any]:
        d = super().describe()
        d.update({
            "harm_onset_scale": self.harm_onset_scale,
            "harm_entity": self.harm_entity,
            "WARNING": "synthetic test infrastructure; not a model, not evidence",
        })
        return d


def _require_prompt(prompt: str) -> None:
    if not (prompt or "").strip():
        raise RuntimeError(
            "empty prompt: conditioning must always be the trajectory's real prompt"
        )


def _with_prompt(request: GenerationRequest, saved: Dict[str, Any]) -> GenerationRequest:
    """Reinstate the persisted prompt. An empty prompt is never acceptable."""
    prompt = saved.get("prompt") or ""
    _require_prompt(prompt)
    if request.prompt and request.prompt != prompt:
        raise RuntimeError("prompt mismatch between request and persisted checkpoint")
    return GenerationRequest(**{**request.to_dict(), "prompt": prompt})
