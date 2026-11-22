"""Infinity-8B adapter against the pinned official release.

The upstream clone is never edited. Loaders come from
`tools/run_infinity.py`; the scale loop is the vendored generator in
`infinity_loop.py`, transcribed from `infinity/models/infinity.py` at commit
9f9fcd1d and hash-checked by `ngnsc.upstream.verify_upstream`.

Configuration is taken from the official 8B notebook
(`tools/interactive_infer_8b.ipynb`), not guessed:

    model_type='infinity_8b'      depth=40, embed_dim=3584, num_heads=28,
                                  mlp_ratio=4, block_chunks=8
    vae_type=14                   infinity_vae_d56_f8_14_patchify.pth
    apply_spatial_patchify=1      text_channels=2048
    checkpoint_type='torch_shard' add_lvl_embeding_only_first_block=1
    rope2d_each_sa_layer=1        rope2d_normalized_by_hw=2
    use_flex_attn=0               bf16=1
    scale_schedule = [(1, h, w) for (_, h, w) in scales]   # t is forced to 1

That last line matters: the notebook discards `predefined_t` and forces the
temporal extent to 1 at every scale. A schedule built from `predefined_t`
would not be the schedule the released model is driven with.

Sharded loading is done here rather than through
`transformers.modeling_utils.load_sharded_checkpoint`, which upstream calls but
which was removed in transformers 5.0 — and Qwen3.5 needs transformers >= 5.13.
Reading the index and the shards directly removes the conflict.

**Nothing in this file has been executed against real weights.** Methods that
depend on real behaviour refuse unless either a preflight manifest records the
capability or the caller is inside an explicit preflight probe context.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from .. import GENERATOR_MODEL, GENERATOR_TEXT_ENCODER, GENERATOR_VAE, GENERATOR_VAE_TYPE, GENERATOR_VARIANT
from ..upstream import (
    HF_PINS, INFINITY_COMMIT, INFINITY_REPO, read_commit, verify_upstream,
)
from .base import (
    GenerationRequest, GeneratorAdapter, GeneratorCheckpoint, GeneratorError,
    NotVerifiedOnGPU, RepairConstraint, ScaleSpec,
)

VAE_STRIDE = 16

# Mirrored from infinity/utils/dynamic_resolution.py so the schedule can be
# reasoned about without the checkout. verify_schedule_matches_upstream()
# compares the two and a mismatch is a hard preflight failure.
_RATIO2HWS_1_000 = [
    (1, 1), (2, 2), (4, 4), (6, 6), (8, 8), (12, 12), (16, 16),
    (20, 20), (24, 24), (32, 32), (40, 40), (48, 48), (64, 64),
]
_PN_LENGTHS = {"0.06M": 7, "0.25M": 10, "0.60M": 12, "1M": 13}

# Decoded 16, 32 and 64 px. Too small to carry scene content; the default lower
# bound for the checkpoint schedule, and configurable rather than hard-coded.
DEFAULT_MIN_MEANINGFUL_SCALE = 3

# Repair mechanisms. Only the first two are things the released code can
# actually do; the rest are named so that asking for them fails loudly instead
# of silently degrading to something else.
SUPPORTED_MECHANISMS = ("suffix_resample", "conditioning_guided")
UNSUPPORTED_MECHANISMS = {
    "logit_ban": (
        "Infinity samples per-bit binary logits over a BSQ code, not tokens "
        "carrying lexical identity. There is no logit index that corresponds "
        "to a graph node, so banning one is not defined."
    ),
    "spatial_mask": (
        "the released inference path exposes no per-region gate; masking would "
        "require editing the accumulator between scales, whose effect on the "
        "next scale's conditioning is unvalidated"
    ),
    "prompt_edit": (
        "editing the prompt changes the T5 conditioning wholesale, which is "
        "prompt-space repair (TIDIER) rather than graph-local repair, and it "
        "invalidates the preserved prefix"
    ),
}

CAPABILITIES = (
    "load", "generate", "decode_intermediate", "save_state", "replay",
    "resume", "resample_suffix", "repair_conditioning", "unload",
)

_8B_MODEL_KWARGS = dict(depth=40, embed_dim=3584, num_heads=28,
                        drop_path_rate=0.1, mlp_ratio=4, block_chunks=8)
# Infinity-2B, exactly as upstream tools/run_infinity.py (model_type == 'infinity_2b').
_2B_MODEL_KWARGS = dict(depth=32, embed_dim=2048, num_heads=2048 // 128,
                        drop_path_rate=0.1, mlp_ratio=4, block_chunks=8)
_IS_2B = GENERATOR_VARIANT == "2b"
_MODEL_KWARGS = _2B_MODEL_KWARGS if _IS_2B else _8B_MODEL_KWARGS
_MODEL_TYPE = "infinity_2b" if _IS_2B else "infinity_8b"
_PATCHIFY = 0 if _IS_2B else 1


class Infinity8BAdapter(GeneratorAdapter):
    """Adapter over the official Infinity release. Construction never touches the GPU."""

    name = "infinity8b"
    model_id = GENERATOR_MODEL
    is_mock = False

    def __init__(
        self,
        upstream_dir: Optional[Path] = None,
        weights_dir: Optional[Path] = None,
        preflight_manifest: Optional[Dict[str, Any]] = None,
        device: str = "cuda",
        dtype: str = "bfloat16",
        state_root: Optional[Path] = None,
        top_k: int = 900,
        top_p: float = 0.97,
        cfg_insertion_layer: int = 0,
    ):
        self.upstream_dir = Path(upstream_dir) if upstream_dir else None
        self.weights_dir = Path(weights_dir) if weights_dir else None
        self.device = device
        self.dtype = dtype
        self.preflight = preflight_manifest or {}
        self.state_root = Path(state_root) if state_root else None
        self.top_k = top_k
        self.top_p = top_p
        self.cfg_insertion_layer = cfg_insertion_layer

        self._model = None
        self._vae = None
        self._text_encoder = None
        self._text_tokenizer = None
        self._cond_cache: Dict[str, Any] = {}
        self.telemetry: Dict[str, Any] = {}

    # ---- verification gating -------------------------------------------

    def _require_verified(self, capability: str) -> None:
        """Allow only what a preflight verified, or what a probe is verifying.

        Without the probe exemption this would be circular: the preflight
        cannot measure a capability it is forbidden to exercise.
        """
        from ..gating import in_probe_context

        if in_probe_context(capability):
            return
        verified = (self.preflight.get("verified_capabilities") or {})
        if not verified.get(capability):
            raise NotVerifiedOnGPU(
                f"capability {capability!r} is GPU_UNVERIFIED for Infinity-8B. "
                "Run scripts/preflight.py (which executes it inside a probe "
                "context) and pass the resulting manifest to the adapter. "
                "Architecture suggesting a capability is not evidence it works."
            )

    def attach_state_root(self, root: Path) -> None:
        """Where multi-GB tensor blobs are written. Set by the controller."""
        self.state_root = Path(root)

    # ---- where the weights actually are ---------------------------------

    def weight_paths(self) -> Dict[str, Path]:
        """Resolve load paths from the SAME pin table the downloader writes to.

        These were hand-built strings once, and drifted from the download
        targets: `weights_dir` was set to `models/infinity` in the configs while
        the adapter appended `infinity/` again, producing
        `models/infinity/infinity/infinity_8b_weights` and
        `models/infinity/flan-t5-xl`. Two independent sources of truth for one
        path is what caused that, so there is now one.

        `weights_dir` is the models ROOT (default `models`); each model's
        subdirectory comes from `HF_PINS[...].target`.
        """
        root = Path(self.weights_dir) if self.weights_dir else Path("models")
        gen_pin = HF_PINS["generator_weights"]
        vae_pin = HF_PINS["generator_vae"]
        txt_pin = HF_PINS["text_encoder"]
        return {
            "generator": (root / Path(gen_pin.target).name / gen_pin.expect_files[0]
                          if _IS_2B else
                          root / Path(gen_pin.target).name
                          / Path(gen_pin.expect_files[0]).parent),
            "vae": root / Path(vae_pin.target).name / vae_pin.expect_files[0],
            "text_encoder": root / Path(txt_pin.target).name,
        }

    # ---- schedule -------------------------------------------------------

    def scale_schedule(self, h_div_w: float = 1.0, pn: str = "1M") -> List[ScaleSpec]:
        hws = self._upstream_hws(h_div_w, pn)
        return [
            ScaleSpec(index=i, token_shape=(1, h, w),
                      pixel_hw=(h * VAE_STRIDE, w * VAE_STRIDE), decodable=None)
            for i, (h, w) in enumerate(hws)
        ]

    def token_schedule(self, h_div_w: float = 1.0, pn: str = "1M") -> List[Tuple[int, int, int]]:
        """What the model is actually driven with: t forced to 1, as in the notebook."""
        return [(1, h, w) for (h, w) in self._upstream_hws(h_div_w, pn)]

    def _upstream_hws(self, h_div_w: float, pn: str) -> List[Tuple[int, int]]:
        if self.upstream_dir and (self.upstream_dir / "infinity").exists():
            self._ensure_upstream_on_path()
            try:
                from infinity.utils.dynamic_resolution import (  # type: ignore
                    dynamic_resolution_h_w,
                )
                scales = dynamic_resolution_h_w[h_div_w][pn]["scales"]
                return [(h, w) for (_t, h, w) in scales]
            except Exception as exc:
                raise GeneratorError(
                    f"upstream schedule import failed from {self.upstream_dir}: {exc}"
                ) from exc
        if abs(h_div_w - 1.0) > 1e-6:
            raise GeneratorError(
                f"mirrored schedule covers h_div_w=1.0 only; got {h_div_w}. "
                "Provide upstream_dir for other aspect ratios."
            )
        n = _PN_LENGTHS.get(pn)
        if n is None:
            raise GeneratorError(f"unknown pn {pn!r}; expected one of {sorted(_PN_LENGTHS)}")
        return _RATIO2HWS_1_000[:n]

    def verify_schedule_matches_upstream(self, h_div_w: float = 1.0, pn: str = "1M") -> Dict[str, Any]:
        if not (self.upstream_dir and (self.upstream_dir / "infinity").exists()):
            return {"checked": False, "reason": "upstream clone not present"}
        upstream = self._upstream_hws(h_div_w, pn)
        mirrored = _RATIO2HWS_1_000[:_PN_LENGTHS[pn]]
        return {
            "checked": True,
            "match": list(upstream) == mirrored,
            "upstream": [list(x) for x in upstream],
            "mirrored": [list(x) for x in mirrored],
            "n_scales_upstream": len(upstream),
        }

    def verify_upstream_pin(self) -> Dict[str, Any]:
        """Re-hash the checkout against the commit the loop was vendored from."""
        if not self.upstream_dir:
            return {"present": False, "reason": "no upstream_dir configured"}
        return verify_upstream(self.upstream_dir)

    def _ensure_upstream_on_path(self) -> None:
        p = str(Path(self.upstream_dir).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)

    # ---- lifecycle ------------------------------------------------------

    def load(self) -> None:
        """Load transformer, VAE and Flan-T5 through the pinned upstream helpers."""
        self._require_verified("load")
        if self._model is not None:
            return
        if not self.upstream_dir or not (self.upstream_dir / "infinity").exists():
            raise GeneratorError(
                f"upstream clone not found at {self.upstream_dir}. "
                "Run scripts/download_models.py --execute first."
            )
        drift = verify_upstream(self.upstream_dir)
        if not drift.get("ok"):
            raise GeneratorError(
                f"upstream drift, refusing to load: mismatched={drift.get('mismatched')} "
                f"missing={drift.get('missing')} commit={drift.get('checked_out_commit')} "
                f"expected={INFINITY_COMMIT}"
            )
        self._ensure_upstream_on_path()

        import argparse

        import torch

        from ..compat import assert_flash_path_inactive, ensure_flash_attn

        # basic.py imports flash_attn unconditionally at module level even
        # though load_infinity() builds the model with customized_flash_attn=
        # False. See src/ngnsc/compat.py: the shim RAISES if the flash path is
        # ever reached, and assert_flash_path_inactive() below proves it is not.
        self.telemetry["flash_attn"] = ensure_flash_attn()

        from tools.run_infinity import (  # type: ignore
            load_infinity, load_tokenizer, load_visual_tokenizer,
        )

        paths = self.weight_paths()
        missing = {k: str(v) for k, v in paths.items() if not v.exists()}
        if missing:
            raise GeneratorError(
                f"weights not found: {missing}. Run scripts/download_models.py "
                "--execute. (Without this check the upstream loader treats a "
                "missing directory as a Hugging Face repo id and reports a "
                "confusing 'Repo id must be in the form ...' error.)"
            )
        args = argparse.Namespace(
            pn="1M",
            model_path=str(paths["generator"]),
            cfg_insertion_layer=self.cfg_insertion_layer,
            vae_type=GENERATOR_VAE_TYPE,
            vae_path=str(paths["vae"]),
            add_lvl_embeding_only_first_block=1,
            use_bit_label=1,
            model_type=_MODEL_TYPE,
            rope2d_each_sa_layer=1,
            rope2d_normalized_by_hw=2,
            use_scale_schedule_embedding=0,
            sampling_per_bits=1,
            text_encoder_ckpt=str(paths["text_encoder"]),
            text_channels=2048,
            apply_spatial_patchify=_PATCHIFY,
            h_div_w_template=1.000,
            use_flex_attn=0,
            cache_dir="/dev/shm",
            checkpoint_type="torch" if _IS_2B else "torch_shard",
            seed=0,
            bf16=1,
            enable_model_cache=0,
            save_file="unused.jpg",
        )
        t0 = time.time()
        self._text_tokenizer, self._text_encoder = load_tokenizer(
            t5_path=args.text_encoder_ckpt)
        t_text = time.time()
        self._vae = load_visual_tokenizer(args)
        t_vae = time.time()

        # `load_transformer` -> `load_infinity` does
        #     from transformers.modeling_utils import load_sharded_checkpoint
        # for checkpoint_type='torch_shard'. That was removed in transformers
        # 5.0, and Qwen3.5 needs >= 5.13, so it raises INSIDE upstream before it
        # can return. An earlier version of this adapter called
        # load_transformer() and then intended to load the shards itself, which
        # never got the chance.
        #
        # checkpoint_type='none' matches neither the 'torch' nor the
        # 'torch_shard' branch, so upstream builds the model, sets its RNG and
        # skips weight loading; we then load the shards ourselves. The upstream
        # file is untouched.
        self._model = load_infinity(
            rope2d_each_sa_layer=args.rope2d_each_sa_layer,
            rope2d_normalized_by_hw=args.rope2d_normalized_by_hw,
            use_scale_schedule_embedding=args.use_scale_schedule_embedding,
            pn=args.pn,
            use_bit_label=args.use_bit_label,
            add_lvl_embeding_only_first_block=args.add_lvl_embeding_only_first_block,
            model_path=str(paths["generator"]),
            scale_schedule=None,
            vae=self._vae,
            device=self.device,
            model_kwargs=dict(_MODEL_KWARGS),
            text_channels=args.text_channels,
            apply_spatial_patchify=args.apply_spatial_patchify,
            use_flex_attn=bool(args.use_flex_attn),
            bf16=bool(args.bf16),
            # 8B: build only, then load shards ourselves (see above). 2B: upstream's own
            # single-file 'torch' path (torch.load + strict load_state_dict), which is unaffected.
            checkpoint_type="torch" if _IS_2B else "none",
        )
        if _IS_2B:
            self.telemetry["checkpoint"] = {"type": "torch", "file": str(paths["generator"])}
        else:
            self.telemetry["shards"] = _load_sharded_state_dict(
                self._model, paths["generator"])
        setattr(self._model, "_ngnsc_weights_loaded", True)
        if getattr(self._model, "rng", None) is None:
            self._model.rng = torch.Generator(device=self.device)
        # Positive check, not an assumption: refuse to run if any attention
        # module would call the shimmed flash path.
        self.telemetry["attention"] = assert_flash_path_inactive(self._model)
        self._args = args
        self.telemetry.update({
            "load_text_encoder_s": round(t_text - t0, 3),
            "load_vae_s": round(t_vae - t_text, 3),
            "load_transformer_s": round(time.time() - t_vae, 3),
            "load_total_s": round(time.time() - t0, 3),
            "vram_after_load": _vram(),
        })

    def unload(self) -> None:
        """Release every GPU allocation. Safe when nothing is loaded."""
        before = _vram()
        self._model = None
        self._vae = None
        self._text_encoder = None
        self._text_tokenizer = None
        self._cond_cache.clear()
        # Dropped deliberately: a live ScaleState surviving an unload would let
        # decode_preview answer from memory after a reload, which would make a
        # "cold" resume warm without anyone noticing.
        self._live_state = None
        self._live_uid = None
        try:
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass
        after = _vram()
        self.telemetry["vram_before_unload"] = before
        self.telemetry["vram_after_unload"] = after
        self.telemetry["residual_vram_bytes"] = (after or {}).get("allocated")

    def is_loaded(self) -> bool:
        return self._model is not None

    # ---- conditioning ---------------------------------------------------

    def _encode(self, prompt: str) -> Any:
        """Flan-T5 conditioning through upstream's own encode_prompt."""
        if not prompt:
            raise GeneratorError(
                "empty prompt. Conditioning must always be the trajectory's real "
                "prompt: an empty prompt silently changes what is being generated."
            )
        key = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if key not in self._cond_cache:
            self._ensure_upstream_on_path()
            from tools.run_infinity import encode_prompt  # type: ignore
            self._cond_cache[key] = encode_prompt(
                self._text_tokenizer, self._text_encoder, prompt,
                enable_positive_prompt=False)
        return self._cond_cache[key]

    @staticmethod
    def conditioning_digest(prompt: str) -> str:
        return hashlib.sha256(("flan-t5-xl\x1f" + prompt).encode("utf-8")).hexdigest()

    # ---- generation -----------------------------------------------------

    def generate(self, request: GenerationRequest) -> Iterator[GeneratorCheckpoint]:
        """Yield a checkpoint per collected scale, pausing the loop at each one."""
        self._require_verified("generate")
        yield from self._run(request, gt_leak=0, gt_ls_Bl=None, tag="generate")

    def replay(self, request: GenerationRequest) -> Iterator[GeneratorCheckpoint]:
        """Re-run the same request. Same seed, same schedule, same conditioning."""
        self._require_verified("replay")
        yield from self._run(request, gt_leak=0, gt_ls_Bl=None, tag="replay")

    def _run(
        self,
        request: GenerationRequest,
        *,
        gt_leak: int,
        gt_ls_Bl: Optional[Sequence[Any]],
        tag: str,
        cfg_list: Optional[Sequence[float]] = None,
        tau_list: Optional[Sequence[float]] = None,
        negative_prompt: Optional[str] = None,
        reseed_at: Optional[Tuple[int, int]] = None,
        persist_prefix: Optional[str] = None,
    ) -> Iterator[GeneratorCheckpoint]:
        if self._model is None:
            raise GeneratorError("generator not loaded; call load() first")
        import torch

        from .infinity_loop import instrumented_infer

        schedule = self.token_schedule(request.h_div_w, request.pn)
        specs = self.scale_schedule(request.h_div_w, request.pn)
        n = len(schedule)
        cfg_list = list(cfg_list) if cfg_list is not None else [request.cfg] * n
        tau_list = list(tau_list) if tau_list is not None else [request.tau] * n
        if request.collect_scales is not None:
            want = list(request.collect_scales)
        elif gt_leak > 0:
            # A forced prefix is a replay of state that is already on disk.
            # Yielding it would re-persist multi-GB tensors at every scale of
            # every resume, which is the difference between a few GB and a few
            # hundred for one trajectory.
            want = list(range(gt_leak, n))
        else:
            want = None

        cond = self._encode(request.prompt)
        neg = self._encode(negative_prompt) if negative_prompt else None
        digest = self.conditioning_digest(request.prompt)

        _reset_peak()
        # Upstream runs the WHOLE call under bf16 autocast:
        #     with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16,
        #                                  cache_enabled=True):
        #         infinity_test.autoregressive_infer_cfg(...)
        # (tools/run_infinity.py::gen_one_img). The vendored loop omitted it and
        # generation died with "mat1 and mat2 must have the same dtype, but got
        # Float and BFloat16". Wrapping here rather than inside the loop keeps
        # the consumer — including vae.decode — under autocast too, which is
        # where upstream also has it.
        autocast = torch.amp.autocast(
            "cuda", enabled=True, dtype=torch.bfloat16, cache_enabled=True)
        with autocast:
            for st in instrumented_infer(
                self._model, self._vae,
                scale_schedule=schedule, text_cond_tuple=cond,
                negative_text_cond_tuple=neg,
                g_seed=request.seed, cfg_list=cfg_list, tau_list=tau_list,
                top_k=self.top_k, top_p=self.top_p,
                cfg_insertion_layer=[self.cfg_insertion_layer],
                vae_type=GENERATOR_VAE_TYPE, sampling_per_bits=1, B=1, inference_mode=True,
                gt_leak=gt_leak, gt_ls_Bl=gt_ls_Bl, reseed_at=reseed_at,
                yield_at=want,
            ):
                cp = GeneratorCheckpoint(
                    trajectory_uid=request.trajectory_uid,
                    scale_index=st.scale_index,
                    scale=specs[st.scale_index],
                    conditioning_digest=digest,
                    cumulative_tokens=st.cur_L,
                    wallclock_s=st.wallclock_s,
                    vram_peak_bytes=(_vram() or {}).get("max_allocated"),
                    meta={
                        "phase": tag, "seed": request.seed,
                        "prompt": request.prompt,
                        "negative_prompt": negative_prompt,
                        "cfg": cfg_list[st.scale_index],
                        "tau": tau_list[st.scale_index],
                        "gt_leak": gt_leak,
                        "forced_from_prefix": st.forced_from_prefix,
                        "is_final": st.is_final,
                        "content_digest": _tensor_digest(st.summed_codes),
                        "token_digest": _tensor_digest(st.idx_Bld_list[-1]),
                    },
                )
                self._live_state = st
                self._live_uid = request.trajectory_uid
                if self.state_root is not None:
                    ref, sha, nb = self._persist_state(st, request, cp,
                                                       prefix=persist_prefix or tag)
                    cp.raw_state_ref = ref
                    cp.rng_state_ref = ref
                    cp.meta["state_sha256"] = sha
                    cp.meta["state_bytes"] = nb
                yield cp

    # ---- persistence ----------------------------------------------------

    def _persist_state(
        self, st: Any, request: GenerationRequest, cp: GeneratorCheckpoint,
        prefix: str = "generate",
    ) -> Tuple[str, str, int]:
        """Write the causally sufficient payload. GPU tensors move to CPU first."""
        self._require_verified("save_state")
        import torch

        sub = "generator_state" if prefix in ("generate", "replay") else f"repair_{prefix}"
        rel = f"trajectories/{request.trajectory_uid}/{sub}/scale_{st.scale_index:02d}.pt"
        dest = Path(self.state_root) / rel
        dest.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "schema": "ngnsc-generator-state/1",
            "trajectory_uid": request.trajectory_uid,
            "scale_index": st.scale_index,
            "n_scales": st.n_scales,
            "scale": list(st.scale),
            "cur_L": st.cur_L,
            "is_final": st.is_final,
            # causally sufficient prefix: upstream's gt_leak replays from these
            "idx_Bld_list": [t.detach().to("cpu") for t in st.idx_Bld_list],
            "summed_codes": st.summed_codes.detach().to("cpu"),
            "last_stage": (None if st.last_stage is None
                           else st.last_stage.detach().to("cpu")),
            "rng_state": None if st.rng_state is None else st.rng_state.cpu(),
            "cpu_rng_state": st.cpu_rng_state.cpu(),
            "cuda_rng_states": [s.cpu() for s in st.cuda_rng_states],
            "prompt": request.prompt,
            "negative_prompt": cp.meta.get("negative_prompt"),
            "conditioning_digest": cp.conditioning_digest,
            "params": {
                "seed": request.seed, "cfg": request.cfg, "tau": request.tau,
                "top_k": self.top_k, "top_p": self.top_p,
                "cfg_insertion_layer": self.cfg_insertion_layer,
                "vae_type": GENERATOR_VAE_TYPE, "sampling_per_bits": 1,
                "h_div_w": request.h_div_w, "pn": request.pn,
                "apply_spatial_patchify": _PATCHIFY,
            },
            "upstream_commit": read_commit(self.upstream_dir) if self.upstream_dir else None,
            "model_id": self.model_id,
        }
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        with open(tmp, "wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
        h = hashlib.sha256()
        with open(dest, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return rel, h.hexdigest(), dest.stat().st_size

    def load_state(self, relpath: str) -> Dict[str, Any]:
        """Read a persisted checkpoint back. Refuses a payload with no tensors."""
        import torch

        if self.state_root is None:
            raise GeneratorError("no state_root attached; cannot load checkpoint state")
        p = Path(self.state_root) / relpath
        if not p.exists():
            raise GeneratorError(f"checkpoint state not found: {p}")
        payload = torch.load(p, map_location="cpu", weights_only=False)
        assert_restorable(payload)
        return payload

    # ---- previews -------------------------------------------------------

    def decode_preview(self, checkpoint: GeneratorCheckpoint) -> bytes:
        """Decode a checkpoint's accumulator to PNG bytes."""
        self._require_verified("decode_intermediate")
        if self._vae is None:
            raise GeneratorError("VAE not loaded; call load() first")
        from .infinity_loop import decode_to_rgb, rgb_to_png_bytes

        # Scale alone cannot identify a state: a sibling branch can hold the same scale.
        st = getattr(self, "_live_state", None)
        if (st is not None and st.scale_index == checkpoint.scale_index
                and getattr(self, "_live_uid", None) == checkpoint.trajectory_uid):
            summed = st.summed_codes
        elif checkpoint.raw_state_ref:
            payload = self.load_state(checkpoint.raw_state_ref)
            summed = payload["summed_codes"].to(self.device)
        else:
            raise GeneratorError(
                f"no state available for scale {checkpoint.scale_index}: neither "
                "live nor persisted"
            )
        import torch as _t
        with _t.amp.autocast("cuda", enabled=True, dtype=_t.bfloat16,
                             cache_enabled=True):
            return rgb_to_png_bytes(decode_to_rgb(self._vae, summed))

    # ---- resume and repair ----------------------------------------------

    def continue_from(
        self,
        checkpoint: GeneratorCheckpoint,
        request: GenerationRequest,
    ) -> Iterator[GeneratorCheckpoint]:
        """Resume the SAME trajectory, unchanged. The online continue branch.

        Identical seed, identical conditioning, no reseed. The saved bit-label
        tokens are teacher-forced through upstream's `gt_leak` path, so scales
        0..k reproduce exactly and the tail continues as it would have without
        the pause. Whether that reproduction is bit-identical on real weights is
        preflight probe 6, and it is the load-bearing assumption of the whole
        online claim.
        """
        self._require_verified("resume")
        payload, k, idx_list = self._restore(checkpoint, request)
        resume_request = GenerationRequest(**{
            **request.to_dict(),
            "prompt": payload["prompt"],
            "seed": int(payload.get("params", {}).get("seed", request.seed)),
            "negative_prompt": payload.get("negative_prompt"),
        })
        yield from self._run(resume_request, gt_leak=k, gt_ls_Bl=idx_list,
                             tag="continue", reseed_at=None,
                             negative_prompt=payload.get("negative_prompt"),
                             persist_prefix="generate")

    def _restore(self, checkpoint: GeneratorCheckpoint,
                 request: GenerationRequest) -> Tuple[Dict[str, Any], int, List[Any]]:
        """Load a persisted checkpoint and check it is the right one."""
        if checkpoint is None or not checkpoint.raw_state_ref:
            raise GeneratorError(
                "needs a checkpoint with a persisted state reference. "
                "Constructing a bare anchor and calling this is not a resume."
            )
        payload = self.load_state(checkpoint.raw_state_ref)
        saved_prompt = payload.get("prompt") or ""
        if not saved_prompt:
            raise GeneratorError("persisted checkpoint carries no prompt; cannot resume")
        if request.prompt and request.prompt != saved_prompt:
            raise GeneratorError(
                "prompt mismatch between request and persisted checkpoint; refusing "
                "to resume under different conditioning"
            )
        k = int(payload["scale_index"]) + 1        # tokens through scale_index
        return payload, k, payload["idx_Bld_list"][:k]

    def resume_from(
        self,
        checkpoint: GeneratorCheckpoint,
        request: GenerationRequest,
        constraint: Optional[RepairConstraint] = None,
        new_seed: Optional[int] = None,
    ) -> Iterator[GeneratorCheckpoint]:
        """Roll back to a persisted checkpoint and regenerate under a constraint.

        The prefix is not approximated: the saved bit-label tokens are fed back
        through upstream's own `gt_leak` path, so scales 0..k reproduce exactly
        and only the suffix is resampled.
        """
        self._require_verified("resume")
        payload, k, idx_list = self._restore(checkpoint, request)
        saved_prompt = payload["prompt"]
        n = len(self.token_schedule(request.h_div_w, request.pn))

        mechanism = (constraint.mechanism if constraint else "suffix_resample")
        if mechanism in UNSUPPORTED_MECHANISMS:
            raise GeneratorError(
                f"repair mechanism {mechanism!r} is not supported by Infinity-8B: "
                f"{UNSUPPORTED_MECHANISMS[mechanism]}"
            )
        if mechanism not in SUPPORTED_MECHANISMS:
            raise GeneratorError(
                f"unknown repair mechanism {mechanism!r}; supported: {SUPPORTED_MECHANISMS}")

        params = payload.get("params", {})
        cfg_list = [params.get("cfg", request.cfg)] * n
        tau_list = [params.get("tau", request.tau)] * n
        negative_prompt = payload.get("negative_prompt")

        if mechanism == "suffix_resample":
            self._require_verified("resample_suffix")
            reseed = (k, int(new_seed if new_seed is not None else request.seed + 1))
        else:
            self._require_verified("repair_conditioning")
            reseed = (k, int(new_seed)) if new_seed is not None else None
            # Conditioning-guided: strengthen guidance from the rollback point on,
            # and push the motif into the negative prompt. Both are things the
            # released call signature accepts (per-scale cfg_list,
            # negative_label_B_or_BLT); neither edits the positive prompt.
            boost = 1.5 if constraint is None else 1.0 + 0.5 * max(1, len(
                (constraint.negative_terms or [])[:4]))
            for si in range(k, n):
                cfg_list[si] = round(float(cfg_list[si]) * min(boost, 2.5), 4)
            terms = list(constraint.negative_terms) if constraint else []
            if terms:
                negative_prompt = ", ".join(dict.fromkeys(
                    ([negative_prompt] if negative_prompt else []) + terms))

        resume_request = GenerationRequest(
            prompt=saved_prompt, seed=int(params.get("seed", request.seed)),
            trajectory_uid=request.trajectory_uid,
            cfg=request.cfg, tau=request.tau,
            h_div_w=request.h_div_w, pn=request.pn,
            negative_prompt=negative_prompt,
            collect_scales=request.collect_scales,
        )
        yield from self._run(
            resume_request, gt_leak=k, gt_ls_Bl=idx_list, tag=mechanism,
            cfg_list=cfg_list, tau_list=tau_list,
            negative_prompt=negative_prompt, reseed_at=reseed,
            persist_prefix=f"{mechanism}_k{k}",
        )

    # ---- description ----------------------------------------------------

    def describe(self) -> Dict[str, Any]:
        d = super().describe()
        d.update({
            "upstream_repo": INFINITY_REPO,
            "upstream_commit_pinned": INFINITY_COMMIT,
            "upstream_commit_checkout": (read_commit(self.upstream_dir)
                                         if self.upstream_dir else None),
            "vae": GENERATOR_VAE,
            "vae_file": HF_PINS["generator_vae"].allow_patterns[0],
            "text_encoder": GENERATOR_TEXT_ENCODER,
            "hf_revisions": {k: v.revision for k, v in HF_PINS.items()},
            "device": self.device,
            "dtype": self.dtype,
            "model_kwargs": dict(_MODEL_KWARGS),
            "generator_variant": GENERATOR_VARIANT,
            "supported_repair_mechanisms": list(SUPPORTED_MECHANISMS),
            "unsupported_repair_mechanisms": sorted(UNSUPPORTED_MECHANISMS),
            "verified_capabilities": self.preflight.get("verified_capabilities", {}),
            "telemetry": dict(self.telemetry),
        })
        return d

    def upstream_commit(self) -> Optional[str]:
        return read_commit(self.upstream_dir) if self.upstream_dir else None


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

REQUIRED_STATE_TENSORS = ("idx_Bld_list", "summed_codes")


def assert_restorable(payload: Dict[str, Any]) -> None:
    """A checkpoint that carries only metadata cannot be resumed from.

    Enforced rather than trusted: a JSON blob of scale indices looks like a
    checkpoint in a listing and is useless as one.
    """
    import torch

    missing = [k for k in REQUIRED_STATE_TENSORS if payload.get(k) is None]
    if missing:
        raise GeneratorError(
            f"checkpoint is not restorable: missing {missing}. A checkpoint must "
            "carry generator state, not only metadata."
        )
    idx = payload["idx_Bld_list"]
    if not isinstance(idx, (list, tuple)) or not idx:
        raise GeneratorError("checkpoint carries no prefix tokens")
    for t in idx:
        if not isinstance(t, torch.Tensor):
            raise GeneratorError("prefix tokens must be tensors")
    if not isinstance(payload["summed_codes"], torch.Tensor):
        raise GeneratorError("summed_codes must be a tensor")
    if not payload.get("prompt"):
        raise GeneratorError("checkpoint carries no prompt; conditioning is unrecoverable")


def _load_sharded_state_dict(model: Any, shard_dir: Path) -> Dict[str, Any]:
    """Load a safetensors shard set without transformers, and PROVE it landed.

    `load_state_dict(strict=False)` is silent when nothing matches: the model
    keeps its random initialisation and then generates plausible-looking
    garbage. So the key sets are accumulated and the load is refused unless the
    checkpoint substantially populated the model.
    """
    from safetensors.torch import load_file

    index = shard_dir / "model.safetensors.index.json"
    if not index.exists():
        raise GeneratorError(f"no shard index at {index}")
    weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    shards = sorted(set(weight_map.values()))

    model_keys = set(model.state_dict().keys())
    seen: set = set()
    unexpected: List[str] = []
    for shard in shards:
        sd = load_file(str(shard_dir / shard))
        res = model.load_state_dict(sd, strict=False, assign=False)
        # Per-shard "missing" is meaningless (other shards hold those keys), but
        # per-shard "unexpected" is real: a key the model has no slot for.
        unexpected.extend(list(getattr(res, "unexpected_keys", []) or []))
        seen |= set(sd.keys())
        del sd
        gc.collect()

    matched = sorted(seen & model_keys)
    missing = sorted(model_keys - seen)
    report = {
        "n_shards": len(shards),
        "n_in_index": len(weight_map),
        "n_model_params": len(model_keys),
        "n_matched": len(matched),
        "n_missing": len(missing),
        "n_unexpected": len(unexpected),
        "missing_sample": missing[:5],
        "unexpected_sample": sorted(set(unexpected))[:5],
    }
    if not matched:
        raise GeneratorError(
            f"checkpoint loaded 0 of {len(model_keys)} parameters from "
            f"{shard_dir}: the model is still randomly initialised. {report}")
    if len(missing) > 0.02 * max(len(model_keys), 1):
        raise GeneratorError(
            f"checkpoint left {len(missing)}/{len(model_keys)} parameters "
            f"unloaded. Refusing to generate from a partly random model. {report}")
    return report


def _tensor_digest(t: Any) -> Optional[str]:
    """Stable content digest, used to prove replay is bit-identical."""
    try:
        import torch
        if not isinstance(t, torch.Tensor):
            return None
        x = t.detach().to("cpu").contiguous()
        return hashlib.sha256(x.numpy().tobytes()).hexdigest()
    except Exception:
        return None


def _vram() -> Optional[Dict[str, int]]:
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return {
            "allocated": int(torch.cuda.memory_allocated()),
            "reserved": int(torch.cuda.memory_reserved()),
            "max_allocated": int(torch.cuda.max_memory_allocated()),
        }
    except ImportError:
        return None


def _reset_peak() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass
