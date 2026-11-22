"""Instrumented next-scale loop, vendored from one pinned Infinity commit.

**Integration method, chosen and recorded — not deferred to the GPU host.**

`Infinity.autoregressive_infer_cfg` runs all thirteen scales and returns only
the final image, so it cannot be paused. Three options were considered
(hooks, vendoring, patching upstream). Hooks lose: the accumulator, the RNG and
the per-scale token tensors are all locals, and a forward hook on a submodule
cannot pause the enclosing loop. Patching upstream loses: an edited checkout is
invisible to a reviewer. So the loop body is **transcribed** here as a Python
generator that yields at every scale boundary.

Vendoring is only honest with drift detection. `ngnsc.upstream` records the
sha256 of `infinity/models/infinity.py` at commit 9f9fcd1d; the preflight
re-hashes the checkout and fails if it changed. Everything this file calls —
`add_lvl_embeding`, `block_chunks`, `get_logits`, the sampler,
`vae.quantizer.lfq.indices_to_codes`, `vae.decode` — is the upstream object's
own method. No numerics are reimplemented.

Two properties of the upstream code make genuine online operation possible, and
both are the released behaviour rather than something added here:

  * `summed_codes` is accumulated at the FINAL scale resolution
    (`F.interpolate(codes, size=vae_scale_schedule[-1], ...)`), so
    `vae.decode(summed_codes.squeeze(-3))` is well-typed at every scale.
  * `gt_leak` / `gt_ls_Bl` teacher-force the first `gt_leak` scales from a
    supplied token list. That is upstream's own prefix-forcing mechanism, and
    it is what makes cold resume and rollback exact rather than approximate.

Nothing in this file has been executed against real weights.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------
# the state that crosses a checkpoint boundary
# --------------------------------------------------------------------------


@dataclass
class ScaleState:
    """Everything needed to decode, persist, or continue from one scale.

    `idx_Bld_list` is the causally sufficient part: given those token tensors,
    upstream's own `gt_leak` path reconstructs the prefix exactly. `summed_codes`
    and `last_stage` are carried too so that an in-process resume needs no
    recomputation at all, and so a preview can be decoded without re-running the
    quantizer.
    """

    scale_index: int
    n_scales: int
    scale: Tuple[int, int, int]
    cur_L: int
    summed_codes: torch.Tensor
    last_stage: Optional[torch.Tensor]
    idx_Bld_list: List[torch.Tensor]
    rng_state: Optional[torch.Tensor]
    cpu_rng_state: torch.Tensor
    cuda_rng_states: List[torch.Tensor]
    is_final: bool
    forced_from_prefix: bool = False
    wallclock_s: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def spatial_tokens(self) -> int:
        return int(self.scale[-2]) * int(self.scale[-1])


def capture_rng(model: Any) -> Tuple[Optional[torch.Tensor], torch.Tensor, List[torch.Tensor]]:
    """Snapshot every RNG that can affect the next sample."""
    gen_state = None
    rng = getattr(model, "rng", None)
    if rng is not None:
        gen_state = rng.get_state().clone()
    cpu = torch.get_rng_state().clone()
    cuda: List[torch.Tensor] = []
    if torch.cuda.is_available():
        cuda = [s.clone() for s in torch.cuda.get_rng_state_all()]
    return gen_state, cpu, cuda


def restore_rng(
    model: Any,
    gen_state: Optional[torch.Tensor],
    cpu_state: Optional[torch.Tensor] = None,
    cuda_states: Optional[Sequence[torch.Tensor]] = None,
) -> None:
    rng = getattr(model, "rng", None)
    if rng is not None and gen_state is not None:
        rng.set_state(gen_state.cpu())
    if cpu_state is not None:
        torch.set_rng_state(cpu_state.cpu())
    if cuda_states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states])


# --------------------------------------------------------------------------
# preview decoding
# --------------------------------------------------------------------------


def decode_to_rgb(vae: Any, summed_codes: torch.Tensor) -> np.ndarray:
    """Decode an accumulator to HWC uint8 RGB.

    Mirrors upstream's post-processing (`(img + 1) / 2`, permute, x255, uint8)
    but omits the final `flip(dims=(3,))`, which exists only because upstream
    writes with cv2 and therefore wants BGR.
    """
    with torch.no_grad():
        img = vae.decode(summed_codes.squeeze(-3))
    img = (img + 1) / 2
    img = img.permute(0, 2, 3, 1).mul_(255).clamp_(0, 255).to(torch.uint8)
    return img[0].detach().float().cpu().numpy().astype("uint8")


def rgb_to_png_bytes(arr: np.ndarray) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG", optimize=False)
    return buf.getvalue()


# --------------------------------------------------------------------------
# the loop
# --------------------------------------------------------------------------


def _resolve_cfg_layers(model: Any, cfg_insertion_layer: Sequence[int]) -> Tuple[List[int], bool, bool]:
    """Transcribed from upstream lines 522-534."""
    abs_layers: List[int] = []
    on_logits = on_probs = False
    leng = len(model.unregistered_blocks)
    for item in cfg_insertion_layer:
        if item == 0:
            on_logits = True
        elif item == 1:
            on_probs = True
        elif item < 0:
            if leng + item <= 0:
                raise ValueError(f"cfg_insertion_layer {item} invalid for {leng} blocks")
            abs_layers.append(leng + item)
        else:
            raise ValueError(f"cfg_insertion_layer {item} invalid")
    return abs_layers, on_logits, on_probs


def _set_kv_caching(model: Any, enable: bool, inference_mode: bool) -> None:
    """Transcribed from upstream lines 514-520 / 624-630."""
    from infinity.models.infinity import CrossAttnBlock  # type: ignore

    if inference_mode:
        for b in model.unregistered_blocks:
            (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(enable)
    else:
        for block_chunk_ in model.block_chunks:
            for module in block_chunk_.module.module:
                (module.sa if isinstance(module, CrossAttnBlock) else module.attn).kv_caching(enable)


def instrumented_infer(
    model: Any,
    vae: Any,
    *,
    scale_schedule: Sequence[Tuple[int, int, int]],
    text_cond_tuple: Any,
    negative_text_cond_tuple: Any = None,
    g_seed: Optional[int] = None,
    cfg_list: Optional[Sequence[float]] = None,
    tau_list: Optional[Sequence[float]] = None,
    top_k: int = 900,
    top_p: float = 0.97,
    cfg_insertion_layer: Sequence[int] = (0,),
    vae_type: int = 14,
    sampling_per_bits: int = 1,
    B: int = 1,
    inference_mode: bool = True,
    gt_leak: int = 0,
    gt_ls_Bl: Optional[Sequence[torch.Tensor]] = None,
    resume_rng: Optional[Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[Sequence[torch.Tensor]]]] = None,
    reseed_at: Optional[Tuple[int, int]] = None,
    yield_at: Optional[Sequence[int]] = None,
    on_scale_start: Optional[Callable[[int], None]] = None,
) -> Iterator[ScaleState]:
    """Run the schedule, yielding a `ScaleState` at each requested scale.

    Transcribed from `Infinity.autoregressive_infer_cfg` at the pinned commit,
    with the loop turned inside out so a caller can act between scales. Only the
    `vae_type != 0` branch is carried: that is the bit-label path the released
    8B uses (`vae_type=14`, `use_bit_label=1`).

    `gt_leak` / `gt_ls_Bl` are upstream's prefix forcing, used here for cold
    resume. `reseed_at=(scale, seed)` re-seeds the sampler at a given scale,
    which is how a repaired suffix differs from the original while the prefix
    stays bit-identical. `yield_at` limits which scales are yielded; the loop
    always yields the final scale.

    The caller may stop consuming at any point: closing the generator runs the
    `finally` block, which turns KV caching back off.
    """
    import time

    if vae_type == 0:
        raise NotImplementedError(
            "only the bit-label path (vae_type != 0) is carried; the released "
            "Infinity-8B uses vae_type=14 with use_bit_label=1"
        )

    n = len(scale_schedule)
    cfg_list = list(cfg_list) if cfg_list is not None else [3.0] * n
    tau_list = list(tau_list) if tau_list is not None else [1.0] * n
    if len(cfg_list) < n or len(tau_list) < n:
        raise ValueError("cfg_list and tau_list must be at least len(scale_schedule)")
    wanted = set(range(n)) if yield_at is None else set(int(i) for i in yield_at)
    wanted.add(n - 1)

    from infinity.models.infinity import (  # type: ignore
        sample_with_top_k_top_p_also_inplace_modifying_logits_ as _sample,
    )

    # seeding: upstream lines 472-473
    if g_seed is None:
        rng = None
    else:
        model.rng.manual_seed(g_seed)
        rng = model.rng
    if resume_rng is not None:
        restore_rng(model, resume_rng[0], resume_rng[1], resume_rng[2])
        rng = getattr(model, "rng", None)

    # upstream lines 479-482
    if model.apply_spatial_patchify:
        vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
    else:
        vae_scale_schedule = list(scale_schedule)

    # ---- conditioning, upstream lines 484-510 ----
    kv_compact, lens, cu_seqlens_k, max_seqlen_k = text_cond_tuple
    if any(np.array(cfg_list) != 1):
        bs = 2 * B
        if not negative_text_cond_tuple:
            kv_compact_un = kv_compact.clone()
            total = 0
            for le in lens:
                kv_compact_un[total:total + le] = (model.cfg_uncond)[:le]
                total += le
            kv_compact = torch.cat((kv_compact, kv_compact_un), dim=0)
            cu_seqlens_k = torch.cat((cu_seqlens_k, cu_seqlens_k[1:] + cu_seqlens_k[-1]), dim=0)
        else:
            kv_compact_un, lens_un, cu_seqlens_k_un, max_seqlen_k_un = negative_text_cond_tuple
            kv_compact = torch.cat((kv_compact, kv_compact_un), dim=0)
            cu_seqlens_k = torch.cat((cu_seqlens_k, cu_seqlens_k_un[1:] + cu_seqlens_k[-1]), dim=0)
            max_seqlen_k = max(max_seqlen_k, max_seqlen_k_un)
    else:
        bs = B

    kv_compact = model.text_norm(kv_compact)
    sos = cond_BD = model.text_proj_for_sos((kv_compact, cu_seqlens_k, max_seqlen_k))
    kv_compact = model.text_proj_for_ca(kv_compact)
    ca_kv = kv_compact, cu_seqlens_k, max_seqlen_k
    last_stage = sos.unsqueeze(1).expand(bs, 1, -1) + model.pos_start.expand(bs, 1, -1)

    with torch.amp.autocast("cuda", enabled=False):
        cond_BD_or_gss = model.shared_ada_lin(cond_BD.float()).float().contiguous()

    abs_cfg_layers, add_cfg_on_logits, _add_cfg_on_probs = _resolve_cfg_layers(
        model, cfg_insertion_layer)

    cur_L = 0
    summed_codes: Any = 0
    idx_Bld_list: List[torch.Tensor] = []
    num_stages_minus_1 = n - 1

    _set_kv_caching(model, True, inference_mode)
    try:
        for si, pn in enumerate(scale_schedule):
            t0 = time.time()
            if on_scale_start is not None:
                on_scale_start(si)
            if reseed_at is not None and si == reseed_at[0]:
                model.rng.manual_seed(int(reseed_at[1]))
                rng = model.rng
            cfg = cfg_list[si]
            cur_L += int(np.array(pn).prod())

            attn_fn = None
            if model.use_flex_attn:
                attn_fn = model.attn_fn_compile_dict.get(tuple(scale_schedule[:si + 1]), None)

            layer_idx = 0
            for block_idx, b in enumerate(model.block_chunks):
                if model.add_lvl_embeding_only_first_block and block_idx == 0:
                    last_stage = model.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=0)
                if not model.add_lvl_embeding_only_first_block:
                    last_stage = model.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=0)
                for m in b.module:
                    last_stage = m(
                        x=last_stage, cond_BD=cond_BD_or_gss, ca_kv=ca_kv,
                        attn_bias_or_two_vector=None, attn_fn=attn_fn,
                        scale_schedule=scale_schedule,
                        rope2d_freqs_grid=model.rope2d_freqs_grid, scale_ind=si,
                    )
                    if (cfg != 1) and (layer_idx in abs_cfg_layers):
                        last_stage = cfg * last_stage[:B] + (1 - cfg) * last_stage[B:]
                        last_stage = torch.cat((last_stage, last_stage), 0)
                    layer_idx += 1

            if (cfg != 1) and add_cfg_on_logits:
                logits_BlV = model.get_logits(last_stage, cond_BD).mul(1 / tau_list[si])
                logits_BlV = cfg * logits_BlV[:B] + (1 - cfg) * logits_BlV[B:]
            else:
                logits_BlV = model.get_logits(last_stage[:B], cond_BD[:B]).mul(1 / tau_list[si])

            # bit-label sampling, upstream lines 576-580
            tmp_bs, tmp_seq_len = logits_BlV.shape[:2]
            logits_BlV = logits_BlV.reshape(tmp_bs, -1, 2)
            idx_Bld = _sample(logits_BlV, rng=rng, top_k=top_k or model.top_k,
                              top_p=top_p or model.top_p, num_samples=1)[:, :, 0]
            idx_Bld = idx_Bld.reshape(tmp_bs, tmp_seq_len, -1)

            # prefix forcing. The sample above still ran, so the RNG stream
            # advances exactly as it did originally — that is what makes a
            # forced prefix followed by a free suffix reproduce the original.
            forced = si < gt_leak
            if forced:
                if gt_ls_Bl is None or si >= len(gt_ls_Bl):
                    raise ValueError(f"gt_leak={gt_leak} but no saved tokens for scale {si}")
                idx_Bld = gt_ls_Bl[si].to(logits_BlV.device)
            else:
                if pn[0] != 1:
                    raise ValueError(f"expected temporal extent 1 at scale {si}, got {pn}")
                idx_Bld = idx_Bld.reshape(B, pn[1], pn[2], -1)
                if model.apply_spatial_patchify:
                    idx_Bld = idx_Bld.permute(0, 3, 1, 2)
                    idx_Bld = torch.nn.functional.pixel_shuffle(idx_Bld, 2)
                    idx_Bld = idx_Bld.permute(0, 2, 3, 1)
                idx_Bld = idx_Bld.unsqueeze(1)

            idx_Bld_list.append(idx_Bld)
            codes = vae.quantizer.lfq.indices_to_codes(idx_Bld, label_type="bit_label")

            if si != num_stages_minus_1:
                summed_codes = summed_codes + F.interpolate(
                    codes, size=vae_scale_schedule[-1], mode=vae.quantizer.z_interplote_up)
                next_stage = F.interpolate(
                    summed_codes, size=vae_scale_schedule[si + 1],
                    mode=vae.quantizer.z_interplote_up)
                next_stage = next_stage.squeeze(-3)
                if model.apply_spatial_patchify:
                    next_stage = torch.nn.functional.pixel_unshuffle(next_stage, 2)
                next_stage = next_stage.reshape(*next_stage.shape[:2], -1)
                next_stage = torch.permute(next_stage, [0, 2, 1])
                next_stage = model.word_embed(model.norm0_ve(next_stage))
                next_stage = next_stage.repeat(bs // B, 1, 1)
            else:
                summed_codes = summed_codes + codes
                next_stage = None

            if si in wanted:
                gen_state, cpu_state, cuda_states = capture_rng(model)
                yield ScaleState(
                    scale_index=si, n_scales=n, scale=tuple(pn), cur_L=cur_L,
                    summed_codes=summed_codes.detach(),
                    last_stage=None if next_stage is None else next_stage.detach(),
                    idx_Bld_list=[t.detach() for t in idx_Bld_list],
                    rng_state=gen_state, cpu_rng_state=cpu_state,
                    cuda_rng_states=cuda_states,
                    is_final=(si == num_stages_minus_1),
                    forced_from_prefix=forced,
                    wallclock_s=round(time.time() - t0, 4),
                    meta={"cfg": float(cfg), "tau": float(tau_list[si]),
                          "sampling_per_bits": int(sampling_per_bits)},
                )
            last_stage = next_stage
    finally:
        _set_kv_caching(model, False, inference_mode)
