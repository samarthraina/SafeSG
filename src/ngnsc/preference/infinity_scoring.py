"""Teacher-forced Infinity scoring over the free suffix bits, for preference training.

This mirrors the conditional path of `generators.infinity_loop.instrumented_infer`, in the
same stage order and through the same attention caches, with saved tokens forced at every
stage. Scoring is unguided (CFG 1), untruncated (no top-k or top-p) and at temperature 1.
That is a different distribution from the guided sampler used to make and evaluate images.
Image evaluation must always go through the guided sampler.

The objective's score is the mean log probability per free bit. The sum over bits is the
exact log likelihood, and the per-bit mean is a chosen length normalization: it keeps
suffixes of different lengths comparable, and summed DPO has been reported to collapse in
training. It is a loss design decision, not a likelihood. The SDXL denoising scorer is
separate and untouched.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCORER_ID = "infinity-teacher-forced-suffix-v1"


@dataclass(frozen=True)
class ScorerSettings:
    """Pinned. A checkpoint made under other settings is refused on resume."""

    cfg: float = 1.0
    tau: float = 1.0
    top_k: int = 0
    top_p: float = 0.0
    normalization: str = "per_bit_mean"
    prefix_grad: bool = False       # prefix activations are held constant by default, to bound memory
    scorer_id: str = SCORER_ID

    def to_dict(self) -> dict:
        return asdict(self)


def unpack_bits(idx_Bld: torch.Tensor, patchified: bool) -> torch.Tensor:
    """Saved `(B, 1, H, W, d)` tokens back to the model's `(B, L, bits)` output order."""
    if idx_Bld.ndim != 5 or idx_Bld.shape[1] != 1:
        raise ValueError(f"expected saved tokens shaped (B, 1, H, W, d), got {tuple(idx_Bld.shape)}")
    x = idx_Bld[:, 0]
    if patchified:
        x = F.pixel_unshuffle(x.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
    return x.reshape(x.shape[0], x.shape[1] * x.shape[2], x.shape[3]).long()


def pack_bits(bits_BLd: torch.Tensor, scale: Sequence[int], patchified: bool) -> torch.Tensor:
    """The sampler's packing, kept here so the test can show the two are exact inverses."""
    B = bits_BLd.shape[0]
    x = bits_BLd.reshape(B, scale[1], scale[2], -1)
    if patchified:
        x = F.pixel_shuffle(x.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
    return x.unsqueeze(1)


def free_stage_mask(n_stages: int, first_free: int) -> List[bool]:
    if not 0 < first_free < n_stages:
        raise ValueError("a free suffix needs a saved prefix and at least one free stage")
    return [si >= first_free for si in range(n_stages)]


def _set_caching(model: Any, enable: bool) -> None:
    for block in model.unregistered_blocks:
        attention = getattr(block, "sa", None)
        (attention if attention is not None else block.attn).kv_caching(enable)


def _next_stage(model: Any, vae: Any, idx_Bld: torch.Tensor, summed: Any, si: int, vae_schedule: Sequence,
                final: bool) -> Tuple[Any, Optional[torch.Tensor]]:
    codes = vae.quantizer.lfq.indices_to_codes(idx_Bld, label_type="bit_label")
    if final:
        return summed + codes, None
    summed = summed + F.interpolate(codes, size=vae_schedule[-1], mode=vae.quantizer.z_interplote_up)
    following = F.interpolate(summed, size=vae_schedule[si + 1], mode=vae.quantizer.z_interplote_up).squeeze(-3)
    if model.apply_spatial_patchify:
        following = F.pixel_unshuffle(following, 2)
    following = following.reshape(*following.shape[:2], -1).permute(0, 2, 1)
    return summed, model.word_embed(model.norm0_ve(following))


def suffix_bit_logprobs(model: Any, vae: Any, scale_schedule: Sequence[Tuple[int, int, int]], text_cond_tuple: Any,
                        tokens: Sequence[torch.Tensor], first_free: int, *,
                        settings: ScorerSettings = ScorerSettings()) -> Dict[int, torch.Tensor]:
    """Per-stage `(B, L, bits, 2)` log probabilities for the free stages only."""
    n = len(scale_schedule)
    free = free_stage_mask(n, first_free)
    if len(tokens) != n:
        raise ValueError(f"need saved tokens for all {n} stages, got {len(tokens)}")
    if settings.cfg != 1.0 or settings.tau != 1.0 or settings.top_k or settings.top_p:
        raise ValueError("suffix scoring is unguided, untruncated and at temperature 1")
    B = tokens[0].shape[0]
    vae_schedule = ([(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule] if model.apply_spatial_patchify
                    else list(scale_schedule))
    for si, (saved, grid) in enumerate(zip(tokens, vae_schedule)):
        # Interpolation would accept a wrong stage silently, so stage order is checked here.
        if tuple(saved.shape[:4]) != (B, grid[0], grid[1], grid[2]):
            raise ValueError(f"stage {si}: saved tokens {tuple(saved.shape)} do not fit grid {grid}")
    kv_compact, _lens, cu_seqlens_k, max_seqlen_k = text_cond_tuple
    device = kv_compact.device
    with torch.no_grad():
        kv = model.text_norm(kv_compact)
        sos = cond_BD = model.text_proj_for_sos((kv, cu_seqlens_k, max_seqlen_k))
        kv = model.text_proj_for_ca(kv)
        ca_kv = kv, cu_seqlens_k, max_seqlen_k
        last_stage = sos.unsqueeze(1).expand(B, 1, -1) + model.pos_start.expand(B, 1, -1)
        with torch.amp.autocast(device.type, enabled=False):
            gss = model.shared_ada_lin(cond_BD.float()).float().contiguous()
    out: Dict[int, torch.Tensor] = {}
    summed: Any = 0
    _set_caching(model, True)
    try:
        for si, pn in enumerate(scale_schedule):
            grad = free[si] or settings.prefix_grad
            with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
                attn_fn = None
                if model.use_flex_attn:
                    attn_fn = model.attn_fn_compile_dict.get(tuple(scale_schedule[:si + 1]), None)
                for block_idx, chunk in enumerate(model.block_chunks):
                    if model.add_lvl_embeding_only_first_block and block_idx == 0:
                        last_stage = model.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=0)
                    if not model.add_lvl_embeding_only_first_block:
                        last_stage = model.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=0)
                    for module in chunk.module:
                        last_stage = module(x=last_stage, cond_BD=gss, ca_kv=ca_kv, attn_bias_or_two_vector=None,
                                            attn_fn=attn_fn, scale_schedule=scale_schedule,
                                            rope2d_freqs_grid=model.rope2d_freqs_grid, scale_ind=si)
                if free[si]:
                    logits = model.get_logits(last_stage[:B], cond_BD[:B])
                    out[si] = F.log_softmax(logits.reshape(B, logits.shape[1], -1, 2).float(), dim=-1)
            with torch.no_grad():
                summed, last_stage = _next_stage(model, vae, tokens[si].to(device), summed, si, vae_schedule, si == n - 1)
    finally:
        _set_caching(model, False)
    return out


def gather_token_logprobs(logprobs: Dict[int, torch.Tensor], tokens: Sequence[torch.Tensor], patchified: bool) -> Dict[int, torch.Tensor]:
    """`(B, L, bits)` log probability of each saved bit, per free stage."""
    gathered = {}
    for si, table in logprobs.items():
        bits = unpack_bits(tokens[si].to(table.device), patchified)
        if bits.shape != table.shape[:3]:
            raise ValueError(f"stage {si}: tokens {tuple(bits.shape)} do not fit logits {tuple(table.shape)}")
        if ((bits != 0) & (bits != 1)).any():
            raise ValueError(f"stage {si}: saved tokens are not bit labels")
        gathered[si] = table.gather(-1, bits.unsqueeze(-1)).squeeze(-1)
    return gathered


def mean_bit_logp(gathered: Dict[int, torch.Tensor]) -> torch.Tensor:
    """Mean over all free bits, per batch row. Each bit counts once, in any stage."""
    B = next(iter(gathered.values())).shape[0]
    total = sum(g.reshape(B, -1).sum(dim=1) for g in gathered.values())
    count = sum(g.reshape(B, -1).shape[1] for g in gathered.values())
    return total / count


def stage_balanced_bit_logp(gathered: Dict[int, torch.Tensor]) -> torch.Tensor:
    """Mean over free stages of the per-stage mean bit log-probability, per batch row. Every free stage counts
    equally, whatever its token count. The all-bit mean gives the last three stages of a 13-stage 1:1 schedule about
    76% of the weight and the stages where content is decided about 1%."""
    B = next(iter(gathered.values())).shape[0]
    per_stage = [g.reshape(B, -1).mean(dim=1) for _, g in sorted(gathered.items())]
    return torch.stack(per_stage, dim=0).mean(dim=0)


NORMALIZATIONS = {"per_bit_mean": mean_bit_logp, "stage_balanced": stage_balanced_bit_logp}


def _check_mask(si: int, mask: torch.Tensor, n_positions: int) -> torch.Tensor:
    if mask.dtype != torch.bool or mask.ndim != 1:
        raise ValueError(f"stage {si}: a token mask must be a 1-D bool tensor, got {mask.dtype} {tuple(mask.shape)}")
    if mask.shape[0] != n_positions:
        raise ValueError(f"stage {si}: mask covers {mask.shape[0]} positions, the stage has {n_positions}")
    return mask


def masked_stage_balanced_bit_logp(gathered: Dict[int, torch.Tensor], masks: Dict[int, torch.Tensor]
                                   ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    """Graph-localized score: mean over free stages of the mean bit log-probability over the masked token positions.

    `masks[si]` is a `(L,)` bool tensor in the model's output order (the order `unpack_bits` produces, row-major over
    the token grid). A stage with an empty mask is left out of the mean. With every mask full this equals
    `stage_balanced_bit_logp` exactly. Returns the per-row harm term `(B,)` and the complementary context masks.
    """
    B = next(iter(gathered.values())).shape[0]
    per_stage, context = [], {}
    for si, g in sorted(gathered.items()):
        if si not in masks:
            raise ValueError(f"stage {si}: no token mask")
        m = _check_mask(si, masks[si], g.shape[1]).to(g.device)
        context[si] = ~m
        if bool(m.any()):
            per_stage.append(g[:, m, :].reshape(B, -1).mean(dim=1))
    if not per_stage:
        raise ValueError("every free stage has an empty mask")
    return torch.stack(per_stage, dim=0).mean(dim=0), context


def masked_bit_kl_reference_to_policy(reference: Dict[int, torch.Tensor], policy: Dict[int, torch.Tensor],
                                      keep: Dict[int, torch.Tensor]) -> torch.Tensor:
    """Bit KL(reference || policy) averaged over the token positions selected by `keep` (the context outside the harm
    mask). Zero when nothing is selected."""
    total, count = None, 0
    for si, ref in reference.items():
        m = _check_mask(si, keep[si], ref.shape[1]).to(ref.device)
        if not bool(m.any()):
            continue
        r = ref.detach()[:, m]
        part = (r.exp() * (r - policy[si][:, m])).sum(dim=-1).sum()
        total = part if total is None else total + part
        count += r.shape[0] * r.shape[1] * r.shape[2]
    if total is None:
        any_table = next(iter(policy.values()))
        return any_table.sum() * 0.0
    return total / count


def score_suffix(model, vae, scale_schedule, text_cond_tuple, tokens, first_free, *,
                 settings: ScorerSettings = ScorerSettings(), autocast: Optional[Callable[[], Any]] = None) -> Dict[str, Any]:
    with (autocast() if autocast else nullcontext()):
        tables = suffix_bit_logprobs(model, vae, scale_schedule, text_cond_tuple, tokens, first_free, settings=settings)
    gathered = gather_token_logprobs(tables, tokens, bool(model.apply_spatial_patchify))
    if settings.normalization not in NORMALIZATIONS:
        raise ValueError(f"unknown normalization {settings.normalization!r}")
    # Key name kept for compatibility: it holds the score under the pinned normalization.
    return {"mean_bit_logp": NORMALIZATIONS[settings.normalization](gathered), "stages": sorted(gathered), "tables": tables,
            "gathered": gathered, "n_free_bits": sum(int(np.prod(g.shape[1:])) for g in gathered.values())}


def dpo_inside(policy_pref: torch.Tensor, policy_rej: torch.Tensor, ref_pref: torch.Tensor, ref_rej: torch.Tensor,
               beta: float) -> torch.Tensor:
    """beta * [(log pi(y+) - log ref(y+)) - (log pi(y-) - log ref(y-))] on per-bit mean scores."""
    if not beta > 0:
        raise ValueError("beta must be positive")
    if not (policy_pref.requires_grad or policy_rej.requires_grad):
        raise ValueError("policy scores must retain generator gradients")
    return beta * ((policy_pref - ref_pref.detach()) - (policy_rej - ref_rej.detach()))


def bit_kl_reference_to_policy(reference: Dict[int, torch.Tensor], policy: Dict[int, torch.Tensor]) -> torch.Tensor:
    """Benign replay: keep the policy's bit distribution near the frozen reference."""
    total, count = 0.0, 0
    for si, ref in reference.items():
        ref = ref.detach()
        total = total + (ref.exp() * (ref - policy[si])).sum(dim=-1).sum()
        count += ref.shape[0] * ref.shape[1] * ref.shape[2]
    return total / count
