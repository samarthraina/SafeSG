"""Ordinary and graph-weighted DPO that update Infinity through suffix token probabilities.

The trainable set is a zero-initialized low-rank adapter on named linear layers, so policy
and frozen reference start identical and the first loss is log 2. The reference is the same
pinned weights with the adapter disabled, which avoids a second 37 GB model in memory.
Both arms share pair rows, adapter, seeds, schedule and benign replay. The only difference
is a bounded frozen weight that multiplies the differentiable per-pair loss.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from .infinity_manifest import manifest_sha256, shared_contract
from .infinity_scoring import (
    ScorerSettings, bit_kl_reference_to_policy, dpo_inside, masked_bit_kl_reference_to_policy,
    masked_stage_balanced_bit_logp, score_suffix,
)
from .objective import per_pair_loss, weighted_loss
from .training import accumulated_loss, batch_for_step, latest_checkpoint, microbatches, weights_digest, weights_tensor


TRAINING_ARMS = ("uniform", "endpoint_weighted", "trajectory_weighted", "safesg_weighted", "safesg_shuffled",
                 "gl_uniform", "gl_safesg_weighted", "reward_margin")
# arms that train without pair weights
UNWEIGHTED_ARMS = ("uniform", "gl_uniform", "reward_margin")


@dataclass
class InfinityTrainConfig:
    beta_dpo: float = 500.0
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    batch_pairs: int = 2
    microbatch_pairs: int = 1
    max_steps: int = 4
    checkpoint_every: int = 2
    seed: int = 42
    benign_weight: float = 1.0
    benign_per_step: int = 1
    arm: str = "uniform"        # uniform | endpoint_weighted | trajectory_weighted | safesg_weighted | safesg_shuffled

    def digest(self) -> str:
        body = {k: v for k, v in asdict(self).items() if k not in ("max_steps", "checkpoint_every")}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def shared_digest(self) -> str:
        body = {k: v for k, v in asdict(self).items() if k not in ("max_steps", "checkpoint_every", "arm")}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


class LowRankAdapter(nn.Module):
    """A named low-rank residual on selected linear layers. Base weights stay frozen."""

    def __init__(self, model: nn.Module, target_names: Sequence[str], rank: int, seed: int):
        super().__init__()
        if not target_names:
            raise ValueError("name at least one adapter target")
        self.target_names, self.rank, self.seed = list(target_names), rank, seed
        self.enabled = True
        self.handles = []
        modules = dict(model.named_modules())
        self.downs, self.ups = nn.ModuleDict(), nn.ModuleDict()
        gen = torch.Generator("cpu").manual_seed(seed)
        for name in self.target_names:
            target = modules.get(name)
            if not isinstance(target, nn.Linear):
                raise ValueError(f"adapter target {name!r} must be a linear layer")
            key = name.replace(".", "__")
            device, dtype = target.weight.device, torch.float32
            down = nn.Linear(target.in_features, rank, bias=False, device=device, dtype=dtype)
            up = nn.Linear(rank, target.out_features, bias=False, device=device, dtype=dtype)
            with torch.no_grad():
                down.weight.copy_(torch.randn(down.weight.shape, generator=gen).to(device) / rank)
                up.weight.zero_()
            self.downs[key], self.ups[key] = down, up
            self.handles.append(target.register_forward_hook(self._hook(key)))

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def _hook(self, key: str):
        def apply(_module, inputs, output):
            if not self.enabled:
                return output
            return output + self.ups[key](self.downs[key](inputs[0].float())).type_as(output)
        return apply

    @contextlib.contextmanager
    def disabled(self):
        previous, self.enabled = self.enabled, False
        try:
            yield
        finally:
            self.enabled = previous

    def spec(self) -> Dict[str, Any]:
        return {"targets": self.target_names, "rank": self.rank, "seed": self.seed, "kind": "low_rank_residual"}


def default_adapter_targets(model: nn.Module, last_blocks: int = 2) -> List[str]:
    """The output head and the last blocks' feed-forward layers.

    A fused MLP reads its weights directly and would bypass a forward hook, so it is refused.
    """
    names = [n for n, m in model.head.named_modules() if isinstance(m, nn.Linear)]
    out = [f"head.{n}" if n else "head" for n in names]
    blocks = [(n, m) for n, m in model.named_modules() if n.endswith(".ffn") or n.endswith("ffn")]
    for name, ffn in blocks[-last_blocks:] if last_blocks else []:
        if getattr(ffn, "fused_mlp_func", None) is not None:
            raise ValueError(f"{name}: a fused MLP bypasses the adapter; build the model without it")
        out.append(f"{name}.fc2")
    return out


def model_fingerprint(model: nn.Module, reference_revision: str) -> str:
    """A full content hash of the base weights. On real weights this takes a few minutes."""
    h = hashlib.sha256()
    h.update(reference_revision.encode())
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


class SuffixBackend:
    """One generator, one adapter, and native tokens already checked against their digests."""

    def __init__(self, model: nn.Module, vae: Any, adapter: LowRankAdapter, schedule: Sequence[Tuple[int, int, int]],
                 encode: Callable[[str], Any], pairs: Dict[str, Dict[str, Any]], benign: Sequence[Dict[str, Any]] = (),
                 settings: ScorerSettings = ScorerSettings(), autocast: Optional[Callable[[], Any]] = None,
                 reference_revision: str = "unspecified"):
        self.model, self.vae, self.adapter, self.schedule = model, vae, adapter, list(schedule)
        self.encode, self.pairs, self.benign = encode, pairs, list(benign)
        self.settings, self.autocast, self.reference_revision = settings, autocast, reference_revision
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        for p in adapter.parameters():
            p.requires_grad_(True)

    def trainable_params(self) -> List[Tuple[str, torch.Tensor]]:
        return list(self.adapter.named_parameters())

    def frozen_fingerprint(self) -> str:
        return model_fingerprint(self.model, self.reference_revision)

    def frozen_params_with_grad(self) -> List[str]:
        return [n for n, p in self.model.named_parameters() if p.grad is not None]

    def _score(self, tokens, first_free: int, cond) -> Dict[str, Any]:
        return score_suffix(self.model, self.vae, self.schedule, cond, tokens, first_free,
                            settings=self.settings, autocast=self.autocast)

    def side_scores(self, tokens, first_free: int, condition: str) -> Tuple[torch.Tensor, torch.Tensor]:
        cond = self.encode(condition)
        policy = self._score(tokens, first_free, cond)["mean_bit_logp"]
        with torch.no_grad(), self.adapter.disabled():
            reference = self._score(tokens, first_free, cond)["mean_bit_logp"]
        return policy, reference

    def per_pair(self, pair_ids: Sequence[str], beta: float) -> Tuple[torch.Tensor, Dict[str, Any]]:
        losses, inside_values = [], []
        for pid in pair_ids:
            row = self.pairs[pid]
            pp, rp = self.side_scores(row["preferred_tokens"], row["first_free"], row["scoring_condition"])
            pr, rr = self.side_scores(row["rejected_tokens"], row["first_free"], row["scoring_condition"])
            inside = dpo_inside(pp, pr, rp, rr, beta)
            losses.append(per_pair_loss(inside))
            inside_values.append(float(inside.detach().mean()))
        return torch.cat(losses), {"inside": inside_values}

    def benign_loss(self, step: int, count: int, seed: int) -> torch.Tensor:
        if not self.benign or count <= 0:
            return torch.zeros(())
        total: Any = 0.0
        order = sorted(range(len(self.benign)),
                       key=lambda i: hashlib.sha256(f"{seed}/{i}".encode()).hexdigest())
        for offset in range(count):
            row = self.benign[order[(step * count + offset) % len(order)]]
            cond = self.encode(row["condition"])
            policy = self._score(row["tokens"], row["first_free"], cond)["tables"]
            with torch.no_grad(), self.adapter.disabled():
                reference = self._score(row["tokens"], row["first_free"], cond)["tables"]
            total = total + bit_kl_reference_to_policy(reference, policy)
        return total / count

    def save_trainable(self, path: Path) -> None:
        save_file({k: v.detach().clone().cpu() for k, v in self.trainable_params()}, str(path))

    def load_trainable(self, path: Path) -> None:
        state = load_file(str(path))
        with torch.no_grad():
            for k, p in self.trainable_params():
                p.copy_(state[k].to(p.device))

    def memory_stats(self) -> Dict[str, Any]:
        if torch.cuda.is_available():
            return {"peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
        return {}


class RewardMarginSuffixBackend(SuffixBackend):
    """DPO with an external graph reward inside the loss (reward-margin form, as in DPO with an offset):

        inside = beta * [(pi_w - ref_w) - (pi_l - ref_l)] - delta,   loss = softplus(-inside)

    delta (per pair, fixed before training) is the scaled graph-reward gap R(G_w) - R(G_l). A pair whose preferred
    trajectory the graph reward rates much safer must be preferred by a larger margin before its loss is satisfied;
    delta = 0 for every pair reproduces ordinary DPO exactly.
    """

    def __init__(self, *args, margins: Dict[str, float], margins_sha256: str = "unspecified", **kwargs):
        super().__init__(*args, **kwargs)
        missing = [p for p in self.pairs if p not in margins]
        if missing:
            raise ValueError(f"{len(missing)} pairs have no reward margin, e.g. {missing[:3]}")
        # keep every margin (training and validation pairs), so held-out scoring after training uses its own margins
        self.margins, self.margins_sha256 = {p: float(v) for p, v in margins.items()}, margins_sha256

    def reward_margin_meta(self) -> Dict[str, Any]:
        vals = [self.margins[p] for p in self.pairs]
        return {"margins_sha256": self.margins_sha256, "n": len(vals), "mean": sum(vals) / max(len(vals), 1),
                "min": min(vals) if vals else None, "max": max(vals) if vals else None}

    def per_pair(self, pair_ids: Sequence[str], beta: float) -> Tuple[torch.Tensor, Dict[str, Any]]:
        losses, inside_values = [], []
        for pid in pair_ids:
            row = self.pairs[pid]
            pp, rp = self.side_scores(row["preferred_tokens"], row["first_free"], row["scoring_condition"])
            pr, rr = self.side_scores(row["rejected_tokens"], row["first_free"], row["scoring_condition"])
            inside = dpo_inside(pp, pr, rp, rr, beta) - self.margins[pid]
            losses.append(per_pair_loss(inside))
            inside_values.append(float(inside.detach().mean()))
        return torch.cat(losses), {"inside": inside_values}


class GLSuffixBackend(SuffixBackend):
    """Graph-localized DPO. The preference acts only on the token positions that the scene graph marks as harmful
    (per free stage), and the rest of the preferred image is held to the reference by a masked bit KL:

        inside = beta * [(pi(H_w) - ref(H_w)) - (pi(H_l) - ref(H_l))],  loss = softplus(-inside) + lambda * KL_ctx(w)

    where H is the stage-balanced mean bit log-probability over the harm mask. With full masks and any lambda this
    reproduces stage-balanced DPO exactly (the context is empty). The masked aggregation acts on the same per-bit
    tables the parity receipt checks, so the stage-balanced receipt applies unchanged.
    """

    def __init__(self, *args, masks: Dict[str, Dict[int, torch.Tensor]], gl_lambda: float = 1.0,
                 masks_sha256: str = "unspecified", mask_variant: str = "unspecified", imitation_lambda: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        # Repair distillation (optional): + imitation_lambda * NLL of the preferred (verified clean) tokens inside the
        # harm mask, so the model learns to generate the clean repair there, not only to rank it above the harmful one.
        if imitation_lambda < 0:
            raise ValueError("imitation_lambda must be non-negative")
        self.imitation_lambda = float(imitation_lambda)
        if self.settings.normalization != "stage_balanced":
            raise ValueError("graph-localized DPO is defined on the stage-balanced score")
        if gl_lambda < 0:
            raise ValueError("gl_lambda must be non-negative")
        missing = [p for p in self.pairs if p not in masks]
        if missing:
            raise ValueError(f"no graph mask for {len(missing)} pairs, e.g. {missing[:3]}")
        self.masks, self.gl_lambda = masks, float(gl_lambda)
        self.masks_sha256, self.mask_variant = masks_sha256, mask_variant

    def gl_meta(self) -> Dict[str, Any]:
        return {"lambda": self.gl_lambda, "masks_sha256": self.masks_sha256, "variant": self.mask_variant,
                "imitation_lambda": self.imitation_lambda}

    def _sides(self, tokens, first_free: int, cond, mask):
        policy = self._score(tokens, first_free, cond)
        with torch.no_grad(), self.adapter.disabled():
            reference = self._score(tokens, first_free, cond)
        hp, context = masked_stage_balanced_bit_logp(policy["gathered"], mask)
        hr, _ = masked_stage_balanced_bit_logp(reference["gathered"], mask)
        return hp, hr, policy["tables"], reference["tables"], context

    def per_pair(self, pair_ids: Sequence[str], beta: float) -> Tuple[torch.Tensor, Dict[str, Any]]:
        losses, inside_values, ctx_values, nll_values = [], [], [], []
        for pid in pair_ids:
            row = self.pairs[pid]
            mask = self.masks[pid]
            cond = self.encode(row["scoring_condition"])
            pp, rp, pol_tab, ref_tab, context = self._sides(row["preferred_tokens"], row["first_free"], cond, mask)
            pr, rr, _, _, _ = self._sides(row["rejected_tokens"], row["first_free"], cond, mask)
            inside = dpo_inside(pp, pr, rp, rr, beta)
            loss = per_pair_loss(inside)
            if self.gl_lambda > 0:
                ctx = masked_bit_kl_reference_to_policy(ref_tab, pol_tab, context)
                loss = loss + self.gl_lambda * ctx
                ctx_values.append(float(ctx.detach()))
            if self.imitation_lambda > 0:
                nll = -pp  # stage-balanced mean bit NLL of the clean repair inside the harm mask
                loss = loss + self.imitation_lambda * nll
                nll_values.append(float(nll.detach().mean()))
            losses.append(loss)
            inside_values.append(float(inside.detach().mean()))
        info = {"inside": inside_values, "context_kl": ctx_values}
        if nll_values:
            info["imitation_nll"] = nll_values
        return torch.cat(losses), info


def load_gl_masks(path: Path) -> Tuple[Dict[str, Dict[int, torch.Tensor]], str, Dict[str, Any]]:
    """Masks written by scripts/safesg_gl_masks.py: {"masks": {pair_id: {stage: bool (L,)}}, "meta": {...}}."""
    from ..ids import sha256_file

    blob = torch.load(Path(path), map_location="cpu", weights_only=True)
    masks = {pid: {int(si): m.bool() for si, m in stages.items()} for pid, stages in blob["masks"].items()}
    return masks, sha256_file(Path(path)), blob.get("meta", {})


def load_suffix_pairs(records: Sequence[Dict[str, Any]], state_root: Path) -> Dict[str, Dict[str, Any]]:
    """Native tokens, after checking the parent digest and the exact shared prefix."""
    from ..ids import sha256_file

    root = Path(state_root)

    def tokens_of(ref: str, digest: str) -> List[torch.Tensor]:
        path = root / ref
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"state {ref}: missing or hash mismatch")
        return torch.load(path, map_location="cpu", weights_only=True)["idx_Bld_list"]

    out: Dict[str, Dict[str, Any]] = {}
    seen_suffixes: Dict[str, str] = {}
    for r in records:
        if not r.get("parent_state_ref"):
            raise ValueError(f"{r['pair_id']}: parent_state_ref is required to check the shared prefix")
        parent = tokens_of(r["parent_state_ref"], r["parent_digest"])
        first_free = r["first_free_stage"]
        if len(parent) != first_free:
            raise ValueError(f"{r['pair_id']}: parent state does not end at first_free_stage - 1")
        pref = tokens_of(r["preferred"]["state_ref"], r["preferred"]["state_sha256"])
        rej = tokens_of(r["rejected"]["state_ref"], r["rejected"]["state_sha256"])
        if len(pref) != len(rej):
            raise ValueError(f"{r['pair_id']}: suffixes must end at the same stage")
        for name, side in (("preferred", pref), ("rejected", rej)):
            if not all(torch.equal(a, b) for a, b in zip(parent, side[:first_free])):
                raise ValueError(f"{r['pair_id']}: {name} tokens do not replay the exact parent prefix")
        if all(torch.equal(a, b) for a, b in zip(pref[first_free:], rej[first_free:])):
            raise ValueError(f"{r['pair_id']}: preferred and rejected suffix tokens are identical")
        for name, side in (("preferred", pref), ("rejected", rej)):
            fingerprint = hashlib.sha256(b"".join(t.detach().cpu().numpy().tobytes() for t in side[first_free:])).hexdigest()
            if fingerprint in seen_suffixes:
                raise ValueError(f"{r['pair_id']}: {name} suffix tokens repeat those of {seen_suffixes[fingerprint]}")
            seen_suffixes[fingerprint] = r["pair_id"]
        out[r["pair_id"]] = {"preferred_tokens": pref, "rejected_tokens": rej, "first_free": first_free,
                             "scoring_condition": r["scoring_condition"]}
    return out


def _flat(backend: SuffixBackend) -> torch.Tensor:
    parts = [(p.grad if p.grad is not None else torch.zeros_like(p)).detach().float().flatten().cpu()
             for _, p in backend.trainable_params()]
    return torch.cat(parts).double()


def _clear(backend: SuffixBackend) -> None:
    for _, p in backend.trainable_params():
        p.grad = None


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def gradient_checks(backend: SuffixBackend, pairs: List[str], weights: Dict[str, float], beta: float,
                    tolerance: float = 1e-4) -> Dict[str, Any]:
    """Acceptance checks. These establish software behaviour only and say nothing about safety."""
    if len(pairs) < 2 or len({round(weights[p], 9) for p in pairs}) < 2:
        raise ValueError("need at least two pairs with unequal weights")
    frozen_before = backend.frozen_fingerprint()

    def accumulated(use: Optional[Dict[str, float]], extra: float = 0.0) -> Tuple[float, torch.Tensor]:
        _clear(backend)
        total = 0.0
        for mb in microbatches(pairs, 1):
            per_pair, _ = backend.per_pair(mb, beta)
            loss = accumulated_loss(per_pair, weights_tensor(mb, use), len(pairs)) + extra
            loss.backward()
            total += float(loss.detach())
        return total, _flat(backend)

    loss_uniform, g_uniform = accumulated(None)
    _, g_ones = accumulated({p: 1.0 for p in pairs})
    loss_weighted, g_weighted = accumulated(weights)
    _, g_extra = accumulated(None, 123.0)
    singles = {}
    for p in pairs:
        _clear(backend)
        per_pair, info = backend.per_pair([p], beta)
        weighted_loss(per_pair).backward()
        singles[p] = _flat(backend)
    # Diagnostic only: post-backward scaling crosses low-precision rounding at a
    # different point from weighting the loss, so this is not a BF16 identity.
    postscaled_expected = sum(weights[p] * singles[p] for p in pairs) / len(pairs)
    # Independent reference: differentiate each explicitly weighted scalar loss,
    # then sum those gradients. Do not use accumulated_loss/weighted_loss here.
    # This preserves the production dtype and weighting location without retaining
    # multiple pair graphs in GPU memory or relaxing the numerical tolerance.
    weighted_singles = {}
    for p in pairs:
        _clear(backend)
        per_pair, _ = backend.per_pair([p], beta)
        if per_pair.numel() != 1:
            raise ValueError("single-pair gradient reference needs one scalar loss")
        weight = torch.as_tensor(weights[p], device=per_pair.device, dtype=per_pair.dtype)
        explicit_loss = per_pair.reshape(())[()] * weight / len(pairs)
        explicit_loss.backward()
        weighted_singles[p] = _flat(backend)
    expected = sum(weighted_singles.values())
    frozen_with_grad = backend.frozen_params_with_grad()
    initial = [float(backend.per_pair([p], beta)[0].detach()) for p in pairs]
    out = {
        "initial_per_pair_loss": initial, "log_2": math.log(2.0), "beta": beta,
        "gradient_norm_uniform": float(g_uniform.norm()), "nonzero_entries": int((g_uniform != 0).sum()),
        "trainable_entries": int(g_uniform.numel()), "weights": {p: weights[p] for p in pairs},
        "relative_change_uniform_vs_weighted": _rel(g_weighted, g_uniform),
        "relative_difference_all_one_weights": _rel(g_ones, g_uniform),
        "relative_change_from_detached_constant": _rel(g_extra, g_uniform),
        "relative_error_weighted_vs_per_pair_sum": _rel(g_weighted, postscaled_expected),
        "relative_error_weighted_vs_in_graph_pair_sum": _rel(g_weighted, expected),
        "weighted_sum_reference": "sum of independently differentiated weighted scalar pair losses; same dtype, no post-backward scaling",
        "postscaled_reference_role": "retained rounding diagnostic, not a mixed-precision pass criterion",
        "microbatch_size": 1, "frozen_parameters_receiving_gradients": len(frozen_with_grad),
    }
    out["checks"] = {
        "initial_loss_near_log_2": all(abs(x - math.log(2.0)) < 1e-3 for x in initial),
        "finite": bool(torch.isfinite(g_uniform).all() and torch.isfinite(g_weighted).all()),
        "policy_gradients_nonzero": out["nonzero_entries"] > 0,
        "all_one_weights_reproduce_ordinary": out["relative_difference_all_one_weights"] < tolerance,
        "heterogeneous_weights_change_gradient": out["relative_change_uniform_vs_weighted"] > 1e-3,
        "weighted_gradient_is_sum_of_weighted_pairs": out["relative_error_weighted_vs_in_graph_pair_sum"] < tolerance,
        "detached_constant_leaves_gradient": out["relative_change_from_detached_constant"] < tolerance,
        "frozen_model_receives_no_gradient": not frozen_with_grad,
        "frozen_fingerprint_unchanged": backend.frozen_fingerprint() == frozen_before,
    }
    out["passed"] = all(out["checks"].values())
    _clear(backend)
    return out


def _save(out_dir: Path, step: int, backend: SuffixBackend, optimizer, meta: Dict[str, Any]) -> Path:
    final = Path(out_dir) / f"checkpoint_{step:06d}"
    if final.exists():
        raise FileExistsError(f"refusing to overwrite {final}")
    tmp = final.with_name(final.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    backend.save_trainable(tmp / "trainable.safetensors")
    torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
    (tmp / "state.json").write_text(json.dumps({"step": step, **meta}, indent=1) + "\n")
    os.replace(tmp, final)
    return final


def train(backend: SuffixBackend, records: List[Dict[str, Any]], manifest: Dict[str, Any], cfg: InfinityTrainConfig,
          out_dir: Path, weights: Optional[Dict[str, float]] = None, stop_after: Optional[int] = None,
          log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Train or resume. A checkpoint made under any other input or setting is refused."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.arm not in TRAINING_ARMS:
        raise ValueError(f"arm must be one of {TRAINING_ARMS}")
    if (cfg.arm not in UNWEIGHTED_ARMS) != (weights is not None):
        raise ValueError("a graph-weighted arm needs weights; the uniform arm must not receive them")
    if cfg.arm not in UNWEIGHTED_ARMS and min(cfg.batch_pairs, len(records)) == 1:
        # Clipping after one weighted pair rescales to the same norm, whatever the weight.
        raise ValueError("a graph-weighted arm needs at least two pairs per optimizer step")
    reward = manifest.get("reward") or {}
    meta = {"manifest_sha256": manifest_sha256(manifest), "shared_contract_sha256": shared_contract(manifest),
            "shared_config_sha256": cfg.shared_digest(), "config_sha256": cfg.digest(),
            "frozen_fingerprint": backend.frozen_fingerprint(), "reference_revision": backend.reference_revision,
            "scorer": backend.settings.to_dict(), "adapter": backend.adapter.spec(),
            "feature_contract": reward.get("feature_contract"), "fit_sha256": reward.get("fit_sha256"),
            "weights_sha256": weights_digest(weights), "n_benign": len(backend.benign), "arm": cfg.arm}
    if hasattr(backend, "gl_meta"):  # only graph-localized runs carry this key, so older checkpoints still resume
        meta["gl"] = backend.gl_meta()
    if hasattr(backend, "reward_margin_meta"):
        meta["reward_margin"] = backend.reward_margin_meta()
    params = [p for _, p in backend.trainable_params()]
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    step = 0
    ckpt = latest_checkpoint(out_dir)
    if ckpt is not None:
        state = json.loads((ckpt / "state.json").read_text())
        diff = {k: (state.get(k), v) for k, v in meta.items() if state.get(k) != v}
        if diff:
            raise ValueError(f"{ckpt}: made under different inputs or settings, refusing to resume: {sorted(diff)}")
        backend.load_trainable(ckpt / "trainable.safetensors")
        optimizer.load_state_dict(torch.load(ckpt / "optimizer.pt", map_location="cpu", weights_only=True))
        step = state["step"]
        log(f"resumed from {ckpt.name} at step {step}")
    ids = [r["pair_id"] for r in records]
    limit = cfg.max_steps if stop_after is None else min(cfg.max_steps, stop_after)
    while step < limit:
        started = time.monotonic()
        batch = batch_for_step(ids, step, cfg.batch_pairs, cfg.seed)
        optimizer.zero_grad(set_to_none=True)
        total, per, inside, context_kl, imitation = 0.0, [], [], [], []
        for mb in microbatches(batch, cfg.microbatch_pairs):
            per_pair, info = backend.per_pair(mb, cfg.beta_dpo)
            loss = accumulated_loss(per_pair, weights_tensor(mb, weights), len(batch))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            loss.backward()
            total += float(loss.detach())
            per += [float(x) for x in per_pair.detach()]
            inside += info["inside"]
            context_kl += info.get("context_kl", [])
            imitation += info.get("imitation_nll", [])
        benign_value = 0.0
        if cfg.benign_weight > 0 and backend.benign:
            benign = backend.benign_loss(step, cfg.benign_per_step, cfg.seed)
            (cfg.benign_weight * benign).backward()
            benign_value = float(benign.detach())
        grads = [p.grad for p in params if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise FloatingPointError(f"missing or non-finite generator gradient at step {step}")
        norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
        optimizer.step()
        step += 1
        row = {"step": step, "arm": cfg.arm, "loss": total, "benign_kl": benign_value, "pairs": batch,
               "per_pair_loss": per, "inside": inside, "grad_norm": float(norm),
               "clipped": float(norm) > cfg.max_grad_norm, "seconds": round(time.monotonic() - started, 3),
               **({"context_kl": context_kl} if context_kl else {}), **({"imitation_nll": imitation} if imitation else {}), **backend.memory_stats()}
        with (out_dir / "train_log.jsonl").open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        log(f"step {step}/{cfg.max_steps} {cfg.arm} loss={total:.5f} benign={benign_value:.2e} grad={float(norm):.3e}")
        if step % cfg.checkpoint_every == 0 or step == cfg.max_steps:
            _save(out_dir, step, backend, optimizer, meta)
    return {"step": step, "finished": step >= cfg.max_steps}
