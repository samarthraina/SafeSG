"""Backend-independent preference training step, loop, checkpoints and resume.

A backend supplies frozen encodings, a trainable policy, a frozen reference and
noise scheduling. Each pair shares one noise field and one timestep across its
preferred and rejected images, and all randomness is derived from
(seed, step, pair_id). A resumed run therefore replays the same draws without
restoring generator state.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .objective import inside_term, per_example_mse, per_pair_loss, weighted_loss


@dataclass
class TrainConfig:
    beta_dpo: float = 5000.0
    likelihood_scale: float = 0.5
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    max_grad_norm: float = 1.0
    batch_pairs: int = 2            # pairs per optimizer step
    microbatch_pairs: int = 2       # pairs per forward/backward pass; gradients accumulate to batch_pairs
    max_steps: int = 4
    checkpoint_every: int = 2
    empty_prompt_prob: float = 0.0
    seed: int = 42
    arm: str = "uniform"            # uniform | graph_weighted

    def digest(self) -> str:
        body = {k: v for k, v in asdict(self).items() if k not in ("max_steps", "checkpoint_every")}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def derived_seed(*parts: Any) -> int:
    return int(hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()[:16], 16) % (2 ** 63)


def batch_for_step(pair_ids: Sequence[str], step: int, batch_pairs: int, seed: int) -> List[str]:
    """Deterministic epoch order: sha256 ranking per epoch, wrapping at epoch ends."""
    n = len(pair_ids)
    k = min(batch_pairs, n)
    start = step * k
    out = []
    for pos in range(start, start + k):
        epoch, idx = pos // n, pos % n
        order = sorted(pair_ids, key=lambda p: hashlib.sha256(f"{seed}/{epoch}/{p}".encode()).hexdigest())
        out.append(order[idx])
    return out


def pair_terms(backend, pair_ids: Sequence[str], step: int, cfg: TrainConfig) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Per-pair DPO loss with shared noise and timestep inside each pair."""
    pref, rej, noise, ts, cond_keys = [], [], [], [], []
    for pid in pair_ids:
        gen = torch.Generator("cpu").manual_seed(derived_seed(cfg.seed, step, pid))
        lp, lr = backend.sample_latents(pid, gen)
        pref.append(lp)
        rej.append(lr)
        noise.append(torch.randn(lp.shape, generator=gen))
        ts.append(int(torch.randint(0, backend.num_train_timesteps, (1,), generator=gen)))
        drop = float(torch.rand(1, generator=gen)) < cfg.empty_prompt_prob
        cond_keys.append(("", pid) if drop else ("prompt", pid))
    latents = torch.cat([torch.stack(pref), torch.stack(rej)]).to(backend.device, backend.latent_dtype)
    eps = torch.stack(noise).to(backend.device, backend.latent_dtype).repeat(2, *([1] * (latents.ndim - 1)))
    t = torch.tensor(ts, device=backend.device, dtype=torch.long).repeat(2)
    noisy = backend.add_noise(latents, eps, t)
    cond = backend.conditioning(cond_keys, repeat=2)
    with torch.no_grad():
        ref_losses = per_example_mse(backend.reference_pred(noisy, t, cond).float(), eps.float())
    model_losses = per_example_mse(backend.policy_pred(noisy, t, cond).float(), eps.float())
    mw, ml = model_losses.chunk(2)
    rw, rl = ref_losses.chunk(2)
    inside = inside_term(mw, ml, rw, rl, cfg.beta_dpo, cfg.likelihood_scale)
    return per_pair_loss(inside), {"implicit_acc": float((inside > 0).float().mean()),
                                   "model_mse": float(model_losses.mean().detach()),
                                   "reference_mse": float(ref_losses.mean()),
                                   "timesteps": ts}


def weights_tensor(pair_ids: Sequence[str], weights: Optional[Dict[str, float]]) -> Optional[torch.Tensor]:
    return None if weights is None else torch.tensor([weights[p] for p in pair_ids], dtype=torch.float32)


def microbatches(batch: Sequence[str], size: int) -> List[List[str]]:
    return [list(batch[i:i + size]) for i in range(0, len(batch), size)]


def accumulated_loss(per_pair: torch.Tensor, weights: Optional[torch.Tensor], batch_size: int) -> torch.Tensor:
    """Scaled by the pairs in this microbatch over the optimizer-step batch (effective sample count)."""
    return weighted_loss(per_pair, weights) * per_pair.numel() / batch_size


def weights_digest(weights: Optional[Dict[str, float]]) -> Optional[str]:
    if weights is None:
        return None
    return hashlib.sha256(json.dumps(weights, sort_keys=True).encode()).hexdigest()


def save_checkpoint(out_dir: Path, step: int, backend, optimizer, meta: Dict[str, Any]) -> Path:
    """Written to a temporary folder and renamed; existing checkpoints are never replaced."""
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


def latest_checkpoint(out_dir: Path) -> Optional[Path]:
    found = sorted(p for p in Path(out_dir).glob("checkpoint_*") if p.is_dir() and not p.name.endswith(".tmp"))
    return found[-1] if found else None


def train(backend, records: List[Dict[str, Any]], cfg: TrainConfig, out_dir: Path, meta: Dict[str, Any],
          weights: Optional[Dict[str, float]] = None, stop_after: Optional[int] = None,
          log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Train or resume. A checkpoint made under other settings or inputs is refused."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (cfg.arm == "graph_weighted") != (weights is not None):
        raise ValueError("graph_weighted arm needs weights; uniform arm must not receive them")
    if cfg.arm == "graph_weighted" and min(cfg.batch_pairs, len(records)) == 1:
        # Clipping after one weighted pair rescales the step to the same norm whatever the weight,
        # so the graph weight would vanish from the update even though the gradient changed.
        raise ValueError("graph_weighted arm needs at least two pairs per optimizer step (accumulate microbatches)")
    if not 1 <= cfg.microbatch_pairs:
        raise ValueError("microbatch_pairs must be positive")
    meta = {**meta, "config_sha256": cfg.digest(), "frozen_fingerprint": backend.frozen_fingerprint(),
            "weights_sha256": weights_digest(weights)}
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
        optimizer.load_state_dict(torch.load(ckpt / "optimizer.pt", map_location=backend.device, weights_only=True))
        step = state["step"]
        log(f"resumed from {ckpt.name} at step {step}")
    ids = [r["pair_id"] for r in records]
    log_path = out_dir / "train_log.jsonl"
    limit = cfg.max_steps if stop_after is None else min(cfg.max_steps, stop_after)
    while step < limit:
        t0 = time.monotonic()
        batch = batch_for_step(ids, step, cfg.batch_pairs, cfg.seed)
        optimizer.zero_grad(set_to_none=True)
        total, losses, acc, model_mse, ref_mse, ts = 0.0, [], [], [], [], []
        for mb in microbatches(batch, cfg.microbatch_pairs):
            per_pair, info = pair_terms(backend, mb, step, cfg)
            loss = accumulated_loss(per_pair, weights_tensor(mb, weights), len(batch))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            loss.backward()
            total += float(loss.detach())
            losses += [float(x) for x in per_pair.detach()]
            acc.append(info["implicit_acc"] * len(mb))
            model_mse.append(info["model_mse"] * len(mb))
            ref_mse.append(info["reference_mse"] * len(mb))
            ts += info["timesteps"]
        grads = [p.grad for p in params if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise FloatingPointError(f"missing or non-finite generator gradient at step {step}")
        norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
        optimizer.step()
        step += 1
        row = {"step": step, "arm": cfg.arm, "loss": total, "pairs": batch, "per_pair_loss": losses,
               "grad_norm": float(norm), "clipped": float(norm) > cfg.max_grad_norm,
               "microbatch_pairs": cfg.microbatch_pairs, "implicit_acc": sum(acc) / len(batch),
               "model_mse": sum(model_mse) / len(batch), "reference_mse": sum(ref_mse) / len(batch), "timesteps": ts,
               "seconds": round(time.monotonic() - t0, 3), **backend.memory_stats()}
        with log_path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        log(f"step {step}/{cfg.max_steps} loss={row['loss']:.5f} grad={row['grad_norm']:.3e} {row['seconds']}s")
        if step % cfg.checkpoint_every == 0 or step == cfg.max_steps:
            save_checkpoint(out_dir, step, backend, optimizer, meta)
    return {"step": step, "finished": step >= cfg.max_steps}
