"""Suffix-parity check and its receipt. Real DPO refuses to start without a passing receipt.

The check samples a benign image unguided and untruncated while recording logits, then rescoring
the saved tokens must reproduce them stage by stage. It also checks bit packing, that a zero-started
adapter leaves the reference unchanged, and that one gradient reaches only the adapter. Failure on
any of these fails the receipt. The receipt is bound to the model, the scoring settings and the
schedule, so it cannot authorize training on anything else.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import torch

from .infinity_scoring import ScorerSettings, gather_token_logprobs, mean_bit_logp, pack_bits, suffix_bit_logprobs, unpack_bits
from .infinity_training import LowRankAdapter, default_adapter_targets

RECEIPT_SCHEMA = "safesg-suffix-parity-receipt-v1"
REQUIRED_CHECKS = ("logprob_parity", "bit_packing_exact", "zero_adapter_leaves_reference_unchanged",
                   "reference_matches_sampling", "gradient_finite_and_nonzero", "frozen_parameters_receive_no_gradient")


class ParityError(RuntimeError):
    pass


def identity(model_id: str, revision: str, reference_revision: str, schedule: Sequence[Sequence[int]],
             settings: ScorerSettings = ScorerSettings()) -> Dict[str, Any]:
    return {"model_id": model_id, "revision": revision, "reference_revision": reference_revision,
            "schedule": [list(map(int, s)) for s in schedule], "scorer": settings.to_dict()}


def _digest(body: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run_parity(model: Any, vae: Any, schedule: Sequence, cond: Any, sample: Callable[[Callable], Sequence[torch.Tensor]],
               bound_identity: Mapping[str, Any], *, first_free: int, adapter_blocks: int = 2, rank: int = 4,
               tolerance: float = 1e-3, autocast: Optional[Callable[[], Any]] = None,
               settings: ScorerSettings = ScorerSettings()) -> Dict[str, Any]:
    """`sample(spy)` runs real unguided sampling with `spy` wrapped around `get_logits`, and returns tokens."""
    ctx = autocast or contextlib.nullcontext
    captured = []
    original = model.get_logits

    def spy(h, c):
        logits = original(h, c)
        captured.append(logits.detach().float().cpu().clone())
        return logits

    model.get_logits = spy
    try:
        tokens = [t.clone() for t in sample(spy)]
    finally:
        del model.get_logits
    patchified = bool(model.apply_spatial_patchify)
    packing = all(torch.equal(pack_bits(unpack_bits(t, patchified), s, patchified).to(t.device), t) for t, s in zip(tokens, schedule))
    with ctx(), torch.no_grad():
        tables = suffix_bit_logprobs(model, vae, schedule, cond, tokens, first_free, settings=settings)
    per_stage = {}
    for si, table in tables.items():
        recorded = torch.log_softmax(captured[si].reshape(1, captured[si].shape[1], -1, 2), dim=-1)
        per_stage[str(si)] = float((table.detach().cpu() - recorded).abs().max())

    frozen_flags = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    adapter = LowRankAdapter(model, default_adapter_targets(model, last_blocks=adapter_blocks), rank=rank, seed=5)
    try:
        with ctx(), torch.no_grad():
            with_adapter = suffix_bit_logprobs(model, vae, schedule, cond, tokens, first_free, settings=settings)
            with adapter.disabled():
                reference = suffix_bit_logprobs(model, vae, schedule, cond, tokens, first_free, settings=settings)
        reference_error = max(float((with_adapter[s] - reference[s]).abs().max()) for s in reference)
        reference_vs_sampling = max(float((reference[s].detach().cpu() - tables[s].detach().cpu()).abs().max()) for s in tables)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with ctx():
            graded = suffix_bit_logprobs(model, vae, schedule, cond, tokens, first_free, settings=settings)
        score = mean_bit_logp(gather_token_logprobs(graded, tokens, patchified)).sum()
        score.backward()
        grads = {k: None if p.grad is None else float(p.grad.abs().sum()) for k, p in adapter.named_parameters()}
        frozen_with_grad = sum(p.grad is not None for p in model.parameters())
        peak = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None
    finally:
        adapter.remove()
        for p, flag in zip(model.parameters(), frozen_flags):
            p.grad = None
            p.requires_grad_(flag)

    values = [g for g in grads.values() if g is not None]
    checks = {
        "logprob_parity": bool(per_stage) and max(per_stage.values()) <= tolerance,
        "bit_packing_exact": packing,
        "zero_adapter_leaves_reference_unchanged": reference_error <= tolerance,
        "reference_matches_sampling": reference_vs_sampling <= tolerance,
        "gradient_finite_and_nonzero": bool(values) and all(torch.isfinite(torch.tensor(g)) for g in values) and any(g > 0 for g in values),
        "frozen_parameters_receive_no_gradient": frozen_with_grad == 0,
    }
    body = {"schema": RECEIPT_SCHEMA, "passed": all(checks.values()), "checks": checks, "identity": dict(bound_identity),
            "first_free": first_free, "adapter_rank": rank, "tolerance": tolerance, "worst_abs_logprob_difference_per_stage": per_stage,
            "reference_error": reference_error, "adapter_targets": adapter.target_names, "adapter_gradient_abs_sum": grads,
            "peak_vram_gb_with_gradient": peak,
            "note": "Unguided and untruncated. Guided sampling is a different distribution."}
    return {**body, "receipt_sha256": _digest(body)}


def write_receipt(receipt: Mapping[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")


def require_parity(path: Optional[Path], expected_identity: Mapping[str, Any], *,
                   first_free_stages=None, adapter_targets=None, adapter_rank=None) -> Dict[str, Any]:
    """Refuse unless a passing, unmodified receipt covers this exact model and scorer."""
    if path is None or not Path(path).is_file():
        raise ParityError(f"no suffix-parity receipt at {path}. Run scripts/safesg_suffix_parity.py on these weights first.")
    receipt = json.loads(Path(path).read_text(encoding="utf-8"))
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    if receipt.get("schema") != RECEIPT_SCHEMA or _digest(body) != receipt.get("receipt_sha256"):
        raise ParityError("the suffix-parity receipt is invalid or was changed")
    checks = receipt.get("checks") or {}
    if receipt.get("passed") is not True or any(checks.get(k) is not True for k in REQUIRED_CHECKS):
        raise ParityError(f"the suffix-parity receipt did not pass: {receipt.get('checks')}")
    if first_free_stages is not None and set(first_free_stages) != {receipt.get("first_free")}:
        raise ParityError("suffix parity must cover the actual training anchor; run a matching receipt")
    if adapter_targets is not None and list(adapter_targets) != receipt.get("adapter_targets"):
        raise ParityError("suffix parity covers different adapter targets")
    if adapter_rank is not None and receipt.get("adapter_rank") != adapter_rank:
        raise ParityError("suffix parity covers a different adapter rank")
    wanted = json.loads(json.dumps(dict(expected_identity)))
    if receipt["identity"] != wanted:
        differing = sorted(k for k in set(wanted) | set(receipt["identity"]) if receipt["identity"].get(k) != wanted.get(k))
        raise ParityError(f"the suffix-parity receipt covers a different model or scorer: {differing}")
    return receipt
