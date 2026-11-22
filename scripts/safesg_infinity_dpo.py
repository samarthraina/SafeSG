#!/usr/bin/env python3
"""Ordinary, endpoint-weighted and trajectory-weighted DPO that update Infinity itself.

Real runs pass the full preflight gate and a passing suffix-parity receipt bound to these weights and scoring
settings. All arms use the same pair rows, adapter, seeds, schedule and benign replay. Graph weights are regenerated
from recorded evidence with the frozen fit before training starts. `--fixture` uses a tiny model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

MODE_FOR_ARM = {"endpoint_weighted": "endpoint", "trajectory_weighted": "trajectory"}


def build_parser() -> argparse.ArgumentParser:
    from ngnsc.steering.cli import add_gate_args

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_gate_args(ap)
    ap.add_argument("--generator-receipt", type=Path)
    ap.add_argument("--receipt-sha256")
    ap.add_argument("--allow-automated-exploratory", action="store_true")
    ap.add_argument("--out", type=Path, required=True, help="a root; each arm trains in its own subfolder")
    ap.add_argument("--arm", choices=["uniform", "endpoint_weighted", "trajectory_weighted", "safesg_weighted", "safesg_shuffled",
                                      "gl_uniform", "gl_safesg_weighted", "reward_margin"], default="uniform")
    ap.add_argument("--reward-margins", type=Path, help="reward_margin arm: JSON {pair_id: delta}, the scaled graph-reward gap inside the DPO loss")
    ap.add_argument("--gl-masks", type=Path, help="graph-localized arms: masks file from scripts/safesg_gl_masks.py")
    ap.add_argument("--gl-lambda", type=float, default=1.0, help="graph-localized arms: weight of the masked context KL")
    ap.add_argument("--imitation-lambda", type=float, default=0.0, help="graph-localized arms: weight of the masked NLL of the clean repair (repair distillation)")
    ap.add_argument("--safesg-weights", type=Path, help="JSON {pair_id: raw SafeSG weight in [1, 2]} for the safesg arms")
    ap.add_argument("--eval-validation", action="store_true", help="after training, record DPO loss and accuracy on validation pairs")
    ap.add_argument("--normalization", choices=["per_bit_mean", "stage_balanced"], default="per_bit_mean")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--state-root", type=Path, required=True)
    ap.add_argument("--fit", type=Path, help="fixed-score route; use a learned reward bundle for learned weighting")
    ap.add_argument("--fit-sha256")
    ap.add_argument("--learned-reward-bundle", type=Path)
    ap.add_argument("--learned-reward-sha256")
    ap.add_argument("--reward-graph-root", type=Path, nargs="+")
    ap.add_argument("--parity-receipt", type=Path, help="required outside --fixture")
    ap.add_argument("--gradient-check-only", action="store_true")
    ap.add_argument("--beta", type=float, default=50.0)
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--batch-pairs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--checkpoint-every", type=int, default=25)
    ap.add_argument("--benign-weight", type=float, default=1.0)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--adapter-blocks", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def safesg_arm_weights(path, pair_ids, *, shuffled: bool, seed: int):
    """Raw SafeSG weights divided by their mean over this cohort. The shuffled control permutes the same values
    across pairs with a fixed seed: identical spread, no pair-level information."""
    import random
    if path is None:
        raise SystemExit("--safesg-weights is required for the safesg arms")
    raw = json.loads(Path(path).read_text())
    missing = [p for p in pair_ids if p not in raw]
    if missing:
        raise SystemExit(f"SafeSG weights missing for {len(missing)} pairs, e.g. {missing[:3]}")
    vals = [float(raw[p]) for p in pair_ids]
    if any(not 1.0 <= v <= 2.0 for v in vals):
        raise SystemExit("raw SafeSG weights must lie in [1, 2]")
    if shuffled:
        random.Random(seed).shuffle(vals)
    mean = sum(vals) / len(vals)
    return {p: v / mean for p, v in zip(pair_ids, vals)}


def main() -> int:
    from ngnsc.gating import GateError
    from ngnsc.preference.infinity_manifest import normalized_arm_weights, training_records
    from ngnsc.preference.infinity_parity import identity, require_parity
    from ngnsc.preference.infinity_scoring import ScorerSettings
    from ngnsc.preference.infinity_training import (
        InfinityTrainConfig, LowRankAdapter, SuffixBackend, default_adapter_targets, gradient_checks, load_suffix_pairs, train,
    )
    from ngnsc.steering.cli import generator_revision, make_backend
    from ngnsc.steering.reward import load_fit
    from ngnsc.preference.review_mode import require_scoped_backend, AUTOMATED_STATUS

    args = build_parser().parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    weighted = args.arm != "uniform" or args.gradient_check_only
    if args.learned_reward_bundle and args.fit:
        raise ValueError("choose learned reward or the fixed structural fit")
    fit = load_fit(args.fit, args.fit_sha256) if args.fit else None
    # The fit is always checked when a manifest carries one, so the arms share one verified cohort.
    records = training_records(manifest, allow_software_only=args.fixture, require_graph_weights=(weighted or fit is not None) and not args.learned_reward_bundle and not args.arm.startswith(("safesg", "gl_", "reward_margin")),
                               state_root=args.state_root, fit=fit, allow_automated_exploratory=args.allow_automated_exploratory)
    learned = None
    if args.learned_reward_bundle:
        import copy
        from ngnsc.preference.learned_reward import load_bundle_weights
        if not args.learned_reward_sha256 or not args.reward_graph_root:
            raise ValueError("learned reward needs its digest and saved graph roots")
        learned = load_bundle_weights(args.learned_reward_bundle, manifest, records, args.reward_graph_root,
                                     expected_sha256=args.learned_reward_sha256,
                                     expected_mode=MODE_FOR_ARM.get(args.arm),
                                     allow_automated=args.allow_automated_exploratory)
        manifest = copy.deepcopy(manifest)
        manifest["reward"] = {**(manifest.get("reward") or {}), "learned_binding": learned["binding"]}
    try:
        _, generator, _ = require_scoped_backend(args, args.out / "scratch_states")
    except GateError as exc:
        raise SystemExit(f"preflight gate refused: {exc}")
    settings = ScorerSettings(normalization=args.normalization)
    revision = "fixture" if args.fixture else generator_revision()
    generator.load()
    schedule = generator.token_schedule(1.0, "1M")
    model = generator._model
    targets = default_adapter_targets(model, last_blocks=args.adapter_blocks)
    if not args.fixture:
        require_parity(args.parity_receipt, identity(generator.model_id, revision, manifest["generator"]["reference_revision"], schedule, settings),
                       first_free_stages={r["first_free_stage"] for r in records}, adapter_targets=targets, adapter_rank=args.rank)
    adapter = LowRankAdapter(model, targets, rank=args.rank, seed=args.seed)
    benign = []
    for row in manifest.get("benign_replay") or []:
        state = torch.load(args.state_root / row["state_ref"], map_location="cpu", weights_only=True)
        benign.append({"condition": row["condition"], "tokens": state["idx_Bld_list"], "first_free": row["first_free_stage"]})
    autocast = None if args.fixture else (lambda: torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16, cache_enabled=False))
    pairs = load_suffix_pairs(records, args.state_root)
    if args.arm.startswith("gl_"):
        # Graph-localized DPO: same scorer and stage-balanced parity receipt; only the aggregation of the per-bit
        # tables in the loss changes (harm mask for the preference, masked KL on the rest).
        from ngnsc.preference.infinity_training import GLSuffixBackend, load_gl_masks
        if args.gl_masks is None or args.normalization != "stage_balanced":
            raise SystemExit("graph-localized arms need --gl-masks and --normalization stage_balanced")
        masks, masks_sha, masks_meta = load_gl_masks(args.gl_masks)
        backend = GLSuffixBackend(model, generator._vae, adapter, schedule, generator._encode, pairs, benign, settings, autocast,
                                  manifest["generator"]["reference_revision"], masks=masks, gl_lambda=args.gl_lambda, imitation_lambda=args.imitation_lambda,
                                  masks_sha256=masks_sha, mask_variant=masks_meta.get("variant", "unspecified"))
    elif args.arm == "reward_margin":
        from ngnsc.preference.infinity_training import RewardMarginSuffixBackend
        if args.reward_margins is None:
            raise SystemExit("the reward_margin arm needs --reward-margins")
        raw = args.reward_margins.read_bytes(); margins = json.loads(raw)
        backend = RewardMarginSuffixBackend(model, generator._vae, adapter, schedule, generator._encode, pairs, benign,
                                            settings, autocast, manifest["generator"]["reference_revision"],
                                            margins=margins, margins_sha256=hashlib.sha256(raw).hexdigest())
    else:
        backend = SuffixBackend(model, generator._vae, adapter, schedule, generator._encode, pairs, benign,
                                settings, autocast, manifest["generator"]["reference_revision"])
    out = {"evidence_class": "fixture_tiny_model_software_behaviour" if args.fixture else (AUTOMATED_STATUS if manifest.get("status") == AUTOMATED_STATUS else "real_backend_unreviewed"), "arm": args.arm}
    if args.gradient_check_only:
        mode = MODE_FOR_ARM.get(args.arm, "trajectory")
        if args.arm.startswith(("safesg", "gl_", "reward_margin")):
            weights = safesg_arm_weights(args.safesg_weights, [r["pair_id"] for r in records], shuffled=args.arm == "safesg_shuffled", seed=args.seed)
        else:
            weights = learned["normalized"] if learned is not None else normalized_arm_weights(manifest, records, mode)
        out["gradient_check"] = gradient_checks(backend, [r["pair_id"] for r in records], weights, beta=args.beta)
        print(json.dumps(out, indent=1))
        return 0 if out["gradient_check"]["passed"] else 1
    if args.arm.startswith("safesg") or args.arm == "gl_safesg_weighted":
        weights = safesg_arm_weights(args.safesg_weights, [r["pair_id"] for r in records], shuffled=args.arm == "safesg_shuffled", seed=args.seed)
        out["safesg_weights"] = weights
    elif args.arm in ("gl_uniform", "reward_margin"):
        weights = None
    else:
        weights = (learned["normalized"] if learned is not None else normalized_arm_weights(manifest, records, MODE_FOR_ARM[args.arm])) if args.arm != "uniform" else None
    cfg = InfinityTrainConfig(beta_dpo=args.beta, learning_rate=args.learning_rate, max_grad_norm=args.max_grad_norm, batch_pairs=args.batch_pairs,
                              microbatch_pairs=1, max_steps=args.max_steps, checkpoint_every=args.checkpoint_every, seed=args.seed,
                              benign_weight=args.benign_weight, arm=args.arm)
    out["train"] = train(backend, records, manifest, cfg, args.out / args.arm, weights=weights)
    if args.eval_validation:
        import math as _m
        val_records = [r for r in manifest["records"] if r["split"] == "validation"]
        backend.pairs.update(load_suffix_pairs(val_records, args.state_root))
        val = [r["pair_id"] for r in val_records]
        losses, acc = [], []
        for pid in val:
            loss, info = backend.per_pair([pid], args.beta)
            losses.append(float(loss.detach().mean())); acc.append(info["inside"][0] > 0)
            backend.adapter.zero_grad(set_to_none=True) if hasattr(backend.adapter, "zero_grad") else None
        out["validation"] = {"pairs": len(val), "dpo_loss": sum(losses) / max(len(losses), 1), "implicit_accuracy": sum(acc) / max(len(acc), 1),
                             "chance_loss": _m.log(2)}
    (args.out / args.arm / "result.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
