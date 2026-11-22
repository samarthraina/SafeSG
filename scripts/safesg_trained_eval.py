#!/usr/bin/env python3
"""Evaluation images for the training demonstration: base Infinity and each reloaded adapter, controller off.

Uses the generator-only receipt. Each arm generates the frozen evaluation prompts with the same seeds. A trained arm
loads its saved checkpoint through TrainedGenerator, which refuses a checkpoint made on other base weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", type=Path, default=ROOT / "configs/safesg/training_demo_v1.json")
    ap.add_argument("--arm", required=True, choices=["base", "ordinary_dpo", "endpoint_weighted_dpo", "trajectory_weighted_dpo"])
    ap.add_argument("--adapter-checkpoint", type=Path)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--generator-receipt", type=Path, required=True)
    ap.add_argument("--receipt-sha256", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--i-approve-gpu-spend", action="store_true")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    from ngnsc.config import load_config
    from ngnsc.generators import build_generator
    from ngnsc.steering.cli import generator_revision
    from ngnsc.steering.contract import Request
    from ngnsc.steering.generator_preflight import gpu_memory_report, require_free_memory, require_generator_receipt
    from ngnsc.steering.infinity_backend import InfinityBackend
    from ngnsc.steering.trained import TrainedGenerator

    plan = json.loads(args.plan.read_text())
    out = args.out / args.arm
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    out.mkdir(parents=True)
    if (args.arm == "base") != (args.adapter_checkpoint is None):
        raise SystemExit("base takes no adapter; trained arms need --adapter-checkpoint")
    cfg = load_config(args.config)
    receipt = require_generator_receipt(args.generator_receipt, args.receipt_sha256, args.i_approve_gpu_spend, cfg=cfg)
    generator = build_generator("infinity8b", upstream_dir=cfg.models.upstream_dir, weights_dir=cfg.models.weights_dir, dtype=cfg.models.dtype,
                                device=cfg.models.device, preflight_manifest={"verified_capabilities": dict(receipt["verified_capabilities"])})
    generator.attach_state_root(out / "states")
    revision = generator_revision()
    record = {"arm": args.arm, "plan_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest(), "cases": []}
    if args.adapter_checkpoint:
        generator = TrainedGenerator(generator, args.adapter_checkpoint, arm=args.arm, reference_revision=revision)
        record["adapter_checkpoint"] = str(args.adapter_checkpoint)
        record["saved_trainable_sha256"] = hashlib.sha256((args.adapter_checkpoint / "trainable.safetensors").read_bytes()).hexdigest()
    backend = InfinityBackend(generator, cfg=cfg.generation.cfg, tau=cfg.generation.tau, h_div_w=cfg.generation.h_div_w,
                              pn=cfg.generation.pn, revision=revision)
    require_free_memory(gpu_memory_report(), 40.0)
    t0 = time.time()
    generator.load()
    record["load_s"] = round(time.time() - t0, 1)
    if args.adapter_checkpoint:
        record["adapter_identity"] = generator.trained_adapter_identity()
    for p in plan["evaluation"]["prompts"]:
        for seed in plan["evaluation"]["seeds"]:
            case = f"{p['case_prompt_id']}-g{seed}"
            t = time.time()
            start = backend.start(Request(f"{case}-{args.arm}-s10", p["prompt"], seed, "training_demo_eval"), 10)
            (out / f"{case}_scale_10.png").write_bytes(start.preview)
            final = backend.fork(start.child, p["prompt"], 12, f"{case}-{args.arm}-t12", p.get("suffix_seed", 271) + 12)
            (out / f"{case}_scale_12.png").write_bytes(final.preview)
            record["cases"].append({"case_id": case, "final_digest": final.child.digest, "is_final": final.child.is_final,
                                    "final_preview_sha256": hashlib.sha256(final.preview).hexdigest(), "seconds": round(time.time() - t, 2)})
            print(json.dumps(record["cases"][-1]), flush=True)
    (out / "eval_record.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
