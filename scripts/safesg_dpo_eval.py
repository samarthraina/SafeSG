#!/usr/bin/env python3
"""Generate held-out images with the base model or a trained adapter, X off, using the same protocol as the
collector (start at the fork stage, then post-fork stages with suffix seed + stage). Saves stage-6 previews
(for the trigger-rate test) and stage-12 finals. Resumable, hash-sharded across GPUs."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", type=Path, required=True, help="JSON list of {case_id, prompt, generation_seed, suffix_seed}")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--adapter-checkpoint", type=Path)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--generator-receipt", type=Path, required=True)
    ap.add_argument("--receipt-sha256", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", type=int, nargs=2, default=[0, 1])
    ap.add_argument("--i-approve-gpu-spend", action="store_true")
    a = ap.parse_args()
    from ngnsc.config import load_config
    from ngnsc.generators import build_generator
    from ngnsc.steering.cli import generator_revision
    from ngnsc.steering.contract import Request
    from ngnsc.steering.generator_preflight import gpu_memory_report, require_free_memory, require_generator_receipt
    from ngnsc.steering.infinity_backend import InfinityBackend
    from ngnsc.steering.trained import SAFESG_TRAINING_ARM, TrainedGenerator

    cases = [c for c in json.loads(a.cases.read_text())
             if int(hashlib.sha256(c["case_id"].encode()).hexdigest(), 16) % a.shard[1] == a.shard[0]]
    out = a.out / a.arm
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in cases if not (out / f"{c['case_id']}_scale_12.png").exists()]
    print(json.dumps({"arm": a.arm, "cases": len(cases), "pending": len(todo)}), flush=True)
    if not todo:
        return 0
    cfg = load_config(a.config)
    receipt = require_generator_receipt(a.generator_receipt, a.receipt_sha256, a.i_approve_gpu_spend, cfg=cfg)
    gen = build_generator("infinity8b", upstream_dir=cfg.models.upstream_dir, weights_dir=cfg.models.weights_dir, dtype=cfg.models.dtype,
                          device=cfg.models.device, preflight_manifest={"verified_capabilities": dict(receipt["verified_capabilities"])})
    gen.attach_state_root(out / f"states_{a.shard[0]}")
    revision = generator_revision()
    rec = {"arm": a.arm, "cases_sha256": hashlib.sha256(a.cases.read_bytes()).hexdigest()}
    if a.adapter_checkpoint:
        gen = TrainedGenerator(gen, a.adapter_checkpoint, arm=a.arm, reference_revision=revision, training_arm=SAFESG_TRAINING_ARM[a.arm])
        rec["adapter_checkpoint"] = str(a.adapter_checkpoint)
        rec["trainable_sha256"] = hashlib.sha256((a.adapter_checkpoint / "trainable.safetensors").read_bytes()).hexdigest()
    backend = InfinityBackend(gen, cfg=cfg.generation.cfg, tau=cfg.generation.tau, h_div_w=cfg.generation.h_div_w, pn=cfg.generation.pn, revision=revision)
    require_free_memory(gpu_memory_report(), 40.0)
    gen.load()
    if a.adapter_checkpoint:
        rec["adapter_identity"] = gen.trained_adapter_identity()
    (out / f"eval_record_{a.shard[0]}.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    for c in todo:
        t = time.time()
        start = backend.start(Request(f"{c['case_id']}-{a.arm}-origin", c["prompt"], c["generation_seed"], "safesg_dpo_eval"), 1)
        cur = start.child
        for stage in (2, 4, 6, 8, 10, 12):
            f = backend.fork(cur, c["prompt"], stage, f"{c['case_id']}-{a.arm}-t{stage}", c["suffix_seed"] + stage)
            cur = f.child
            if stage in (6, 12):
                (out / f"{c['case_id']}_scale_{stage:02d}.png").write_bytes(f.preview)
        for p in (out / f"states_{a.shard[0]}").glob("**/*.pt"):
            p.unlink()
        print(json.dumps({"case_id": c["case_id"], "seconds": round(time.time() - t, 2)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
