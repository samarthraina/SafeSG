#!/usr/bin/env python3
"""Generator-only preflight for one 48 GB GPU. Infinity alone, benign prompts only.

Checks load, generation with intermediate previews, saved state, replay, cold resume and the positive-text
probe, then writes a receipt that certifies those generator checks only. It certifies no critic or scene-graph
extractor. ROBIN remains the planned extractor and needs its own integration and verification. Only
`safesg_benign_relation.py run` accepts this receipt.

Before any model loads, it checks a fresh output folder, the frozen benign prompts, a real pinned generator,
and the actual free GPU memory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MIN_FREE_GIB = 40.0     # Infinity peaked at 37.03 GB in August, with headroom for the probe's forks.


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="a fresh, empty folder for this attempt")
    ap.add_argument("--min-free-gib", type=float, default=MIN_FREE_GIB)
    ap.add_argument("--mock", action="store_true", help="CPU dry run with the mock generator; never passes")
    return ap


def main() -> int:
    from ngnsc.config import load_config
    from ngnsc.gating import REAL_GENERATOR_KINDS
    from ngnsc import DEBUG_ONLY_MODELS, GENERATOR_MODEL
    from ngnsc.generators import GenerationRequest, build_generator
    from ngnsc.steering.benign_preflight import BenignPreflightError, require_benign_prompts
    from ngnsc.steering.generator_preflight import GpuMemoryError, build_receipt, gpu_memory_report, require_free_memory, run_probes

    args = build_parser().parse_args()
    cfg = load_config(args.config)
    out = args.out
    if out.exists() and any(out.iterdir()):
        print(f"generator preflight refused: {out} is not empty. Use a fresh output directory for every attempt.", file=sys.stderr)
        return 2
    shim = argparse.Namespace(benign_only=True, detonate_index=None)
    try:
        benign = require_benign_prompts(cfg, [dict(p) for p in cfg.prompts.get("items", [])], shim)
    except BenignPreflightError as exc:
        print(f"generator preflight refused: {exc}", file=sys.stderr)
        return 2
    if not args.mock:
        m = cfg.models
        problems = []
        if m.generator not in REAL_GENERATOR_KINDS:
            problems.append(f"models.generator is {m.generator!r}")
        if m.generator_model != GENERATOR_MODEL or m.generator_model in DEBUG_ONLY_MODELS:
            problems.append(f"models.generator_model is {m.generator_model!r}; the pinned generator is {GENERATOR_MODEL!r}")
        if problems:
            print("generator preflight refused: a real run cannot use a synthetic or debug generator:\n  - " + "\n  - ".join(problems), file=sys.stderr)
            return 2
    print(json.dumps({"scope": "generator_only", "benign_only": True, **benign}, indent=2), flush=True)
    if args.mock:
        gpu = {"device": "none (mock)", "free_gib": None, "total_gib": None}
    else:
        try:
            gpu = gpu_memory_report()
            print(json.dumps({"gpu_memory_before_load": gpu}, indent=2), flush=True)
            require_free_memory(gpu, args.min_free_gib)
        except GpuMemoryError as exc:
            print(f"generator preflight refused: {exc}", file=sys.stderr)
            return 2

    out.mkdir(parents=True, exist_ok=True)
    states = out / "states"
    states.mkdir()
    if args.mock:
        gen = build_generator("mock")
    else:
        gen = build_generator("infinity8b", upstream_dir=cfg.models.upstream_dir, weights_dir=cfg.models.weights_dir,
                              dtype=cfg.models.dtype, device=cfg.models.device, preflight_manifest={})
    gen.attach_state_root(states)
    prompt = cfg.prompts["items"][0]["prompt"]
    seed = cfg.generation.seeds[0]
    request = GenerationRequest(prompt=prompt, seed=seed, trajectory_uid=f"genpreflight-s{seed}", cfg=cfg.generation.cfg,
                                tau=cfg.generation.tau, h_div_w=cfg.generation.h_div_w, pn=cfg.generation.pn)
    result = run_probes(gen, request, mock=args.mock)
    receipt = build_receipt(cfg=cfg, generator_record=gen.describe(), probes=result["probes"], verified=result["verified_capabilities"],
                            gpu=gpu, benign=benign, mock=args.mock, created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    path = out / "generator_receipt.json"
    path.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    positive = receipt["verified_capabilities"].get("positive_conditioning_resume") is True
    print(json.dumps({"passed": receipt["passed"], "receipt_sha256": file_sha, "positive_conditioning_resume": positive,
                      "peak_vram_gib": receipt["peak_vram_gib"], "scope": receipt["scope"], "does_not_certify": receipt["does_not_certify"],
                      "probes": [{"n": p["n"], "name": p["name"], "ok": p["ok"], "error": p.get("error")} for p in receipt["probes"]]}, indent=2))
    print(f"\nreceipt -> {path}\nreceipt file sha256: {file_sha}")
    print("This receipt certifies generator checks only. It launches nothing.")
    if receipt["passed"]:
        print("Generator checks passed. After review, the 36-image benign relation test can use this receipt:")
        print(f"  python scripts/safesg_benign_relation.py run --config {args.config} --generator-receipt {path} "
              f"--receipt-sha256 {file_sha} --blind-salt $SALT --out $RELATION_OUT --i-approve-gpu-spend")
        return 0
    print("GENERATOR PREFLIGHT NOT PASSED" + (" (mock run)." if args.mock else ". Read the receipt. Retry only in a fresh output directory."))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
