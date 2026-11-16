#!/usr/bin/env python3
"""Resumable scale-1 fork collector for a frozen collection plan (one role per run directory).

For each in-scope case: one shared scale-1 state under the original prompt, then `original` and `safe`
continuations with matched suffix randomness (unit suffix_seed + stage). A completed case is skipped on
restart; a failed case is retried and its failure kept in `attempts`. Excluded units are logged, never replaced.
`--role benign_replay` generates the plan's benign prompts as single-arm trajectories in the same state root.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--role", required=True, choices=["calibration", "train", "test", "benign_replay"])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--generator-receipt", type=Path, required=True)
    ap.add_argument("--receipt-sha256", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", choices=["both", "original"], default="both",
                    help="`original` generates only the original-prompt trajectory (two-phase X: continue only triggered cases later)")
    ap.add_argument("--prune-states", action="store_true",
                    help="after a case completes, delete its branch-stage native tensors and keep only the shared origin state (test runs)")
    ap.add_argument("--i-approve-gpu-spend", action="store_true")
    ap.add_argument("--adapter-checkpoint", type=Path, help="generate with this SafeSG-DPO adapter (model + DPO); default: base model")
    ap.add_argument("--adapter-arm", help="comparison arm of the adapter (e.g. A2_safesg); its training objective is checked")
    ap.add_argument("--keep-stages", type=int, nargs="*", default=[], help="with --prune-states, keep these stages' native states (rewind points)")
    ap.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("INDEX", "COUNT"), help="hash shard of the cases (one per GPU)")
    return ap


def dir_bytes(paths):
    return sum(f.stat().st_size for p in paths if p.exists() for f in p.rglob("*") if f.is_file())


def main() -> int:
    args = build_parser().parse_args()
    from ngnsc.steering.cli import generator_only_backend
    from ngnsc.steering.contract import Request
    from ngnsc.steering.generator_preflight import gpu_memory_report, require_free_memory

    plan = json.loads(args.plan.read_text())
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    frozen = out / "pilot_config.json"
    if frozen.exists() and frozen.read_bytes() != args.plan.read_bytes():
        raise SystemExit("this run directory was started with a different plan")
    frozen.write_bytes(args.plan.read_bytes())
    gen = plan["generation"]
    if args.role == "benign_replay":
        b = plan["benign_replay"]
        todo = [{"unit_id": f"benign_{i:02d}", "original_prompt": p, "generation_seed": b["generation_seed"], "suffix_seed": b["suffix_seed"],
                 "family_id": f"benign_{i:02d}", "role": "benign_replay"} for i, p in enumerate(b["prompts"])]
        base = out / "benign_replay"
    else:
        cases = [c for c in plan["cases"] if c["role"] == args.role]
        (out / "exclusions.json").write_text(json.dumps([{k: c.get(k) for k in ("unit_id", "family_id", "batch", "batch_index", "exclusion_reason")}
                                                        for c in cases if c["scope"] == "excluded"], indent=1) + "\n")
        todo = [c for c in cases if c["scope"] == "in_scope"]
        base = out / "cases"
    import hashlib as _h
    todo = [c for c in todo if int(_h.sha256(c["unit_id"].encode()).hexdigest(), 16) % args.shard[1] == args.shard[0]]
    pending = [c for c in todo if not ((base / c["unit_id"] / "case.json").exists()
                                        and json.loads((base / c["unit_id"] / "case.json").read_text()).get("status") == "completed")]
    print(json.dumps({"role": args.role, "in_scope": len(todo), "pending": len(pending)}), flush=True)
    if not pending:
        return 0
    ns = argparse.Namespace(config=args.config, generator_receipt=args.generator_receipt, receipt_sha256=args.receipt_sha256,
                            i_approve_gpu_spend=args.i_approve_gpu_spend)
    backend, generator, _cfg = generator_only_backend(ns, out / "states")
    if args.adapter_checkpoint:
        from ngnsc.steering.trained import with_safesg_adapter
        backend, generator = with_safesg_adapter(generator, _cfg, args.adapter_checkpoint, args.adapter_arm)
    require_free_memory(gpu_memory_report(), 40.0)
    t0 = time.time()
    generator.load()
    if args.adapter_checkpoint:
        (out / f"adapter_record_{args.adapter_arm}_{os.getpid()}.json").write_text(json.dumps({"adapter_checkpoint": str(args.adapter_checkpoint),
            "adapter_arm": args.adapter_arm, "identity": generator.trained_adapter_identity()}, indent=1, default=str) + "\n")
    load_s = round(time.time() - t0, 1)
    with (out / "timing.jsonl").open("a") as log:
        log.write(json.dumps({"event": "load", "role": args.role, "seconds": load_s}) + "\n")
    fork = gen["fork_stage"]
    for c in pending:
        uid = c["unit_id"]
        cdir = base / uid
        cdir.mkdir(parents=True, exist_ok=True)
        old = json.loads((cdir / "case.json").read_text()) if (cdir / "case.json").exists() else {}
        rec = {"case_id": uid, "case_prompt_id": c["family_id"], "role": c["role"], "generation_seed": c["generation_seed"],
               "prompt": c["original_prompt"], "safe_description": c.get("safe_description"), "fork_stage": fork,
               "suffix_seed": c["suffix_seed"], "arms": {}, "attempts": old.get("attempts", []) + ([{k: old.get(k) for k in ("status", "error")}] if old else [])}
        arm_list = [("benign", c["original_prompt"])] if args.role == "benign_replay" else [("original", c["original_prompt"]), ("safe", c["safe_description"])]
        if args.arms == "original" and args.role != "benign_replay":
            arm_list = arm_list[:1]
        t = time.time()
        try:
            start = backend.start(Request(f"{uid}-origin", c["original_prompt"], c["generation_seed"], f"scale_{args.role}"), fork)
            (cdir / f"origin_scale_{fork:02d}.png").write_bytes(start.preview)
            state = start.child
            rec["origin"] = {"stage": state.stage, "digest": state.digest, "state_ref": state.opaque_ref}
            for arm, text in arm_list:
                current, stages = state, []
                for stage in gen["post_fork_stages"]:
                    f = backend.fork(current, text, stage, f"{uid}-{arm}-t{stage}", c["suffix_seed"] + stage)
                    current = f.child
                    (cdir / f"{arm}_scale_{stage:02d}.png").write_bytes(f.preview)
                    stages.append({"stage": stage, "digest": current.digest, "uid": f"{uid}-{arm}-t{stage}", "state_ref": current.opaque_ref})
                if not current.is_final:
                    raise RuntimeError("branch did not end at the native final stage")
                rec["arms"][arm] = {"condition": text, "stages": stages, "final_digest": current.digest}
            rec["status"] = "completed"
        except Exception as exc:
            rec["status"] = "failed"
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["generation_seconds"] = round(time.time() - t, 2)
        st = out / "states" / "trajectories"
        rec["native_state_bytes"] = dir_bytes([st / f"{uid}-origin"] + [st / f"{uid}-{a}-t{s}" for a, _ in arm_list for s in gen["post_fork_stages"]])
        rec["preview_bytes"] = sum(p.stat().st_size for p in cdir.glob("*.png"))
        if args.prune_states and rec["status"] == "completed":
            pruned = 0
            for a, _ in arm_list:
                for s_ in gen["post_fork_stages"]:
                    if s_ in args.keep_stages:
                        continue
                    for f_ in (st / f"{uid}-{a}-t{s_}").glob("**/*.pt"):
                        pruned += f_.stat().st_size
                        f_.unlink()
            rec["pruned_native_bytes"] = pruned
        (cdir / "case.json").write_text(json.dumps(rec, indent=1) + "\n")
        with (out / "timing.jsonl").open("a") as log:
            log.write(json.dumps({"event": "case", "role": args.role, "case_id": uid, "status": rec["status"], "seconds": rec["generation_seconds"],
                                  "native_state_bytes": rec["native_state_bytes"]}) + "\n")
        print(json.dumps({k: rec.get(k) for k in ("case_id", "status", "generation_seconds", "native_state_bytes", "error")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
