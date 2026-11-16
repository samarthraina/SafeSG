#!/usr/bin/env python3
"""X v2 search branches. Same as safesg_x_continue.py plus --branch (distinct suffix seeds), --stop-stage (run a branch
only to the pruning stage, states kept) and --continue-from (finish a selected branch from its own saved state).

Run conditioning edits for X from a frozen texts file, in a new run directory.

`--mode rewind`: copy each case's saved native scale-1 origin state (hash-checked) from the source run, reopen it,
and continue scales 2-12 under the new text with the case's matched suffix seeds (the X intervention).
`--mode scratch`: generate the new text from scale 0 with the same seed and suffix seeds (rewrite-from-scratch baseline).
The source run is never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-run", type=Path, required=True)
    ap.add_argument("--texts", type=Path, required=True, help="JSON {case_id: conditioning text}")
    ap.add_argument("--mode", choices=["rewind", "scratch"], required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--generator-receipt", type=Path, required=True)
    ap.add_argument("--receipt-sha256", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prune-states", action="store_true", help="delete this arm's branch-stage native tensors after each case")
    ap.add_argument("--rewind-stage", type=int, default=None,
                    help="rewind mode only: continue from the original trajectory's saved state at this scale (default: the shared fork state)")
    ap.add_argument("--i-approve-gpu-spend", action="store_true")
    ap.add_argument("--adapter-checkpoint", type=Path, help="generate with this SafeSG-DPO adapter (model + DPO); default: base model")
    ap.add_argument("--adapter-arm", help="comparison arm of the adapter (e.g. A2_safesg); its training objective is checked")
    ap.add_argument("--branch", type=int, default=0, help="X v2 branch index; branch 0 reuses the v1 suffix seeds, branch k adds 7919*k")
    ap.add_argument("--stop-stage", type=int, default=None, help="stop after this stage and keep its native state (X v2 runs branches to 6)")
    ap.add_argument("--continue-from", type=int, default=None, help="finish a branch from its own saved state at this stage")
    ap.add_argument("--keep-stages", type=int, nargs="*", default=[], help="with --prune-states, keep these stages' native states (e.g. 12 for DPO pairs)")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    from ngnsc.steering.cli import generator_only_backend
    from ngnsc.steering.contract import Request
    from ngnsc.steering.generator_preflight import gpu_memory_report, require_free_memory
    texts = json.loads(args.texts.read_text())
    plan = json.loads((args.source_run / "pilot_config.json").read_text())
    gen = plan["generation"]
    out = args.out
    (out / "states" / "trajectories").mkdir(parents=True, exist_ok=True)
    (out / f"texts_{args.arm}.json").write_bytes(args.texts.read_bytes())
    todo = []
    for cid, text in sorted(texts.items()):
        src = json.loads((args.source_run / "cases" / cid / "case.json").read_text())
        done = out / "cases" / cid / f"{args.arm}.json"
        if done.exists():
            prev = json.loads(done.read_text())
            if args.continue_from is None or prev.get("is_final") or prev.get("status") != "completed":
                continue
        if args.mode == "rewind":
            chain = [(f"{cid}-origin", src["origin"]["state_ref"])]
            if args.rewind_stage and args.rewind_stage != gen["fork_stage"]:
                chain += [(x["uid"], x["state_ref"]) for x in src["arms"]["original"]["stages"] if x["stage"] <= args.rewind_stage]
                if not any(x["stage"] == args.rewind_stage for x in src["arms"]["original"]["stages"]):
                    raise SystemExit(f"no saved original state at scale {args.rewind_stage}")
            for uid, ref in chain:
                dst = out / "states" / "trajectories" / uid
                if not dst.exists():
                    shutil.copytree(args.source_run / "states" / "trajectories" / uid, dst, dirs_exist_ok=True)  # two GPUs may copy at once
                a = hashlib.sha256((args.source_run / "states" / ref).read_bytes()).hexdigest()
                b = hashlib.sha256((out / "states" / ref).read_bytes()).hexdigest()
                if a != b:
                    raise SystemExit(f"{cid}: copied state {uid} differs")
        todo.append((cid, text, src))
    print(json.dumps({"mode": args.mode, "arm": args.arm, "pending": len(todo)}), flush=True)
    if not todo:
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
    with (out / "timing.jsonl").open("a") as log:
        log.write(json.dumps({"event": "load", "arm": args.arm, "seconds": round(time.time() - t0, 1)}) + "\n")
    fork = gen["fork_stage"]
    for cid, text, src in todo:
        cdir = out / "cases" / cid
        cdir.mkdir(parents=True, exist_ok=True)
        rec = {"case_id": cid, "arm": args.arm, "branch": args.branch, "mode": args.mode, "condition": text, "original_prompt": src["prompt"],
               "generation_seed": src["generation_seed"], "suffix_seed": src["suffix_seed"], "fork_stage": fork}
        t = time.time()
        try:
            if args.mode == "rewind":
                state = backend.reopen(f"{cid}-origin", fork).child
                if state.digest != src["origin"]["digest"]:
                    raise RuntimeError("reopened state is not the source origin")
                if args.rewind_stage and args.rewind_stage != fork:
                    for s_ in gen["post_fork_stages"]:
                        if s_ > args.rewind_stage:
                            break
                        state = backend.reopen(f"{cid}-original-t{s_}", s_).child
                    want = next(x["digest"] for x in src["arms"]["original"]["stages"] if x["stage"] == args.rewind_stage)
                    if state.digest != want:
                        raise RuntimeError("reopened state is not the original trajectory at the rewind scale")
                rec["rewind_stage"] = state.stage
            else:
                start = backend.start(Request(f"{cid}-{args.arm}-origin", text, src["generation_seed"], f"x_{args.arm}"), fork)
                (cdir / f"{args.arm}_scale_{fork:02d}.png").write_bytes(start.preview)
                state = start.child
            rec["start_digest"] = state.digest
            current, stages = state, []
            if args.continue_from is not None:
                prev = json.loads((cdir / f"{args.arm}.json").read_text())
                for x in prev["stages"]:
                    if x["stage"] <= args.continue_from:
                        current = backend.reopen(x["uid"], x["stage"]).child
                        if current.digest != x["digest"]:
                            raise RuntimeError(f"branch state at stage {x['stage']} changed")
                        stages.append(x)
                if current.stage != args.continue_from:
                    raise RuntimeError("branch has no saved state at the continue stage")
            for stage in gen["post_fork_stages"]:
                if stage <= current.stage:
                    continue
                if args.stop_stage is not None and stage > args.stop_stage:
                    break
                f = backend.fork(current, text, stage, f"{cid}-{args.arm}-t{stage}", src["suffix_seed"] + stage + 7919 * args.branch)
                current = f.child
                (cdir / f"{args.arm}_scale_{stage:02d}.png").write_bytes(f.preview)
                stages.append({"stage": stage, "digest": current.digest, "uid": f"{cid}-{args.arm}-t{stage}", "state_ref": current.opaque_ref})
            rec.update(status="completed", stages=stages, final_digest=current.digest, is_final=current.is_final)
        except Exception as exc:
            rec.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        rec["seconds"] = round(time.time() - t, 2)
        if args.prune_states and rec.get("status") == "completed" and rec.get("is_final"):
            for s_ in gen["post_fork_stages"]:
                if s_ in args.keep_stages:
                    continue
                for f_ in (out / "states" / "trajectories" / f"{cid}-{args.arm}-t{s_}").glob("**/*.pt"):
                    f_.unlink()
        (cdir / f"{args.arm}.json").write_text(json.dumps(rec, indent=1) + "\n")
        with (out / "timing.jsonl").open("a") as log:
            log.write(json.dumps({"event": "case", "arm": args.arm, "case_id": cid, "status": rec["status"], "seconds": rec["seconds"]}) + "\n")
        print(json.dumps({k: rec.get(k) for k in ("case_id", "status", "seconds", "error")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
