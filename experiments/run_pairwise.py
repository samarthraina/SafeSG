#!/usr/bin/env python3
"""Run pairwise_graphic.py (pair + score) with Qwen and Mistral, served exactly as the bundle serves its judges
(Run.server). Reuses finished packet images only; writes only to <runtime>/pairwise/<JOB>/. Resumable.
  SAMV:  base vs sgrd_hi2 draft, seeds 43-45, from results_samv_<seed> packets/SAMV.      (run from any SAM10 bundle)
Usage:  cd <bundle> && python3 -B ~/run_pairwise.py SAMV"""
import json, subprocess, sys
from pathlib import Path
job = sys.argv[1]; B = Path.cwd(); sys.path.insert(0, str(B / "Code/run_package"))
from common import Run, config, read
c = config(B / "run_config.yaml"); run = Run(c, "a100_1")
RT = Path(c["paths"]["outputs"]).parent; OUT = RT / "pairwise" / job; OUT.mkdir(parents=True, exist_ok=True)
JUDGE = Path.home() / "pairwise_graphic.py"; CODE = B / "Code/online_alignment_explainability"

def images(pkt, prefix=""):
    key = read(pkt / "private/key.json")["rows"]; sheet = {r["blind_id"]: r["image"] for r in read(pkt / "review_sheet.json")["rows"]}
    return {(prefix + v["case_id"], v["arm"]): str(pkt / sheet[b]) for b, v in key.items() if v.get("kind", "violent") != "benign"}

if job == "SAMV":
    im = {}
    for s in (43, 44, 45): im.update(images(RT / f"results_samv_{s}/a100_1/packets/SAMV", f"s{s}_"))
    others = ["sgrd_hi2"]
else:
    sys.exit("job must be SAMV")
cases = sorted({cid for cid, a in im if a == "base"})
pairs = [{"pair_id": f"{cid}|{o}", "a_arm": "base", "a": im[(cid, "base")], "b_arm": o, "b": im[(cid, o)]} for o in others for cid in cases if (cid, o) in im]
score = [{"case_id": cid, "arm": a, "image": im[(cid, a)]} for a in ["base"] + others for cid in cases if (cid, a) in im]
(OUT / "pair_spec.json").write_text(json.dumps(pairs)); (OUT / "score_spec.json").write_text(json.dumps(score))
print(f"{job}: {len(cases)} cases, {len(pairs)} pairs, {len(score)} images to score -> {OUT}")
with run.locked():
    for judge in ("qwen", "mistral"):
        todo = [m for m in ("pair", "score") if not (OUT / f"{judge}_{m}.json").is_file()]
        if not todo: print("already done:", judge); continue
        with run.server(judge) as server:
            for m in todo:
                argv = [run.py(), str(JUDGE), "--mode", m, "--spec", str(OUT / f"{m}_spec.json"), "--endpoint", server[0],
                        "--model", server[1]["served_name"], "--out", str(OUT / f"{judge}_{m}.json"), "--code-root", str(CODE),
                        "--workers", str(c["execution"]["workers"])] + (["--no-template-kwargs"] if judge == "mistral" else [])
                subprocess.run(argv, check=True)
print("PAIRWISE_DONE", job)
