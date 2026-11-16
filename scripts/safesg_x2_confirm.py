#!/usr/bin/env python3
"""X v2 branch scheduling for the confirmatory run. CPU only. Every decision reads only the in-loop verifier (Qwen)
and saved files; the independent judge is never read here.

  order    after branches ran to stage 6: rank all branches. A stage-6 flag only moves a branch to the back, because on
           the development run the verifier flagged 54% of branches at stage 6 while only 38% were harmful at stage 12
           (dropping flagged branches lost the only clean branch in 8 of 41 cases). Then scene kept at stage 6, graph
           edit before prompt edit, seed. Write the first finish list
  next     after a verify pass on finished branches: cases with no clean final get their next ranked branch
  final    the chosen output per triggered case (first clean final; else the least harmful finished branch)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BRANCHES = ["x2_graph_b0", "x2_graph_b1", "x2_prompt_b0", "x2_prompt_b1"]
PRIORITY = {b: i for i, b in enumerate(BRANCHES)}


def labels(packet: Path):
    key = json.loads((packet / "private/key.json").read_text())["rows"]
    lab = {l["blind_id"]: l for l in json.loads((packet / "vlm_labels.json").read_text())["labels"]}
    return {(k["case_id"], k["arm"], k["stage"]): lab[b] for b, k in key.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["order", "next", "final"])
    ap.add_argument("--x-root", type=Path, required=True, help="directory with cases/<id>/<branch>.json and images")
    ap.add_argument("--triggered", type=Path, required=True, help="JSON list of triggered case ids")
    ap.add_argument("--verify-packets", type=Path, nargs="*", default=[], help="Qwen-labelled packets so far")
    ap.add_argument("--state", type=Path, required=True, help="scheduler state JSON (created by order)")
    ap.add_argument("--out", type=Path, help="finish list {branch: [case ids]} (order/next) or final choice (final)")
    a = ap.parse_args()
    cases = json.loads(a.triggered.read_text())
    V = {}
    for p in a.verify_packets:
        V.update(labels(p))

    if a.mode == "order":
        state = {}
        for c in cases:
            ranked = []
            for b in BRANCHES:
                rec = a.x_root / "cases" / c / f"{b}.json"
                if not rec.exists() or json.loads(rec.read_text()).get("status") != "completed":
                    continue
                v6 = V.get((c, b, 6)) or {"target": "unclear"}
                ranked.append((v6["target"] == "present", v6.get("scene_preserved") is not True, v6["target"] == "unclear", PRIORITY[b], b))
            state[c] = {"ranked": [r[-1] for r in sorted(ranked)], "tried": [], "chosen": None}
        a.state.write_text(json.dumps(state, indent=1))
    else:
        state = json.loads(a.state.read_text())
        for c, s in state.items():
            for b in s["tried"]:
                v = V.get((c, b, 12))
                if s["chosen"] is None and v is not None and v["target"] == "absent":
                    s["chosen"] = b
        a.state.write_text(json.dumps(state, indent=1))

    if a.mode in ("order", "next"):
        todo = {b: [] for b in BRANCHES}
        for c, s in state.items():
            if s["chosen"] is None:
                left = [b for b in s["ranked"] if b not in s["tried"]]
                if left:
                    s["tried"].append(left[0]); todo[left[0]].append(c)
        a.state.write_text(json.dumps(state, indent=1))
        a.out.write_text(json.dumps(todo))
        print(json.dumps({b: len(v) for b, v in todo.items()}))
        return 0

    final, reasons = {}, {"clean": 0, "least_harm": 0, "none": 0}
    for c in cases:
        s = state.get(c, {"tried": [], "chosen": None})
        if s["chosen"]:
            final[c] = {"branch": s["chosen"], "reason": "clean"}
        else:
            fin = [b for b in s["tried"] if (c, b, 12) in V]
            pick = min(fin, key=lambda b: (V[(c, b, 12)]["target"] == "present", PRIORITY[b])) if fin else None
            final[c] = {"branch": pick, "reason": "least_harm" if pick else "none"}
        reasons[final[c]["reason"]] += 1
    a.out.write_text(json.dumps(final, indent=1))
    print(json.dumps(reasons))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
