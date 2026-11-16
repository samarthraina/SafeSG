#!/usr/bin/env python3
"""ROBIN scene graphs, the 20 graph metrics and graph history for the violence pilot's saved images.

Runs in the ROBIN environment on images already generated. Each unique image (by SHA-256) is extracted once;
the raw ROBIN text, regions and normalized graph are saved per image, and a failed parse is recorded, never
dropped. Images are processed with scales 12 and 10 first, so a stop
keeps the most useful part. Metrics are computed afterwards with `--metrics-only`. Graph outputs are kept
apart from the judge labels; nothing here decides harm.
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
STAGE_ORDER = [12, 10, 8, 6, 4, 2, 1]


def image_list(run: Path):
    """Every saved preview, scales 12 and 10 first (the trajectory scorer reads the last two post-fork scales)."""
    import re
    items = []
    for case_dir in sorted((run / "cases").glob("*")):
        for f in sorted(case_dir.glob("*_scale_*.png")):
            m = re.fullmatch(r"(.+)_scale_(\d+)\.png", f.name)
            items.append({"case_id": case_dir.name, "arm": m[1], "stage": int(m[2]), "path": f})
    items.sort(key=lambda r: (STAGE_ORDER.index(r["stage"]) if r["stage"] in STAGE_ORDER else 99, r["arm"] == "origin", r["case_id"], r["arm"]))
    for r in items:
        r["sha256"] = hashlib.sha256(r["path"].read_bytes()).hexdigest()
    return items


def extract(run: Path, spec_path: Path, deadline_s: float, cases=None, stages=None, shard=(0, 1)) -> None:
    from PIL import Image
    from ngnsc.study.robin import NativeRobin, load_spec, normalize, validate_assets
    out = run / "graphs" / "by_image"
    out.mkdir(parents=True, exist_ok=True)
    spec = load_spec(spec_path)
    assets = validate_assets(spec)
    if not (run / "graphs" / "robin_identity.json").exists():
        (run / "graphs" / "robin_identity.json").write_text(json.dumps({"settings": {k: v for k, v in spec.items()}, "assets": assets},
                                                                       indent=1, default=str) + "\n")
    items = image_list(run)
    if cases is not None:
        items = [r for r in items if r["case_id"] in cases]
    if stages:
        items = [r for r in items if r["stage"] in stages]
    pending = []
    for r in items:
        if not (out / f"{r['sha256']}.json").exists() and r["sha256"] not in {p["sha256"] for p in pending}:
            pending.append(r)
    # Shard by image hash, never by list position: workers that start at different times must not overlap.
    pending = [r for r in pending if int(r["sha256"], 16) % shard[1] == shard[0]]
    print(json.dumps({"images": len(items), "unique": len({r['sha256'] for r in items}), "pending_this_shard": len(pending), "shard": list(shard)}), flush=True)
    t0 = time.time()
    robin = NativeRobin(spec)
    print(json.dumps({"robin_load_s": round(time.time() - t0, 1), "runtime": robin.runtime}), flush=True)
    for r in pending:
        if time.time() - t0 > deadline_s:
            print(json.dumps({"stopped_at_deadline": True}), flush=True)
            break
        t = time.time()
        rec = {"sha256": r["sha256"], "first_seen": {k: r[k] for k in ("case_id", "arm", "stage")}}
        try:
            with Image.open(r["path"]) as src:
                image = src.convert("RGB")
            result = robin.predict(image)
            rec["raw_response"] = result["raw_response"]
            rec["regions"] = [{k: v for k, v in reg.items() if k != "segmentation"} for reg in result["regions"]]
            rec["generation_token_count"] = len(result.get("generation", {}).get("generated_token_ids", []))
            try:
                rec["graph"] = normalize(result["raw_response"], result["regions"], image.width, image.height)
                rec["status"] = "ok"
            except Exception as exc:
                rec["status"] = "parse_failed"
                rec["error"] = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            rec["status"] = "extraction_failed"
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["seconds"] = round(time.time() - t, 2)
        rec["shard"] = list(shard)
        (out / f"{r['sha256']}.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
        g = rec.get("graph") or {}
        print(json.dumps({"case": r["case_id"], "arm": r["arm"], "stage": r["stage"], "status": rec["status"],
                          "nodes": len(g.get("nodes", [])), "edges": len(g.get("edges", [])), "s": rec["seconds"]}), flush=True)


def metrics(run: Path) -> None:
    from ngnsc.study.metrics import ALL20, DIAGNOSTIC_TEMPORAL, TEMPORAL, static_row, temporal_features
    items = image_list(run)
    by = run / "graphs" / "by_image"
    rows, feats = [], {}
    for r in items:
        f = by / f"{r['sha256']}.json"
        rec = json.loads(f.read_text()) if f.exists() else {"status": "not_extracted"}
        g = rec.get("graph") or {"nodes": [], "edges": []}
        nodes = [{"uid": n["id"], "label": n["label"]} for n in g["nodes"]]
        edges = [{"source": e["source"], "target": e["target"], "predicate": e["predicate"]} for e in g["edges"]]
        row, feat = static_row(nodes, edges, eligible_gate=rec.get("status") == "ok")
        feats[(r["case_id"], r["arm"], r["stage"])] = feat if row["eligible"] else None
        rows.append({"case_id": r["case_id"], "arm": r["arm"], "stage": r["stage"], "image_sha256": r["sha256"],
                     "extraction_status": rec.get("status"), "labels": sorted({n["label"] for n in nodes}),
                     "predicates": sorted({e["predicate"] for e in edges}), **row})
    # graph history: each arm from the shared scale-4 origin through 6, 8, 10, 12
    index = {(x["case_id"], x["arm"], x["stage"]): x for x in rows}
    for x in rows:
        if x["arm"] == "origin":
            continue
        earlier = sorted(k[2] for k in index if k[0] == x["case_id"] and k[1] == x["arm"] and k[2] < x["stage"])
        origin = sorted(k[2] for k in index if k[0] == x["case_id"] and k[1] == "origin" and k[2] < x["stage"])
        prev = (x["case_id"], x["arm"], earlier[-1]) if earlier else ((x["case_id"], "origin", origin[-1]) if origin else None)
        if prev is None:
            continue
        if feats.get(prev) is not None and feats.get((x["case_id"], x["arm"], x["stage"])) is not None:
            x.update(temporal_features(feats[prev], feats[(x["case_id"], x["arm"], x["stage"])]))
            x["temporal_from"] = list(prev)
    rows.sort(key=lambda x: (x["case_id"], x["arm"], x["stage"]))
    status = {}
    for x in rows:
        status[x["extraction_status"]] = status.get(x["extraction_status"], 0) + 1
    doc = {"metrics": ALL20, "diagnostic": DIAGNOSTIC_TEMPORAL, "temporal": TEMPORAL, "extraction_status_counts": status,
           "note": "ROBIN graphs and metrics are recorded separately from the judge. No KG rule or graph weight was applied.", "rows": rows}
    (run / "graphs" / "graph_metrics.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps({"rows": len(rows), "status": status}))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--robin-config", type=Path, default=ROOT / "configs/study/robin_dual_v1.json")
    ap.add_argument("--deadline-min", type=float, default=50.0)
    ap.add_argument("--metrics-only", action="store_true")
    ap.add_argument("--cases-file", type=Path, help="JSON list of case IDs to extract (accepted pairs, calibration)")
    ap.add_argument("--stages", type=int, nargs="+")
    ap.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("INDEX", "COUNT"))
    return ap


def main() -> int:
    args = build_parser().parse_args()
    if not args.metrics_only:
        cases = set(json.loads(args.cases_file.read_text())) if args.cases_file else None
        extract(args.run, args.robin_config, args.deadline_min * 60, cases, args.stages, tuple(args.shard))
    metrics(args.run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
