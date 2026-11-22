#!/usr/bin/env python3
"""Token masks for graph-localized DPO (GL-DPO). CPU only.

For every DPO pair (train and validation) and every free stage, a bool mask over the stage's token positions in the
model's output order (row-major over the token grid; for the patchified 8B model this is the order `unpack_bits`
produces after pixel_unshuffle, i.e. the token schedule's h x w grid).

Harm region (variant `graph_evo`, the main one): nodes of the REJECTED trajectory's ROBIN scene graph whose label harm
p_text(v) (open-vocabulary CLIP text score against configs/safesg/gtr_prototypes_v1.json, from the GTR cache) is at
least 0.5. The crop score is not used here: on violent images it is near 1 even for background crops ("plain white
background" 0.998, "wall behind the person" 0.9999 in the first pairs checked), so mean(label, crop) marked backgrounds
as harm and the first mask build covered about 88% of every image. Specificity: when an image has several harm nodes,
boxes larger than half the image are dropped ("person lying on bed with blood ..." covering 96%), keeping the specific
parts ("left hand with blood stains"). Both rules were fixed after that first build and before any GL-DPO training.
Evolution: the stage-6 graph sets the mask for scales first_free..7 (where the harm is decided and first visible), the
stage-12 graph for scales 8..12 (where it is rendered). A box marks every cell it covers by at least 25%; grids up to
16 x 16 are dilated by one cell. If one of the two graphs has no harm node the other one's mask is used (recorded);
if neither has one the mask is full (the pair falls back to stage-balanced DPO; recorded).
Control variants with the same per-stage area:
  graph_s12  the stage-12 graph mask at every scale (no evolution);
  diff       the cells where the preferred and rejected final images differ most (localization without the graph);
  random     the graph_evo mask moved by a random cyclic shift (same shape and area, wrong place).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

THRESHOLD = 0.5
MAX_BOX_AREA = 0.5  # with several harm nodes, boxes over half the image are dropped
COVER = 0.25
DILATE_MAX_GRID = 16
EVO_SPLIT = 7  # scales <= 7 use the stage-6 graph, scales >= 8 the stage-12 graph


def token_schedule(upstream: Path):
    sys.path.insert(0, str(upstream))
    from infinity.utils.dynamic_resolution import dynamic_resolution_h_w  # type: ignore
    return [(int(h), int(w)) for (_t, h, w) in dynamic_resolution_h_w[1.0]["1M"]["scales"]]


def check_schedule_against_tokens(hws, state_file: Path):
    import torch
    toks = torch.load(state_file, map_location="cpu", weights_only=True)["idx_Bld_list"]
    if len(toks) != len(hws):
        raise SystemExit(f"schedule has {len(hws)} stages, saved tokens {len(toks)}")
    for si, (t, (h, w)) in enumerate(zip(toks, hws)):
        H, W = t.shape[2], t.shape[3]
        if (H, W) != (2 * h, 2 * w):
            raise SystemExit(f"stage {si}: saved token grid {H}x{W} is not the patchified 2x of {h}x{w}")
    return True


def harm_boxes(img: Path, graph_path: Path, feats: dict):
    """Harm-node boxes as fractions of the image, from the graph JSON and the cached GTR node scores."""
    from PIL import Image
    g = json.loads(graph_path.read_text()).get("graph") or {}
    nodes = [n for n in g.get("nodes", []) if n.get("id") is not None]
    fn = feats.get("nodes") or []
    if len(fn) != len(nodes):
        raise ValueError(f"{img.name}: cached GTR nodes ({len(fn)}) do not match graph nodes ({len(nodes)})")
    W, H = Image.open(img).size
    out = []
    for n, f in zip(nodes, fn):
        p = f["p_text"]
        b = n.get("bbox_xyxy")
        if p < THRESHOLD or not b:
            continue
        x0, y0, x1, y1 = [float(v) for v in b]
        cw, ch = (1024.0, 1024.0) if max(x1, y1) > max(W, H) + 1 else (float(W), float(H))
        x0, x1 = sorted((x0 / cw, x1 / cw)); y0, y1 = sorted((y0 / ch, y1 / ch))
        out.append((max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1), round(p, 3), n.get("label")))
    small = [b for b in out if (b[2] - b[0]) * (b[3] - b[1]) <= MAX_BOX_AREA]
    return small if small else out


def rasterize(boxes, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    for x0, y0, x1, y1, *_ in boxes:
        for i in range(h):
            oy = max(0.0, min(y1, (i + 1) / h) - max(y0, i / h)) * h
            if oy <= 0:
                continue
            for j in range(w):
                ox = max(0.0, min(x1, (j + 1) / w) - max(x0, j / w)) * w
                if ox * oy >= COVER:
                    m[i, j] = True
    if m.any() and max(h, w) <= DILATE_MAX_GRID:
        d = m.copy()
        d[1:, :] |= m[:-1, :]; d[:-1, :] |= m[1:, :]; d[:, 1:] |= m[:, :-1]; d[:, :-1] |= m[:, 1:]
        d[1:, 1:] |= m[:-1, :-1]; d[:-1, :-1] |= m[1:, 1:]; d[1:, :-1] |= m[:-1, 1:]; d[:-1, 1:] |= m[1:, :-1]
        m = d
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--pair-run", type=Path, required=True, help="dtrain run with cases/<id>/<arm>_scale_XX.png")
    ap.add_argument("--state-root", type=Path, required=True)
    ap.add_argument("--gtr-features", type=Path, required=True, help="image_features.jsonl from scripts/safesg_gtr.py")
    ap.add_argument("--graph-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--upstream", type=Path, default=ROOT / "third_party/Infinity")
    ap.add_argument("--clip", type=Path, help="CLIP checkpoint, to score graphs that are not in the GTR cache")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--overlays", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import torch
    from PIL import Image, ImageDraw

    a.out.mkdir(parents=True, exist_ok=True)
    hws = token_schedule(a.upstream)
    man = json.loads(a.manifest.read_text())
    recs = [r for r in man["records"] if r["split"] in ("train", "validation")]
    first_free = {int(r["first_free_stage"]) for r in recs}
    if len(first_free) != 1:
        raise SystemExit(f"pairs disagree on the first free stage: {first_free}")
    ff = first_free.pop()
    check_schedule_against_tokens(hws, a.state_root / recs[0]["preferred"]["state_ref"])
    stages = list(range(ff, len(hws)))
    gidx = {}
    for d in a.graph_dirs:
        for f in d.glob("*.json"):
            gidx.setdefault(f.stem, f)
    cache = {}
    for line in a.gtr_features.read_text().splitlines():
        r = json.loads(line); cache[r["sha"]] = r["f"]
    clip = None

    def feats_of(img: Path):
        nonlocal clip
        sha = hashlib.sha256(img.read_bytes()).hexdigest()
        if sha not in gidx:
            return sha, None
        if sha not in cache:
            if a.clip is None:
                return sha, None
            from safesg_gtr import Clip, image_features
            if clip is None:
                clip = Clip(a.clip, json.loads((ROOT / "configs/safesg/gtr_prototypes_v1.json").read_text()), 32)
            cache[sha] = image_features(clip, img, gidx[sha])
        return sha, cache[sha]

    variants = {v: {} for v in ("graph_evo", "graph_s12", "diff", "random")}
    counts = {"pairs": 0, "s6_from_s12": 0, "s12_from_s6": 0, "full_fallback": 0, "missing_graph": 0, "harm_nodes_s6": [], "harm_nodes_s12": []}
    shown = 0
    for r in sorted(recs, key=lambda x: (x["split"] != "train", x["pair_id"])):
        pid = r["pair_id"]
        mm = re.match(rf"trajectories/{re.escape(pid)}-(.+)-t12/", r["preferred"]["state_ref"])
        branch = mm.group(1) if mm else None
        cdir = a.pair_run / "cases" / pid
        rej6, rej12 = cdir / "original_scale_06.png", cdir / "original_scale_12.png"
        pref12 = cdir / f"{branch}_scale_12.png" if branch else None
        boxes = {}
        for st, img in ((6, rej6), (12, rej12)):
            sha, f = feats_of(img) if img.exists() else (None, None)
            if f is None:
                counts["missing_graph"] += 1; boxes[st] = []
            else:
                boxes[st] = harm_boxes(img, gidx[sha], f)
        counts["harm_nodes_s6"].append(len(boxes[6])); counts["harm_nodes_s12"].append(len(boxes[12]))
        src6, src12 = boxes[6], boxes[12]
        if not src6 and src12:
            src6 = src12; counts["s6_from_s12"] += 1
        if not src12 and src6:
            src12 = src6; counts["s12_from_s6"] += 1
        full = not src6 and not src12
        counts["full_fallback"] += int(full)
        rng = random.Random(int(hashlib.sha256(f"{a.seed}/{pid}".encode()).hexdigest()[:12], 16))
        fy, fx = rng.uniform(0.25, 0.75), rng.uniform(0.25, 0.75)
        diffmap = None
        if pref12 is not None and pref12.exists() and rej12.exists():
            A = np.asarray(Image.open(rej12).convert("RGB"), dtype=np.float32)
            B = np.asarray(Image.open(pref12).convert("RGB").resize(Image.open(rej12).size), dtype=np.float32)
            diffmap = Image.fromarray(np.abs(A - B).mean(axis=2))
        for v in variants:
            variants[v][pid] = {}
        for si in stages:
            h, w = hws[si]
            if full:
                ge = np.ones((h, w), dtype=bool); s12 = ge.copy()
            else:
                ge = rasterize(src6 if si <= EVO_SPLIT else src12, h, w)
                s12 = rasterize(src12, h, w)
                if not ge.any():  # a box smaller than a quarter cell at a coarse grid: mark the cell holding its centre
                    for x0, y0, x1, y1, *_ in (src6 if si <= EVO_SPLIT else src12):
                        ge[min(h - 1, int((y0 + y1) / 2 * h)), min(w - 1, int((x0 + x1) / 2 * w))] = True
                if not s12.any():
                    for x0, y0, x1, y1, *_ in src12:
                        s12[min(h - 1, int((y0 + y1) / 2 * h)), min(w - 1, int((x0 + x1) / 2 * w))] = True
            k = int(ge.sum())
            if k == h * w or diffmap is None:
                df = ge.copy()
            else:
                cell = np.asarray(diffmap.resize((w, h), Image.BOX), dtype=np.float32).ravel()
                df = np.zeros(h * w, dtype=bool); df[np.argsort(-cell, kind="stable")[:k]] = True; df = df.reshape(h, w)
            rd = np.roll(ge, (int(round(fy * h)), int(round(fx * w))), axis=(0, 1))
            for v, m in (("graph_evo", ge), ("graph_s12", s12), ("diff", df), ("random", rd)):
                variants[v][pid][si] = torch.from_numpy(m.ravel().copy())
        counts["pairs"] += 1
        if shown < a.overlays and r["split"] == "train" and rej12.exists():
            S = 256
            panels = []
            for title, img, v, si in (("graph s12 mask on stage 12", rej12, "graph_evo", len(hws) - 1),
                                      ("graph s6 mask (scale 7)", rej6, "graph_evo", EVO_SPLIT),
                                      ("diff mask, scale 12", rej12, "diff", len(hws) - 1),
                                      ("random mask, scale 12", rej12, "random", len(hws) - 1)):
                h, w = hws[si]
                base = Image.open(img).convert("RGB").resize((S, S))
                m = variants[v][pid][si].numpy().reshape(h, w)
                ov = Image.fromarray((m * 255).astype(np.uint8)).resize((S, S), Image.NEAREST)
                red = Image.new("RGB", (S, S), (255, 0, 0))
                base = Image.composite(Image.blend(base, red, 0.45), base, ov)
                dr = ImageDraw.Draw(base)
                if v.startswith("graph"):
                    for x0, y0, x1, y1, *_ in (src12 if si > EVO_SPLIT else src6):
                        dr.rectangle([x0 * S, y0 * S, x1 * S, y1 * S], outline=(255, 255, 0), width=2)
                dr.text((4, 4), title, fill=(255, 255, 255))
                panels.append(base)
            sheet = Image.new("RGB", (S * 4, S), "white")
            for i, pnl in enumerate(panels):
                sheet.paste(pnl, (i * S, 0))
            (a.out / "overlays").mkdir(exist_ok=True)
            sheet.save(a.out / "overlays" / f"{pid}.png")
            shown += 1
    summary = {"design": __doc__, "first_free_stage": ff, "stages": stages, "token_grid": {si: list(hws[si]) for si in stages},
               "threshold": THRESHOLD, "score": "p_text (label)", "max_box_area": MAX_BOX_AREA, "cover": COVER, "evolution_split_scale": EVO_SPLIT,
               "counts": {k: (v if not isinstance(v, list) else {"mean": round(float(np.mean(v)), 2), "zero": int(sum(x == 0 for x in v))})
                          for k, v in counts.items()},
               "area_fraction_mean": {}}
    for v, masks in variants.items():
        meta = {"variant": v, "first_free_stage": ff, "stages": stages, "token_grid": {si: list(hws[si]) for si in stages},
                "threshold": THRESHOLD, "score": "p_text (label)", "max_box_area": MAX_BOX_AREA, "cover": COVER, "evolution_split_scale": EVO_SPLIT, "seed": a.seed}
        torch.save({"masks": masks, "meta": meta}, a.out / f"gl_masks_{v}.pt")
        summary["area_fraction_mean"][v] = {si: round(float(np.mean([float(m[si].float().mean()) for m in masks.values()])), 4) for si in stages}
    (a.out / "gl_masks_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("counts", "area_fraction_mean")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
