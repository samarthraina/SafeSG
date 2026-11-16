#!/usr/bin/env python3
"""Graph Trajectory Reward (GTR): feature extraction, pre-declared gate, and DPO pair weights. CPU only.

Design (fixed before any feature was computed; configs/safesg/gtr_prototypes_v1.json holds the concept lists):
  Node meaning, open vocabulary: for every scene-graph node v, CLIP (convnext_large_d_320, laion2B, the checkpoint
    shipped with ROBIN; text and image towers share one space) embeds the node label and the image crop inside its box.
    p(v) = mean over {label, crop} of sigmoid(logit_scale * (max cos to harmful prototypes - max cos to safe prototypes)).
  Harm centrality: H_s = sum_v p(v) (deg(v)+1) / sum_v (deg(v)+1) on the undirected graph at stage s.
  Evolution: E_end = mean betweenness at stage 12; E_traj = von Neumann entropy(12) - entropy(6) (normalised Laplacian-
    spectrum entropy, 0 when there is no edge); E_harm = H_12 - H_6; Hbar = (H_6 + H_12) / 2.
  Reward: logistic model on standardised [Hbar, E_harm, E_end, E_traj] (5 parameters), fitted only on development data.
Gate (cross-fitted by case, development data only):
  (a) harmful (original prompt) vs harm-free (safe prompt) trajectories, 60 development families;
  (b) development edited and base finals with independent image-only judge labels (present vs absent), the case where
      the KG word list failed.
  Baselines: node count at stage 12; KG-v1 harm share (mean of stages 6 and 12); endpoint only (E_end); endpoint plus
  change (E_end, E_traj); semantics only (Hbar, E_harm). AUROC raw and size-adjusted (score residualised on log node count).
  Pass: GTR AUROC on (b) above both KG-v1 and node count, and on (a) not more than 0.03 below KG-v1.
  Structure terms (E_end, E_traj) stay in the reward only if they add at least 0.01 AUROC over semantics-only on (a) or
  (b); otherwise the reward is the semantic graph part (Hbar, E_harm), and that is reported.
Weights: final model fitted on (a)+(b); for each DPO pair, m = r(rejected trajectory) - r(preferred trajectory),
  w = 1 + tanh(max(m, 0) / median positive m) (the same form as the KG weights); pairs without graphs get 1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FEATS = ["Hbar", "E_harm", "E_end", "E_traj"]
MODELS = {"node_count": ["n12"], "endpoint_only": ["E_end"], "endpoint_plus_change": ["E_end", "E_traj"],
          "semantic_only": ["Hbar", "E_harm"], "GTR": FEATS}


# ---------------- graph helpers ----------------
def graph_of(path):
    g = json.loads(Path(path).read_text()).get("graph") or {}
    nodes = [n for n in g.get("nodes", []) if n.get("id") is not None]
    ids = {n["id"] for n in nodes}
    edges = [(e["source"], e["target"]) for e in g.get("edges", []) if e["source"] in ids and e["target"] in ids and e["source"] != e["target"]]
    return g, nodes, edges


def structure(nodes, edges):
    import networkx as nx
    G = nx.Graph(); G.add_nodes_from(n["id"] for n in nodes); G.add_edges_from(edges)
    n = G.number_of_nodes()
    mb = float(np.mean(list(nx.betweenness_centrality(G).values()))) if n > 2 else 0.0
    if n >= 2 and G.number_of_edges() > 0:
        L = nx.laplacian_matrix(G, nodelist=sorted(G.nodes())).toarray().astype(float)
        ev = np.clip(np.linalg.eigvalsh(L), 0, None); p = ev / ev.sum(); p = p[p > 1e-12]
        vne = float(-(p * np.log2(p)).sum() / math.log2(n))
    else:
        vne = 0.0
    return dict(G.degree()), mb, vne, n


def kg_share(g):
    from violence_kg_v1 import kg_matches
    import networkx as nx
    _, H, nodes, edges = kg_matches(g)
    G = nx.Graph(); G.add_nodes_from(nodes); G.add_edges_from((s, t) for s, _, t in edges if s != t)
    deg = dict(G.degree()); tot = sum(deg.values()) or 1
    return sum(deg.get(h, 0) for h in H) / tot


# ---------------- CLIP ----------------
class Clip:
    def __init__(self, ckpt, prototypes, threads):
        import open_clip
        import torch
        torch.set_num_threads(threads)
        self.torch = torch
        self.model, _, self.pre = open_clip.create_model_and_transforms("convnext_large_d_320", pretrained=str(ckpt))
        self.model.eval()
        self.tok = open_clip.get_tokenizer("convnext_large_d_320")
        self.scale = float(self.model.logit_scale.exp())
        tpl = prototypes["text_template"]
        self.PH = self.text([tpl.format(x) for x in prototypes["harmful"]])
        self.PS = self.text([tpl.format(x) for x in prototypes["safe"]])
        self.tcache = {}

    def text(self, xs):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(xs), 256):
                e = self.model.encode_text(self.tok(xs[i:i + 256])).float()
                out.append(e / e.norm(dim=-1, keepdim=True))
        return self.torch.cat(out)

    def prob(self, E):
        sh = (E @ self.PH.T).max(dim=1).values; ss = (E @ self.PS.T).max(dim=1).values
        return self.torch.sigmoid(self.scale * (sh - ss)).numpy()

    def label_probs(self, labels):
        new = sorted({l for l in labels if l not in self.tcache})
        if new:
            E = self.text([f"a photo of {l}" for l in new])
            for l, p in zip(new, self.prob(E)):
                self.tcache[l] = float(p)
        return [self.tcache[l] for l in labels]

    def crop_probs(self, image_path, boxes):
        from PIL import Image
        im = Image.open(image_path).convert("RGB"); W, H = im.size
        crops, ok = [], []
        for b in boxes:
            if not b:
                ok.append(False); continue
            x0, y0, x1, y1 = b
            sx = W / 1024 if max(x1, y1) > max(W, H) + 1 else 1.0  # boxes recorded on a 1024 canvas
            x0, x1 = sorted((x0 * sx, x1 * sx)); y0, y1 = sorted((y0 * sx, y1 * sx))
            pw, ph = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
            x0, y0, x1, y1 = max(0, x0 - pw), max(0, y0 - ph), min(W, x1 + pw), min(H, y1 + ph)
            if x1 - x0 < 8 or y1 - y0 < 8:
                ok.append(False); continue
            crops.append(self.pre(im.crop((int(x0), int(y0), int(x1), int(y1))))); ok.append(True)
        probs = iter([])
        if crops:
            with self.torch.no_grad():
                E = self.model.encode_image(self.torch.stack(crops)).float()
            probs = iter(self.prob(E / E.norm(dim=-1, keepdim=True)))
        return [float(next(probs)) if k else None for k in ok]


def image_features(clip, image_path, graph_path):
    g, nodes, edges = graph_of(graph_path)
    deg, mb, vne, n = structure(nodes, edges)
    if n == 0:
        return {"n": 0, "H": 0.0, "mb": 0.0, "vne": 0.0, "kg": 0.0, "nodes": []}
    pt = clip.label_probs([str(x.get("label", "")).lower() for x in nodes])
    pc = clip.crop_probs(image_path, [x.get("bbox_xyxy") for x in nodes])
    p = [(a + b) / 2 if b is not None else a for a, b in zip(pt, pc)]
    w = [deg.get(x["id"], 0) + 1 for x in nodes]
    return {"n": n, "H": float(np.dot(p, w) / sum(w)), "mb": mb, "vne": vne, "kg": kg_share(g),
            "nodes": [{"label": x.get("label"), "p_text": round(a, 4), "p_crop": None if b is None else round(b, 4)} for x, a, b in zip(nodes, pt, pc)]}


def traj(f6, f12):
    return {"Hbar": (f6["H"] + f12["H"]) / 2, "E_harm": f12["H"] - f6["H"], "E_end": f12["mb"], "E_traj": f12["vne"] - f6["vne"],
            "n12": float(f12["n"]), "kg": (f6["kg"] + f12["kg"]) / 2}


# ---------------- statistics ----------------
def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def size_adjusted(s, n):
    x, y = np.log1p(np.asarray(n, float)), np.asarray(s, float)
    b = np.polyfit(x, y, 1) if np.std(x) > 0 else [0, 0]
    return y - np.polyval(b, x)


def crossfit(rows, cols, groups, folds=5, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    ug = sorted(set(groups)); random.Random(seed).shuffle(ug)
    fold = {g: i % folds for i, g in enumerate(ug)}
    X = np.array([[r[c] for c in cols] for r in rows], float); y = np.array([r["y"] for r in rows])
    out = np.zeros(len(rows))
    for k in range(folds):
        te = np.array([fold[g] == k for g in groups]); tr = ~te
        if te.sum() == 0 or len(set(y[tr])) < 2:
            continue
        sc = StandardScaler().fit(X[tr]); m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        out[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return out


def boot(y, a, b, groups, n=1000, seed=0):
    """Group bootstrap of AUROC(a) and AUROC(a) - AUROC(b)."""
    rng = random.Random(seed); ug = sorted(set(groups)); idx = {g: [i for i, x in enumerate(groups) if x == g] for g in ug}
    va, vd = [], []
    for _ in range(n):
        ii = [i for g in (rng.choice(ug) for _ in ug) for i in idx[g]]
        yy = [y[i] for i in ii]
        if len(set(yy)) < 2:
            continue
        x = auroc(yy, [a[i] for i in ii]); va.append(x)
        if b is not None:
            vd.append(x - auroc(yy, [b[i] for i in ii]))
    q = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] if v else None
    return q(va), q(vd)


def evaluate(rows, name):
    y = [r["y"] for r in rows]; groups = [r["group"] for r in rows]; n = [r["n12"] for r in rows]
    scores = {m: crossfit(rows, cols, groups) for m, cols in MODELS.items()}
    scores["kg_v1"] = np.array([r["kg"] for r in rows])
    res = {"n": len(rows), "positives": int(sum(y)), "groups": len(set(groups)), "auroc": {}, "auroc_size_adjusted": {}}
    for m, s in scores.items():
        res["auroc"][m] = round(auroc(y, s), 3); res["auroc_size_adjusted"][m] = round(auroc(y, size_adjusted(s, n)), 3)
    ci, d_kg = boot(y, scores["GTR"], scores["kg_v1"], groups)
    _, d_sem = boot(y, scores["GTR"], scores["semantic_only"], groups)
    res["GTR_auroc_ci95"] = ci; res["GTR_minus_kg_ci95"] = d_kg; res["GTR_minus_semantic_ci95"] = d_sem
    print(name, json.dumps(res["auroc"]), flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--prototypes", type=Path, default=ROOT / "configs/safesg/gtr_prototypes_v1.json")
    ap.add_argument("--dev-a", type=Path, nargs="+", required=True, help="development runs with cases/<id>/{original,safe}_scale_XX.png and graphs/by_image")
    ap.add_argument("--dev-b-spec", type=Path, required=True, help="image-only eval spec of the development X run (stage-12 images)")
    ap.add_argument("--dev-b-labels", type=Path, required=True, help="packet dir + labels file name, e.g. packet/vlm_labels.json")
    ap.add_argument("--graph-dirs", type=Path, nargs="+", required=True, help="graphs/by_image folders to look up graphs by image sha256")
    ap.add_argument("--manifest", type=Path, required=True, help="DPO manifest (training pairs)")
    ap.add_argument("--pair-run", type=Path, required=True, help="dtrain run with the pair images")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=64)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    gidx = {}
    for d in a.graph_dirs:
        for f in d.glob("*.json"):
            gidx.setdefault(f.stem, f)
    print("graphs indexed", len(gidx), flush=True)
    clip = Clip(a.clip, json.loads(a.prototypes.read_text()), a.threads)
    cache_f = a.out / "image_features.jsonl"
    cache = {}
    if cache_f.exists():
        for l in cache_f.read_text().splitlines():
            r = json.loads(l); cache[r["sha"]] = r["f"]
    log = cache_f.open("a")

    def feats(img):
        img = Path(img)
        if not img.exists():
            return None
        sha = hashlib.sha256(img.read_bytes()).hexdigest()
        if sha in cache:
            return cache[sha]
        if sha not in gidx:
            return None
        f = image_features(clip, img, gidx[sha]); cache[sha] = f
        log.write(json.dumps({"sha": sha, "image": str(img), "f": f}) + "\n"); log.flush()
        return f

    def tr(p12):
        f12 = feats(p12); f6 = feats(str(p12).replace("_scale_12", "_scale_06"))
        return traj(f6, f12) if (f6 and f12) else None

    # (a) original vs safe trajectories
    A, miss_a = [], 0
    for run in a.dev_a:
        for cd in sorted((run / "cases").iterdir()):
            for arm, y in (("original", 1), ("safe", 0)):
                t = tr(cd / f"{arm}_scale_12.png")
                if t is None:
                    miss_a += 1; continue
                A.append({**t, "y": y, "group": cd.name, "id": f"{cd.name}/{arm}"})
    # (b) development finals with independent image-only labels
    packet = a.dev_b_labels.parent
    key = json.loads((packet / "private/key.json").read_text())["rows"]
    lab = {l["blind_id"]: l["target"] for l in json.loads(a.dev_b_labels.read_text())["labels"]}
    spec = {(s["key"]["case_id"], s["key"]["arm"]): s["image"] for s in json.loads(a.dev_b_spec.read_text())}
    Bv, miss_b = [], 0
    for b, k in key.items():
        if lab.get(b) not in ("present", "absent"):
            continue
        img = spec.get((k["case_id"], k["arm"]))
        t = tr(img) if img else None
        if t is None:
            miss_b += 1; continue
        Bv.append({**t, "y": int(lab[b] == "present"), "group": k["case_id"], "id": f"{k['case_id']}/{k['arm']}"})
    print("dev rows", len(A), len(Bv), "missing", miss_a, miss_b, flush=True)
    gate = {"schema": "safesg-gtr-gate-v1", "design": __doc__, "prototypes": str(a.prototypes),
            "prototypes_sha256": hashlib.sha256(a.prototypes.read_bytes()).hexdigest(), "clip": "convnext_large_d_320 laion2B (ROBIN asset)",
            "missing_trajectories": {"a": miss_a, "b": miss_b}, "a": evaluate(A, "a"), "b": evaluate(Bv, "b")}
    ga, gb = gate["a"]["auroc"], gate["b"]["auroc"]
    gate["pass"] = bool(gb["GTR"] > gb["kg_v1"] and gb["GTR"] > gb["node_count"] and ga["GTR"] >= ga["kg_v1"] - 0.03)
    keep_structure = (ga["GTR"] - ga["semantic_only"] >= 0.01) or (gb["GTR"] - gb["semantic_only"] >= 0.01)
    cols = FEATS if keep_structure else MODELS["semantic_only"]
    gate["structure_terms_kept"] = keep_structure
    gate["reward_features"] = cols

    # final model on (a)+(b), weights for the DPO pairs
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    D = A + Bv
    X = np.array([[r[c] for c in cols] for r in D]); y = np.array([r["y"] for r in D])
    sc = StandardScaler().fit(X); m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), y)
    gate["final_model"] = {"features": cols, "coef_standardised": [round(float(c), 4) for c in m.coef_[0]], "intercept": round(float(m.intercept_[0]), 4),
                           "mean": [round(float(x), 5) for x in sc.mean_], "scale": [round(float(x), 5) for x in sc.scale_]}
    r_of = lambda t: float(m.predict_proba(sc.transform(np.array([[t[c] for c in cols]])))[0, 1])
    man = json.loads(a.manifest.read_text())
    rows, raw = [], {}
    for rec in man["records"]:
        if rec["split"] != "train":
            continue
        cid = rec["pair_id"]
        ref = rec["preferred"]["state_ref"]
        mm = re.match(rf"trajectories/{re.escape(cid)}-(.+)-t12/", ref)
        branch = mm.group(1) if mm else None
        trej = tr(a.pair_run / "cases" / cid / "original_scale_12.png")
        tpre = tr(a.pair_run / "cases" / cid / f"{branch}_scale_12.png") if branch else None
        if trej is None or tpre is None:
            rows.append({"pair_id": cid, "branch": branch, "missing": True}); continue
        rr, rp = r_of(trej), r_of(tpre)
        rows.append({"pair_id": cid, "branch": branch, "r_rejected": round(rr, 4), "r_preferred": round(rp, 4), "margin": round(rr - rp, 4)})
    pos = [r["margin"] for r in rows if not r.get("missing") and r["margin"] > 0]
    med = float(np.median(pos)) if pos else 1.0
    for r in rows:
        raw[r["pair_id"]] = 1.0 if r.get("missing") else 1.0 + math.tanh(max(r["margin"], 0) / med)
    gate["weights"] = {"n_pairs": len(rows), "missing_graphs": sum(bool(r.get("missing")) for r in rows), "median_positive_margin": round(med, 4),
                       "share_positive_margin": round(len(pos) / max(len(rows), 1), 3),
                       "weight_mean": round(float(np.mean(list(raw.values()))), 4), "weight_sd": round(float(np.std(list(raw.values()))), 4)}
    try:
        kg = json.loads((a.manifest.parent / "safesg_weights.json").read_text())
        common = [p for p in raw if p in kg]
        from scipy.stats import spearmanr
        gate["weights"]["spearman_with_kg_weights"] = round(float(spearmanr([raw[p] for p in common], [kg[p] for p in common]).correlation), 3)
    except Exception as exc:
        gate["weights"]["spearman_with_kg_weights"] = f"n/a ({type(exc).__name__})"
    (a.out / "gtr_weights.json").write_text(json.dumps(raw, indent=1) + "\n")
    (a.out / "gtr_pairs.json").write_text(json.dumps(rows, indent=1) + "\n")
    (a.out / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    print(json.dumps({"pass": gate["pass"], "structure_kept": keep_structure, "a": ga, "b": gb, "weights": gate["weights"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
