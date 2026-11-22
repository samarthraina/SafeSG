"""CPU-only export of saved violence-pilot states, graphs and explicit review records.

Native ROBIN graphs remain unverified predictions. They may support an explicitly
exploratory structural-weighting experiment, never a confirmed online KG edit.
No images, model outputs or review labels are generated here.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

from .manifest import ManifestError, sha256_file
from .review_mode import AUTO_MODE, AUTOMATED_STATUS, HUMAN_MODE, check_reviewer


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")


def checked_file(root, ref, digest):
    root = Path(root).resolve()
    path = (root / ref).resolve()
    if not path.is_relative_to(root) or not path.is_file() or sha256_file(path) != digest:
        raise ManifestError(f"missing, changed or out-of-root artifact: {ref}")
    return path


# Scale-plan roles map to the source split the joins check: calibration and train are development data,
# validation and test are held-out evaluation (IMPLEMENTATION.md, "Map calibration to the reward fitter's development role").
SOURCE_ROLE = {"calibration": "development", "train": "development", "validation": "evaluation", "test": "evaluation"}


def export_pilot(run: Path, out: Path, generator: Mapping[str, str]) -> dict:
    """Export the existing fork sidecars without copying or loading state tensors."""
    from ..study.metrics import ALL20, graph_features, static_row, temporal_features

    run, out = Path(run), Path(out)
    state_root = run / "states"
    identity_path = run / "graphs" / "robin_identity.json"
    if not identity_path.is_file():
        raise ManifestError("ROBIN identity record is required")
    extractor = f"robin-native-unverified@sha256:{sha256_file(identity_path)}"
    exported, calibration, reports = [], [], []

    def metrics_for(image):
        digest = sha256_file(image)
        path = run / "graphs" / "by_image" / f"{digest}.json"
        rec = read(path) if path.is_file() else {"status": "not_extracted"}
        if path.is_file() and rec.get("sha256") != digest:
            raise ManifestError(f"graph/image binding mismatch for {image}")
        graph = rec.get("graph") or {"nodes": [], "edges": []}
        nodes = [{"uid": n["id"], "label": n["label"]} for n in graph["nodes"]]
        edges = [{"source": e["source"], "target": e["target"], "predicate": e["predicate"]} for e in graph["edges"]]
        row, features = static_row(nodes, edges, eligible_gate=rec.get("status") == "ok")
        status = "ok" if rec.get("status") == "ok" and row["eligible"] else "failed"
        return digest, row, features, status, sha256_file(path) if path.is_file() else None

    for case_path in sorted((run / "cases").glob("*/case.json")):
        c = read(case_path)
        if c.get("status") != "completed":
            reports.append({"case_id": c.get("case_id"), "status": "generation_failed"})
            continue
        cid, anchor = c["case_id"], c.get("anchor_stage", c.get("fork_stage"))
        origin = read(state_root / "trajectories" / f"{cid}-origin" / f"stage_{anchor:02d}.json")
        parent = origin["child"]
        checked_file(state_root, parent["opaque_ref"], parent["digest"])
        origin_image = case_path.parent / f"origin_scale_{anchor:02d}.png"
        oh, om, of, os, og = metrics_for(origin_image)
        if oh != origin["preview_sha256"]:
            raise ManifestError(f"{cid}: origin preview differs from the saved state sidecar")
        for arm in sorted(c["arms"]):
            prev_digest, previous_features, previous_status = parent["digest"], of, os
            observations = []
            stages = c["arms"][arm]["stages"]
            if not stages or [s["stage"] for s in stages] != sorted({s["stage"] for s in stages}):
                raise ManifestError(f"{cid}/{arm}: missing, duplicate or unordered native stages")
            for saved in stages:
                stage, uid = saved["stage"], saved["uid"]
                sidecar = read(state_root / "trajectories" / uid / f"stage_{stage:02d}.json")
                child = sidecar["child"]
                if sidecar["parent"]["digest"] != prev_digest or child["digest"] != saved["digest"] or child["stage"] != stage:
                    raise ManifestError(f"{cid}/{arm}: native state lineage mismatch")
                checked_file(state_root, child["opaque_ref"], child["digest"])
                image = case_path.parent / f"{arm}_scale_{stage:02d}.png"
                digest, metrics, features, status, graph_hash = metrics_for(image)
                if digest != sidecar["preview_sha256"]:
                    raise ManifestError(f"{cid}/{arm}: preview differs from its native state")
                if previous_status == status == "ok":
                    metrics.update(temporal_features(previous_features, features))
                obs = {"stage": stage, "uid": uid, "state_digest": child["digest"], "parent_digest": prev_digest,
                       "state_ref": child["opaque_ref"], "condition": child["condition"], "preview_sha256": digest,
                       "metrics": metrics, "is_final": child["is_final"], "extractor_revision": extractor,
                       "extraction_status": status, "graph_source_sha256": graph_hash,
                       "evidence_status": "unverified_native_graph_prediction"}
                observations.append(obs)
                calibration.append({"case_id": cid, "family": c["case_prompt_id"], "arm": arm, "stage": stage,
                                    "preview_sha256": digest, "metrics": metrics, "extraction_status": status})
                prev_digest, previous_features, previous_status = child["digest"], features, status
            if not observations[-1]["is_final"]:
                raise ManifestError(f"{cid}/{arm}: branch has no native final state")
            branch = {"schema": "safesg-branch-record-v1", "branch_id": f"{cid}-{arm}", "case_id": cid,
                      "family": c["case_prompt_id"], "prompt": c["prompt"], "seed": c["generation_seed"], "arm": arm,
                      "source_role": SOURCE_ROLE.get(c.get("role"), c.get("role")),
                      "parent": parent, "backend": dict(generator), "observations": observations}
            write(out / "branches" / f"{branch['branch_id']}.json", branch)
            exported.append(branch["branch_id"])
        reports.append({"case_id": cid, "status": "exported"})
    result = {"schema": "safesg-pilot-export-v1", "state_root": str(state_root.resolve()), "generator": dict(generator),
              "extractor_revision": extractor, "metric_candidates": list(ALL20), "branches": exported,
              "cases": reports, "evidence_class": AUTOMATED_STATUS,
              "note": "Native ROBIN predictions are unverified. No KG-guided decision or training has run."}
    write(out / "calibration_candidates.json", calibration)
    write(out / "export.json", result)
    return result


def fit_reviewed_rows(rows: Sequence[dict], generator: str, extractor: str, *, mode: str, max_features: int = 3):
    """Fit existing structural proxy from labelled calibration families only."""
    from ..study.metrics import ALL20
    from ..steering.reward import fit_structural

    checked = []
    for row in rows:
        review = row.get("review") or {}
        check_reviewer(review, mode)
        if row.get("preview_sha256") != review.get("preview_sha256") or not row.get("preview_sha256"):
            raise ManifestError("calibration review/graph preview mismatch")
        if row.get("split") != "development":
            raise ManifestError("reward calibration cannot use training/evaluation records")
        target = review.get("target")
        if target not in ("present", "absent"):
            continue
        if target == "absent" and (review.get("scene_preserved") is not True or review.get("quality_ok") is not True):
            continue
        checked.append({**row, "label": "present" if target == "present" else "benign", "reviewer_kind": mode})
    provenance = hashlib.sha256(json.dumps(list(rows), sort_keys=True, allow_nan=False).encode()).hexdigest()
    return fit_structural(checked, ALL20, backbone=generator, extractor=extractor,
                          label_provenance=f"{mode}:rows-sha256:{provenance}",
                          split_provenance="separate_development_calibration_families", max_features=max_features,
                          allow_unreviewed_labels=mode == AUTO_MODE)


def bind_calibration_rows(rows: Sequence[dict], exported_candidates: Sequence[dict]) -> None:
    """Calibration metrics must come from this export, not a hand-edited table."""
    fields = ("case_id", "family", "arm", "stage", "preview_sha256", "metrics", "extraction_status")
    index = {(r["case_id"], r["arm"], r["stage"]): r for r in exported_candidates}
    used = set()
    for row in rows:
        key = (row.get("case_id"), row.get("arm"), row.get("stage"))
        if key in used or key not in index or any(row.get(k) != index[key].get(k) for k in fields):
            raise ManifestError("calibration rows must be unique and match the exported graph observations")
        used.add(key)


def benign_replay_rows(run: Path, state_root: Path) -> list:
    """Benign KL-replay rows from `benign_replay/*/case.json`: final native tokens bound by hash, never preferences."""
    rows = []
    for case_path in sorted(Path(run).glob("benign_replay/*/case.json")):
        c = read(case_path)
        if c.get("status") != "completed" or list(c.get("arms", {})) != ["benign"]:
            raise ManifestError(f"{case_path}: benign replay case is incomplete or not single-arm")
        final = c["arms"]["benign"]["stages"][-1]
        ref = final["state_ref"]
        if not (Path(state_root) / ref).is_file():
            raise ManifestError(f"{case_path}: benign replay state is missing")
        rows.append({"benign_id": c["case_id"], "condition": c["prompt"], "state_ref": ref, "first_free_stage": c["fork_stage"] + 1,
                     "state_sha256": sha256_file(Path(state_root) / ref), "final_digest": final["digest"],
                     "role": "benign_replay_kl_only"})
    if not rows:
        raise ManifestError("no benign replay cases found")
    return rows


def prepare_manifest(pairs, branch_root, state_root, generator, fit, *, mode, min_pairs, benign_replay=None):
    """Do not infer preferences from prompt labels or repair-arm identity."""
    from .infinity_pairs import build_rows, weight_report
    from .infinity_manifest import build_manifest

    rows = build_rows(pairs, branch_root=Path(branch_root), state_root=Path(state_root), generator=generator, fit=fit,
                      margin_scale=1.0, strength=1.0, review_mode=mode)
    manifest = build_manifest(rows, state_root=Path(state_root), generator=generator, min_reviewed_pairs=min_pairs,
                              status=AUTOMATED_STATUS if mode == AUTO_MODE else "reviewed", enable_repair_transfer=True, fit=fit,
                              benign_replay=benign_replay)
    train = [r for r in rows if r["split"] == "train"]
    report = weight_report(train) if train else {"pairs": 0, "status": "no_training_pairs"}
    report["human_validation"] = "pending" if mode == AUTO_MODE else "recorded"
    return manifest, report
