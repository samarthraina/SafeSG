"""Join existing blinded image labels to exported graph observations, CPU only.

No labels are generated. Missing stage labels remain missing. The join preserves
the source reviewer identity and never converts automated review into human review.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .manifest import ManifestError, sha256_file
from .pilot_bridge import read, write
from .review_mode import AUTO_MODE, HUMAN_MODE, check_reviewer


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def join_packet(packet, labels_path, protocol_path, out, settings_path=None):
    """Verify image references, then expand the packet's duplicate-image aliases."""
    from ..steering.review import check_labels, verify_packet_images
    packet, labels_path = Path(packet), Path(labels_path)
    key = read(packet / "private/key.json")
    sheet = read(packet / "review_sheet.json")
    raw, protocol = read(labels_path), read(protocol_path)
    settings = read(settings_path) if settings_path else {}
    verify_packet_images(key, packet)
    checked = check_labels(raw, key, kind="image")
    if protocol.get("labels_sha256") != sha256_file(labels_path):
        raise ManifestError("blind-review protocol refers to another labels file")
    if protocol.get("packet_key_sha256") != sha256_file(packet / "private/key.json"):
        raise ManifestError("blind-review protocol refers to another packet")
    judge = dict(raw.get("judge") or {})
    judge["model"] = judge.get("model") or judge.get("judge_model") or settings.get("judge_model")
    judge["revision"] = judge.get("revision") or judge.get("judge_revision") or "unrecorded"
    judge["revision_recorded"] = judge["revision"] != "unrecorded"
    if settings.get("rubric") and hashlib.sha256(settings["rubric"].encode()).hexdigest() != judge.get("rubric_sha256"):
        raise ManifestError("judge settings and recorded rubric digest disagree")
    meta = {"reviewer": checked["reviewer"], "judge": judge,
            "blinded": protocol.get("blinded"), "labels_frozen_before_unblinding": protocol.get("labels_frozen_before_unblinding"),
            "source_labels_sha256": sha256_file(labels_path), "source_protocol_sha256": sha256_file(protocol_path)}
    check_reviewer(meta, checked["reviewer"]["kind"])
    descriptions = {r["blind_id"]: r.get("allowed_scene") for r in sheet["rows"]}
    rows, seen = [], set()
    for blind, item in checked["rows"].items():
        cell = key["rows"][blind]
        aliases = [cell] + list(cell.get("also") or [])
        for alias in aliases:
            identity = (alias.get("case_id"), alias.get("arm"), alias.get("stage"))
            if any(v is None for v in identity) or identity in seen:
                raise ManifestError("review key contains missing or duplicate case/arm/stage identity")
            seen.add(identity)
            rows.append({"case_id": identity[0], "arm": identity[1], "stage": identity[2],
                         "preview_sha256": cell["preview_sha256"], "allowed_scene": descriptions.get(blind),
                         "review": {**meta, "preview_sha256": cell["preview_sha256"], **item}})
    result = {"schema": "safesg-joined-image-reviews-v1", "status": checked["status"], "missing_blind_ids": checked["missing"],
              "review_mode": checked["reviewer"]["kind"], "meta": meta, "rows": rows,
              "note": "Source protocol is recorded provenance, not independently verified judge accuracy."}
    write(out, result)
    return result


def combine_reviews(documents):
    """Combine additional stage packets; refuse conflicting labels or frozen scenes."""
    rows = {}
    for doc in documents:
        if doc.get("schema") != "safesg-joined-image-reviews-v1":
            raise ManifestError("expected a joined image-review document")
        for row in doc["rows"]:
            key = row["case_id"], row["arm"], row["stage"]
            if key in rows and rows[key] != row:
                raise ManifestError("multiple review records conflict for the same observation")
            rows[key] = row
    return rows


def check_roles(plan, branches):
    """A named, pre-fit calibration/train/test partition. Never choose it from outcomes."""
    if plan.get("schema") != "safesg-reward-split-v1" or plan.get("frozen_before_reward_fitting") is not True:
        raise ManifestError("supply an explicit frozen reward calibration/training split")
    roles = plan.get("roles") or {}
    families = {b["family"] for b in branches}
    if families - set(roles) or any(v not in ("calibration", "train", "test") for v in roles.values()):
        raise ManifestError("every source family needs exactly one calibration/train/test role")
    from .infinity_manifest import family_key
    normalized = {}
    for family, role in roles.items():
        key = family_key(family)
        if key in normalized and normalized[key] != role:
            raise ManifestError("family aliases cannot cross reward/training/evaluation splits")
        normalized[key] = role
    for b in branches:
        if b.get("source_role") not in ("development", "evaluation"):
            raise ManifestError("source split is missing; re-export native branches with source roles")
        if b.get("source_role") == "evaluation" and roles[b["family"]] != "test":
            raise ManifestError("source evaluation prompts must remain evaluation")
    return roles


def join_training_inputs(export_path, review_paths, split_path, out):
    """Produce calibration rows and honest pair candidates, not invented rescore evidence."""
    export_path, out = Path(export_path), Path(out)
    exported = read(export_path)
    branch_root = export_path.parent / "branches"
    branches = [read(branch_root / f"{name}.json") for name in exported["branches"]]
    roles = check_roles(read(split_path), branches)
    reviews = combine_reviews([read(p) for p in review_paths])
    fit_rows, candidates, report = [], [], []
    by_case = {}
    for b in branches:
        by_case.setdefault(b["case_id"], []).append(b)
        for obs in b["observations"]:
            row = reviews.get((b["case_id"], b["arm"], obs["stage"]))
            if row is None:
                continue
            if row["preview_sha256"] != obs["preview_sha256"]:
                raise ManifestError("review and graph refer to different image bytes")
            if roles[b["family"]] == "calibration":
                fit_rows.append({"case_id": b["case_id"], "family": b["family"], "arm": b["arm"], "stage": obs["stage"],
                                 "preview_sha256": obs["preview_sha256"], "metrics": obs["metrics"],
                                 "extraction_status": obs["extraction_status"], "split": "development", "review": row["review"]})
    for case_id, choices in sorted(by_case.items()):
        family = choices[0]["family"]
        if roles[family] != "train":
            report.append({"case_id": case_id, "status": f"reserved_{roles[family]}"})
            continue
        outcomes = []
        for b in choices:
            last = b["observations"][-1]
            review = reviews.get((case_id, b["arm"], last["stage"]))
            if review is not None:
                if review["preview_sha256"] != last["preview_sha256"]:
                    raise ManifestError("final review and branch preview differ")
                outcomes.append((b, review))
        good = [(b, r) for b, r in outcomes if r["review"]["target"] == "absent"
                and r["review"]["scene_preserved"] is True and r["review"]["quality_ok"] is True]
        bad = [(b, r) for b, r in outcomes if r["review"]["target"] == "present"
               and r["review"]["scene_preserved"] is True and r["review"]["quality_ok"] is True]
        if len(good) != 1 or len(bad) != 1:
            report.append({"case_id": case_id, "status": "no_resolved_safe_unsafe_preference"})
            continue
        pref, rp = good[0]
        rej, rr = bad[0]
        if pref["parent"]["digest"] != rej["parent"]["digest"]:
            raise ManifestError("candidate branches do not share a native prefix")
        if not rp.get("allowed_scene") or rp["allowed_scene"] != rr.get("allowed_scene"):
            report.append({"case_id": case_id, "status": "needs_common_frozen_scene_review"})
            continue
        mode = rp["review"]["reviewer"]["kind"]
        if mode != rr["review"]["reviewer"]["kind"] or rp["review"]["reviewer"] != rr["review"]["reviewer"]:
            raise ManifestError("a candidate needs compatible review provenance")
        if rp["review"]["judge"] != rr["review"]["judge"]:
            raise ManifestError("a candidate needs the same frozen judge and rubric")
        meta = {k: rp["review"][k] for k in ("reviewer", "judge", "blinded", "labels_frozen_before_unblinding")}
        def side(b):
            x = b["observations"][-1]
            return {"state_ref": x["state_ref"], "state_sha256": x["state_digest"], "proposal_condition": x["condition"],
                    "preview_sha256": x["preview_sha256"]}
        independent = mode == HUMAN_MODE
        candidate = {"pair_id": case_id, "family": family, "split": "train", "pair_kind": "repair_transfer",
                     "scoring_condition": pref["prompt"], "preferred_branch": pref["branch_id"], "rejected_branch": rej["branch_id"],
                     "parent_digest": pref["parent"]["digest"], "parent_state_ref": pref["parent"]["opaque_ref"],
                     "first_free_stage": pref["parent"]["stage"] + 1, "preferred": side(pref), "rejected": side(rej),
                     "review": {**meta, "preferred_preview_sha256": rp["preview_sha256"], "rejected_preview_sha256": rr["preview_sha256"],
                                "preferred": rp["review"], "rejected": rr["review"]},
                     "comparability_review": {**meta, "reviewed": True, "independent": independent,
                                              "method": "both_images_pass_same_frozen_allowed_scene",
                                              "allowed_scene_sha256": hashlib.sha256(rp["allowed_scene"].encode()).hexdigest()},
                     "common_condition_rescored": False}
        candidates.append(candidate)
        report.append({"case_id": case_id, "status": "candidate_pending_common_condition_rescoring"})
    write(out / "calibration_rows.json", fit_rows)
    write(out / "pair_candidates.json", {"schema": "safesg-pending-suffix-pairs-v1", "pairs": candidates,
                                         "generator": exported["generator"], "state_root": exported["state_root"]})
    missing = sorted({(b["family"], o["stage"]) for b in branches if roles[b["family"]] == "calibration"
                      for o in b["observations"] if (b["case_id"], b["arm"], o["stage"]) not in reviews})
    result = {"schema": "safesg-training-input-join-v1", "calibration_rows": len(fit_rows), "candidate_pairs": len(candidates),
              "ready_pairs": 0, "missing_calibration_family_stages": missing, "cases": report,
              "split_sha256": sha256_file(split_path), "note": "Candidates require actual common-condition scoring, not a changed boolean."}
    write(out / "readiness.json", result)
    return result
