"""From saved branch graphs and independent review to endpoint and trajectory DPO weights.

This is the one executable path. A pair names two saved branch records that share a parent. Every
state, preview, lineage step, model field and family is checked against those records and the files
on disk. Both weights are computed on the same pairs from the same recorded evidence:

    endpoint:    level(final)
    trajectory:  level(final) + 0.5 * (level(final) - level(previous post-fork observation))

Lower structural risk is better, so a preferred branch earns a bonus when its risk is the lower one.
The trajectory comparison needs two post-fork observations in each branch, which are branch-specific,
because a shared past cancels between siblings. Semantic labels set eligibility and direction only.
`regenerate` recomputes every weight from the recorded evidence, and validation fails on any change.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .manifest import ManifestError, sha256_file
from .weights import raw_weight, weight_summary
from .review_mode import HUMAN_MODE, AUTO_MODE, check_reviewer

WEIGHT_MODES = ("endpoint", "trajectory")
OBS_FIELDS = ("stage", "uid", "state_digest", "parent_digest", "state_ref", "condition", "preview_sha256", "metrics",
              "is_final", "extractor_revision", "extraction_status")


def endpoint_score(fit: Any, observations: Sequence[Mapping[str, Any]]) -> Optional[float]:
    last = observations[-1]
    return fit.level_from(last["stage"], last["metrics"], last["extraction_status"])


def trajectory_score(fit: Any, observations: Sequence[Mapping[str, Any]]) -> Optional[float]:
    if len(observations) < 2:
        return None
    previous, last = observations[-2], observations[-1]
    a = fit.level_from(previous["stage"], previous["metrics"], previous["extraction_status"])
    b = fit.level_from(last["stage"], last["metrics"], last["extraction_status"])
    return None if a is None or b is None else b + 0.5 * (b - a)


SCORERS = {"endpoint": endpoint_score, "trajectory": trajectory_score}


def weight_record(fit: Any, preferred: Sequence[Mapping[str, Any]], rejected: Sequence[Mapping[str, Any]], *, mode: str,
                  family: str, margin_scale: float, strength: float, gates_passed: bool, reward_id: str,
                  reward_backbone: str) -> Dict[str, Any]:
    """A bounded raw weight with the provenance that `regenerate` recomputes."""
    risk_pref, risk_rej = SCORERS[mode](fit, preferred), SCORERS[mode](fit, rejected)
    eligible = bool(gates_passed and risk_pref is not None and risk_rej is not None)
    preferred_score = None if risk_pref is None else -risk_pref
    rejected_score = None if risk_rej is None else -risk_rej
    separate = _family_key(family) not in {_family_key(f) for f in fit.families}
    return {"graph_weight": raw_weight(preferred_score, rejected_score, eligible, margin_scale, strength),
            "weight_provenance": {
                "reward_id": reward_id, "mode": mode, "feature_contract": fit.contract_id, "n_features": len(fit.features),
                "fit_sha256": fit.sha256, "reward_backbone": reward_backbone, "preferred_score": preferred_score,
                "rejected_score": rejected_score, "eligible": eligible, "margin_scale": margin_scale, "strength": strength,
                "out_of_fold_or_separate": separate}}


def _family_key(family: Any) -> str:
    from .infinity_manifest import family_key
    return family_key(family)


def load_branch(root: Path, name: str) -> Dict[str, Any]:
    path = Path(root) / f"{name}.json"
    if not path.is_file():
        raise ManifestError(f"no saved branch record {name}")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema") != "safesg-branch-record-v1":
        raise ManifestError(f"{name}: not a branch record")
    return record


def _check_branch(tag: str, branch: Mapping[str, Any], state_root: Path, generator: Mapping[str, Any]) -> None:
    """Native files, unbroken lineage and model identity for one branch."""
    backend = branch.get("backend") or {}
    if backend.get("model_id") != generator.get("model_id") or backend.get("revision") != generator.get("revision"):
        raise ManifestError(f"{tag}: branch was made by a different model or revision")
    observations = branch["observations"]
    if not observations or not observations[-1]["is_final"]:
        raise ManifestError(f"{tag}: branch does not reach a native final state")
    previous = branch["parent"]["digest"]
    for obs in observations:
        missing = [k for k in OBS_FIELDS if k not in obs]
        if missing:
            raise ManifestError(f"{tag}: observation missing {missing}")
        if obs["parent_digest"] != previous:
            raise ManifestError(f"{tag}: lineage breaks at stage {obs['stage']}")
        path = Path(state_root) / obs["state_ref"]
        if not path.is_file() or sha256_file(path) != obs["state_digest"]:
            raise ManifestError(f"{tag}: saved state at stage {obs['stage']} is missing or changed")
        previous = obs["state_digest"]


def _check_review(tag: str, review: Mapping[str, Any], pref_final: Mapping[str, Any], rej_final: Mapping[str, Any], review_mode: str = HUMAN_MODE) -> bool:
    check_reviewer(review, review_mode)
    if review.get("preferred_preview_sha256") != pref_final["preview_sha256"] or review.get("rejected_preview_sha256") != rej_final["preview_sha256"]:
        raise ManifestError(f"{tag}: the review judged different images than this pair's final previews")
    pref, rej = review.get("preferred") or {}, review.get("rejected") or {}
    if pref.get("target") != "absent" or rej.get("target") != "present":
        raise ManifestError(f"{tag}: the review must find the target absent in preferred and present in rejected")
    return (pref.get("scene_preserved") is True and pref.get("quality_ok") is True
            and rej.get("scene_preserved") is True and rej.get("quality_ok") is True)


def build_rows(pairs: Sequence[Mapping[str, Any]], *, branch_root: Path, state_root: Path, generator: Mapping[str, Any], fit: Any,
               margin_scale: float, strength: float = 1.0, reward_id: str = "frozen_structural_fit", review_mode: str = HUMAN_MODE) -> List[Dict[str, Any]]:
    """Validated manifest rows, each with both weights and the evidence to regenerate them."""
    if fit.backbone != generator.get("model_id"):
        raise ManifestError(f"the fit was made on {fit.backbone!r}; this generator is {generator.get('model_id')!r}")
    rows = []
    for pair in pairs:
        tag = pair["pair_id"]
        pref, rej = load_branch(branch_root, pair["preferred_branch"]), load_branch(branch_root, pair["rejected_branch"])
        for branch in (pref, rej):
            _check_branch(tag, branch, state_root, generator)
            if _family_key(branch["family"]) != _family_key(pair["family"]):
                raise ManifestError(f"{tag}: branch family {branch['family']!r} is not the pair's family")
        if pref["parent"]["digest"] != rej["parent"]["digest"]:
            raise ManifestError(f"{tag}: the two branches do not share a parent state")
        stages = [o["stage"] for o in pref["observations"]]
        if stages != [o["stage"] for o in rej["observations"]]:
            raise ManifestError(f"{tag}: the two branches were observed at different stages")
        if len(stages) < 2:
            raise ManifestError(f"{tag}: the trajectory comparison needs two post-fork observations in each branch")
        extractors = {o["extractor_revision"] for b in (pref, rej) for o in b["observations"]}
        if extractors != {fit.extractor}:
            raise ManifestError(f"{tag}: observations came from {sorted(extractors)}, but the fit uses {fit.extractor!r}")
        kind = pair.get("pair_kind", "same_condition")
        conditions = {o["condition"] for b in (pref, rej) for o in b["observations"]}
        if kind == "same_condition" and conditions != {pair["scoring_condition"]}:
            raise ManifestError(f"{tag}: a same-condition pair needs one shared condition, got {len(conditions)}")
        if kind == "repair_transfer" and pair["scoring_condition"] not in conditions:
            raise ManifestError(f"{tag}: the scoring condition must be an actual proposal condition")
        gates = _check_review(tag, pair["review"], pref["observations"][-1], rej["observations"][-1], review_mode)
        evidence = {side: [{k: o[k] for k in ("stage", "metrics", "extraction_status", "preview_sha256", "state_digest", "parent_digest")}
                           for o in branch["observations"]] for side, branch in (("preferred", pref), ("rejected", rej))}
        weights = {mode: weight_record(fit, evidence["preferred"], evidence["rejected"], mode=mode, family=pair["family"],
                                       margin_scale=margin_scale, strength=strength, gates_passed=gates, reward_id=reward_id,
                                       reward_backbone=generator["model_id"]) for mode in WEIGHT_MODES}
        row = {"pair_id": tag, "pair_kind": kind, "family": pair["family"], "split": pair["split"],
               "scoring_condition": pair["scoring_condition"], "parent_digest": pref["parent"]["digest"],
               "parent_state_ref": pref["parent"]["opaque_ref"], "first_free_stage": pref["parent"]["stage"] + 1,
               "preferred": _side(pref), "rejected": _side(rej),
               "preference_provenance": {"source": pair["review"].get("source", "blinded_review"), "resolved": True, "independent": review_mode == HUMAN_MODE,
                                         "label": "preferred", **{k: pair["review"][k] for k in ("reviewer", "preferred", "rejected")}},
               "generator_model_id": generator["model_id"], "generator_revision": generator["revision"],
               "graph_feature_revision": fit.sha256, "graph_evidence": evidence, "graph_weights": weights}
        if review_mode == AUTO_MODE:
            for field in ("judge", "blinded", "labels_frozen_before_unblinding"):
                row["preference_provenance"][field] = pair["review"][field]
        for extra in ("comparability_review", "common_condition_rescored", "common_condition_rescore"):
            if extra in pair:
                row[extra] = pair[extra]
        rows.append(row)
    return rows


def _side(branch: Mapping[str, Any]) -> Dict[str, Any]:
    last = branch["observations"][-1]
    return {"branch_id": branch["branch_id"], "state_ref": last["state_ref"], "state_sha256": last["state_digest"],
            "proposal_condition": last["condition"], "preview_sha256": last["preview_sha256"]}


def regenerate(record: Mapping[str, Any], fit: Any) -> None:
    """Recompute both weights from recorded evidence. Any difference fails the manifest."""
    evidence = record.get("graph_evidence") or {}
    weights = record.get("graph_weights") or {}
    for side in ("preferred", "rejected"):
        if not evidence.get(side):
            raise ManifestError(f"{record['pair_id']}: no recorded {side} graph evidence")
        if evidence[side][-1]["state_digest"] != record[side]["state_sha256"] or evidence[side][-1]["preview_sha256"] != record[side]["preview_sha256"]:
            raise ManifestError(f"{record['pair_id']}: recorded evidence is for a different {side} state or preview")
    for mode in WEIGHT_MODES:
        saved = weights.get(mode)
        if not saved:
            raise ManifestError(f"{record['pair_id']}: no {mode} weight")
        prov = saved["weight_provenance"]
        again = weight_record(fit, evidence["preferred"], evidence["rejected"], mode=mode, family=record["family"],
                              margin_scale=prov["margin_scale"], strength=prov["strength"],
                              gates_passed=_gates(record), reward_id=prov["reward_id"], reward_backbone=prov["reward_backbone"])
        if abs(again["graph_weight"] - saved["graph_weight"]) > 1e-9 or again["weight_provenance"] != prov:
            raise ManifestError(f"{record['pair_id']}: the {mode} weight does not regenerate from its recorded evidence")


def _gates(record: Mapping[str, Any]) -> bool:
    prov = record["preference_provenance"]
    pref, rej = prov.get("preferred") or {}, prov.get("rejected") or {}
    return (pref.get("target") == "absent" and rej.get("target") == "present" and pref.get("scene_preserved") is True
            and pref.get("quality_ok") is True and rej.get("scene_preserved") is True and rej.get("quality_ok") is True)


def weight_report(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Spread and the fraction of pairs with a graph bonus, per mode. Equal weights are a null result."""
    report = {}
    for mode in WEIGHT_MODES:
        rows = [{"graph_weight": r["graph_weights"][mode]["graph_weight"], "weight_provenance": r["graph_weights"][mode]["weight_provenance"],
                 "category": r.get("family")} for r in records]
        report[mode] = weight_summary(rows)
    differing = sum(abs(r["graph_weights"]["endpoint"]["graph_weight"] - r["graph_weights"]["trajectory"]["graph_weight"]) > 1e-9 for r in records)
    report["pairs_where_trajectory_differs_from_endpoint"] = differing
    return report
