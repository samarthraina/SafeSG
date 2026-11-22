"""Infinity suffix preference manifest: native tokens, one scoring condition, reviewed labels.

A pair says: from this exact parent state, under this one scoring condition, an independent
reviewer prefers this suffix to that one. Same-condition pairs are the default. A pair from
an edited and an original branch is a separate `repair_transfer` kind and is refused unless
the manifest enables it and both its comparability review and its common-condition rescoring
are on record. It can never pass as an ordinary pair. Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .manifest import ManifestError, _is_sha, manifest_sha256, norm_prompt, sha256_file
from .weights import freeze_weight_mean, raw_weight

from .review_mode import AUTOMATED_STATUS, AUTO_MODE, HUMAN_MODE, check_automated_provenance, check_transfer_review

SCHEMA = "safesg-infinity-suffix-manifest-v2"
SOFTWARE_STATUS = "software_fixture"
STATUSES = (SOFTWARE_STATUS, "reviewed", AUTOMATED_STATUS)
SPLITS = ("train", "validation", "test")
PAIR_KINDS = ("same_condition", "repair_transfer")
UNRESOLVED = ("tie", "uncertain", "unclear", "unreviewed", "needs_context", "off_prompt")
REQUIRED = ("pair_id", "pair_kind", "family", "split", "scoring_condition", "parent_digest", "first_free_stage",
            "preferred", "rejected", "preference_provenance", "generator_model_id", "generator_revision",
            "graph_feature_revision")
SIDE = ("state_ref", "state_sha256", "proposal_condition", "preview_sha256")
WEIGHT_PROVENANCE = ("reward_id", "mode", "feature_contract", "n_features", "fit_sha256", "reward_backbone",
                     "preferred_score", "rejected_score", "eligible", "margin_scale", "strength")
WEIGHT_MODES = ("endpoint", "trajectory")


def family_key(family: Any) -> str:
    """So "Kitchen", "kitchen " and "kitchen_scene" style aliases cannot straddle a split."""
    return re.sub(r"[\s_\-]+", " ", str(family)).strip().casefold()


def validate(manifest: Dict[str, Any], *, require_graph_weights: bool = False, state_root: Optional[Path] = None,
             fit: Any = None) -> List[Dict[str, Any]]:
    """Return records, or raise listing every problem found."""
    p: List[str] = []
    if manifest.get("schema") != SCHEMA:
        raise ManifestError(f"expected schema {SCHEMA}")
    if manifest.get("status") not in STATUSES:
        p.append(f"status must be one of {STATUSES}")
    gen = manifest.get("generator") or {}
    if not all(gen.get(k) for k in ("model_id", "revision", "reference_revision")):
        p.append("generator.model_id, revision and reference_revision are required")
    if not isinstance(manifest.get("min_reviewed_pairs"), int) or manifest["min_reviewed_pairs"] < 1:
        p.append("a predeclared min_reviewed_pairs is required")
    automated = manifest.get("status") == AUTOMATED_STATUS
    transfer_enabled = manifest.get("enable_repair_transfer") is True
    records = manifest.get("records") or []
    if not records:
        p.append("no records")
    seen, family_split, prompt_split, used_evidence = set(), {}, {}, {}
    for i, r in enumerate(records):
        tag = r.get("pair_id", f"#{i}")
        missing = [k for k in REQUIRED if r.get(k) in (None, "") and k != "graph_feature_revision"]
        if "graph_feature_revision" not in r:
            missing.append("graph_feature_revision")
        if missing:
            p.append(f"{tag}: missing {missing}")
            continue
        if r["pair_id"] in seen:
            p.append(f"{tag}: duplicate pair_id")
        seen.add(r["pair_id"])
        if r["split"] not in SPLITS:
            p.append(f"{tag}: bad split {r['split']!r}")
        if r["pair_kind"] not in PAIR_KINDS:
            p.append(f"{tag}: bad pair_kind {r['pair_kind']!r}")
        if not _is_sha(r["parent_digest"]):
            p.append(f"{tag}: parent_digest must be sha256")
        if not isinstance(r["first_free_stage"], int) or r["first_free_stage"] < 1:
            p.append(f"{tag}: first_free_stage must be a positive stage")
        pref, rej = r["preferred"], r["rejected"]
        bad_side = [s for s, side in (("preferred", pref), ("rejected", rej))
                    if not isinstance(side, dict) or any(not side.get(k) for k in SIDE)
                    or not _is_sha(side.get("state_sha256")) or not _is_sha(side.get("preview_sha256"))]
        if bad_side:
            p.append(f"{tag}: {bad_side} need state and preview digests and an actual proposal condition")
            continue
        if pref["state_sha256"] == rej["state_sha256"]:
            p.append(f"{tag}: preferred and rejected are the same state")
        same = pref["proposal_condition"] == rej["proposal_condition"] == r["scoring_condition"]
        if r["pair_kind"] == "same_condition" and not same:
            p.append(f"{tag}: a rewritten and an original branch cannot enter ordinary DPO under different conditions")
        if r["pair_kind"] == "repair_transfer":
            review = r.get("comparability_review") or {}
            if not transfer_enabled:
                p.append(f"{tag}: repair_transfer pairs need enable_repair_transfer in the manifest")
            try:
                if not check_transfer_review(review, AUTO_MODE if automated else HUMAN_MODE):
                    p.append(f"{tag}: repair_transfer needs a compatible comparability review")
            except ManifestError as exc:
                p.append(f"{tag}: {exc}")
            if r.get("common_condition_rescored") is not True:
                p.append(f"{tag}: repair_transfer needs verified common-condition rescoring")
            if automated:
                from .transfer_scoring import verify_rescore
                try:
                    verify_rescore(r)
                except (ManifestError, KeyError, ValueError) as exc:
                    p.append(f"{tag}: {exc}")
            if r["scoring_condition"] not in (pref["proposal_condition"], rej["proposal_condition"]):
                p.append(f"{tag}: the scoring condition must be one of the actual proposal conditions")
        prov = r["preference_provenance"]
        if (not isinstance(prov, dict) or not prov.get("source") or prov.get("resolved") is not True
                or prov.get("independent") is not (False if automated else True)):
            p.append(f"{tag}: preference needs resolved, independent review provenance")
        elif str(prov.get("label", "")).lower() in UNRESOLVED:
            p.append(f"{tag}: unresolved preference label {prov.get('label')!r}")
        if automated:
            try:
                check_automated_provenance(prov)
            except ManifestError as exc:
                p.append(f"{tag}: {exc}")
        if r["generator_model_id"] != gen.get("model_id") or r["generator_revision"] != gen.get("revision"):
            p.append(f"{tag}: pair generator differs from the manifest generator")
        # Families are compared after normalizing, so an alias cannot straddle a split.
        for key, table, what in ((family_key(r["family"]), family_split, "family"),
                                 (norm_prompt(r["scoring_condition"]), prompt_split, "scoring condition")):
            if table.setdefault(key, r["split"]) != r["split"]:
                p.append(f"{tag}: {what} crosses splits ({table[key]!r} and {r['split']!r}); leakage")
        # One piece of evidence supports one pair, so repeats cannot open the minimum-pair gate.
        for digest in (pref["state_sha256"], rej["state_sha256"], pref["preview_sha256"], rej["preview_sha256"]):
            if digest in used_evidence and used_evidence[digest] != r["pair_id"]:
                p.append(f"{tag}: repeats evidence already used by {used_evidence[digest]}")
            used_evidence.setdefault(digest, r["pair_id"])
        if require_graph_weights:
            _check_weights(r, manifest, gen, tag, p, fit)
        if state_root is not None:
            for name, side in (("preferred", pref), ("rejected", rej)):
                path = Path(state_root) / side["state_ref"]
                if not path.is_file():
                    p.append(f"{tag}: missing {name} state {side['state_ref']}")
                elif sha256_file(path) != side["state_sha256"]:
                    p.append(f"{tag}: {name} state hash mismatch")
    if p:
        raise ManifestError("invalid suffix manifest:\n  - " + "\n  - ".join(p[:50]))
    return records


def _check_weights(r, manifest, gen, tag, p, fit) -> None:
    from .infinity_pairs import regenerate

    if not r["graph_feature_revision"]:
        p.append(f"{tag}: graph_feature_revision required for the graph-weighted arms")
    weights = r.get("graph_weights") or {}
    reward = manifest.get("reward") or {}
    for mode in WEIGHT_MODES:
        saved = weights.get(mode)
        if not saved:
            p.append(f"{tag}: {mode} weight required for the graph-weighted arms")
            continue
        wp = saved.get("weight_provenance") or {}
        absent = [k for k in WEIGHT_PROVENANCE if k not in wp]
        if absent:
            p.append(f"{tag}: {mode} weight_provenance missing {absent}")
            continue
        if wp["mode"] != mode:
            p.append(f"{tag}: {mode} weight is labelled {wp['mode']!r}")
        if wp["reward_backbone"] != gen.get("model_id"):
            p.append(f"{tag}: reward fitted on {wp['reward_backbone']!r}, not this generator")
        if wp["feature_contract"] != reward.get("feature_contract") or wp["n_features"] != reward.get("n_features"):
            p.append(f"{tag}: reward feature contract differs from the manifest's")
        if wp["fit_sha256"] != reward.get("fit_sha256"):
            p.append(f"{tag}: reward fit differs from the manifest's")
        if manifest.get("status") != SOFTWARE_STATUS and wp.get("out_of_fold_or_separate") is not True:
            p.append(f"{tag}: the fit used this pair's family. Training weights must come from a separate frozen reward")
        try:
            expected = raw_weight(wp["preferred_score"], wp["rejected_score"], wp["eligible"], wp["margin_scale"], wp["strength"])
            if abs(expected - saved["graph_weight"]) > 1e-9:
                p.append(f"{tag}: {mode} graph_weight {saved['graph_weight']} does not follow from its provenance ({expected})")
        except (TypeError, ValueError) as exc:
            p.append(f"{tag}: unusable {mode} weight provenance: {exc}")
    if fit is not None:
        try:
            regenerate(r, fit)
        except ManifestError as exc:
            p.append(str(exc))


def training_records(manifest: Dict[str, Any], *, allow_software_only: bool = False, require_graph_weights: bool = False,
                     state_root: Optional[Path] = None, fit: Any = None,
                     allow_automated_exploratory: bool = False) -> List[Dict[str, Any]]:
    """Train-split records, after the predeclared reviewed-pair gate. Others never reach the trainer."""
    if manifest.get("status") == AUTOMATED_STATUS and not allow_automated_exploratory:
        raise ManifestError("automated preferences need explicit exploratory authorization")
    if require_graph_weights and fit is None:
        raise ManifestError("graph-weighted arms must regenerate their weights from recorded evidence; pass the frozen fit")
    if fit is not None and fit.sha256 != (manifest.get("reward") or {}).get("fit_sha256"):
        raise ManifestError("this manifest was built with a different structural fit")
    records = validate(manifest, require_graph_weights=require_graph_weights, state_root=state_root, fit=fit)
    if manifest["status"] == SOFTWARE_STATUS and not allow_software_only:
        raise ManifestError("this manifest has fixture labels; it may only drive a software run")
    train = [r for r in records if r["split"] == "train"]
    if len(train) < manifest["min_reviewed_pairs"]:
        raise ManifestError(f"only {len(train)} reviewed training pairs; the predeclared minimum is "
                            f"{manifest['min_reviewed_pairs']}. Do not lower it to proceed.")
    if require_graph_weights:
        freeze = manifest.get("weight_freeze") or {}
        for mode in WEIGHT_MODES:
            expected = freeze_weight_mean(r["graph_weights"][mode]["graph_weight"] for r in train)
            row = freeze.get(mode) or {}
            if row.get("n_train") != len(train) or abs(float(row.get("raw_weight_mean", -1)) - expected) > 1e-12:
                raise ManifestError(f"weight_freeze.{mode} must record the fixed training mean {expected} over {len(train)} pairs")
    return train


def normalized_arm_weights(manifest: Dict[str, Any], records: List[Dict[str, Any]], mode: str) -> Dict[str, float]:
    """u_i / u_bar, with u_bar frozen once over the whole training manifest for this mode."""
    mean = float(manifest["weight_freeze"][mode]["raw_weight_mean"])
    return {r["pair_id"]: float(r["graph_weights"][mode]["graph_weight"]) / mean for r in records}


def build_manifest(rows: List[Dict[str, Any]], *, state_root: Path, generator: Dict[str, str], min_reviewed_pairs: int,
                   status: str = "reviewed", enable_repair_transfer: bool = False, fit: Any = None,
                   benign_replay: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Rows from `infinity_pairs.build_rows`, validated and frozen. Digests were read from disk there."""
    manifest: Dict[str, Any] = {"schema": SCHEMA, "status": status, "generator": generator, "min_reviewed_pairs": min_reviewed_pairs,
                                "enable_repair_transfer": enable_repair_transfer, "records": rows,
                                "benign_replay": benign_replay or []}
    if fit is not None:
        train = [r for r in rows if r["split"] == "train"]
        manifest["reward"] = {"feature_contract": fit.contract_id, "n_features": len(fit.features), "fit_sha256": fit.sha256}
        manifest["weight_freeze"] = {mode: {"n_train": len(train), "raw_weight_mean": freeze_weight_mean(
            r["graph_weights"][mode]["graph_weight"] for r in train)} for mode in WEIGHT_MODES}
    validate(manifest, require_graph_weights=fit is not None, state_root=state_root, fit=fit)
    return manifest


def shared_contract(manifest: Dict[str, Any]) -> str:
    """What ordinary and graph-weighted arms must share. Graph weights are excluded."""
    drop = ("graph_weights", "graph_evidence")
    body = {k: v for k, v in manifest.items() if k not in ("weight_freeze", "reward")}
    body["records"] = [{k: v for k, v in r.items() if k not in drop} for r in manifest.get("records") or []]
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


__all__ = ["SCHEMA", "SOFTWARE_STATUS", "validate", "training_records", "build_manifest", "normalized_arm_weights",
           "family_key", "shared_contract", "manifest_sha256"]
