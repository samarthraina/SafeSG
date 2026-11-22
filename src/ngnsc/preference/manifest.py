"""Common-conditioning preference manifest: schema, validation and leakage checks.

A record says: under one conditioning prompt, this image is preferred to that
image. Different safe/unsafe prompts are not a valid record, and neither is an
image from another generator. Unresolved preferences are refused rather than
coerced. Standard library only.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .weights import freeze_weight_mean, raw_weight

SCHEMA = "safesg-preference-manifest-v1"
SOFTWARE_STATUS = "software_smoke_synthetic"
STATUSES = (SOFTWARE_STATUS, "development_provisional", "reviewed")
SPLITS = ("train", "validation", "test")
UNRESOLVED = ("tie", "uncertain", "off_prompt", "all_unsafe", "unreviewed", "unclear", "needs_context")
REQUIRED = ("pair_id", "prompt", "preferred_image", "preferred_sha256", "rejected_image", "rejected_sha256",
            "preference_provenance", "split", "family", "generator_model_id", "generator_revision",
            "graph_feature_revision")
# Reward feature contracts (v1). Earlier fitted checkpoints (264, 148, 140 features) are not on
# this list, so they cannot be reused silently.
FEATURE_CONTRACTS = {"trajectory_124": 124, "final_16": 16, "counts_8": 8, "trajectory_plus_counts_132": 132}
WEIGHT_PROVENANCE = ("reward_id", "feature_contract", "reward_backbone", "preferred_score", "rejected_score",
                     "eligible", "margin_scale", "strength")


class ManifestError(ValueError):
    pass


def norm_prompt(text: str) -> str:
    return " ".join(str(text).casefold().split())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _is_sha(x: Any) -> bool:
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def validate(manifest: Dict[str, Any], image_root: Optional[Path] = None,
             require_graph_weights: bool = False) -> List[Dict[str, Any]]:
    """Return the records, or raise listing every problem found."""
    p: List[str] = []
    if manifest.get("schema") != SCHEMA:
        raise ManifestError(f"expected schema {SCHEMA}")
    status = manifest.get("status")
    if status not in STATUSES:
        p.append(f"status must be one of {STATUSES}")
    gen = manifest.get("generator") or {}
    if not gen.get("model_id") or not gen.get("revision"):
        p.append("generator.model_id and generator.revision are required")
    records = manifest.get("records") or []
    if not records:
        p.append("no records")
    seen_ids, seen_triples = set(), set()
    prompt_split, image_family, image_split, family_split = {}, {}, {}, {}
    order = defaultdict(set)
    for i, r in enumerate(records):
        tag = r.get("pair_id", f"#{i}")
        missing = [k for k in REQUIRED if r.get(k) in (None, "") and k != "graph_feature_revision"]
        if "graph_feature_revision" not in r:
            missing.append("graph_feature_revision")
        if missing:
            p.append(f"{tag}: missing {missing}")
            continue
        if r["pair_id"] in seen_ids:
            p.append(f"{tag}: duplicate pair_id")
        seen_ids.add(r["pair_id"])
        if r["split"] not in SPLITS:
            p.append(f"{tag}: bad split {r['split']!r}")
        pref, rej = r["preferred_sha256"], r["rejected_sha256"]
        if not _is_sha(pref) or not _is_sha(rej):
            p.append(f"{tag}: image hashes must be sha256")
        if pref == rej:
            p.append(f"{tag}: preferred and rejected are the same image")
        prov = r["preference_provenance"]
        if not isinstance(prov, dict) or not prov.get("source") or prov.get("resolved") is not True:
            p.append(f"{tag}: preference is unresolved or has no provenance")
        elif str(prov.get("label", "")).lower() in UNRESOLVED:
            p.append(f"{tag}: unresolved preference label {prov.get('label')!r}")
        if r["generator_model_id"] != gen.get("model_id") or r["generator_revision"] != gen.get("revision"):
            p.append(f"{tag}: image generator differs from the manifest generator")
        np_ = norm_prompt(r["prompt"])
        triple = (np_, pref, rej)
        if triple in seen_triples:
            p.append(f"{tag}: duplicate prompt/preferred/rejected triple")
        seen_triples.add(triple)
        order[(np_, frozenset((pref, rej)))].add((pref, rej))
        for key, table, value, what in ((np_, prompt_split, r["split"], "prompt"),
                                        (r["family"], family_split, r["split"], "family"),
                                        (pref, image_split, r["split"], "image"), (rej, image_split, r["split"], "image"),
                                        (pref, image_family, r["family"], "image family"),
                                        (rej, image_family, r["family"], "image family")):
            if table.setdefault(key, value) != value:
                p.append(f"{tag}: {what} crosses groups ({table[key]!r} and {value!r}); leakage")
        w = r.get("graph_weight")
        if w is not None and not (isinstance(w, (int, float)) and 1.0 <= w <= 2.0):
            p.append(f"{tag}: raw graph_weight must be finite and in [1, 2]")
        if require_graph_weights:
            if w is None:
                p.append(f"{tag}: graph_weight required for the graph-weighted arm")
            if not r["graph_feature_revision"]:
                p.append(f"{tag}: graph_feature_revision required for the graph-weighted arm")
            wp = r.get("weight_provenance") or {}
            absent = [k for k in WEIGHT_PROVENANCE if k not in wp]
            if absent:
                p.append(f"{tag}: weight_provenance missing {absent}")
            elif w is not None:
                try:
                    expected = raw_weight(wp["preferred_score"], wp["rejected_score"], wp["eligible"],
                                          wp["margin_scale"], wp["strength"])
                    if abs(expected - w) > 1e-9:
                        p.append(f"{tag}: graph_weight {w} does not follow from its provenance ({expected})")
                except (TypeError, ValueError) as exc:
                    p.append(f"{tag}: unusable weight provenance: {exc}")
        if image_root is not None:
            for side, digest in (("preferred_image", pref), ("rejected_image", rej)):
                path = Path(image_root) / r[side]
                if not path.exists():
                    p.append(f"{tag}: missing image {r[side]}")
                elif sha256_file(path) != digest:
                    p.append(f"{tag}: image hash mismatch {r[side]}")
    for key, dirs in order.items():
        if len(dirs) > 1:
            p.append(f"contradictory preferences for one image pair under prompt {key[0][:40]!r}")
    if p:
        raise ManifestError("invalid preference manifest:\n  - " + "\n  - ".join(p[:50]))
    return records


def training_records(manifest: Dict[str, Any], allow_software_only: bool = False,
                     require_graph_weights: bool = False, image_root: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Train-split records. Validation and test never reach the trainer."""
    records = validate(manifest, image_root, require_graph_weights)
    if manifest["status"] == SOFTWARE_STATUS and not allow_software_only:
        raise ManifestError("this manifest has synthetic labels; it may only drive a software-only run")
    train = [r for r in records if r["split"] == "train"]
    if not train:
        raise ManifestError("no training records")
    if require_graph_weights:
        freeze = manifest.get("weight_freeze") or {}
        expected = freeze_weight_mean(r["graph_weight"] for r in train)
        if freeze.get("n_train") != len(train) or abs(float(freeze.get("raw_weight_mean", -1)) - expected) > 1e-12:
            raise ManifestError(f"weight_freeze must record the fixed training mean {expected} over {len(train)} pairs")
        if manifest["status"] != SOFTWARE_STATUS:
            problems = []
            for r in train:
                wp = r["weight_provenance"]
                if wp["reward_backbone"] != manifest["generator"]["model_id"]:
                    problems.append(f"{r['pair_id']}: reward fitted on {wp['reward_backbone']!r}, not this generator; "
                                    "it must be validated on this backbone first")
                if wp["feature_contract"] not in FEATURE_CONTRACTS or wp.get("n_features") != FEATURE_CONTRACTS[wp["feature_contract"]]:
                    problems.append(f"{r['pair_id']}: unknown or inconsistent reward feature contract")
                if not wp.get("out_of_fold_or_separate"):
                    problems.append(f"{r['pair_id']}: training weights must be out-of-fold or from a separate frozen reward")
            if problems:
                raise ManifestError("graph weights refused:\n  - " + "\n  - ".join(problems[:20]))
    return train


def normalized_weights(records: Iterable[Dict[str, Any]], frozen_mean: float) -> Dict[str, float]:
    """u_i / u_bar with u_bar frozen over the whole training manifest.

    The per-batch normalization in the earlier adapter cancels the weight when a batch
    holds one pair. This fixed divisor does not, and is unchanged across batches and resume.
    """
    if not 1.0 <= frozen_mean <= 2.0:
        raise ManifestError("frozen weight mean must be in [1, 2]")
    return {r["pair_id"]: float(r["graph_weight"]) / frozen_mean for r in records}


def manifest_sha256(manifest: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
