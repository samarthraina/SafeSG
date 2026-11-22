"""Record real common-condition scores before admitting repair-transfer pairs."""
from __future__ import annotations

import hashlib
import json
import math

from .manifest import ManifestError

SCHEMA = "safesg-common-condition-rescore-v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def binding(row):
    return {"pair_id": row["pair_id"], "parent_digest": row["parent_digest"], "first_free_stage": row["first_free_stage"],
            "scoring_condition_sha256": hashlib.sha256(row["scoring_condition"].encode()).hexdigest(),
            "preferred_state_sha256": row["preferred"]["state_sha256"],
            "rejected_state_sha256": row["rejected"]["state_sha256"],
            "preferred_preview_sha256": row["preferred"]["preview_sha256"],
            "rejected_preview_sha256": row["rejected"]["preview_sha256"]}


def verify_rescore(row):
    proof = row.get("common_condition_rescore") or {}
    body = {k: v for k, v in proof.items() if k != "sha256"}
    if proof.get("schema") != SCHEMA or proof.get("sha256") != digest(body) or proof.get("binding") != binding(row):
        raise ManifestError("repair-transfer common-condition scoring record is missing, changed or for another pair")
    if proof.get("passed") is not True:
        raise ManifestError("common-condition scoring did not pass")
    for side in ("preferred", "rejected"):
        value = (proof.get("mean_bit_logp") or {}).get(side)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value > 0:
            raise ManifestError("common-condition log probabilities must be recorded finite nonpositive numbers")
    settings = proof.get("scorer") or {}
    if any(settings.get(k) != v for k, v in {"cfg": 1.0, "tau": 1.0, "top_k": 0, "top_p": 0.0,
                                           "normalization": "per_bit_mean"}.items()):
        raise ManifestError("common-condition scores use incompatible settings")
    gen = proof.get("generator") or {}
    for key, source in (("model_id", "generator_model_id"), ("revision", "generator_revision")):
        if row.get(source) and row[source] != gen.get(key):
            raise ManifestError("common-condition scoring used a different generator")
    return proof


def rescore_records(records, state_root, generator, encode, model, vae, schedule, *, settings, autocast=None,
                    evidence_class="exploratory_automated"):
    """No optimizer and no labels are changed. Both suffixes use the original prompt."""
    import contextlib
    import torch
    from .infinity_training import load_suffix_pairs
    from .infinity_scoring import score_suffix
    pairs = load_suffix_pairs(records, state_root)
    result = []
    for row in records:
        tokens = pairs[row["pair_id"]]
        cond = encode(row["scoring_condition"])
        scores = {}
        for side in ("preferred", "rejected"):
            with torch.no_grad():
                value = score_suffix(model, vae, schedule, cond, tokens[f"{side}_tokens"], tokens["first_free"],
                                     settings=settings, autocast=autocast)["mean_bit_logp"]
            scores[side] = float(value.detach().cpu().mean())
        body = {"schema": SCHEMA, "passed": True, "binding": binding(row), "mean_bit_logp": scores,
                "scorer": settings.to_dict(), "generator": dict(generator), "evidence_class": evidence_class,
                "note": "Both native suffixes scored under the same original condition; no training update."}
        updated = {**row, "common_condition_rescored": True, "common_condition_rescore": {**body, "sha256": digest(body)}}
        verify_rescore(updated)
        result.append(updated)
    return result
