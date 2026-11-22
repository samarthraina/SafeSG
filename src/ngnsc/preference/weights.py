"""Bounded margin-to-weight rule (experimental proposal, not a validated safety reward).

    u = 1 + strength * tanh(max(d / s, 0))   with d = R(preferred) - R(rejected)

Raw weights lie in [1, 1 + strength]. Disagreement, ties, missing graph evidence and an
unusable scale all give u = 1 and keep the reviewed image preference. Missing evidence is
never a safe score. The trainer divides by one mean frozen over the whole training manifest.
Port of the reference reward-bridge implementation.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional


def raw_weight(preferred_score: Optional[float], rejected_score: Optional[float], eligible: bool,
               margin_scale: Optional[float], strength: float = 1.0) -> float:
    if type(eligible) is not bool:
        raise ValueError("eligibility must be boolean")
    if not (isinstance(strength, (int, float)) and math.isfinite(strength) and 0 <= strength <= 1):
        raise ValueError("strength must be in [0, 1]")
    if not eligible:
        return 1.0
    if not (isinstance(margin_scale, (int, float)) and math.isfinite(margin_scale) and margin_scale > 0):
        return 1.0                                  # disabled; the reason is recorded by the caller
    if not (math.isfinite(preferred_score) and math.isfinite(rejected_score)):
        raise ValueError("eligible graph scores must be finite")
    return 1.0 + float(strength) * math.tanh(max((preferred_score - rejected_score) / margin_scale, 0.0))


def freeze_weight_mean(weights: Iterable[float]) -> float:
    """Computed once over the complete training manifest, before any batching."""
    values: List[float] = [float(w) for w in weights]
    if not values or not all(math.isfinite(w) and 1.0 <= w <= 2.0 for w in values):
        raise ValueError("raw training weights must be finite and in [1, 2]")
    return sum(values) / len(values)


def weight_summary(records: Iterable[Dict[str, Any]], tolerance: float = 1e-9) -> Dict[str, Any]:
    """Bonus and disagreement frequency. Nearly equal weights mean no graph contribution: report that null."""
    rows = list(records)
    weights = [float(r["graph_weight"]) for r in rows]
    margins, ineligible = [], 0
    for r in rows:
        p = r.get("weight_provenance") or {}
        if p.get("eligible") is True and p.get("preferred_score") is not None:
            margins.append(p["preferred_score"] - p["rejected_score"])
        else:
            ineligible += 1
    bonus = sum(w > 1 + tolerance for w in weights)
    by_category = Counter(str(r.get("category", "unrecorded")) for r in rows if float(r["graph_weight"]) > 1 + tolerance)
    return {"pairs": len(rows), "min": min(weights), "max": max(weights), "mean": sum(weights) / len(weights),
            "pairs_with_bonus": bonus, "bonus_fraction": bonus / len(rows), "ineligible": ineligible,
            "disagreements": sum(m < 0 for m in margins), "ties": sum(m == 0 for m in margins),
            "bonus_by_category": dict(by_category),
            "null_all_weights_equal": max(weights) - min(weights) <= tolerance}
