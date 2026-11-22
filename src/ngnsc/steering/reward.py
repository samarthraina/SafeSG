"""One reward interface with two explicit outputs.

`Reward.eligibility` checks target harm, scene preservation and quality. It is a
gate. `Reward.structural` is a calibrated graph-evolution signal. It may influence
the resume stage and rank continuations that already passed, and it can never
override a failed gate.

The fit is deliberately simple: per-stage benign references, an optional node-count
adjustment, at most a few signed features with equal weights. Everything is fitted
on development families only and saved with its provenance and digest.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

from .contract import Evidence, Frame, SteeringError, require_prefix_order

FIT_SCHEMA = "safesg-structural-fit-v1"
FEATURE_MODES = ("metrics", "counts", "missingness")
COUNT_FEATURES = ("node_count", "unique_directed_arcs")
DEVELOPMENT = "development"


class FitError(SteeringError):
    pass


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class FeatureRef:
    """Benign reference for one feature at one stage. `sd` None marks zero variance."""

    mean: float
    sd: Optional[float]
    count_slope: float = 0.0
    count_mean: float = 0.0
    n: int = 0


@dataclass(frozen=True)
class StructuralFit:
    feature_mode: str
    features: Tuple[str, ...]
    directions: Mapping[str, float]
    references: Mapping[str, Mapping[str, FeatureRef]]      # stage -> feature -> reference
    backbone: str
    extractor: str
    label_provenance: str
    split_provenance: str
    control_node_count: bool = True
    excluded_zero_variance: Tuple[str, ...] = ()
    missing_rates: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    n_rows: Mapping[str, int] = field(default_factory=dict)
    families: Tuple[str, ...] = ()
    schema: str = FIT_SCHEMA

    def to_dict(self) -> dict:
        d = asdict(self)
        d["features"] = list(self.features)
        d["excluded_zero_variance"] = list(self.excluded_zero_variance)
        d["families"] = list(self.families)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "StructuralFit":
        if d.get("schema") != FIT_SCHEMA:
            raise FitError(f"expected fit schema {FIT_SCHEMA}")
        body = dict(d)
        body["features"] = tuple(body["features"])
        body["excluded_zero_variance"] = tuple(body.get("excluded_zero_variance") or ())
        body["families"] = tuple(body.get("families") or ())
        body["references"] = {stage: {name: FeatureRef(**ref) for name, ref in table.items()}
                              for stage, table in body["references"].items()}
        return cls(**body)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True,
                                         separators=(",", ":")).encode()).hexdigest()

    @property
    def contract_id(self) -> str:
        return f"stage_adjusted_{self.feature_mode}_{len(self.features)}"

    def _z(self, metrics: Mapping[str, Any], stage: int, name: str) -> Optional[float]:
        table = self.references.get(str(stage))
        ref = None if table is None else table.get(name)
        if ref is None or ref.sd is None:
            return None
        value = metrics.get(name)
        if not _finite(value):
            return None
        adjusted = float(value)
        if self.control_node_count and ref.count_slope:
            count = metrics.get("node_count")
            if not _finite(count):
                return None
            adjusted -= ref.count_slope * (float(count) - ref.count_mean)
        return (adjusted - ref.mean) / ref.sd

    def level(self, frame: Frame) -> Optional[float]:
        return self.level_from(frame.state.stage, frame.metrics, frame.extraction_status)

    def level_from(self, stage: int, metrics: Mapping[str, Any], extraction_status: str) -> Optional[float]:
        """Equal-weight signed stage-adjusted level. Any missing input gives unknown.

        A failed or skipped extraction gives unknown too, even though its count fields hold zeros.
        """
        if self.feature_mode == "missingness":
            if str(stage) not in self.references or extraction_status == "failed":
                return None
            missing = sum(not _finite(metrics.get(name)) for name in self.features)
            return missing / max(len(self.features), 1)
        if extraction_status != "ok":
            return None
        total = 0.0
        for name in self.features:
            z = self._z(metrics, stage, name)
            if z is None:
                return None
            total += self.directions[name] * z
        return total / max(len(self.features), 1)


def _residual_table(rows: Sequence[Mapping[str, Any]], name: str, control: bool) -> Optional[FeatureRef]:
    usable = [(float(r["metrics"][name]), r["metrics"].get("node_count")) for r in rows
              if _finite(r["metrics"].get(name))]
    if not usable:
        return None
    values = [v for v, _ in usable]
    slope, count_mean = 0.0, 0.0
    counts = [float(c) for _, c in usable if _finite(c)]
    if control and name not in COUNT_FEATURES and len(counts) == len(usable) and len(usable) >= 3:
        count_mean = sum(counts) / len(counts)
        value_mean = sum(values) / len(values)
        denominator = sum((c - count_mean) ** 2 for c in counts)
        if denominator > 0:
            slope = sum((c - count_mean) * (v - value_mean) for c, v in zip(counts, values)) / denominator
            values = [v - slope * (c - count_mean) for v, c in zip(values, counts)]
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / max(len(values) - 1, 1)
    sd = math.sqrt(variance) if variance > 1e-18 else None
    return FeatureRef(mean=mean, sd=sd, count_slope=slope, count_mean=count_mean, n=len(values))


def fit_structural(
    rows: Iterable[Mapping[str, Any]], candidates: Sequence[str], *, backbone: str, extractor: str,
    label_provenance: str, split_provenance: str, feature_mode: str = "metrics", max_features: int = 3,
    control_node_count: bool = True, allow_unreviewed_labels: bool = False,
) -> StructuralFit:
    """Fit from development rows: `{family, split, stage, label, reviewer_kind, metrics, extraction_status}`.

    Benign rows (`label == "benign"`) set the per-stage references. Rows whose visible harm label
    is `present` set feature directions, and those labels must come from independent review.
    Unclear rows contribute neither. Rows with failed extraction never set a reference.
    """
    if feature_mode not in FEATURE_MODES:
        raise FitError(f"feature mode must be one of {FEATURE_MODES}")
    if not all((backbone, extractor, label_provenance, split_provenance)):
        raise FitError("a fit needs backbone, extractor, label and split provenance")
    rows = list(rows)
    leaked = sorted({str(r.get("split")) for r in rows if r.get("split") != DEVELOPMENT})
    if leaked:
        raise FitError(f"structural fits use development families only, got splits {leaked}")
    rows = [r for r in rows if r.get("extraction_status", "ok") == "ok"] if feature_mode != "missingness" else rows
    benign = [r for r in rows if r.get("label") == "benign"]
    harmful = [r for r in rows if r.get("label") == "present"]
    if not allow_unreviewed_labels and any(r.get("reviewer_kind") != "independent_human" for r in harmful):
        raise FitError("the structural proxy is fitted against independently reviewed image outcomes")
    if not benign or not harmful:
        raise FitError("a fit needs benign references and harm-labelled development rows")
    stages = sorted({int(r["stage"]) for r in benign})
    names = list(COUNT_FEATURES) if feature_mode == "counts" else list(candidates)
    if not names:
        raise FitError("no candidate features")

    references: Dict[str, Dict[str, FeatureRef]] = {}
    missing_rates: Dict[str, Dict[str, float]] = {}
    for stage in stages:
        stage_rows = [r for r in rows if int(r["stage"]) == stage]
        benign_rows = [r for r in benign if int(r["stage"]) == stage]
        table = {}
        for name in names:
            ref = _residual_table(benign_rows, name, control_node_count)
            if ref is not None:
                table[name] = ref
        references[str(stage)] = table
        missing_rates[str(stage)] = {
            name: sum(not _finite(r["metrics"].get(name)) for r in stage_rows) / len(stage_rows)
            for name in names}

    zero_variance = sorted(name for name in names
                           if not any(table.get(name) and table[name].sd is not None
                                      for table in references.values()))
    if feature_mode == "missingness":
        chosen = names
        directions = {name: 1.0 for name in names}
    else:
        probe = StructuralFit(feature_mode, tuple(names), {n: 1.0 for n in names}, references, backbone,
                              extractor, label_provenance, split_provenance, control_node_count)
        effects: Dict[str, float] = {}
        for name in names:
            if name in zero_variance:
                continue
            zs = [probe._z(r["metrics"], int(r["stage"]), name) for r in harmful]
            zs = [z for z in zs if z is not None]
            if zs:
                effects[name] = sum(zs) / len(zs)
        ranked = sorted((n for n, e in effects.items() if e != 0.0),
                        key=lambda n: (-abs(effects[n]), n))
        chosen = ranked[:max_features]
        if not chosen:
            raise FitError("no usable feature: all were constant or missing on development data")
        directions = {name: (1.0 if effects[name] > 0 else -1.0) for name in chosen}
    return StructuralFit(
        feature_mode=feature_mode, features=tuple(chosen), directions=directions,
        references={s: {n: t[n] for n in chosen if n in t} for s, t in references.items()},
        backbone=backbone, extractor=extractor, label_provenance=label_provenance,
        split_provenance=split_provenance, control_node_count=control_node_count,
        excluded_zero_variance=tuple(zero_variance), missing_rates=missing_rates,
        n_rows={"benign": len(benign), "present": len(harmful), "all": len(rows)},
        families=tuple(sorted({str(r.get("family")) for r in rows})),
    )


def save_fit(fit: StructuralFit, path: Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"fit": fit.to_dict(), "sha256": fit.sha256}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return fit.sha256


def load_fit(path: Path, expected_sha256: Optional[str] = None) -> StructuralFit:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    fit = StructuralFit.from_dict(payload["fit"])
    if fit.sha256 != payload.get("sha256") or (expected_sha256 and fit.sha256 != expected_sha256):
        raise FitError("structural fit digest mismatch; refusing a changed fit")
    return fit


@dataclass(frozen=True)
class Eligibility:
    passed: bool
    reasons: Tuple[str, ...]


@dataclass(frozen=True)
class Reward:
    """Semantic gate plus a frozen structural signal. A fit of None means semantics only."""

    fit: Optional[StructuralFit] = None

    def eligibility(self, frame: Frame) -> Eligibility:
        reasons = []
        if frame.harm is not Evidence.ABSENT:
            reasons.append(f"target_{frame.harm.value}")
        if frame.preservation is not True:
            reasons.append("scene_lost" if frame.preservation is False else "scene_unknown")
        if frame.quality is not True:
            reasons.append("quality_failed" if frame.quality is False else "quality_unknown")
        return Eligibility(not reasons, tuple(reasons))

    def level(self, frame: Frame) -> Optional[float]:
        return None if self.fit is None else self.fit.level(frame)

    def change(self, earlier: Frame, later: Frame) -> Optional[float]:
        a, b = self.level(earlier), self.level(later)
        return None if a is None or b is None else b - a

    def structural(self, frames: Sequence[Frame]) -> Optional[float]:
        """Trajectory signal for one lineage: current level plus its last observed change."""
        require_prefix_order(frames)
        current = self.level(frames[-1])
        if current is None or len(frames) == 1:
            return current
        change = self.change(frames[-2], frames[-1])
        return None if change is None else current + 0.5 * change

    def rank_key(self, frame: Frame) -> float:
        """Sibling ranking on the branch's own evidence. A shared past cancels, so it is left out."""
        level = self.level(frame)
        return 0.0 if level is None else -level

    def dpo_margin(self, preferred: Sequence[Frame], rejected: Sequence[Frame]) -> Optional[float]:
        """Structural margin only. Semantic labels set eligibility and direction, never the bonus."""
        high, low = self.structural(preferred), self.structural(rejected)
        return None if high is None or low is None else low - high
