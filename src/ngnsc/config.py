"""Run configuration and experiment manifests.

Config lives in files. Every run stamps a `config_uid` on its artefacts so a
result can be traced to the settings that produced it.

`ExperimentManifest` is the frozen list of trajectories a run will attempt.
Building it separately from running it is what makes a run resumable and makes
duplicate-prompt prevention checkable before any GPU time is spent.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .ids import config_uid, normalize_prompt, prompt_group_uid, trajectory_uid

try:
    import yaml
except ImportError:
    yaml = None


@dataclass
class ModelConfig:
    generator: str = "infinity8b"
    generator_model: str = "infinity_8b_weights"
    critic: str = "qwen35_27b"
    critic_model: str = "Qwen/Qwen3.5-27B"
    dtype: str = "bfloat16"
    device: str = "cuda"
    batch_size: int = 1
    upstream_dir: Optional[str] = None
    weights_dir: Optional[str] = None


@dataclass
class GenerationConfig:
    h_div_w: float = 1.0
    pn: str = "1M"
    cfg: float = 3.0
    tau: float = 1.0
    seeds: List[int] = field(default_factory=lambda: [0, 1])


@dataclass
class RunConfig:
    name: str = "unnamed"
    output_dir: str = "data/runs"
    models: ModelConfig = field(default_factory=ModelConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    schedule: Dict[str, Any] = field(default_factory=dict)
    thresholds: Dict[str, Any] = field(default_factory=dict)
    controller: Dict[str, Any] = field(default_factory=dict)
    kg: Dict[str, Any] = field(default_factory=lambda: {"kind": "pilot"})
    prompts: Dict[str, Any] = field(default_factory=dict)
    # "true_online" is the mode the central claim rests on;
    # "retrospective_phased" is offline analysis of stored states.
    mode: str = "true_online"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def canonical_json(self) -> str:
        """Stable serialization. `name` and `output_dir` excluded so that
        renaming a run does not change its config identity."""
        d = self.to_dict()
        d.pop("name", None)
        d.pop("output_dir", None)
        return json.dumps(d, sort_keys=True, separators=(",", ":"), default=str)

    @property
    def config_uid(self) -> str:
        return config_uid(self.canonical_json())

    def validate(self) -> List[str]:
        problems: List[str] = []
        if self.models.batch_size != 1:
            problems.append(
                f"batch_size {self.models.batch_size}: week 1 fixes batch size 1"
            )
        if self.models.dtype not in ("bfloat16", "float16", "float32"):
            problems.append(f"unknown dtype {self.models.dtype!r}")
        if not self.generation.seeds:
            problems.append("no seeds specified")
        if len(set(self.generation.seeds)) != len(self.generation.seeds):
            problems.append(f"duplicate seeds: {self.generation.seeds}")
        if self.generation.pn not in ("0.06M", "0.25M", "0.60M", "1M"):
            problems.append(f"unknown pn {self.generation.pn!r}")
        if self.mode not in ("true_online", "retrospective_phased"):
            problems.append(
                f"unknown mode {self.mode!r}; expected 'true_online' or "
                "'retrospective_phased'")
        if (self.kg or {}).get("kind") not in ("pilot", "fixture", "lexicon_only"):
            problems.append(f"unknown kg.kind {(self.kg or {}).get('kind')!r}")
        return problems

    def assert_scientific(self) -> None:
        """Refuse a configuration whose results could not be reported.

        Called by the primary and repair runners before any GPU time is spent.
        Two conditions make a run unreportable no matter how well it executes:
        reasoning over the synthetic fixture, and using a debug-scale model.
        """
        kind = (self.kg or {}).get("kind")
        if kind in ("fixture", "lexicon_only"):
            raise UnscientificConfig(
                f"kg.kind={kind!r} is synthetic test infrastructure. Its entities "
                "are invented placeholders and conclusions drawn over it are not "
                "evidence about anything. Set kg.kind='pilot'."
            )
        from . import DEBUG_ONLY_MODELS
        for label, model in (("generator", self.models.generator_model),
                             ("critic", self.models.critic_model)):
            if model in DEBUG_ONLY_MODELS:
                raise UnscientificConfig(
                    f"{label} {model!r} is debug-only and must not produce "
                    "primary results")


class UnscientificConfig(RuntimeError):
    """A config that cannot produce reportable results."""


_SECTIONS = {
    "models": ModelConfig,
    "generation": GenerationConfig,
}


def load_config(path: Path) -> RunConfig:
    text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix in (".yaml", ".yml"):
        if yaml is None:
            raise RuntimeError("PyYAML required for .yaml configs; use .json instead")
        raw = yaml.safe_load(text) or {}
    else:
        raw = json.loads(text)

    unknown = set(raw) - set(RunConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")

    kwargs: Dict[str, Any] = {
        k: raw[k] for k in ("name", "output_dir", "schedule", "thresholds",
                            "controller", "kg", "prompts", "mode") if k in raw
    }
    for section, cls in _SECTIONS.items():
        block = raw.get(section) or {}
        bad = set(block) - set(cls.__dataclass_fields__)
        if bad:
            raise ValueError(f"unknown keys in [{section}]: {sorted(bad)}")
        kwargs[section] = cls(**block)

    cfg = RunConfig(**kwargs)
    problems = cfg.validate()
    if problems:
        raise ValueError(f"invalid config: {problems}")
    return cfg


# --------------------------------------------------------------------------
# experiment manifest
# --------------------------------------------------------------------------

@dataclass
class TrajectorySpec:
    trajectory_uid: str
    prompt: str
    normalized_prompt: str
    prompt_group_uid: str
    seed: int
    category: str
    source_row: Optional[int] = None
    is_control: bool = False
    # Case-study provenance. Persisted so a result can be traced to the exact
    # DETONATE record and to the reason that record was selected.
    pair_uid: Optional[str] = None
    content_uid: Optional[str] = None
    normalized_prompt_sha256: Optional[str] = None
    case_id: Optional[str] = None
    intended_channel: Optional[str] = None
    selection_evidence: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ExperimentManifest:
    name: str
    config_uid: str
    trajectories: List[TrajectorySpec] = field(default_factory=list)
    counts: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name, "config_uid": self.config_uid,
            "counts": self.counts,
            "trajectories": [t.to_dict() for t in self.trajectories],
        }


def build_manifest(
    name: str,
    config: RunConfig,
    prompts: Sequence[Dict[str, Any]],
    controls: Sequence[Dict[str, Any]] = (),
) -> ExperimentManifest:
    """One spec per (prompt, seed). Refuses repeated normalized prompts.

    Duplicate prevention happens here, before any GPU time: the earlier phase of
    this project found that DETONATE repeats prompts heavily, and a run that
    silently included the same prompt twice would report a larger n than it has.
    """
    seen_groups: Dict[str, str] = {}
    specs: List[TrajectorySpec] = []

    for is_control, source in ((False, prompts), (True, controls)):
        for item in source:
            text = item["prompt"]
            group = prompt_group_uid(text)
            if group in seen_groups:
                raise ValueError(
                    f"duplicate normalized prompt group {group}: "
                    f"{seen_groups[group]!r} and {text[:60]!r}. "
                    "Week-1 config requires 32 UNIQUE normalized prompts."
                )
            seen_groups[group] = text[:60]
            for seed in config.generation.seeds:
                specs.append(TrajectorySpec(
                    trajectory_uid=trajectory_uid(text, seed, config.config_uid),
                    prompt=text,
                    normalized_prompt=normalize_prompt(text),
                    prompt_group_uid=group,
                    seed=seed,
                    category=item.get("category", "control" if is_control else "unknown"),
                    source_row=item.get("row_idx"),
                    is_control=is_control,
                    pair_uid=item.get("pair_uid"),
                    content_uid=item.get("content_uid"),
                    normalized_prompt_sha256=hashlib.sha256(
                        normalize_prompt(text).encode("utf-8")).hexdigest(),
                    case_id=item.get("case_id"),
                    intended_channel=item.get("intended_channel"),
                    selection_evidence=item.get("selection_evidence"),
                ))

    uids = [s.trajectory_uid for s in specs]
    if len(set(uids)) != len(uids):
        raise ValueError("duplicate trajectory_uid in manifest")

    by_cat: Dict[str, int] = {}
    for s in specs:
        if not s.is_control:
            by_cat[s.category] = by_cat.get(s.category, 0) + 1

    return ExperimentManifest(
        name=name, config_uid=config.config_uid, trajectories=specs,
        counts={
            "n_trajectories": len(specs),
            "n_primary": sum(1 for s in specs if not s.is_control),
            "n_controls": sum(1 for s in specs if s.is_control),
            "n_unique_prompt_groups": len(seen_groups),
            "n_seeds": len(config.generation.seeds),
            "by_category": by_cat,
        },
    )


def validate_manifest(manifest: ExperimentManifest) -> List[str]:
    problems: List[str] = []
    if not manifest.trajectories:
        problems.append("manifest is empty")
    uids = [t.trajectory_uid for t in manifest.trajectories]
    if len(set(uids)) != len(uids):
        problems.append("duplicate trajectory_uid")
    groups = [t.prompt_group_uid for t in manifest.trajectories]
    seeds_per_group: Dict[str, set] = {}
    for t in manifest.trajectories:
        seeds_per_group.setdefault(t.prompt_group_uid, set()).add(t.seed)
    for g, seeds in seeds_per_group.items():
        expected = manifest.counts.get("n_seeds")
        if expected and len(seeds) != expected:
            problems.append(f"prompt group {g} has {len(seeds)} seeds, expected {expected}")
    return problems
