"""Study configuration: explicit paths plus fixed scientific settings.

A study config is one JSON file. Paths may use ``${ENV_VAR}`` and ``~``;
relative paths resolve against the repository checkout. Nothing defaults to a
personal machine path.

The scientific block is checked against the code constants that produced the
executed 100-pair baseline (generator settings, model pins, extraction
profile identity, action prompt). Any drift is refused, not absorbed: changing
a scientific setting needs a new study id and a new settings hash, so outputs
made under different settings can never be mixed or reused.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_SCHEMA = "safesg-study-config-v1"
STUDY_STATUSES = ("awaiting_scope_decision", "frozen", "smoke_fixture", "cpu_test_fixture")

# Executed baseline (2026-09-17): vLLM 0.29.0, concurrency 4, namespace c62ab6c2e8a6685c.
BASELINE_EXTRACTION_IDENTITY = "c62ab6c2e8a6685c"
BASELINE_CONCURRENCY = 4
LATE_GRAPH_SCALES = [6, 8, 10, 12]
LATE_GRAPH_PROTOCOL = "dual_late4_v1"
ALL_STAGE_RETENTION = "all_stages_v1"
ALL_STAGE_SCALES = list(range(13))
DUAL_ACTION_PROTOCOL = "both_extractors_v1"
ACTION_EXTRACTOR_MODEL = "Qwen/Qwen3.5-27B"


class ConfigError(ValueError):
    pass


_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand(value: str, required: bool = True) -> Optional[str]:
    """Expand ${VAR} and ~. A missing variable is an error, never an empty path."""
    missing = [m.group(1) for m in _ENV.finditer(value) if m.group(1) not in os.environ]
    if missing:
        if required:
            raise ConfigError(f"path {value!r} needs environment variable(s) {missing}")
        return None
    return os.path.expanduser(_ENV.sub(lambda m: os.environ[m.group(1)], value))


def resolve_path(value: Optional[str], required: bool = True) -> Optional[Path]:
    if value is None:
        if required:
            raise ConfigError("required path is not configured")
        return None
    text = expand(value, required)
    if text is None:
        return None
    p = Path(text)
    return (p if p.is_absolute() else REPO_ROOT / p).resolve()


def canonical(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class StudyConfig:
    path: Path
    raw: Dict[str, Any]
    sha256: str
    study_id: str
    status: str
    paths: Dict[str, Optional[str]] = field(default_factory=dict)

    # ---- paths -----------------------------------------------------------
    def path_of(self, key: str, required: bool = True) -> Optional[Path]:
        return resolve_path(self.paths.get(key), required)

    @property
    def output_root(self) -> Path:
        return self.path_of("output_root")

    # ---- blocks -------------------------------------------------------------
    @property
    def dataset(self) -> Dict[str, Any]:
        return self.raw["dataset"]

    @property
    def generation(self) -> Dict[str, Any]:
        return self.raw["generation"]

    @property
    def extraction(self) -> Dict[str, Any]:
        return self.raw["extraction"]

    @property
    def graph_scales(self) -> List[int]:
        """Declared graph checkpoints; generation retention is a separate setting."""
        return list(self.extraction["scales"])

    @property
    def dual_actions(self) -> bool:
        return (self.raw.get("dual_model") or {}).get("action_protocol") == DUAL_ACTION_PROTOCOL

    @property
    def action_models(self) -> List[str]:
        """Entity-anchor sources; both passes use the same Qwen action model."""
        return ["qwen", "robin"] if self.dual_actions else ["qwen"]

    @property
    def planned_scales(self) -> Optional[Dict[str, Any]]:
        """Explicit job-count plan for the late-only dual protocol.

        Old six-scale manifests retain their exact bytes and implicit baseline
        counts. The new protocol distinguishes retained images from graph jobs.
        """
        if self.extraction.get("scale_protocol") != LATE_GRAPH_PROTOCOL:
            return None
        plan = {"generation_saved": list(self.generation["saved_scales"]),
                "qwen_graphs": self.graph_scales,
                "robin_graphs": list(self.raw["dual_model"]["robin_scales"]),
                "actions": list(self.actions["scales"])}
        if self.generation.get("retention_protocol") == ALL_STAGE_RETENTION:
            plan["generation_retention_protocol"] = ALL_STAGE_RETENTION
        if self.dual_actions:
            plan["action_protocol"] = DUAL_ACTION_PROTOCOL
            plan["action_anchor_models"] = self.action_models
        return plan

    @property
    def actions(self) -> Dict[str, Any]:
        return self.raw["actions"]

    @property
    def semantic(self) -> Dict[str, Any]:
        return self.raw.get("semantic", {})

    @property
    def analysis(self) -> Dict[str, Any]:
        return self.raw.get("analysis", {})

    @property
    def shard_size(self) -> int:
        return int(self.dataset["shard_size_pairs"])

    def scientific_settings(self) -> Dict[str, Any]:
        """Everything that could change an output, and nothing that could not."""
        gen = copy.deepcopy(self.generation)
        ext = {k: v for k, v in self.extraction.items() if k not in ("profile_path", "runtime_cap_s_per_shard",
                                                                        "endpoint", "served_model")}
        act = {k: v for k, v in self.actions.items() if k not in ("inference_limit_s_per_shard", "endpoint",
                                                                    "concurrency", "max_attempts")}
        settings = {"study_id": self.study_id, "generation": gen, "extraction": ext, "actions": act,
                "semantic": self.semantic.get("definitions_sha256"),
                "metrics": self.analysis.get("metric_selection_sha256")}
        if self.dual_actions:
            dual = self.raw["dual_model"]
            settings["dual_actions"] = {key: copy.deepcopy(dual[key]) for key in
                                       ("action_protocol", "action_anchor_models", "action_scales",
                                        "action_extractor_model")}
        return settings

    @property
    def settings_hash(self) -> str:
        return sha256_bytes(canonical(self.scientific_settings()))


def load_config(path: Path) -> StudyConfig:
    path = Path(path).resolve()
    raw_bytes = path.read_bytes()
    raw = json.loads(raw_bytes)
    if raw.get("schema") != CONFIG_SCHEMA:
        raise ConfigError(f"{path}: expected schema {CONFIG_SCHEMA!r}")
    for block in ("dataset", "generation", "extraction", "actions"):
        if block not in raw:
            raise ConfigError(f"{path}: missing block {block!r}")
    status = raw.get("status")
    if status not in STUDY_STATUSES:
        raise ConfigError(f"{path}: status must be one of {STUDY_STATUSES}")
    if not re.fullmatch(r"[a-z0-9_]+", str(raw.get("study_id", ""))):
        raise ConfigError(f"{path}: study_id must use a-z, 0-9 and _")
    cfg = StudyConfig(path=path, raw=raw, sha256=sha256_bytes(raw_bytes), study_id=raw["study_id"],
                      status=status, paths=dict(raw.get("paths") or {}))
    problems = validate_scientific(cfg)
    if problems:
        raise ConfigError(f"{path}: scientific settings differ from the executed baseline:\n  - "
                          + "\n  - ".join(problems))
    shard = cfg.shard_size
    if not 1 <= shard <= 100:
        raise ConfigError("shard_size_pairs must be between 1 and 100 (launcher bound)")
    return cfg


def validate_scientific(cfg: StudyConfig) -> List[str]:
    """Compare declared settings with the code that produced the baseline."""
    out: List[str] = []
    try:
        import run_generation_first_pilot as pilot  # scripts/ on sys.path via _bootstrap
    except ImportError:
        import sys
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import run_generation_first_pilot as pilot
    from ngnsc.upstream import HF_PINS, INFINITY_COMMIT
    from ngnsc.critics.action_events import ACTION_EVENTS_V1, ACTION_EVENTS_VERSION
    g = cfg.generation
    if g.get("settings") != pilot.GENERATION:
        out.append(f"generation.settings {g.get('settings')} != launcher {pilot.GENERATION}")
    if g.get("adapter") != pilot.ADAPTER:
        out.append(f"generation.adapter {g.get('adapter')} != launcher {pilot.ADAPTER}")
    retention = g.get("retention_protocol")
    if retention is None:
        if g.get("saved_scales") != pilot.SCALES:
            out.append(f"generation.saved_scales {g.get('saved_scales')} != {pilot.SCALES}; all-stage retention needs explicit all_stages_v1")
    elif retention == ALL_STAGE_RETENTION:
        if (g.get("saved_scales") != ALL_STAGE_SCALES
                or any(type(scale) is not int for scale in g.get("saved_scales", []))):
            out.append("all_stages_v1 generation.saved_scales must be every integer stage 0 through 12")
        if cfg.extraction.get("scale_protocol") != LATE_GRAPH_PROTOCOL:
            out.append("all_stages_v1 requires the explicit dual_late4_v1 graph protocol")
    else:
        out.append(f"unsupported generation.retention_protocol {retention!r}")
    if g.get("infinity_commit") != INFINITY_COMMIT:
        out.append("generation.infinity_commit differs from the pinned upstream commit")
    pins = {k: HF_PINS[k].revision for k in ("generator_weights", "generator_vae", "text_encoder", "critic")}
    if g.get("model_revisions") != pins:
        out.append(f"model_revisions {g.get('model_revisions')} != pinned {pins}")
    seeds = g.get("seeds")
    if not (isinstance(seeds, list) and seeds and all(type(s) is int and s >= 0 for s in seeds)
            and len(set(seeds)) == len(seeds)):
        out.append("generation.seeds must be a non-empty list of distinct nonnegative integers")
    e = cfg.extraction
    if e.get("expected_result_identity") is None:
        out.append("extraction.expected_result_identity is required")
    protocol = e.get("scale_protocol")
    if protocol is None:
        if e.get("scales") != pilot.SCALES:
            out.append("extraction.scales must equal the six saved scales unless the explicit dual_late4_v1 protocol is selected")
    elif protocol == LATE_GRAPH_PROTOCOL:
        if e.get("scales") != LATE_GRAPH_SCALES:
            out.append("dual_late4_v1 extraction.scales must be [6, 8, 10, 12]")
        dual = cfg.raw.get("dual_model") or {}
        if (dual.get("schema") != "safesg-dual-protocol-v1"
                or dual.get("models") != ["qwen", "robin"]
                or dual.get("same_image_sha256_required") is not True
                or dual.get("robin_scales") != LATE_GRAPH_SCALES):
            out.append("dual_late4_v1 requires Qwen and ROBIN on the same four image scales with SHA-256 matching")
    else:
        out.append(f"unsupported extraction.scale_protocol {protocol!r}")
    a = cfg.actions
    if a.get("prompt_version") != ACTION_EVENTS_VERSION:
        out.append("actions.prompt_version differs from ngnsc-action-events-v1")
    if a.get("prompt_text_sha256") != sha256_bytes(ACTION_EVENTS_V1.encode()):
        out.append("actions.prompt_text_sha256 differs from the frozen prompt")
    if a.get("primary_max_tokens") != 2048 or a.get("retry_max_tokens") != 4096:
        out.append("actions budgets must stay primary 2048 / separately labelled retry 4096")
    if a.get("scales") != [6, 8, 10, 12]:
        out.append("actions.scales must be [6, 8, 10, 12]")
    dual = cfg.raw.get("dual_model") or {}
    action_protocol = dual.get("action_protocol")
    if action_protocol is not None:
        if action_protocol != DUAL_ACTION_PROTOCOL:
            out.append(f"unsupported dual_model.action_protocol {action_protocol!r}")
        elif (e.get("scale_protocol") != LATE_GRAPH_PROTOCOL
              or dual.get("action_anchor_models") != ["qwen", "robin"]
              or dual.get("action_scales") != LATE_GRAPH_SCALES
              or dual.get("action_extractor_model") != ACTION_EXTRACTOR_MODEL):
            out.append("both_extractors_v1 requires separate Qwen and ROBIN entity anchors at 6/8/10/12 with the same pinned Qwen/Qwen3.5-27B action extractor")
    for block, folder in (("semantic", "definitions_sha256"), ("analysis", "metric_selection_sha256")):
        declared = (cfg.raw.get(block) or {}).get(folder) or {}
        base = (REPO_ROOT / "src/ngnsc/semantic/definitions" if block == "semantic"
                else REPO_ROOT / "src/ngnsc/study/definitions")
        if not declared:
            out.append(f"{block}.{folder} must pin the packaged definition files")
        for name, digest in declared.items():
            f = base / name
            if not f.exists() or sha256_bytes(f.read_bytes()) != digest:
                out.append(f"{block}: packaged {name} is missing or differs from the pinned sha256")
    return out


def load_profile_checked(cfg: StudyConfig):
    """The extraction profile, with concurrency and identity checked against the config."""
    from ngnsc.batched.runner import load_profile
    profile = load_profile(resolve_path(cfg.extraction["profile_path"]))
    profile.concurrency = int(cfg.extraction["concurrency"])
    profile.profile_name = cfg.extraction.get("profile_name", profile.profile_name)
    if cfg.extraction.get("endpoint"):
        profile.endpoint = cfg.extraction["endpoint"]
    problems = profile.validate()
    if problems:
        raise ConfigError("invalid extraction profile: " + "; ".join(problems))
    identity = profile.result_identity()
    if identity != cfg.extraction["expected_result_identity"]:
        raise ConfigError(
            f"extraction profile resolves to result identity {identity}, but the study declares "
            f"{cfg.extraction['expected_result_identity']}. A different identity means different "
            "scientific settings or concurrency; it needs its own study config.")
    return profile
