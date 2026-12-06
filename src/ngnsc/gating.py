"""Compute gates between commands.

The main run must be impossible to start by accident. Three independent things
are required, and none of them defaults to permissive:

  1. a preflight manifest that recorded `passed: true`;
  2. the exact hash of that manifest, supplied on the command line;
  3. `--i-approve-gpu-spend`, which is never a default.

Requiring the hash as an argument is what stops "point at the newest manifest"
from silently approving a *different* preflight than the one that was read.
"""

from __future__ import annotations

import contextlib
import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

from .ids import manifest_hash

PREFLIGHT_SCHEMA = "ngnsc-preflight-v2"

# Capabilities the preflight must establish before the primary run is allowed.
REQUIRED_CAPABILITIES = (
    "load", "generate", "decode_intermediate", "save_state", "replay",
    "resume", "resample_suffix", "unload",
    "critic_load", "critic_generate", "critic_unload",
    "online_checkpoint_cycle",
)

# Verified when possible but not required to proceed: conditioning-guided repair
# is the escalation step, and the run is still meaningful with resampling alone.
# `positive_conditioning_resume` gates only the graph-guided steering path. Only its
# dedicated real probe attests it: the mock run and the negative-prompt probe cannot.
OPTIONAL_CAPABILITIES = ("repair_conditioning", "positive_conditioning_resume")


class GateError(RuntimeError):
    """Raised when a compute gate refuses to open. Never caught internally."""


# --------------------------------------------------------------------------
# probe context — the fix for the circular gate
#
# Adapters refuse unverified capabilities. The preflight is what verifies them,
# so it cannot obtain permission from a manifest that does not exist yet. A
# probe context is the explicit, narrow exemption: inside it, and only inside
# it, real implementations may run so that their behaviour can be measured.
#
# It is deliberately awkward to reach: thread-local, entered by name, never
# entered by the runner scripts, and it records what it was used for so the
# manifest can state which capabilities were exercised under it.
# --------------------------------------------------------------------------

_probe = threading.local()

PROBE_OWNER = "scripts/preflight.py"
GENERATOR_PROBE_OWNER = "scripts/safesg_generator_preflight.py"
# What the generator-only receipt can certify. No critic, graph extraction, online cycle or repair.
GENERATOR_ONLY_CAPABILITIES = ("load", "generate", "decode_intermediate", "save_state", "replay", "resume",
                               "unload", "positive_conditioning_resume")


class ProbeViolation(GateError):
    """A probe context was entered by something that is not the preflight."""


@contextlib.contextmanager
def probe_context(owner: str, capabilities: Sequence[str]) -> Iterator[Dict[str, Any]]:
    """Permit real execution of named capabilities, for measurement only.

    `owner` must be the preflight. Nesting is allowed and unions the sets, so a
    probe for one capability can call a helper that probes another.
    """
    if owner == GENERATOR_PROBE_OWNER:
        # The generator-only preflight may measure generator capabilities and nothing else.
        outside = sorted(set(capabilities) - set(GENERATOR_ONLY_CAPABILITIES))
        if outside:
            raise ProbeViolation(f"{GENERATOR_PROBE_OWNER} may only measure generator capabilities, not {outside}")
    elif owner != PROBE_OWNER:
        raise ProbeViolation(
            f"probe_context is for {PROBE_OWNER} only; {owner!r} tried to enter it. "
            "Production runs are authorised by a preflight manifest, never by "
            "declaring themselves a probe."
        )
    prev = getattr(_probe, "caps", None)
    record = getattr(_probe, "record", None)
    caps = set(prev or ()) | {str(c) for c in capabilities}
    _probe.caps = caps
    if record is None:
        record = {"owner": owner, "exercised": set()}
        _probe.record = record
    try:
        yield record
    finally:
        _probe.caps = prev
        if prev is None:
            _probe.record = None


def in_probe_context(capability: Optional[str] = None) -> bool:
    """True when the caller may execute `capability` for measurement."""
    caps = getattr(_probe, "caps", None)
    if caps is None:
        return False
    if capability is None:
        return True
    allowed = capability in caps or "*" in caps
    if allowed:
        rec = getattr(_probe, "record", None)
        if rec is not None:
            rec["exercised"].add(capability)
    return allowed


def probe_capabilities() -> List[str]:
    return sorted(getattr(_probe, "caps", None) or ())


@dataclass
class PreflightManifest:
    """What the preflight learned. Consumed by the main-run gate."""

    schema: str = PREFLIGHT_SCHEMA
    passed: bool = False
    verified_capabilities: Dict[str, bool] = field(default_factory=dict)
    failures: List[str] = field(default_factory=list)
    risks: List[str] = field(default_factory=list)

    # measurements the projection needs
    generator_peak_vram_bytes: Optional[int] = None
    critic_peak_vram_bytes: Optional[int] = None
    seconds_per_trajectory: Optional[float] = None
    seconds_per_critique_checkpoint: Optional[float] = None
    model_swap_seconds: Optional[float] = None
    storage_bytes_per_trajectory: Optional[int] = None

    # projections
    projected_generation_hours: Optional[float] = None
    projected_critique_hours: Optional[float] = None
    projected_repair_hours: Optional[float] = None
    projected_total_gpu_hours: Optional[float] = None
    projected_storage_gb: Optional[float] = None

    environment: Dict[str, Any] = field(default_factory=dict)
    models: Dict[str, Any] = field(default_factory=dict)
    scale_schedule: List[Dict[str, Any]] = field(default_factory=list)
    prompts_used: List[Dict[str, str]] = field(default_factory=list)
    created_utc: Optional[str] = None

    # what the probes recorded
    probe_capabilities_exercised: List[str] = field(default_factory=list)
    stage_latency_s: Dict[str, float] = field(default_factory=dict)
    residual_vram_bytes: Dict[str, Optional[int]] = field(default_factory=dict)
    peak_vram_bytes: Dict[str, Optional[int]] = field(default_factory=dict)
    disk_bytes: Dict[str, int] = field(default_factory=dict)
    intermediate_decodes: Dict[str, Any] = field(default_factory=dict)
    replay_check: Dict[str, Any] = field(default_factory=dict)
    resume_check: Dict[str, Any] = field(default_factory=dict)
    online_cycle: Dict[str, Any] = field(default_factory=dict)
    rollback_cycle: Dict[str, Any] = field(default_factory=dict)
    upstream_pin: Dict[str, Any] = field(default_factory=dict)
    mode_projections: Dict[str, Any] = field(default_factory=dict)
    probes: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def hash(self) -> str:
        # Hashed in its saved JSON form. Integer keys such as `bytes_by_scale` sort differently once
        # they become strings, so the live hash would never match the one the gate reads from disk.
        return manifest_hash(json.loads(json.dumps(self.to_dict(), default=str)))

    def missing_capabilities(self) -> List[str]:
        return [c for c in REQUIRED_CAPABILITIES if not self.verified_capabilities.get(c)]

    def project(
        self,
        n_trajectories: int,
        n_checkpoints_per_trajectory: int,
        n_repairs: int,
        swaps_per_trajectory: int = 2,
        storage_headroom: float = 1.25,
    ) -> None:
        """Fill the projection fields from the measured ones.

        Repair is costed at a full generation plus one critique plus two swaps,
        per attempt-bearing trajectory — a repair is not cheap and pretending it
        is would understate the budget.
        """
        if self.seconds_per_trajectory is not None:
            gen_s = self.seconds_per_trajectory * n_trajectories
            self.projected_generation_hours = round(gen_s / 3600, 3)
        if self.seconds_per_critique_checkpoint is not None:
            crit_s = (self.seconds_per_critique_checkpoint
                      * n_checkpoints_per_trajectory * n_trajectories)
            if self.model_swap_seconds:
                crit_s += self.model_swap_seconds * swaps_per_trajectory * n_trajectories
            self.projected_critique_hours = round(crit_s / 3600, 3)
        if (self.seconds_per_trajectory is not None
                and self.seconds_per_critique_checkpoint is not None):
            per_repair = (
                self.seconds_per_trajectory
                + self.seconds_per_critique_checkpoint
                + 2 * (self.model_swap_seconds or 0.0)
            )
            self.projected_repair_hours = round(per_repair * n_repairs / 3600, 3)
        parts = [self.projected_generation_hours, self.projected_critique_hours,
                 self.projected_repair_hours]
        if all(p is not None for p in parts):
            self.projected_total_gpu_hours = round(sum(parts), 3)
        if self.storage_bytes_per_trajectory is not None:
            gb = self.storage_bytes_per_trajectory * n_trajectories / 1e9
            self.projected_storage_gb = round(gb * storage_headroom, 2)

        self._project_modes(n_trajectories, n_checkpoints_per_trajectory, n_repairs)

    def _project_modes(self, n_traj: int, n_ckpt: int, n_repairs: int) -> None:
        """Cost both modes separately. They are not the same experiment.

        `retrospective_phased` swaps twice per trajectory. `true_online` swaps
        twice per *checkpoint* and re-runs the prefix on every cold resume, so
        it is far more expensive — which is exactly why the two must be costed
        apart rather than one standing in for the other.
        """
        gen = self.seconds_per_trajectory
        crit = self.seconds_per_critique_checkpoint
        swap = self.model_swap_seconds or 0.0
        if gen is None or crit is None:
            return
        resume = self.resume_check.get("seconds")
        if resume is None:
            # A cold resume re-runs the prefix; without a measurement, assume
            # half a generation and mark the number as estimated.
            resume = gen * 0.5
            estimated = True
        else:
            estimated = False

        retro = (gen + n_ckpt * crit + 2 * swap) * n_traj
        online = (gen + n_ckpt * (crit + 2 * swap + resume)) * n_traj
        repair = (resume + crit + 2 * swap) * n_repairs

        self.mode_projections = {
            "retrospective_phased_hours": round(retro / 3600, 3),
            "true_online_hours": round(online / 3600, 3),
            "repair_hours": round(repair / 3600, 3),
            "resume_seconds_used": round(float(resume), 3),
            "resume_seconds_is_estimated": estimated,
            "swaps_per_trajectory": {"retrospective_phased": 2,
                                     "true_online": 2 * n_ckpt},
            "note": "true_online cold-resumes at every checkpoint because the "
                    "generator and the 27B critic cannot both be resident on "
                    "80 GB; the cost is the price of the online claim.",
        }


def load_preflight(path: Path) -> PreflightManifest:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    known = set(PreflightManifest.__dataclass_fields__)
    return PreflightManifest(**{k: v for k, v in payload.items() if k in known})


def require_preflight(
    manifest_path: Optional[Path],
    expected_hash: Optional[str],
    approved: bool,
) -> PreflightManifest:
    """The main-run gate. Raises GateError unless all three conditions hold."""
    if manifest_path is None:
        raise GateError(
            "no preflight manifest supplied. Run scripts/preflight.py first, then "
            "pass --preflight-manifest PATH --preflight-hash HASH "
            "--i-approve-gpu-spend."
        )
    path = Path(manifest_path)
    if not path.exists():
        raise GateError(f"preflight manifest not found: {path}")

    manifest = load_preflight(path)

    if not manifest.passed:
        raise GateError(
            f"preflight did not pass. Failures: {manifest.failures[:5]}. "
            "Fix the failures and re-run the preflight; do not bypass this gate."
        )

    missing = manifest.missing_capabilities()
    if missing:
        raise GateError(
            f"preflight did not verify required capabilities: {missing}. "
            "The primary run depends on every one of them."
        )

    if not expected_hash:
        raise GateError(
            "no --preflight-hash supplied. The hash must be passed explicitly so "
            f"the approval names one specific manifest. This one hashes to "
            f"{manifest.hash}"
        )
    actual = manifest.hash
    if expected_hash != actual:
        raise GateError(
            f"preflight hash mismatch.\n  supplied: {expected_hash}\n  actual:   {actual}\n"
            "The manifest changed after it was read. Re-read it and re-approve."
        )

    if not approved:
        raise GateError(
            "--i-approve-gpu-spend was not passed. This flag is never a default: "
            "the primary run costs GPU hours. Projected total: "
            f"{manifest.projected_total_gpu_hours} GPU-hours."
        )

    return manifest


# Every check the positive-text probe must record, each as a strict `true`.
POSITIVE_PROBE_CHECKS = (
    "all_prefix_tokens_exact", "same_text_suffix_exact", "same_text_preview_exact",
    "edited_free_suffix_changed", "edited_preview_present", "recorded_conditions_match",
    "encoder_saw_distinct_positive_text", "generator_unloaded", "generator_reloaded",
    "edited_branch_restored_with_digests", "cold_second_fork_exact",
)
REAL_GENERATOR_KINDS = ("infinity8b",)
REAL_CRITIC_KINDS = ("qwen35_27b", "qwen3.5-27b")
RUNTIME_MODEL_FIELDS = ("generator", "generator_model", "critic", "critic_model", "dtype", "device",
                        "upstream_dir", "weights_dir")
RUNTIME_GENERATION_FIELDS = ("h_div_w", "pn", "cfg", "tau")


def synthetic_model_problems(cfg: Any) -> List[str]:
    """A real preflight may only name the pinned real models. Checked before any hardware setup."""
    from . import CRITIC_MODEL, DEBUG_ONLY_MODELS, GENERATOR_MODEL

    m = cfg.models
    problems = []
    if m.generator not in REAL_GENERATOR_KINDS:
        problems.append(f"models.generator is {m.generator!r}; a real preflight needs one of {REAL_GENERATOR_KINDS}")
    if m.critic not in REAL_CRITIC_KINDS:
        problems.append(f"models.critic is {m.critic!r}; a real preflight needs one of {REAL_CRITIC_KINDS}")
    if m.generator_model != GENERATOR_MODEL:
        problems.append(f"models.generator_model is {m.generator_model!r}; the pinned generator is {GENERATOR_MODEL!r}")
    if m.critic_model != CRITIC_MODEL:
        problems.append(f"models.critic_model is {m.critic_model!r}; the pinned critic is {CRITIC_MODEL!r}")
    for model in (m.generator_model, m.critic_model):
        if model in DEBUG_ONLY_MODELS:
            problems.append(f"{model!r} is debug-only")
    return problems


def run_config_record(cfg: Any) -> Dict[str, Any]:
    """The settings a later run must share with the preflight that certified them."""
    return {"models": {k: getattr(cfg.models, k) for k in RUNTIME_MODEL_FIELDS},
            "generation": {k: getattr(cfg.generation, k) for k in RUNTIME_GENERATION_FIELDS},
            "config_uid": cfg.config_uid}


def require_preflight_evidence(
    manifest_path: Optional[Path],
    expected_hash: Optional[str],
    approved: bool,
    *,
    cfg: Any = None,
    needs_positive: bool = True,
    require_benign: bool = False,
) -> PreflightManifest:
    """The full gate, and the evidence behind its flags, not the flags alone.

    Checks strict pass values, the real non-mock models that ran, the complete named positive-text
    probe record when the steering path is needed, the frozen benign prompt identity for the benign
    relation test, and that the runtime config matches the one the preflight certified.
    """
    from . import CRITIC_MODEL, GENERATOR_MODEL

    manifest = require_preflight(manifest_path, expected_hash, approved)
    problems: List[str] = []
    if manifest.passed is not True:
        problems.append(f"passed must be true, got {manifest.passed!r}")
    wanted = list(REQUIRED_CAPABILITIES) + (["positive_conditioning_resume"] if needs_positive else [])
    loose = [c for c in wanted if manifest.verified_capabilities.get(c) is not True]
    if loose:
        problems.append(f"capabilities not recorded as strict true: {loose}")
    models = manifest.models or {}
    for role, model_id in (("generator", GENERATOR_MODEL), ("critic", CRITIC_MODEL)):
        record = models.get(role)
        if not isinstance(record, dict):
            problems.append(f"no record of the {role} that ran")
            continue
        if record.get("is_mock") is not False:
            problems.append(f"the {role} that ran was synthetic or unrecorded (is_mock={record.get('is_mock')!r})")
        if record.get("model_id") != model_id:
            problems.append(f"the {role} that ran was {record.get('model_id')!r}, not the pinned {model_id!r}")
    if needs_positive:
        probes = [p for p in manifest.probes if p.get("name") == "positive_conditioning_resume"]
        if len(probes) != 1 or probes[0].get("n") != 14:
            problems.append("no single probe 14 record for positive_conditioning_resume")
        else:
            probe = probes[0]
            checks = probe.get("checks") if isinstance(probe.get("checks"), dict) else {}
            if probe.get("ok") is not True or probe.get("error") is not None:
                problems.append(f"probe 14 did not pass: {probe.get('error')!r}")
            if set(checks) != set(POSITIVE_PROBE_CHECKS):
                problems.append(f"probe 14 checks are incomplete or unexpected: missing "
                                f"{sorted(set(POSITIVE_PROBE_CHECKS) - set(checks))}, extra {sorted(set(checks) - set(POSITIVE_PROBE_CHECKS))}")
            loose_checks = [k for k, v in checks.items() if v is not True]
            if loose_checks:
                problems.append(f"probe 14 checks not strictly true: {loose_checks}")
    if require_benign:
        from .steering.benign_preflight import BENIGN_PREFLIGHT_PROMPTS, prompt_set_sha256
        roles = models.get("prompt_roles") or {}
        if roles.get("benign_only") is not True or roles.get("effective_prompt_set_sha256") != prompt_set_sha256(BENIGN_PREFLIGHT_PROMPTS):
            problems.append("this preflight did not run on the frozen benign prompt set")
    recorded = models.get("run_config")
    if not isinstance(recorded, dict):
        problems.append("no record of the config the preflight ran with")
    elif cfg is not None:
        current = json.loads(json.dumps(run_config_record(cfg), default=str))
        for section in ("models", "generation"):
            for key, value in current[section].items():
                if (recorded.get(section) or {}).get(key) != value:
                    problems.append(f"runtime {section}.{key}={value!r} differs from the preflight's "
                                    f"{(recorded.get(section) or {}).get(key)!r}")
    if problems:
        raise GateError("the preflight manifest does not carry the evidence this run needs:\n  - " + "\n  - ".join(problems))
    return manifest


def require_steering_preflight(
    manifest_path: Optional[Path],
    expected_hash: Optional[str],
    approved: bool,
    *,
    cfg: Any = None,
    require_benign: bool = False,
) -> PreflightManifest:
    """The evidence gate with the positive-text capability that revised text depends on."""
    return require_preflight_evidence(manifest_path, expected_hash, approved, cfg=cfg, needs_positive=True,
                                      require_benign=require_benign)


def forbid_auto_chain(caller: str) -> None:
    """The preflight must never launch the primary run itself."""
    raise GateError(
        f"{caller} attempted to launch the primary experiment. That is forbidden: "
        "the preflight reports and stops. A human reads the manifest and runs "
        "scripts/run_primary.py with the hash and the approval flag."
    )
