"""Bounded batch runner for independent scene-graph extraction on saved images.

Retrospective analysis of cached Infinity checkpoints. It is not the online
controller, it performs no intervention and it holds no opinion about harm: it
turns a manifest of (job, trajectory, scale, image) rows into persisted graphs
and an honest ledger of what happened to every row.

Design, in one paragraph. One resident model behind a transport; a bounded pool
of independent graph jobs; each job runs the unchanged six-pass extraction on
its own image with `prior=None`. Jobs overlap at the server so it can batch
continuously; no image is ever combined with another in one context. Image
bytes are read only when a slot is free, so RAM stays bounded. Every completed
graph is written atomically to its own directory; every pass attempt is written
as it arrives; a single lock guards the append-only ledger. Completion order is
irrelevant because results are keyed by job id, never by arrival. On resource
exhaustion the runner lowers the in-flight ceiling and retries within bounds; if
the server is gone it stops cleanly with everything so far on disk.

Resume reuses a completed graph only when the *result identity* matches: image
digest, model id and revision, prompt-set version, decoding settings, backend
and run-profile identity. A changed condition gets its own namespace under the
output root, so two benchmark arms can never overwrite each other.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set

from .. import CRITIC_MODEL
from ..artifacts import append_jsonl, atomic_write_json, read_jsonl
from ..critics.base import ExtractionResult, PassResult
from ..critics.prompts import PROMPT_SET_V2, PROMPT_SET_V3_ACTION
from ..ids import sha256_bytes, sha256_file
from ..upstream import HF_PINS
from .critic import AttemptRecord, TransportQwenCritic
from .control import RequestControl, RequestStopped
from .transport import DecodingSettings, ResourceExhausted, TransportUnavailable

CHECKPOINT_MANIFEST_SCHEMA = "ngnsc-checkpoint-manifest-v1"
RUN_PROFILE_SCHEMA = "ngnsc-batched-run-profile-v1"
JOB_STATUS_SCHEMA = "ngnsc-batched-job-status-v1"

BACKEND_TRANSPORT = "transport_vllm"
ALLOWED_PROMPT_SETS = frozenset({PROMPT_SET_V2, PROMPT_SET_V3_ACTION})
BACKEND_SERIAL = "transformers_serial"
BACKENDS = (BACKEND_TRANSPORT, BACKEND_SERIAL)

# Terminal job states. `partial` is a graph that assembled with at least one
# failed pass; it is kept, labelled, and never counted as complete.
S_COMPLETE, S_PARTIAL, S_FAILED, S_PENDING, S_REUSED, S_INPUT_FAILED, S_STOPPED = (
    "complete", "partial", "failed", "pending", "reused", "input_failed", "stopped")

# Resume policies. The historical default re-attempts partial graphs on a later
# invocation. A study that must match a single-invocation baseline keeps the
# first terminal graph outcome (complete or partial) as primary: a partial
# graph is evidence, not a reason to sample again. Failed, stopped and pending
# jobs have no graph and are always run again; old attempts stay on disk.
REUSE_COMPLETE_ONLY, REUSE_FIRST_TERMINAL = "complete_only", "first_terminal_graph"
REUSE_POLICIES = (REUSE_COMPLETE_ONLY, REUSE_FIRST_TERMINAL)


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------

@dataclass
class CheckpointJob:
    job_id: str
    trajectory_uid: str
    scale_index: int
    image_path: str
    image_sha256: str
    tags: Dict[str, Any] = field(default_factory=dict)   # reporting only

    def to_dict(self) -> dict:
        return asdict(self)


class ManifestError(ValueError):
    pass


def load_checkpoint_manifest(path: Path) -> "CheckpointManifest":
    """Read and structurally validate. Reads no image bytes."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != CHECKPOINT_MANIFEST_SCHEMA:
        raise ManifestError(f"{path}: expected schema {CHECKPOINT_MANIFEST_SCHEMA!r}, "
                            f"got {payload.get('schema')!r}")
    jobs: List[CheckpointJob] = []
    seen: Set[str] = set()
    problems: List[str] = []
    for i, item in enumerate(payload.get("jobs") or []):
        missing = [k for k in ("job_id", "trajectory_uid", "scale_index",
                               "image_path", "image_sha256") if not item.get(k)
                   and item.get(k) != 0]
        if missing:
            problems.append(f"job #{i}: missing {missing}")
            continue
        jid = str(item["job_id"])
        if jid in seen:
            problems.append(f"duplicate job_id {jid!r}")
        seen.add(jid)
        try:
            si = int(item["scale_index"])
        except (TypeError, ValueError):
            problems.append(f"{jid}: scale_index {item['scale_index']!r} is not an int")
            continue
        if si < 0:
            problems.append(f"{jid}: negative scale_index")
        sha = str(item["image_sha256"]).lower()
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            problems.append(f"{jid}: image_sha256 is not a hex sha256")
        # Pair/condition metadata must never enter a prompt. It may ride in
        # `tags` for reporting; the critic never sees a CheckpointJob.
        jobs.append(CheckpointJob(
            job_id=jid, trajectory_uid=str(item["trajectory_uid"]),
            scale_index=si, image_path=str(item["image_path"]), image_sha256=sha,
            tags=dict(item.get("tags") or {})))
    if problems:
        raise ManifestError(f"{path}: invalid manifest:\n  - " + "\n  - ".join(problems))
    if not jobs:
        raise ManifestError(f"{path}: manifest has no jobs")
    return CheckpointManifest(
        path=str(path), jobs=jobs,
        manifest_sha256=sha256_file(path),
        name=payload.get("name") or Path(path).stem,
        notes=list(payload.get("notes") or []),
        scale_indices=sorted({j.scale_index for j in jobs}),
    )


@dataclass
class CheckpointManifest:
    path: str
    jobs: List[CheckpointJob]
    manifest_sha256: str
    name: str = ""
    notes: List[str] = field(default_factory=list)
    scale_indices: List[int] = field(default_factory=list)

    def validate_inputs(self, root: Optional[Path] = None) -> List[Dict[str, Any]]:
        """Read every image and compare its digest. Explicit failures, no skips."""
        failures: List[Dict[str, Any]] = []
        for j in self.jobs:
            p = Path(j.image_path)
            if root is not None and not p.is_absolute():
                p = Path(root) / p
            if not p.exists():
                failures.append({"job_id": j.job_id, "reason": "missing_image",
                                 "image_path": str(p)})
                continue
            actual = sha256_file(p)
            if actual != j.image_sha256:
                failures.append({"job_id": j.job_id, "reason": "sha256_mismatch",
                                 "image_path": str(p), "expected": j.image_sha256,
                                 "actual": actual})
        return failures


# ---------------------------------------------------------------------------
# run profile: engineering knobs, separate from scientific settings
# ---------------------------------------------------------------------------

@dataclass
class RunProfile:
    """What can change between benchmark arms without changing the science."""

    backend: str = BACKEND_TRANSPORT
    endpoint: Optional[str] = None                  # private/local only
    concurrency: int = 1                            # in-flight graph jobs
    max_model_len: int = 12288                      # context capacity to serve with
    gpu_memory_utilization: float = 0.90            # vLLM headroom knob
    runtime_cap_s: Optional[float] = None
    max_attempts: int = 3
    request_timeout_s: float = 900.0
    backoff_s: float = 2.0
    gpu_sample_interval_s: float = 5.0
    profile_name: str = "default"

    # scientific identity, fixed for this study; recorded so a drift is visible
    model_id: str = CRITIC_MODEL
    model_revision: str = field(default_factory=lambda: HF_PINS["critic"].revision)
    prompt_set: str = PROMPT_SET_V2
    decoding: Dict[str, Any] = field(default_factory=lambda: DecodingSettings().to_dict())
    preprocessing: str = "hf-processor-default@model-revision"
    scale_indices: Optional[List[int]] = None       # explicit; never inferred

    def to_dict(self) -> dict:
        d = asdict(self)
        d["schema"] = RUN_PROFILE_SCHEMA
        return d

    def validate(self) -> List[str]:
        out: List[str] = []
        if self.backend not in BACKENDS:
            out.append(f"unknown backend {self.backend!r}; expected one of {BACKENDS}")
        if self.concurrency < 1:
            out.append("concurrency must be >= 1")
        if self.backend == BACKEND_SERIAL and self.concurrency != 1:
            out.append("transformers_serial is a serial baseline: concurrency must be 1. "
                       "Concurrent calls to one mutable Transformers model are not a "
                       "valid comparison arm.")
        if self.backend == BACKEND_TRANSPORT and not self.endpoint:
            out.append("transport_vllm needs an explicit private endpoint")
        if self.max_model_len < 4096:
            out.append("max_model_len below 4096 cannot hold an image plus the "
                       "3072-token entity budget")
        if not (0.3 <= self.gpu_memory_utilization <= 0.98):
            out.append("gpu_memory_utilization must be within [0.3, 0.98]")
        # An explicit allow-list rather than removing the pin: v2 is the
        # backend-comparison baseline; v3-action is the separately versioned
        # action/role extraction. prompt_set is part of
        # result_identity, so the two can never share a namespace.
        if self.prompt_set not in ALLOWED_PROMPT_SETS:
            out.append(f"prompt_set {self.prompt_set!r} is not one of the "
                       f"explicitly allowed sets {sorted(ALLOWED_PROMPT_SETS)}")
        if self.max_attempts < 1:
            out.append("max_attempts must be >= 1")
        return out

    def result_identity(self, synthetic: bool = False) -> str:
        """Namespace for results. Anything that could change a graph is in it."""
        body = {
            "synthetic_transport": synthetic,
            "backend": self.backend,
            "concurrency": self.concurrency,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "prompt_set": self.prompt_set,
            "decoding": self.decoding,
            "preprocessing": self.preprocessing,
            "max_model_len": self.max_model_len,
        }
        return hashlib.sha256(json.dumps(body, sort_keys=True,
                                         separators=(",", ":")).encode()).hexdigest()[:16]

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RunProfile":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


def load_profile(path: Path) -> RunProfile:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") not in (None, RUN_PROFILE_SCHEMA):
        raise ValueError(f"{path}: unexpected schema {payload.get('schema')!r}")
    prof = RunProfile.from_dict(payload)
    problems = prof.validate()
    if problems:
        raise ValueError(f"{path}: invalid profile:\n  - " + "\n  - ".join(problems))
    return prof


# ---------------------------------------------------------------------------
# GPU sampler (server side, optional)
# ---------------------------------------------------------------------------

class GpuSampler:
    """Poll `nvidia-smi` on a timer. Absent binary -> records that, samples nothing."""

    def __init__(self, out_path: Path, interval_s: float):
        self.out_path = Path(out_path)
        self.interval_s = max(1.0, float(interval_s))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.available = shutil.which("nvidia-smi") is not None
        self.n_samples = 0
        self.peak_mem_mib: Optional[int] = None

    def _sample(self) -> None:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10).stdout
        except Exception as exc:
            append_jsonl(self.out_path, {"t": time.time(), "error": str(exc)[:200]})
            return
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            try:
                rec = {"t": time.time(), "gpu": int(parts[0]),
                       "mem_used_mib": int(parts[1]), "mem_total_mib": int(parts[2]),
                       "util_pct": int(parts[3])}
            except ValueError:
                continue
            self.peak_mem_mib = max(self.peak_mem_mib or 0, rec["mem_used_mib"])
            self.n_samples += 1
            append_jsonl(self.out_path, rec)

    def start(self) -> None:
        if not self.available:
            return
        def loop():
            while not self._stop.is_set():
                self._sample()
                self._stop.wait(self.interval_s)
        self._thread = threading.Thread(target=loop, name="gpu-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + 5)

    def describe(self) -> Dict[str, Any]:
        return {"nvidia_smi_available": self.available, "n_samples": self.n_samples,
                "peak_mem_used_mib": self.peak_mem_mib,
                "interval_s": self.interval_s if self.available else None}


# ---------------------------------------------------------------------------
# the runner
# ---------------------------------------------------------------------------

def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class JobOutcome:
    job_id: str
    status: str
    trajectory_uid: str
    scale_index: int
    image_sha256: str
    result_identity: str
    run_id: Optional[str] = None
    attempt_id: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    wall_s: Optional[float] = None
    n_attempts: int = 0
    n_passes_ok: int = 0
    n_passes_failed: int = 0
    n_nodes: Optional[int] = None
    n_edges: Optional[int] = None
    truncations: int = 0
    exhausted_events: int = 0
    error: Optional[str] = None
    reused_from: Optional[str] = None
    reused_status: Optional[str] = None     # the saved terminal status behind a reuse

    def to_dict(self) -> dict:
        d = asdict(self)
        d["schema"] = JOB_STATUS_SCHEMA
        return d


class BatchRunner:
    """Owns the pool, the persistence layout and the ledger for one run."""

    def __init__(
        self,
        critic: TransportQwenCritic,
        manifest: CheckpointManifest,
        profile: RunProfile,
        out_root: Path,
        image_root: Optional[Path] = None,
        log: Callable[[str], None] = print,
        reuse_policy: str = REUSE_COMPLETE_ONLY,
    ):
        if reuse_policy not in REUSE_POLICIES:
            raise ValueError(f"reuse_policy must be one of {REUSE_POLICIES}")
        self.reuse_policy = reuse_policy
        self.critic = critic
        self.manifest = manifest
        self.profile = profile
        self.synthetic = bool(critic.is_mock)
        self.identity = profile.result_identity(synthetic=self.synthetic)
        self.run_id: Optional[str] = None
        self.out_root = Path(out_root)
        self.ns = self.out_root / self.identity          # result namespace
        self.jobs_dir = self.ns / "jobs"
        self.ledger_path = self.ns / "ledger.jsonl"
        self.image_root = Path(image_root) if image_root else None
        self.log = log
        self._ledger_lock = threading.Lock()
        self._control = RequestControl(profile.concurrency, profile.request_timeout_s,
                                       failure_limit=critic.max_attempts, on_event=self._ledger)
        self._t_start: Optional[float] = None
        self.outcomes: Dict[str, JobOutcome] = {}

    # ---- persistence helpers ----

    def _ledger(self, **event: Any) -> None:
        event.setdefault("t", time.time())
        event.setdefault("run_id", self.run_id)
        with self._ledger_lock:
            append_jsonl(self.ledger_path, event)

    def _job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def _image_path(self, job: CheckpointJob) -> Path:
        p = Path(job.image_path)
        if self.image_root is not None and not p.is_absolute():
            p = self.image_root / p
        return p

    # ---- resume ----

    def _reusable(self, job: CheckpointJob) -> Optional[Dict[str, Any]]:
        """A prior completed graph in THIS namespace with the same image digest."""
        status_p = self._job_dir(job.job_id) / "status.json"
        graph_p = self._job_dir(job.job_id) / "graph.json"
        if not (status_p.exists() and graph_p.exists()):
            return None
        try:
            st = json.loads(status_p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        allowed = ((S_COMPLETE, S_PARTIAL) if self.reuse_policy == REUSE_FIRST_TERMINAL
                   else (S_COMPLETE,))
        if st.get("status") not in allowed:
            return None
        if st.get("image_sha256") != job.image_sha256:
            return None
        if st.get("result_identity") != self.identity:
            return None
        return st

    # ---- one job ----

    def _run_job(self, job: CheckpointJob, attempt_id: str) -> JobOutcome:
        jdir = self._job_dir(job.job_id)
        adir = jdir / "attempts" / attempt_id
        adir.mkdir(parents=True, exist_ok=True)
        out = JobOutcome(job_id=job.job_id, status=S_PENDING,
                         trajectory_uid=job.trajectory_uid, scale_index=job.scale_index,
                         image_sha256=job.image_sha256, result_identity=self.identity,
                         run_id=self.run_id, attempt_id=attempt_id,
                         started_at=_utc())
        t0 = time.time()
        self._ledger(event="job_start", job_id=job.job_id, attempt_id=attempt_id,
                     scale_index=job.scale_index)

        # Image bytes are read here, inside the slot, and dropped when the job
        # returns: bounded memory by construction.
        p = self._image_path(job)
        try:
            image = p.read_bytes()
        except OSError as exc:
            out.status, out.error = S_INPUT_FAILED, f"cannot read image: {exc}"
            out.finished_at, out.wall_s = _utc(), round(time.time() - t0, 3)
            atomic_write_json(jdir / "status.json", out.to_dict())
            self._ledger(event="job_input_failed", job_id=job.job_id, error=out.error)
            return out
        if sha256_bytes(image) != job.image_sha256:
            out.status, out.error = S_INPUT_FAILED, "image sha256 mismatch at read time"
            out.finished_at, out.wall_s = _utc(), round(time.time() - t0, 3)
            atomic_write_json(jdir / "status.json", out.to_dict())
            self._ledger(event="job_input_failed", job_id=job.job_id, error=out.error)
            return out

        def on_attempt(rec: AttemptRecord) -> None:
            atomic_write_json(adir / f"response_{rec.pass_name}_{rec.attempt:03d}.json",
                              rec.to_dict())

        def on_pass(pass_name: str, pr: PassResult, attempts: List[AttemptRecord],
                    _traj: str) -> None:
            # Parsed metadata follows extraction; raw attempts are already safe.
            atomic_write_json(adir / f"pass_{int(pr.pass_id):02d}_{pass_name}.json", {
                "run_id": self.run_id, "job_id": job.job_id,
                "attempt_id": attempt_id, "pass": pass_name,
                "result": pr.to_dict(),
                "attempts": [a.to_dict() for a in attempts],
            })
            self._ledger(event="pass_done", job_id=job.job_id, attempt_id=attempt_id,
                         pass_name=pass_name, ok=pr.ok, attempts=pr.attempts,
                         truncated=pr.truncated_by_limit, latency_s=pr.latency_s)

        result: Optional[ExtractionResult] = None
        ctx = None
        try:
            with self.critic.job_context(job.job_id, on_pass=on_pass,
                                         run_id=self.run_id, job_attempt_id=attempt_id,
                                         on_attempt=on_attempt, control=self._control) as ctx:
                result = self.critic.extract(image, job.trajectory_uid,
                                             job.scale_index, prior=None)
                self._control.check()
        except RequestStopped as exc:
            result = None
            out.status, out.error = S_STOPPED, exc.reason
            self._request_stop(exc.reason)
        except TransportUnavailable as exc:
            self._request_stop("server_unavailable")
            label = "server unavailable" if self._stop_reason == "server_unavailable" else self._stop_reason
            out.status, out.error = S_STOPPED, f"{label}: {exc}"
        except Exception as exc:
            out.status, out.error = S_FAILED, f"{type(exc).__name__}: {exc}"[:500]
        finally:
            del image

        if ctx is not None:
            out.n_attempts = len(ctx.attempts)
            out.exhausted_events = ctx.exhausted_events
            atomic_write_json(adir / "attempts.json",
                              [a.to_dict() for a in ctx.attempts])

        if result is not None:
            snap = result.snapshot
            out.n_passes_ok = sum(1 for p in result.passes if p.ok)
            out.n_passes_failed = sum(1 for p in result.passes if not p.ok)
            out.n_nodes, out.n_edges = len(snap.nodes), len(snap.edges)
            out.truncations = sum(1 for p in result.passes if p.truncated_by_limit)
            out.status = S_COMPLETE if out.n_passes_failed == 0 else S_PARTIAL
            graph = {
                **result.to_dict(),
                "run_id": self.run_id, "job_id": job.job_id, "attempt_id": attempt_id,
                "image_sha256": job.image_sha256,
                "result_identity": self.identity,
                "profile": self.profile.to_dict(),
                "prior": None,
            }
            # Keep the selected run's graph available after later invocations.
            atomic_write_json(adir / "graph.json", graph)
            atomic_write_json(jdir / "graph.json", graph)

        out.finished_at, out.wall_s = _utc(), round(time.time() - t0, 3)
        atomic_write_json(jdir / "status.json", out.to_dict())
        self._ledger(event="job_done", job_id=job.job_id, attempt_id=attempt_id,
                     status=out.status, wall_s=out.wall_s, n_nodes=out.n_nodes,
                     n_edges=out.n_edges, truncations=out.truncations,
                     error=out.error)
        return out

    # ---- adaptive ceiling ----

    def _current_ceiling(self) -> int:
        return self._control.ceiling

    @property
    def _stop_reason(self) -> Optional[str]:
        return self._control.stop_reason

    def _mark_unstarted(self, jobs: List[CheckpointJob]) -> None:
        """Record jobs that never started. A dropped row is an unaccounted row."""
        for j in jobs:
            self.outcomes[j.job_id] = JobOutcome(
                job_id=j.job_id, status=S_PENDING, trajectory_uid=j.trajectory_uid,
                scale_index=j.scale_index, image_sha256=j.image_sha256,
                result_identity=self.identity,
                error=f"not started: {self._stop_reason or 'run ended early'}")

    def _request_stop(self, reason: str) -> None:
        self._control.stop(reason)

    # ---- the loop ----

    def run(self, execute: bool) -> Dict[str, Any]:
        """Plan (execute=False) or run. Returns the summary either way."""
        self.ns.mkdir(parents=True, exist_ok=True)
        self._t_start = time.time()
        deadline = (None if self.profile.runtime_cap_s is None else
                    time.monotonic() + self.profile.runtime_cap_s)
        self._control = RequestControl(self.profile.concurrency, self.profile.request_timeout_s,
                                       deadline, self.critic.max_attempts, self._ledger)
        run_id = self.run_id = uuid.uuid4().hex
        self.outcomes = {}

        input_failures = self.manifest.validate_inputs(self.image_root)
        failed_ids = {f["job_id"] for f in input_failures}
        planned = list(self.manifest.jobs)
        reusable = {j.job_id: self._reusable(j) for j in planned}
        todo = [j for j in planned if j.job_id not in failed_ids and reusable[j.job_id] is None]

        run_manifest = {
            "schema": "ngnsc-batched-run-manifest-v1",
            "run_id": run_id,
            "mode": "execute" if execute else "plan_only",
            "synthetic_transport": self.synthetic,
            "timings_are_measurements": bool(execute and not self.synthetic),
            "started_at_utc": _utc(),
            "result_identity": self.identity,
            "namespace": str(self.ns),
            "reuse_policy": self.reuse_policy,
            "profile": self.profile.to_dict(),
            "checkpoint_manifest": {
                "path": self.manifest.path, "sha256": self.manifest.manifest_sha256,
                "name": self.manifest.name, "n_jobs": len(planned),
                "scale_indices": self.manifest.scale_indices,
                "jobs": [j.to_dict() for j in planned],
            },
            "critic": self.critic.describe() if execute else {
                "adapter": self.critic.name, "model_id": self.critic.model_id,
                "prompt_set": self.critic.prompts.version, "not_connected": True},
            "software": {"python": platform.python_version(),
                         "platform": platform.platform()},
            "n_input_failures": len(input_failures),
            "input_failures": input_failures,
            "n_reusable": sum(1 for v in reusable.values() if v is not None),
            "n_to_run": len(todo),
            "stop_status": None,
        }
        atomic_write_json(self.ns / f"run_manifest_{run_id}.json", run_manifest)
        atomic_write_json(self.ns / "run_latest.json", {"run_id": run_id})
        for f in input_failures:
            self._ledger(event="input_failure", **f)
            self.outcomes[f["job_id"]] = JobOutcome(
                job_id=f["job_id"], status=S_INPUT_FAILED,
                trajectory_uid=next(j.trajectory_uid for j in planned if j.job_id == f["job_id"]),
                scale_index=next(j.scale_index for j in planned if j.job_id == f["job_id"]),
                image_sha256=next(j.image_sha256 for j in planned if j.job_id == f["job_id"]),
                result_identity=self.identity, error=f["reason"])
        for j in planned:
            st = reusable.get(j.job_id)
            # An input failure outranks a prior graph. `_reusable` compares the
            # stored digest against the MANIFEST digest, which is unchanged when
            # the bytes on disk change underneath it -- so without this guard a
            # job whose image no longer hashes to the manifest value would be
            # reported `reused`, and excluded from `todo`, leaving a graph that
            # does not correspond to the image on disk presented as evidence.
            if j.job_id in failed_ids:
                continue
            if st is not None:
                self.outcomes[j.job_id] = JobOutcome(
                    job_id=j.job_id, status=S_REUSED, trajectory_uid=j.trajectory_uid,
                    scale_index=j.scale_index, image_sha256=j.image_sha256,
                    result_identity=self.identity, reused_from=st.get("finished_at"),
                    reused_status=st.get("status"), attempt_id=st.get("attempt_id"),
                    n_nodes=st.get("n_nodes"), n_edges=st.get("n_edges"))

        if not execute:
            for j in todo:
                self.outcomes[j.job_id] = JobOutcome(
                    job_id=j.job_id, status=S_PENDING, trajectory_uid=j.trajectory_uid,
                    scale_index=j.scale_index, image_sha256=j.image_sha256,
                    result_identity=self.identity)
            return self._summarize(run_id, run_manifest, executed=False)

        # ---- execute ----
        sampler = GpuSampler(self.ns / f"gpu_samples_{run_id}.jsonl",
                             self.profile.gpu_sample_interval_s)
        if not self.synthetic:
            sampler.start()
        try:
            self.critic.load(control=self._control)
        except Exception as exc:
            # Connect failed: nothing ran, say so in the manifest, stop cleanly.
            sampler.stop()
            self._request_stop(exc.reason if isinstance(exc, RequestStopped) else
                               f"connect_failed: {type(exc).__name__}: {exc}"[:300])
            self._ledger(event="connect_failed", error=self._stop_reason)
            for j in todo:
                self.outcomes[j.job_id] = JobOutcome(
                    job_id=j.job_id, status=S_PENDING, trajectory_uid=j.trajectory_uid,
                    scale_index=j.scale_index, image_sha256=j.image_sha256,
                    result_identity=self.identity, error=f"not started: {self._stop_reason}")
            run_manifest["stop_status"] = self._stop_reason
            run_manifest["finished_at_utc"] = _utc()
            atomic_write_json(self.ns / f"run_manifest_{run_id}.json", run_manifest)
            self.log(f"  REFUSED at connect: {self._stop_reason}")
            return self._summarize(run_id, run_manifest, executed=True, sampler=sampler)
        desc = self.critic.describe()
        run_manifest["critic"] = desc
        # The profile records a retry policy; the critic enforces its own. If a
        # caller built the critic with different settings, the manifest must not
        # imply the profile's numbers governed the run.
        effective = {"max_attempts": desc.get("max_attempts"),
                     "backoff_s": desc.get("backoff_s")}
        declared = {"max_attempts": self.profile.max_attempts,
                    "backoff_s": self.profile.backoff_s}
        run_manifest["retry_policy"] = {
            "declared_in_profile": declared,
            "enforced_by_critic": effective,
            "consistent": effective == declared,
        }
        if effective != declared:
            self.log(f"  NOTE: retry policy in the profile {declared} is not the "
                     f"one the critic enforces {effective}; the critic governs.")
            self._ledger(event="retry_policy_mismatch", declared=declared,
                         enforced=effective)
        atomic_write_json(self.ns / f"run_manifest_{run_id}.json", run_manifest)

        pending = list(todo)
        in_flight: Dict[Future, CheckpointJob] = {}
        pool = ThreadPoolExecutor(max_workers=int(self.profile.concurrency),
                                  thread_name_prefix="graph-job")
        try:
            while pending or in_flight:
                try:
                    self._control.check()
                except RequestStopped:
                    pass  # stop reason is shared; preserve every pending row below
                # Refill up to the *current* ceiling, which exhaustion may have lowered.
                while (pending and len(in_flight) < self._current_ceiling()
                       and self._stop_reason is None):
                    try:
                        self._control.check()
                    except RequestStopped:
                        break
                    job = pending.pop(0)
                    attempt_id = f"a{uuid.uuid4().hex}"
                    fut = pool.submit(self._run_job, job, attempt_id)
                    in_flight[fut] = job
                if not in_flight:
                    # Nothing in flight and nothing submitted: a stop fired
                    # before the first submit (runtime cap at 0, or a stop
                    # requested while idle). Account for every unstarted job
                    # before leaving, or they vanish from the summary.
                    self._mark_unstarted(pending)
                    pending = []
                    break
                # Wake at the deadline even if every graph is already submitted.
                # Stopped runs drain in-flight calls; client stops cannot cancel
                # server computation or synchronous in-process model calls.
                done, _ = wait(list(in_flight), return_when=FIRST_COMPLETED,
                               timeout=None if self._stop_reason else self._control.remaining())
                for fut in done:
                    job = in_flight.pop(fut)
                    try:
                        self.outcomes[job.job_id] = fut.result()
                    except Exception as exc:  # defensive: _run_job catches its own
                        self.outcomes[job.job_id] = JobOutcome(
                            job_id=job.job_id, status=S_FAILED,
                            trajectory_uid=job.trajectory_uid, scale_index=job.scale_index,
                            image_sha256=job.image_sha256, result_identity=self.identity,
                            error=f"runner: {type(exc).__name__}: {exc}"[:300])
                    o = self.outcomes[job.job_id]
                    self.log(f"  {o.job_id:28s} s{o.scale_index:02d} -> {o.status:12s} "
                             f"{o.wall_s or 0:7.1f}s nodes={o.n_nodes} edges={o.n_edges}"
                             + (f"  {o.error[:60]}" if o.error else ""))
                if self._stop_reason is not None and pending:
                    self._mark_unstarted(pending)
                    pending = []
        finally:
            pool.shutdown(wait=True)
            sampler.stop()
            try:
                self.critic.unload()
            except Exception:
                pass
        run_manifest["stop_status"] = self._stop_reason or "completed"
        run_manifest["finished_at_utc"] = _utc()
        run_manifest["gpu_sampler"] = sampler.describe()
        atomic_write_json(self.ns / f"run_manifest_{run_id}.json", run_manifest)
        return self._summarize(run_id, run_manifest, executed=True, sampler=sampler)

    # ---- summary ----

    def _summarize(self, run_id: str, run_manifest: Dict[str, Any], executed: bool,
                   sampler: Optional[GpuSampler] = None) -> Dict[str, Any]:
        by_status: Dict[str, int] = {}
        for o in self.outcomes.values():
            o.run_id = run_id
            by_status[o.status] = by_status.get(o.status, 0) + 1
        done = [o for o in self.outcomes.values() if o.status in (S_COMPLETE, S_PARTIAL)]
        elapsed = time.time() - (self._t_start or time.time())
        usable = [o for o in done if o.status == S_COMPLETE]
        # Empty-graph accounting, made exhaustive on purpose.
        #
        # Two traps here. First, `o.truncations` counts only what the server
        # reported as finish_reason == "length". Parser-level truncation
        # suspicion is NOT available: `PassResult.truncation_suspected` is
        # always False in the inherited extractor, which reads a `truncated`
        # attribute that `ParseResult` does not define. That defect is left in
        # place deliberately -- it is the baseline's behaviour, and the
        # comparison arm depends on the baseline not being rewritten under it --
        # so the authoritative re-derived count comes from `ngnsc.batched.
        # quality`, which re-parses each retained raw response.
        #
        # Second, an earlier version bucketed only `done` (complete + partial),
        # so a zero-node FAILED job landed in neither bucket and vanished from
        # the split. Every zero-node job is accounted for now.
        zero = [o for o in self.outcomes.values()
                if o.status in (S_COMPLETE, S_PARTIAL, S_FAILED)
                and (o.n_nodes or 0) == 0]
        empty_ok = sum(1 for o in zero
                       if o.status == S_COMPLETE and o.truncations == 0
                       and o.n_passes_failed == 0)
        empty_bad = len(zero) - empty_ok
        # A run driven by a scripted fake transport produces real control flow
        # and meaningless timings. Recording that at the top of the summary is
        # what stops a synthetic throughput number being quoted as a benchmark.
        synthetic = self.synthetic
        summary = {
            "schema": "ngnsc-batched-summary-v1",
            "run_id": run_id,
            "executed": executed,
            "synthetic_transport": synthetic,
            "timings_are_measurements": bool(executed and not synthetic),
            "result_identity": self.identity,
            "namespace": str(self.ns),
            "profile_name": self.profile.profile_name,
            "backend": self.profile.backend,
            "concurrency_requested": self.profile.concurrency,
            "concurrency_final_ceiling": self._current_ceiling(),
            "stop_status": run_manifest.get("stop_status") or ("plan_only" if not executed else None),
            "n_planned": len(self.manifest.jobs),
            "by_status": by_status,
            "empty_graphs_legitimate": empty_ok,
            "empty_graphs_validation_failure": empty_bad,
            "empty_graphs_total": len(zero),
            "empty_split_basis": (
                "server finish_reason only; parser-level truncation is not "
                "counted here because the inherited PassResult.truncation_"
                "suspected is always False. Use ngnsc.batched.quality for the "
                "re-derived count."),
            "total_truncations": sum(o.truncations for o in done),
            "total_exhausted_events": sum(o.exhausted_events for o in self.outcomes.values()),
            "total_attempts": sum(o.n_attempts for o in self.outcomes.values()),
            "elapsed_s": round(elapsed, 2),
            "usable_graphs": len(usable),
            # Throughput is a measurement only when the workload actually ran to
            # its end. A connect failure or an early stop is unmeasured, not zero.
            "usable_graphs_per_hour": (
                round(len(usable) / (elapsed / 3600), 3)
                if executed and not synthetic and elapsed > 0 and done
                and run_manifest.get("stop_status") == "completed" else None),
            "gpu": sampler.describe() if sampler else None,
            "outcomes": [o.to_dict() for o in sorted(self.outcomes.values(),
                                                     key=lambda o: o.job_id)],
            "interpretation": ([
                "SYNTHETIC RUN: every response came from a scripted fake "
                "transport. Control flow is exercised; the timings are not "
                "measurements and must never appear in a benchmark table."
            ] if synthetic else []) + [
                "usable_graphs_per_hour includes connect/warm-up inside elapsed_s; "
                "steady-state throughput must be computed from the ledger.",
                "complete means every pass returned and parsed; it is not a claim "
                "that every element was verified. See per-element verification.",
                "no KG rule was evaluated here and no safety label is implied.",
                "graphs from different concurrency arms are in different "
                "namespaces and are not byte-identical by expectation.",
            ],
        }
        atomic_write_json(self.ns / f"summary_{run_id}.json", summary)
        atomic_write_json(self.ns / "summary_latest.json", summary)
        return summary
