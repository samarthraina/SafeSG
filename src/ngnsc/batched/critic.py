"""`Qwen35Critic` with the model call routed through a transport.

The six-pass orchestration in `Qwen35Critic.extract` — pass order, the
empty-entity skip, the legibility condition on cross-modal linking,
verification without justifications, canonicalization, per-pass token budgets,
parsers and the truncated-and-empty failure rule — is reused unchanged. Only
what happens *inside one model call* differs: the request goes to a transport
instead of a locally loaded Transformers model.

Concurrency changes what is safe to keep on `self`. The parent's `_generate`
writes to a shared `self.telemetry` dict and `extract` calls a global CUDA peak
reset; neither is meaningful when several graph jobs run at once against a
remote server. This subclass keeps every per-job fact in a thread-local
`JobContext` that the runner opens around each `extract()` call, and reports
nothing about client-process VRAM at all — GPU figures belong to the server and
are sampled by the runner across the whole workload.

`prior` is refused, not merely ignored. Independent checkpoint extraction is a
scientific requirement of the paired-trajectory study (§2 of the brief): the
model sees only its own image and the versioned instructions.
"""

from __future__ import annotations

import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from .. import CRITIC_MODEL
from ..critics.base import CriticError, ExtractionPass, ExtractionResult, PassResult
from ..critics.prompts import PROMPT_SET_V2
from ..critics.qwen35_27b import MAX_ATTEMPTS, MAX_NEW_TOKENS, Qwen35Critic, strip_thinking
from ..graph.schema import GraphSnapshot
from .control import RequestControl, RequestStopped
from .transport import (
    ModelMismatch, ResourceExhausted, ServerError, Transport, TransportRequest,
    TransportUnavailable,
)


class NotAuthorized(CriticError):
    """Execution was not explicitly authorized; no request is sent."""


class PriorNotAllowed(CriticError):
    """Independent checkpoint extraction forbids a prior graph."""


class AttemptPersistenceError(CriticError):
    """Do not advance or retry when a completed attempt could not be saved."""


@dataclass
class AttemptRecord:
    """One model call, successful or not. Every attempt is kept."""

    request_id: str
    pass_name: str
    attempt: int
    started_at: float
    run_id: str = ""
    job_id: str = ""
    job_attempt_id: str = ""
    latency_s: Optional[float] = None
    ok: bool = False
    error: Optional[str] = None
    error_kind: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    truncated_by_limit: Optional[bool] = None
    raw_response: Optional[str] = None
    prompt_sha256: Optional[str] = None
    timeout_s: Optional[float] = None

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        return d


@dataclass
class JobContext:
    """Per-job, per-thread state. Never shared between jobs."""

    job_id: str
    run_id: str = ""
    job_attempt_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    current_pass: Optional[ExtractionPass] = None
    attempt_counter: Dict[str, int] = field(default_factory=dict)
    attempts: List[AttemptRecord] = field(default_factory=list)
    on_pass: Optional[Callable[[str, PassResult, List[AttemptRecord], str], None]] = None
    on_attempt: Optional[Callable[[AttemptRecord], None]] = None
    exhausted_events: int = 0
    server_unavailable: bool = False
    control: RequestControl = field(default_factory=lambda: RequestControl(1))

    def next_attempt(self, pass_name: str) -> int:
        n = self.attempt_counter.get(pass_name, 0) + 1
        self.attempt_counter[pass_name] = n
        return n


class TransportQwenCritic(Qwen35Critic):
    """Same model, same passes, same prompts; calls go through a transport."""

    name = "qwen35_27b_transport"
    is_mock = False

    def __init__(
        self,
        transport: Transport,
        model_id: str = CRITIC_MODEL,
        prompt_set: str = PROMPT_SET_V2,
        revision: Optional[str] = None,
        keep_raw_chars: int = 20000,
        max_attempts: int = MAX_ATTEMPTS,
        backoff_s: float = 2.0,
        require_model_match: bool = True,
    ):
        super().__init__(model_id=model_id, prompt_set=prompt_set, device="remote",
                         dtype="bfloat16", revision=revision,
                         keep_raw_chars=keep_raw_chars)
        self.transport = transport
        self.max_attempts = int(max_attempts)
        self.backoff_s = float(backoff_s)
        self.require_model_match = require_model_match
        self.is_mock = bool(getattr(transport, "name", "") == "fake")
        self._local = threading.local()
        self._connected = False
        self._authorized = False
        self.served_models: List[str] = []
        self.health_report: Dict[str, Any] = {}

    # ---- authorization replaces the Transformers preflight gate ----

    def authorize(self, token: str) -> None:
        """The runner passes an explicit token after its own gate opened.

        The parent class gates on a preflight manifest that verified the
        *Transformers* path on a specific host. That manifest says nothing about
        a vLLM server, so it is not consulted here; instead nothing is sent until
        the runner has checked the endpoint, the served model and the operator's
        explicit approval flag, and then called this.
        """
        if token != "i-approve-batched-extraction":
            raise NotAuthorized("wrong authorization token")
        self._authorized = True

    def _require_verified(self, capability: str) -> None:  # noqa: D401
        if not self._authorized:
            raise NotAuthorized(
                f"{capability}: batched extraction was not authorized. The runner "
                "must open its gate and call authorize() first.")
        if capability in ("critic_generate",) and not self._connected:
            raise CriticError("transport not connected; call load() first")

    # ---- lifecycle: connect, do not load weights ----

    def load(self, control: Optional[RequestControl] = None) -> None:
        self._require_verified("critic_load")
        t0 = time.time()
        rep = (self.transport.health_with_timeout(control.request_timeout())
               if control else self.transport.health())
        if control:
            control.check()
        self.health_report = rep
        self.served_models = list(rep.get("served_models") or [])
        if self.require_model_match:
            want = self.model_id
            ok = any(want == m or want.split("/")[-1] in str(m)
                     for m in self.served_models)
            if not ok:
                raise ModelMismatch(
                    f"server serves {self.served_models}, not {want!r}. A different "
                    "model is a different experiment; refusing.")
        self._connected = True
        self.telemetry.update({
            "connect_s": round(time.time() - t0, 3),
            "served_models": self.served_models,
            "weights_loaded_in_this_process": False,
        })

    def unload(self) -> None:
        self.transport.close()
        self._connected = False
        self.telemetry["residual_vram_bytes"] = None

    def is_loaded(self) -> bool:
        return self._connected

    # ---- per-job context ----

    @contextmanager
    def job_context(
        self, job_id: str,
        on_pass: Optional[Callable[[str, PassResult, List[AttemptRecord], str], None]] = None,
        *, run_id: str = "", job_attempt_id: Optional[str] = None,
        on_attempt: Optional[Callable[[AttemptRecord], None]] = None,
        control: Optional[RequestControl] = None,
    ) -> Iterator[JobContext]:
        if getattr(self._local, "ctx", None) is not None:
            raise CriticError("nested job_context on one thread is not allowed")
        ctx = JobContext(job_id=job_id, on_pass=on_pass, run_id=run_id,
                         job_attempt_id=job_attempt_id or uuid.uuid4().hex,
                         on_attempt=on_attempt,
                         control=control or RequestControl(1, failure_limit=self.max_attempts))
        self._local.ctx = ctx
        try:
            yield ctx
        finally:
            self._local.ctx = None

    def _ctx(self) -> JobContext:
        ctx = getattr(self._local, "ctx", None)
        if ctx is None:
            raise CriticError(
                "extract() must run inside job_context(); a call without a job "
                "identity cannot be persisted or resumed")
        return ctx

    # ---- one model call ----

    def _generate(self, image_bytes: bytes, prompt: str,
                  max_new_tokens: int = 2048) -> Tuple[str, Dict[str, Any]]:
        self._require_verified("critic_generate")
        with self._ctx().control.slot() as serial:
            return self._generate_attempt(image_bytes, prompt, max_new_tokens, serial)

    def _generate_attempt(self, image_bytes: bytes, prompt: str,
                          max_new_tokens: int, serial: bool) -> Tuple[str, Dict[str, Any]]:
        ctx = self._ctx()
        pass_name = ctx.current_pass.name if ctx.current_pass else "UNKNOWN"
        attempt = ctx.next_attempt(pass_name)
        req = TransportRequest(
            request_id=f"{ctx.job_id}:{ctx.run_id}:{ctx.job_attempt_id}:{pass_name}:{attempt}",
            job_id=ctx.job_id, pass_name=pass_name, attempt=attempt,
            prompt=prompt, max_tokens=int(max_new_tokens),
            image_bytes=image_bytes,
            timeout_s=ctx.control.request_timeout(),
            deadline_monotonic=ctx.control.deadline,
        )
        import hashlib
        rec = AttemptRecord(
            request_id=req.request_id, pass_name=pass_name, attempt=attempt,
            run_id=ctx.run_id, job_id=ctx.job_id, job_attempt_id=ctx.job_attempt_id,
            started_at=time.time(),
            timeout_s=req.timeout_s,
            prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest())
        ctx.attempts.append(rec)
        try:
            ctx.control.check()
            resp = self.transport.complete(req)
            # Keep the complete transport response here. Parsed pass/graph
            # excerpts retain the historical keep_raw_chars setting.
            rec.raw_response = resp.text
            tel = resp.telemetry()
            rec.ok = True
            rec.latency_s = tel["latency_s"]
            rec.input_tokens = tel["input_tokens"]
            rec.output_tokens = tel["output_tokens"]
            rec.finish_reason = tel["finish_reason"]
            rec.truncated_by_limit = tel["truncated_by_limit"]
        except ResourceExhausted as exc:
            rec.error, rec.error_kind = str(exc), "resource_exhausted"
            rec.latency_s = round(time.time() - rec.started_at, 4)
            ctx.exhausted_events += 1
            ctx.control.failed("resource_exhausted", serial, self.backoff_s * attempt)
            raise
        except ServerError as exc:
            rec.error, rec.error_kind = str(exc), "server_error"
            rec.latency_s = round(time.time() - rec.started_at, 4)
            ctx.control.failed("server_error", serial, self.backoff_s * attempt)
            raise
        except RequestStopped as exc:
            rec.error, rec.error_kind = str(exc), exc.reason
            rec.latency_s = round(time.time() - rec.started_at, 4)
            ctx.control.stop(exc.reason)
            raise
        except TransportUnavailable as exc:
            rec.error, rec.error_kind = str(exc), "server_unavailable"
            rec.latency_s = round(time.time() - rec.started_at, 4)
            ctx.server_unavailable = True
            ctx.control.stop("server_unavailable")
            raise
        except BaseException as exc:
            rec.ok = False
            rec.error = f"{type(exc).__name__}: {exc}"
            rec.error_kind = "transport_error" if isinstance(exc, Exception) else "interrupted"
            rec.latency_s = round(time.time() - rec.started_at, 4)
            raise
        finally:
            # Synchronous and before parsing, the next pass, or retry backoff.
            if ctx.on_attempt is not None:
                try:
                    ctx.on_attempt(rec)
                except Exception as exc:
                    raise AttemptPersistenceError(f"could not save {req.request_id}: {exc}") from exc
        # Preserve even a late successful response, but never advance the graph
        # once the deadline or another job's terminal failure has stopped the run.
        ctx.control.check()
        ctx.control.succeeded(serial)
        return resp.text, {
            "latency_s": tel["latency_s"],
            "input_tokens": tel["input_tokens"],
            "output_tokens": tel["output_tokens"],
            "truncated_by_limit": bool(tel["truncated_by_limit"]),
            "max_new_tokens": int(max_new_tokens),
            "finish_reason": tel["finish_reason"],
            "request_id": req.request_id,
        }

    def _call_with_retry(
        self, image_bytes: bytes, prompt: str, pass_id: ExtractionPass,
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[str, PassResult]:
        """Bounded retries under shared admission, cooldown and deadline checks.

        Transport faults keep durable attempt records. Exhaustion/server errors
        reduce pressure before retry; exhausting their budget stops the run.
        Other pass failures retain the historical partial-graph behavior.
        """
        ctx = self._ctx()
        ctx.current_pass = pass_id
        budget = (max_new_tokens or self.max_new_tokens
                  or MAX_NEW_TOKENS.get(pass_id, 2048))
        last_error = None
        attempts_made = 0
        try:
            for attempt in range(1, self.max_attempts + 1):
                attempts_made = attempt
                try:
                    raw, tel = self._generate(image_bytes, prompt, budget)
                    clean = strip_thinking(raw)
                    pr = PassResult(
                        pass_id=pass_id, ok=True, attempts=attempt,
                        latency_s=tel["latency_s"],
                        raw_response=raw[: self.keep_raw_chars],
                        max_new_tokens=budget,
                        output_chars=len(raw),
                        truncated_by_limit=tel["truncated_by_limit"],
                    )
                    return clean, pr
                except (NotAuthorized, TransportUnavailable, AttemptPersistenceError, RequestStopped):
                    raise
                except (ResourceExhausted, ServerError) as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    if attempt == self.max_attempts:
                        ctx.control.stop("resource_exhaustion" if isinstance(exc, ResourceExhausted)
                                         else "persistent_server_failure")
                    ctx.control.check()
                    # Shared admission applies drain + cooldown before retry.
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    ctx.control.check()
                    if attempt < self.max_attempts:
                        ctx.control.backoff(self.backoff_s * attempt)
            return "", PassResult(
                pass_id=pass_id, ok=False, attempts=attempts_made,
                error=last_error, max_new_tokens=budget)
        finally:
            ctx.current_pass = None

    # ---- extraction: independent per checkpoint ----

    def extract(
        self,
        image_bytes: bytes,
        trajectory_uid: str,
        scale_index: int,
        prior: Optional[GraphSnapshot] = None,
    ) -> ExtractionResult:
        if prior is not None:
            raise PriorNotAllowed(
                "independent checkpoint extraction forbids a prior graph: the "
                "model may see only its own image and the versioned instructions")
        ctx = self._ctx()
        result = super().extract(image_bytes, trajectory_uid, scale_index, prior=None)
        # Client-process VRAM is not the server's VRAM. Say so instead of
        # reporting a meaningless number.
        result.vram_peak_bytes = None
        result.is_mock = self.is_mock
        # Parsed metadata follows graph assembly. Raw responses/errors have
        # already been synchronously persisted by _generate's on_attempt hook.
        if ctx.on_pass is not None:
            by_pass: Dict[str, List[AttemptRecord]] = {}
            for a in ctx.attempts:
                by_pass.setdefault(a.pass_name, []).append(a)
            for p in result.passes:
                ctx.on_pass(p.pass_id.name, p, by_pass.get(p.pass_id.name, []),
                            trajectory_uid)
        return result

    # ---- identity ----

    def describe(self) -> Dict[str, Any]:
        d = super().describe()
        d.pop("verified_capabilities", None)
        d.update({
            "adapter": self.name,
            "transport": self.transport.describe(),
            "served_models": self.served_models,
            "prior_forced_none": True,
            "weights_loaded_in_this_process": False,
            "max_attempts": self.max_attempts,
            "backoff_s": self.backoff_s,
            "thinking": "disabled via chat_template_kwargs.enable_thinking=false",
            "sampling": "greedy (temperature=0, top_p=1, top_k=-1)",
            "note": ("GPU memory and utilization are sampled by the runner from "
                     "the server side; per-request client VRAM is not reported"),
        })
        return d
