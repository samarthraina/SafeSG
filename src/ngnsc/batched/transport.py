"""Model-call transports for batched checkpoint extraction.

The existing critic reaches the model through one seam, `Qwen35Critic._generate`,
which takes image bytes and a prompt and returns text plus telemetry. A
transport is that seam made explicit: one request in, one response out, no
knowledge of passes, graphs or jobs. Everything scientific stays in the critic.

Two transports:

  * `OpenAICompatTransport` — talks to a locally served vLLM instance over its
    OpenAI-compatible HTTP API using only the standard library. It refuses to
    send images anywhere but an explicitly configured private endpoint.
  * `FakeTransport` — scripted responses with optional delays and injected
    failures, so ordering, isolation and failure handling can be checked with
    no model, no GPU and no network.

Neither transport imports torch, transformers or vllm. Planning and checks stay
inference-free by construction.

What a response carries is deliberately more than the old path knew: the
server's `finish_reason` says whether the answer hit its token cap, which is a
direct signal rather than the `n_new >= max_new_tokens` heuristic, and token
usage is reported by the server rather than counted client-side.
"""

from __future__ import annotations

import base64
import ipaddress
import json
import threading
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from urllib.parse import urlparse

from .control import RequestStopped


class TransportError(RuntimeError):
    """A request failed. Retryable unless a subclass says otherwise."""


class ResourceExhausted(TransportError):
    """The server signals capacity pressure. Back off and reduce concurrency;
    this signal alone does not establish engine health."""


class ServerError(TransportError):
    """A reachable server failed (HTTP 5xx); recovery must be bounded globally."""


class TransportUnavailable(TransportError):
    """The server cannot be reached at all. Not retryable: the run must stop
    cleanly rather than loop."""


class EndpointNotPrivate(TransportError):
    """Refused: the endpoint is not a local or private-network address."""


class ModelMismatch(TransportError):
    """The server serves a different model than the one pinned."""


@dataclass(frozen=True)
class DecodingSettings:
    """Greedy, non-thinking, same output budgets as the Transformers path.

    `temperature=0` is greedy on vLLM's OpenAI API. `top_p`/`top_k` are set to
    their no-op values explicitly so the server's generation_config defaults
    cannot silently apply. `seed` is left unset: greedy decoding does not need
    one and setting it would imply a sampling path that is not in use.
    """

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    enable_thinking: bool = False
    repetition_penalty: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TransportRequest:
    request_id: str
    job_id: str
    pass_name: str
    attempt: int
    prompt: str
    max_tokens: int
    image_bytes: Optional[bytes] = None
    image_mime: str = "image/png"
    timeout_s: Optional[float] = None
    deadline_monotonic: Optional[float] = None

    def describe(self) -> Dict[str, Any]:
        """Everything but the payload, for the ledger."""
        return {
            "request_id": self.request_id, "job_id": self.job_id,
            "pass_name": self.pass_name, "attempt": self.attempt,
            "max_tokens": self.max_tokens,
            "prompt_chars": len(self.prompt),
            "image_bytes": len(self.image_bytes) if self.image_bytes else 0,
            "timeout_s": self.timeout_s,
        }


@dataclass
class TransportResponse:
    request_id: str
    text: str
    finish_reason: Optional[str] = None       # "stop" | "length" | other
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    latency_s: float = 0.0
    model: Optional[str] = None
    reasoning_text: Optional[str] = None      # server-separated <think> content
    raw_excerpt: Optional[str] = None

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"

    def telemetry(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "latency_s": round(self.latency_s, 4),
            "input_tokens": self.prompt_tokens,
            "output_tokens": self.completion_tokens,
            "finish_reason": self.finish_reason,
            "truncated_by_limit": self.truncated,
            "served_model": self.model,
            "had_reasoning_content": bool(self.reasoning_text),
        }


class Transport(ABC):
    name: str = "abstract"

    @abstractmethod
    def complete(self, request: TransportRequest) -> TransportResponse: ...

    @abstractmethod
    def health(self) -> Dict[str, Any]:
        """Reach the server and report what it serves. Sends no images."""

    def health_with_timeout(self, timeout_s: float) -> Dict[str, Any]:
        """In-process transports need no socket timeout; HTTP overrides this."""
        return self.health()

    def close(self) -> None:
        return None

    def describe(self) -> Dict[str, Any]:
        return {"transport": self.name}


# ---------------------------------------------------------------------------
# endpoint privacy
# ---------------------------------------------------------------------------

def assert_private_endpoint(endpoint: str) -> Dict[str, Any]:
    """Only loopback, private-range or link-local hosts are accepted.

    Private checkpoint images are research evidence. A typo that pointed the
    runner at a public API would upload them, so the check is structural and
    not overridable from a config file.
    """
    u = urlparse(endpoint)
    if u.scheme not in ("http", "https"):
        raise EndpointNotPrivate(f"endpoint {endpoint!r}: scheme must be http or https")
    host = u.hostname or ""
    if host in ("localhost", "localhost.localdomain"):
        return {"host": host, "kind": "loopback"}
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        raise EndpointNotPrivate(
            f"endpoint host {host!r} is a DNS name; use localhost or a literal "
            "private IP so the destination is unambiguous")
    if ip.is_loopback:
        return {"host": host, "kind": "loopback"}
    if ip.is_private or ip.is_link_local:
        return {"host": host, "kind": "private"}
    raise EndpointNotPrivate(
        f"endpoint host {host!r} is a public address; private images are only "
        "sent to a local or private-network vLLM server")


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP transport (vLLM serve)
# ---------------------------------------------------------------------------

_EXHAUSTION_MARKERS = (
    "out of memory", "cuda oom", "kv cache", "no available memory",
    "too many requests", "exceeds the maximum", "engine is overloaded",
    "server is busy", "max_num_seqs",
)


class OpenAICompatTransport(Transport):
    """`vllm serve` speaks this API. Standard library only; no `openai` package."""

    name = "openai_compat_http"

    def __init__(
        self,
        endpoint: str,
        model: str,
        decoding: Optional[DecodingSettings] = None,
        timeout_s: float = 900.0,
        api_key: Optional[str] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ):
        self.privacy = assert_private_endpoint(endpoint)
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.decoding = decoding or DecodingSettings()
        self.timeout_s = float(timeout_s)
        self._api_key = api_key
        self.extra_body = dict(extra_body or {})
        self._n_requests = 0
        self._lock = threading.Lock()

    # ---- helpers ----

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self._api_key:
            h["Authorization"] = f"Bearer {self._api_key}"
        return h

    def _post(self, path: str, payload: Dict[str, Any],
              timeout_s: Optional[float] = None,
              deadline: Optional[float] = None) -> Tuple[Dict[str, Any], float]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint + path, data=body, headers=self._headers(), method="POST")
        t0 = time.time()
        timeout = min(self.timeout_s, timeout_s) if timeout_s is not None else self.timeout_s
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RequestStopped("runtime_cap_reached")
            timeout = min(timeout, remaining)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:1000]
            except Exception:
                pass
            low = detail.lower()
            if exc.code == 429 or any(m in low for m in _EXHAUSTION_MARKERS):
                raise ResourceExhausted(f"HTTP {exc.code}: {detail[:300]}")
            if exc.code >= 500:
                raise ServerError(f"HTTP {exc.code}: {detail[:300]}")
            raise TransportError(f"HTTP {exc.code}: {detail[:300]}")
        except urllib.error.URLError as exc:
            raise TransportUnavailable(f"cannot reach {self.endpoint}: {exc.reason}")
        except (TimeoutError, OSError) as exc:
            raise TransportError(f"request failed: {type(exc).__name__}: {exc}")
        return data, time.time() - t0

    def _get(self, path: str, timeout_s: Optional[float] = None) -> Dict[str, Any]:
        req = urllib.request.Request(self.endpoint + path, headers=self._headers())
        try:
            timeout = min(self.timeout_s, 60.0, timeout_s if timeout_s is not None else 60.0)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise TransportUnavailable(f"cannot reach {self.endpoint}: {exc.reason}")
        except (TimeoutError, OSError) as exc:
            raise TransportUnavailable(f"health check failed: {exc}")

    # ---- API ----

    def health(self) -> Dict[str, Any]:
        return self.health_with_timeout(min(self.timeout_s, 60.0))

    def health_with_timeout(self, timeout_s: float) -> Dict[str, Any]:
        data = self._get("/v1/models", timeout_s)
        served = [m.get("id") for m in (data.get("data") or []) if isinstance(m, dict)]
        return {"endpoint": self.endpoint, "served_models": served,
                "privacy": self.privacy}

    def complete(self, request: TransportRequest) -> TransportResponse:
        content: List[Dict[str, Any]] = []
        if request.image_bytes:
            b64 = base64.b64encode(request.image_bytes).decode("ascii")
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:{request.image_mime};base64,{b64}"}})
        content.append({"type": "text", "text": request.prompt})

        d = self.decoding
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": int(request.max_tokens),
            "temperature": d.temperature,
            "top_p": d.top_p,
            "top_k": d.top_k,
            "repetition_penalty": d.repetition_penalty,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": d.enable_thinking},
        }
        payload.update(self.extra_body)
        payload = {k: v for k, v in payload.items() if v is not None}  # extra_body may drop a key by setting it to None

        data, latency = self._post("/v1/chat/completions", payload,
                                   request.timeout_s, request.deadline_monotonic)
        with self._lock:
            self._n_requests += 1

        choices = data.get("choices") or []
        if not choices:
            raise TransportError(f"no choices in response: {json.dumps(data)[:300]}")
        msg = choices[0].get("message") or {}
        text = msg.get("content") or ""
        usage = data.get("usage") or {}
        return TransportResponse(
            request_id=request.request_id,
            text=text,
            finish_reason=choices[0].get("finish_reason"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_s=latency,
            model=data.get("model"),
            reasoning_text=msg.get("reasoning_content") or None,
            raw_excerpt=None,
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "transport": self.name,
            "endpoint": self.endpoint,          # no key, no secrets
            "endpoint_privacy": self.privacy,
            "model": self.model,
            "decoding": self.decoding.to_dict(),
            "timeout_s": self.timeout_s,
            "extra_body_keys": sorted(self.extra_body),
            "n_requests": self._n_requests,
            "client": "urllib (stdlib)",
        }


# ---------------------------------------------------------------------------
# fake transport for checks
# ---------------------------------------------------------------------------

Script = Union[
    Dict[Tuple[str, str], Union[str, Exception, Callable[[], str]]],
    Callable[[TransportRequest], Union[str, Exception]],
]


class FakeTransport(Transport):
    """Scripted responses keyed by (job_id, pass_name), with delays and faults.

    `script` maps `(job_id, pass_name)` to a response string, an exception
    instance to raise, or a zero-arg callable. A callable `script` receives the
    whole request instead. `delays` maps the same key to seconds to sleep before
    answering, which is how out-of-order completion is produced in checks.

    Every request is recorded verbatim in `received`, so a check can assert
    what the model was *not* shown.
    """

    name = "fake"

    def __init__(
        self,
        script: Script,
        delays: Optional[Dict[Tuple[str, str], float]] = None,
        served_model: str = "Qwen/Qwen3.5-27B",
        default_response: str = '{"entities": []}',
        fail_health: bool = False,
    ):
        self.script = script
        self.delays = dict(delays or {})
        self.served_model = served_model
        self.default_response = default_response
        self.fail_health = fail_health
        self.received: List[TransportRequest] = []
        self.order: List[str] = []
        self._lock = threading.Lock()
        self._closed = False

    def health(self) -> Dict[str, Any]:
        if self.fail_health:
            raise TransportUnavailable("fake server is down")
        return {"endpoint": "fake://", "served_models": [self.served_model],
                "privacy": {"host": "fake", "kind": "in_process"}}

    def _lookup(self, request: TransportRequest):
        if callable(self.script):
            return self.script(request)
        return self.script.get((request.job_id, request.pass_name),
                               self.default_response)

    def complete(self, request: TransportRequest) -> TransportResponse:
        with self._lock:
            if self._closed:
                raise TransportUnavailable("fake transport closed")
            self.received.append(request)
        delay = self.delays.get((request.job_id, request.pass_name), 0.0)
        if delay:
            time.sleep(delay)
        out = self._lookup(request)
        if callable(out):
            out = out()
        if isinstance(out, Exception):
            raise out
        text = str(out)
        with self._lock:
            self.order.append(request.request_id)
        # A fake never truncates unless the script says so with a sentinel.
        truncated = text.endswith("<<TRUNCATED>>")
        if truncated:
            text = text[: -len("<<TRUNCATED>>")]
        return TransportResponse(
            request_id=request.request_id, text=text,
            finish_reason="length" if truncated else "stop",
            prompt_tokens=len(request.prompt) // 4,
            completion_tokens=len(text) // 4,
            latency_s=delay, model=self.served_model,
        )

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def describe(self) -> Dict[str, Any]:
        return {"transport": self.name, "served_model": self.served_model,
                "n_received": len(self.received),
                "WARNING": "synthetic test transport; not a model, not evidence"}
