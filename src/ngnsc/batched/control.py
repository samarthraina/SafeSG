"""Shared request admission, bounded recovery and a monotonic run deadline."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Callable, Optional


class RequestStopped(RuntimeError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


class RequestControl:
    """A run owns one controller; every pass/retry must acquire a request slot.

    Failures close admission until existing requests drain. Capacity failures
    halve the ceiling; other server failures switch directly to serial recovery.
    Neither successful requests nor new jobs restore the original ceiling.
    """

    def __init__(self, concurrency: int, timeout_s: float = 900.0,
                 deadline: Optional[float] = None, failure_limit: int = 3,
                 on_event: Optional[Callable[..., None]] = None):
        self._condition = threading.Condition()
        self._ceiling = max(1, int(concurrency))
        self._active = 0
        self._draining = False
        self._retry_at = 0.0
        self._serial_failures = 0
        self._reason: Optional[str] = None
        self.timeout_s = float(timeout_s)
        if not self.timeout_s > 0:
            raise ValueError("request timeout must be positive")
        self.deadline = deadline
        self.failure_limit = max(1, int(failure_limit))
        self.on_event = on_event or (lambda **event: None)

    @property
    def ceiling(self) -> int:
        with self._condition:
            return self._ceiling

    @property
    def stop_reason(self) -> Optional[str]:
        with self._condition:
            return self._reason

    def stop(self, reason: str) -> None:
        with self._condition:
            if self._reason is None:
                if self.deadline is not None and time.monotonic() >= self.deadline:
                    reason = "runtime_cap_reached"
                self._reason = reason
                self._condition.notify_all()
                self.on_event(event="stop_requested", reason=reason)

    def check(self) -> None:
        with self._condition:
            if self.deadline is not None and time.monotonic() >= self.deadline:
                self.stop("runtime_cap_reached")
            if self._reason is not None:
                raise RequestStopped(self._reason)

    def remaining(self) -> Optional[float]:
        return None if self.deadline is None else max(0.0, self.deadline - time.monotonic())

    def request_timeout(self) -> float:
        self.check()
        remaining = self.remaining()
        return self.timeout_s if remaining is None else min(self.timeout_s, remaining)

    @contextmanager
    def slot(self):
        with self._condition:
            while True:
                self.check()
                if self._draining and self._active == 0:
                    self._draining = False
                delay = max(0.0, self._retry_at - time.monotonic())
                if not self._draining and self._active < self._ceiling and delay == 0:
                    self._active += 1
                    serial = self._ceiling == 1
                    break
                waits = [v for v in (self.remaining(), delay or None) if v is not None]
                self._condition.wait(timeout=min(waits) if waits else None)
        try:
            yield serial
        finally:
            with self._condition:
                self._active -= 1
                self._condition.notify_all()

    def failed(self, kind: str, serial: bool, backoff_s: float) -> None:
        with self._condition:
            before = self._ceiling
            self._ceiling = max(1, before // 2) if kind == "resource_exhausted" else 1
            self._draining = True
            self._retry_at = max(self._retry_at, time.monotonic() + max(0.0, backoff_s))
            if before != self._ceiling:
                self.on_event(event="ceiling_lowered", before=before, after=self._ceiling,
                              reason=kind)
            # Only requests admitted after reaching concurrency one qualify as
            # serial recovery probes. Late replies from the old burst do not.
            if serial:
                self._serial_failures += 1
                if self._serial_failures >= self.failure_limit:
                    self.stop("persistent_server_failure" if kind == "server_error"
                              else "resource_exhaustion")
            self._condition.notify_all()

    def succeeded(self, serial: bool) -> None:
        with self._condition:
            if serial:
                self._serial_failures = 0

    def backoff(self, delay: float) -> None:
        """Interruptible retry wait, also bounded by the run deadline."""
        until = time.monotonic() + max(0.0, delay)
        with self._condition:
            while True:
                self.check()
                left = until - time.monotonic()
                if left <= 0:
                    return
                remaining = self.remaining()
                self._condition.wait(timeout=left if remaining is None else min(left, remaining))
