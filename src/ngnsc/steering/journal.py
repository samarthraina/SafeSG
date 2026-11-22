"""Atomic run journal. A resumed run reuses each finished step and redoes only the rest."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _plain(value: Any) -> Any:
    """NumPy scalars must stay numbers after a resume; a string would read as missing."""
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


class RunJournal:
    """One JSON document per run: identity, finished steps and the ordered trace."""

    def __init__(self, path: Path, identity: Mapping[str, Any]):
        self.path = Path(path)
        self.identity = dict(identity)
        self.steps: Dict[str, Any] = {}
        self.trace: List[Dict[str, Any]] = []
        self.resumed = False
        if self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            # Compared through JSON, so tuples and lists read the same after a restart.
            fresh = json.loads(json.dumps(self.identity, sort_keys=True, default=_plain))
            differing = sorted(k for k in set(fresh) | set(saved["identity"]) if saved["identity"].get(k) != fresh.get(k))
            if differing:
                raise ValueError(f"{self.path}: made under different inputs, refusing to resume: {differing}")
            self.steps, self.trace, self.resumed = saved["steps"], saved["trace"], True
        else:
            self._flush()

    def _flush(self) -> None:
        atomic_write_text(self.path, json.dumps(
            {"identity": self.identity, "steps": self.steps, "trace": self.trace}, indent=1, default=_plain) + "\n")

    def once(self, key: str, make: Callable[[], Any]) -> Any:
        if key in self.steps:
            return self.steps[key]
        value = make()
        self.steps[key] = value
        self._flush()
        return value

    def has(self, key: str) -> bool:
        return key in self.steps

    def get(self, key: str, default: Any = None) -> Any:
        return self.steps.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.steps[key] = value
        self._flush()

    def event(self, kind: str, **fields: Any) -> None:
        self.trace.append({"event": kind, **fields})
        self._flush()
