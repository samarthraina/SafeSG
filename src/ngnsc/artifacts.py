"""Durable artefact storage: atomic writes, checksums, resumable manifests.

Two properties this module exists to guarantee, because a GPU instance can die
mid-run and its disk is not permanent:

  1. **A killed process never corrupts completed work.** Every write goes to a
     temp file in the same directory, is flushed and fsynced, then atomically
     renamed. A partially written file therefore never carries its final name.
  2. **Re-running skips valid completed work.** Completion is decided by a
     recorded checksum matching the bytes on disk, not by the file existing —
     a truncated file is not "done".
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

from .ids import sha256_bytes, sha256_file

ARTIFACT_SCHEMA = "ngnsc-artifact-v1"


class ArtifactError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# atomic primitives
# --------------------------------------------------------------------------

def atomic_write_bytes(path: Path, data: bytes) -> str:
    """Write bytes atomically. Returns the sha256 of what was written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=path.suffix)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)          # atomic within a filesystem
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return sha256_bytes(data)


def atomic_write_json(path: Path, payload: Any, indent: int = 2) -> str:
    body = json.dumps(payload, indent=indent, ensure_ascii=False, default=str)
    return atomic_write_bytes(Path(path), body.encode("utf-8"))


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    """Append one record, flushed and fsynced.

    Append-with-fsync rather than atomic-replace: a log grows, and rewriting it
    wholesale on every record would make a kill mid-rewrite lose everything
    already written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def read_jsonl(path: Path, skip_bad: bool = True) -> Iterator[Dict[str, Any]]:
    """Stream a JSONL log. A torn final line from a kill is skipped, not fatal."""
    p = Path(path)
    if not p.exists():
        return
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if not skip_bad:
                    raise ArtifactError(f"malformed JSONL at {p}:{lineno}")


# --------------------------------------------------------------------------
# artefact records
# --------------------------------------------------------------------------

@dataclass
class ArtifactRecord:
    """One stored file, with enough metadata to verify and to resume."""

    kind: str                 # "preview" | "scale_state" | "graph" | "trace" | ...
    relpath: str
    sha256: str
    n_bytes: int
    trajectory_uid: Optional[str] = None
    scale_index: Optional[int] = None
    schema: str = ARTIFACT_SCHEMA
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class ArtifactStore:
    """Content-verified store rooted at one directory.

    Layout:
        <root>/trajectories/<traj_uid>/...      per-trajectory artefacts
        <root>/index.jsonl                      append-only artefact index
        <root>/manifest.json                    run manifest (atomic)
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.jsonl"
        self._index: Optional[Dict[str, ArtifactRecord]] = None

    # ---- index ----

    def _load_index(self) -> Dict[str, ArtifactRecord]:
        if self._index is None:
            self._index = {}
            for rec in read_jsonl(self.index_path):
                try:
                    self._index[rec["relpath"]] = ArtifactRecord(**rec)
                except (TypeError, KeyError):
                    continue        # unreadable index line: treat as absent
        return self._index

    def record(self, rec: ArtifactRecord) -> None:
        append_jsonl(self.index_path, rec.to_dict())
        self._load_index()[rec.relpath] = rec

    # ---- write ----

    def put_bytes(self, relpath: str, data: bytes, kind: str, **meta) -> ArtifactRecord:
        digest = atomic_write_bytes(self.root / relpath, data)
        rec = ArtifactRecord(
            kind=kind, relpath=relpath, sha256=digest, n_bytes=len(data),
            trajectory_uid=meta.pop("trajectory_uid", None),
            scale_index=meta.pop("scale_index", None),
            meta=meta,
        )
        self.record(rec)
        return rec

    def put_json(self, relpath: str, payload: Any, kind: str, **meta) -> ArtifactRecord:
        body = json.dumps(payload, indent=2, ensure_ascii=False, default=str).encode("utf-8")
        return self.put_bytes(relpath, body, kind, **meta)

    def register_external(self, relpath: str, kind: str, **meta) -> ArtifactRecord:
        """Index a file another component already wrote inside the store root.

        Multi-GB generator state is streamed straight to disk by the adapter
        rather than passed through `put_bytes` as one bytes object. Indexing it
        here is what puts it under the same checksum verification, resume logic
        and export plan as everything else.
        """
        p = self.path(relpath)
        if not p.exists():
            raise FileNotFoundError(f"cannot register missing artefact: {p}")
        rec = ArtifactRecord(
            kind=kind, relpath=relpath, sha256=sha256_file(p),
            n_bytes=p.stat().st_size,
            trajectory_uid=meta.pop("trajectory_uid", None),
            scale_index=meta.pop("scale_index", None),
            meta=meta,
        )
        self.record(rec)
        return rec

    # ---- read / verify ----

    def records(self, kind: Optional[str] = None,
                trajectory_uid: Optional[str] = None) -> List[ArtifactRecord]:
        """Indexed artefacts, optionally filtered. Ordered by relpath."""
        out = [r for r in self._load_index().values()
               if (kind is None or r.kind == kind)
               and (trajectory_uid is None or r.trajectory_uid == trajectory_uid)]
        return sorted(out, key=lambda r: r.relpath)

    def path(self, relpath: str) -> Path:
        return self.root / relpath

    def is_complete(self, relpath: str) -> bool:
        """True only if indexed AND the bytes on disk still match the checksum.

        This is what makes re-running safe: an interrupted write leaves either
        no file (atomic rename never happened) or an unindexed one.
        """
        rec = self._load_index().get(relpath)
        if rec is None:
            return False
        p = self.path(relpath)
        if not p.exists() or p.stat().st_size != rec.n_bytes:
            return False
        return sha256_file(p) == rec.sha256

    def verify_all(self) -> Dict[str, List[str]]:
        ok, corrupt, missing = [], [], []
        for relpath in self._load_index():
            p = self.path(relpath)
            if not p.exists():
                missing.append(relpath)
            elif self.is_complete(relpath):
                ok.append(relpath)
            else:
                corrupt.append(relpath)
        return {"ok": ok, "corrupt": corrupt, "missing": missing}

    def trajectory_dir(self, traj_uid: str) -> Path:
        d = self.root / "trajectories" / traj_uid
        d.mkdir(parents=True, exist_ok=True)
        return d

    def completed_trajectories(self) -> set:
        """Trajectories with a verified `complete.json` sentinel."""
        done = set()
        for relpath, rec in self._load_index().items():
            if rec.kind == "trajectory_complete" and self.is_complete(relpath):
                if rec.trajectory_uid:
                    done.add(rec.trajectory_uid)
        return done

    def mark_trajectory_complete(self, traj_uid: str, summary: Dict[str, Any]) -> ArtifactRecord:
        """Sentinel written LAST. Its presence means every prior write landed."""
        return self.put_json(
            f"trajectories/{traj_uid}/complete.json", summary,
            kind="trajectory_complete", trajectory_uid=traj_uid,
        )

    # ---- persistence ----

    def bytes_on_disk(self) -> int:
        return sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())

    def export_plan(self) -> Dict[str, Any]:
        """What must be copied off an ephemeral GPU instance before deletion.

        Ordered by irreplaceability: model weights are re-downloadable, run
        artefacts are not.
        """
        by_kind: Dict[str, Dict[str, int]] = {}
        for rec in self._load_index().values():
            slot = by_kind.setdefault(rec.kind, {"n": 0, "bytes": 0})
            slot["n"] += 1
            slot["bytes"] += rec.n_bytes
        return {
            "root": str(self.root),
            "total_bytes": self.bytes_on_disk(),
            "by_kind": by_kind,
            "must_copy": [
                "index.jsonl", "manifest.json",
                "trajectories/*/complete.json",
                "trajectories/*/events.json",
                "trajectories/*/graphs/*", "trajectories/*/traces/*",
                "trajectories/*/scale_states/*",
                "trajectories/*/generator_state/*",
                "trajectories/*/repair/*", "trajectories/*/repair_*/*",
                "reports/*",
            ],
            "regenerable_if_lost": [
                "trajectories/*/previews/*  (re-decodable from scale_states)",
                "model weights (re-downloadable)",
            ],
        }
