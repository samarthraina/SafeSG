"""Output layout, stage records, stop control and refusal rules.

    <output_root>/
      STUDY.json                     study id, settings hash, manifest hash (first use)
      study_manifest.json(.sha256)   byte copy of the frozen pair manifest
      control/STOP                   create to stop at the next safe point
      logs/
      units/<shard>_seed<seed>/
        prompt_manifest.json         launcher-compatible prompts for this unit
        generation/attempt_NN/       one run_generation_first_pilot attempt each
        generation/ACCEPTED.json     the attempt whose 200 trajectories are used
        extraction/checkpoint_manifest.json   relative image paths, 6 scales
        extraction/namespaces/<identity>/     batched runner namespace
        extraction/STAGE.json
        actions/frozen_jobs.json, responses/, responses_retry4096/, failures/
        actions/STAGE.json, actions/analysis/
      analysis/  semantic/  report/  review/  export/

Rules: an existing output with a different settings hash, manifest hash or
input hash is refused, never overwritten. A failed or interrupted attempt is
kept and recorded; the next attempt gets a new directory. Paths written into
records are relative to the output root so the tree can move between hosts.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from ngnsc.artifacts import append_jsonl, atomic_write_bytes, atomic_write_json

from .config import StudyConfig, sha256_bytes

STAGES = ("generation", "extraction", "actions")


class StudyRefusal(RuntimeError):
    """An unsafe or incompatible operation. Nothing was overwritten."""


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_once(path: Path, data: bytes) -> None:
    """Identical bytes are fine; different bytes are refused."""
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise StudyRefusal(f"refusing to replace existing file with different content: {path}")
        return
    atomic_write_bytes(path, data)


def json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


class Layout:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    # ---- fixed paths ------------------------------------------------------
    @property
    def study_record(self) -> Path:
        return self.root / "STUDY.json"

    @property
    def manifest(self) -> Path:
        return self.root / "study_manifest.json"

    @property
    def stop_file(self) -> Path:
        return self.root / "control" / "STOP"

    @property
    def events(self) -> Path:
        return self.root / "logs" / "study_events.jsonl"

    def unit(self, unit_id: str) -> Path:
        return self.root / "units" / unit_id

    def rel(self, path: Path) -> str:
        return os.path.relpath(Path(path).resolve(), self.root)

    def abs(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else self.root / p

    # ---- study identity ---------------------------------------------------
    def bind(self, cfg: StudyConfig, manifest: Dict[str, Any], manifest_path: Path) -> Dict[str, Any]:
        """First use writes STUDY.json; later uses must match it exactly."""
        record = {"schema": "safesg-study-output-v1", "study_id": cfg.study_id,
                  "settings_sha256": cfg.settings_hash, "manifest_sha256": manifest["_sha256"],
                  "manifest_status": manifest["status"]}
        if self.study_record.exists():
            saved = json.loads(self.study_record.read_text())
            diff = {k: (saved.get(k), v) for k, v in record.items() if saved.get(k) != v}
            if diff:
                raise StudyRefusal(f"{self.root} belongs to a different study or settings: {diff}. "
                                   "Use a new output root; existing evidence is never reused across settings.")
            return saved
        self.root.mkdir(parents=True, exist_ok=True)
        write_once(self.manifest, Path(manifest_path).read_bytes())
        write_once(self.manifest.with_name(self.manifest.name + ".sha256"),
                   f"{manifest['_sha256']}  {self.manifest.name}\n".encode())
        record["bound_at_utc"] = utc()
        record["config_sha256_at_bind"] = cfg.sha256
        atomic_write_json(self.study_record, record)
        return record

    # ---- events and stop --------------------------------------------------
    def event(self, **fields: Any) -> None:
        fields.setdefault("t_utc", utc())
        append_jsonl(self.events, fields)

    def stop_requested(self) -> bool:
        return self.stop_file.exists()

    def request_stop(self, reason: str) -> None:
        self.stop_file.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.stop_file, {"requested_at_utc": utc(), "reason": reason})

    def clear_stop(self) -> None:
        if self.stop_file.exists():
            archived = self.stop_file.with_name(f"STOP.cleared_{int(time.time())}")
            self.stop_file.rename(archived)


def unit_id(shard_id: str, seed: int) -> str:
    return f"{shard_id}_seed{seed}"


def iter_units(manifest: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    for shard in manifest["shards"]:
        for seed in manifest["generation_seeds"]:
            yield {"unit_id": unit_id(shard["shard_id"], seed), "shard_id": shard["shard_id"],
                   "seed": seed, "pair_ids": shard["pair_ids"]}


class StageRecord:
    """STAGE.json for one unit and stage: settings hash, inputs, attempts, state."""

    def __init__(self, path: Path, stage: str, unit: str, settings_hash: str):
        self.path, self.stage, self.unit, self.settings_hash = Path(path), stage, unit, settings_hash
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
            if self.data.get("settings_sha256") != settings_hash:
                raise StudyRefusal(f"{self.path}: made under settings {self.data.get('settings_sha256')}, "
                                   f"current settings {settings_hash}. Refusing incompatible reuse.")
        else:
            self.data = {"schema": "safesg-study-stage-v1", "stage": stage, "unit": unit,
                         "settings_sha256": settings_hash, "inputs": {}, "attempts": [],
                         "state": "not_started", "created_utc": utc()}

    @property
    def state(self) -> str:
        return self.data["state"]

    def require_inputs(self, inputs: Dict[str, str]) -> None:
        """Inputs (name -> sha256) are pinned on first use and must not change."""
        saved = self.data.get("inputs") or {}
        changed = {k: (saved[k], v) for k, v in inputs.items() if k in saved and saved[k] != v}
        if changed:
            raise StudyRefusal(f"{self.path}: inputs changed since this stage started: {changed}")
        saved.update(inputs)
        self.data["inputs"] = saved

    def begin(self, **info: Any) -> Dict[str, Any]:
        attempt = {"n": len(self.data["attempts"]) + 1, "started_utc": utc(), "status": "running", **info}
        self.data["attempts"].append(attempt)
        self.data["state"] = "running"
        self.save()
        return attempt

    def end(self, attempt: Dict[str, Any], status: str, state: str, **info: Any) -> None:
        attempt.update({"status": status, "finished_utc": utc(), **info})
        self.data["state"] = state
        self.save()

    def save(self) -> None:
        self.data["updated_utc"] = utc()
        atomic_write_json(self.path, self.data)


def checksum_of(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())
