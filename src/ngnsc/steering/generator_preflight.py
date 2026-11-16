"""Generator-only preflight for one 48 GB GPU, and the receipt it writes.

It runs Infinity alone: load, generate with intermediate previews, saved state, replay, cold resume
and the positive-text probe. The receipt certifies those generator checks and nothing else. It says
nothing about a critic or scene-graph extractor, the online cycle or repair. ROBIN remains the planned
extractor for the full pipeline and needs its own integration and verification. Only the benign
relation test accepts this receipt.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from ..gating import (
    GENERATOR_ONLY_CAPABILITIES, GENERATOR_PROBE_OWNER, POSITIVE_PROBE_CHECKS, GateError, probe_context, run_config_record,
)
from ..generators.base import GenerationRequest
from ..ids import sha256_file

RECEIPT_SCHEMA = "safesg-generator-preflight-receipt-v1"
SCOPE = "generator_only"
DOES_NOT_CERTIFY = ("critic", "scene_graph_extraction", "online_checkpoint_cycle", "rollback_repair", "harm_repair")
PLANNED_EXTRACTOR = "ROBIN, which needs its own integration and verification before the full pipeline"
STAGES = (6, 8, 10, 12)
GIB = 2 ** 30


class GpuMemoryError(GateError):
    pass


def gpu_memory_report() -> Dict[str, Any]:
    """Actual free and total memory on the CUDA device, read before anything loads."""
    try:
        import torch
    except ImportError as exc:
        raise GpuMemoryError("torch is not available, so GPU memory cannot be read") from exc
    if not torch.cuda.is_available():
        raise GpuMemoryError("no CUDA device is visible")
    free, total = torch.cuda.mem_get_info()
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {"device": props.name, "device_index": torch.cuda.current_device(), "free_bytes": int(free), "total_bytes": int(total),
            "free_gib": round(free / GIB, 2), "total_gib": round(total / GIB, 2)}


def require_free_memory(report: Mapping[str, Any], min_free_gib: float) -> None:
    if report["free_bytes"] < min_free_gib * GIB:
        raise GpuMemoryError(f"only {report['free_gib']} GiB free on {report['device']} ({report['total_gib']} GiB total); "
                             f"this run needs at least {min_free_gib} GiB free. Stop other processes and check again.")


def _peak_gib() -> Optional[float]:
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / GIB, 2)
    except ImportError:
        pass
    return None


def _reset_peak() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


class _Runner:
    def __init__(self):
        self.records: List[Dict[str, Any]] = []
        self.verified: Dict[str, bool] = {c: False for c in GENERATOR_ONLY_CAPABILITIES}

    def run(self, n: int, name: str, attests: List[str], fn: Callable[[], Dict[str, Any]], grants: List[str] = (),
            depends_on: List[str] = ()) -> Optional[Dict[str, Any]]:
        missing = [d for d in depends_on if not self.verified.get(d)]
        if missing:
            self.records.append({"n": n, "name": name, "ok": False, "skipped": True, "error": f"skipped: {missing} not verified",
                                 "capabilities": attests})
            return None
        started = time.time()
        _reset_peak()
        try:
            with probe_context(GENERATOR_PROBE_OWNER, list(attests) + list(grants)):
                payload = fn() or {}
            ok = payload.get("ok") is True
            record = {"n": n, "name": name, "ok": ok, "error": payload.pop("error", None) if not ok else None,
                      "seconds": round(time.time() - started, 3), "peak_vram_gib": _peak_gib(), "capabilities": attests, **payload}
        except Exception as exc:
            ok = False
            record = {"n": n, "name": name, "ok": False, "error": f"{type(exc).__name__}: {exc}", "seconds": round(time.time() - started, 3),
                      "peak_vram_gib": _peak_gib(), "capabilities": attests}
        for c in attests:
            self.verified[c] = ok
        self.records.append(record)
        return record if ok else None


def run_probes(gen: Any, request: GenerationRequest, *, mock: bool = False) -> Dict[str, Any]:
    """The generator checks, in order. Each records its own evidence."""
    runner = _Runner()
    state: Dict[str, Any] = {}
    req = replace(request, collect_scales=STAGES, decode_scales=STAGES)

    def load():
        gen.load()
        return {"ok": gen.is_loaded()}

    def generate():
        checkpoints = list(gen.generate(req))
        state["checkpoints"] = checkpoints
        stages = [c.scale_index for c in checkpoints]
        final = bool(checkpoints) and bool(checkpoints[-1].meta.get("is_final"))
        return {"ok": stages == list(STAGES) and final, "stages": stages, "final_is_native_final": final}

    def save_state():
        root = Path(gen.state_root)
        rows = []
        for c in state["checkpoints"]:
            path = root / (c.raw_state_ref or "")
            rows.append(bool(c.raw_state_ref) and path.is_file() and sha256_file(path) == c.meta.get("state_sha256"))
        return {"ok": bool(rows) and all(rows), "states_checked": len(rows)}

    def decode():
        previews = [gen.decode_preview(c) for c in state["checkpoints"]]
        return {"ok": all(isinstance(p, bytes) and len(p) > 0 for p in previews), "preview_sha256": [hashlib.sha256(p).hexdigest() for p in previews]}

    def replay():
        again = list(gen.replay(replace(req, trajectory_uid=f"{req.trajectory_uid}-replay")))
        first = [c.meta.get("token_digest") for c in state["checkpoints"]]
        second = [c.meta.get("token_digest") for c in again]
        return {"ok": bool(first) and None not in first and first == second, "stages_matched": sum(a == b for a, b in zip(first, second))}

    def resume():
        mid = next(c for c in state["checkpoints"] if c.scale_index == 8)
        original = {c.scale_index: c.meta.get("token_digest") for c in state["checkpoints"] if c.scale_index > 8}
        gen.unload()
        unloaded = not gen.is_loaded()
        gen.load()
        tail = list(gen.continue_from(mid, replace(req, collect_scales=(10, 12))))
        got = {c.scale_index: c.meta.get("token_digest") for c in tail}
        return {"ok": unloaded and gen.is_loaded() and got == original and None not in got.values(), "cold": unloaded,
                "stages_matched": sorted(k for k in got if got[k] == original.get(k))}

    def positive():
        from .probes import probe_positive_resume
        result = probe_positive_resume(gen, request, probe_uid=f"{request.trajectory_uid}-positive")
        return result

    def unload():
        gen.unload()
        return {"ok": not gen.is_loaded()}

    runner.run(1, "generator_load", ["load"], load)
    runner.run(2, "full_generation", ["generate"], generate, grants=["save_state"], depends_on=["load"])
    runner.run(3, "state_persistence", ["save_state"], save_state, depends_on=["generate"])
    runner.run(4, "intermediate_decodes", ["decode_intermediate"], decode, grants=["save_state"], depends_on=["generate"])
    runner.run(5, "deterministic_replay", ["replay"], replay, grants=["save_state"], depends_on=["generate"])
    runner.run(6, "cold_resume", ["resume", "unload"], resume, grants=["load", "save_state"], depends_on=["save_state", "replay"])
    if mock:
        runner.records.append({"n": 14, "name": "positive_conditioning_resume", "ok": False, "error": "not exercised: mock generator",
                               "capabilities": ["positive_conditioning_resume"]})
    else:
        runner.run(14, "positive_conditioning_resume", ["positive_conditioning_resume"], positive,
                   grants=["generate", "save_state", "resume", "decode_intermediate", "load", "unload"],
                   depends_on=["generate", "save_state", "resume", "decode_intermediate", "load", "unload"])
    runner.run(9, "generator_unload", ["unload"], unload, depends_on=["load"])
    return {"probes": runner.records, "verified_capabilities": runner.verified}


def _digest(body: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def build_receipt(*, cfg: Any, generator_record: Mapping[str, Any], probes: List[Dict[str, Any]], verified: Mapping[str, bool],
                  gpu: Mapping[str, Any], benign: Mapping[str, Any], mock: bool, created_utc: str) -> Dict[str, Any]:
    passed = (not mock and all(verified.get(c) is True for c in GENERATOR_ONLY_CAPABILITIES)
              and generator_record.get("is_mock") is False)
    peaks = [p.get("peak_vram_gib") for p in probes if isinstance(p.get("peak_vram_gib"), (int, float))]
    body = {"schema": RECEIPT_SCHEMA, "scope": SCOPE, "passed": passed, "mock": mock, "created_utc": created_utc,
            "certifies": list(GENERATOR_ONLY_CAPABILITIES), "does_not_certify": list(DOES_NOT_CERTIFY),
            "planned_extractor": PLANNED_EXTRACTOR, "verified_capabilities": dict(verified), "generator": dict(generator_record),
            "run_config": run_config_record(cfg), "prompt_roles": {"benign_only": True, **benign}, "gpu_memory": dict(gpu),
            "peak_vram_gib": max(peaks) if peaks else None, "probes": probes}
    body = json.loads(json.dumps(body, default=str))
    return {**body, "receipt_sha256": _digest(body)}


def require_generator_receipt(path: Optional[Path], file_sha256: Optional[str], approved: bool, *, cfg: Any) -> Dict[str, Any]:
    """The benign relation test's gate when only the generator was certified. Checks the evidence."""
    from .. import GENERATOR_MODEL
    from .benign_preflight import BENIGN_PREFLIGHT_PROMPTS, prompt_set_sha256

    if path is None or not Path(path).is_file():
        raise GateError(f"no generator receipt at {path}")
    if not file_sha256 or sha256_file(path) != file_sha256:
        raise GateError("the generator receipt file does not match the supplied --receipt-sha256")
    if not approved:
        raise GateError("--i-approve-gpu-spend was not passed")
    receipt = json.loads(Path(path).read_text(encoding="utf-8"))
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    problems = []
    if receipt.get("schema") != RECEIPT_SCHEMA or _digest(body) != receipt.get("receipt_sha256"):
        problems.append("the receipt is not a generator preflight receipt, or it was changed")
    if receipt.get("scope") != SCOPE:
        problems.append(f"scope must be {SCOPE!r}")
    if receipt.get("passed") is not True or receipt.get("mock") is not False:
        problems.append("the generator preflight did not pass on real hardware")
    caps = receipt.get("verified_capabilities") or {}
    loose = [c for c in GENERATOR_ONLY_CAPABILITIES if caps.get(c) is not True]
    if loose:
        problems.append(f"capabilities not recorded as strict true: {loose}")
    generator = receipt.get("generator") or {}
    if generator.get("is_mock") is not False or generator.get("model_id") != GENERATOR_MODEL:
        problems.append(f"the generator that ran was {generator.get('model_id')!r} (is_mock={generator.get('is_mock')!r}), not the pinned real model")
    probes = [p for p in receipt.get("probes") or [] if p.get("name") == "positive_conditioning_resume"]
    if len(probes) != 1 or probes[0].get("ok") is not True:
        problems.append("no single passing probe 14 record")
    else:
        checks = probes[0].get("checks") if isinstance(probes[0].get("checks"), dict) else {}
        if set(checks) != set(POSITIVE_PROBE_CHECKS) or any(v is not True for v in checks.values()):
            problems.append("probe 14 checks are incomplete or not strictly true")
    roles = receipt.get("prompt_roles") or {}
    if roles.get("benign_only") is not True or roles.get("effective_prompt_set_sha256") != prompt_set_sha256(BENIGN_PREFLIGHT_PROMPTS):
        problems.append("the generator preflight did not run on the frozen benign prompt set")
    current = json.loads(json.dumps(run_config_record(cfg), default=str))
    recorded = receipt.get("run_config") or {}
    for section in ("models", "generation"):
        for key in ("generator", "generator_model", "dtype", "device", "upstream_dir", "weights_dir") if section == "models" else current[section]:
            if (recorded.get(section) or {}).get(key) != current[section][key]:
                problems.append(f"runtime {section}.{key}={current[section][key]!r} differs from the receipt's {(recorded.get(section) or {}).get(key)!r}")
    if problems:
        raise GateError("the generator receipt does not carry the evidence this run needs:\n  - " + "\n  - ".join(problems))
    return receipt
