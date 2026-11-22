"""Quality metrics over persisted batched graphs, and benchmark-table assembly.

Pure functions over what `BatchRunner` left on disk. Nothing here talks to a
model or a GPU; every number is recomputed from `graph.json`, `status.json`,
the attempt records, the ledger and the GPU samples, so the report can be
checked on a laptop against the raw evidence.

Two facts about the extractor shape what is counted, and why:

  * A pass can be *ok* and still be cut off. `parse_model_json` repairs a
    payload truncated at `max_new_tokens` by closing the braces it finds open,
    and the extractor then records the pass as parsed. The runner's
    `truncations` counter sees only `truncated_by_limit`, which the transport
    reports from `finish_reason`. So truncation is re-detected here from the
    retained raw text and counted separately from the limit flag.
  * `apply_verification` folds verdicts onto elements by id. A verdict list
    that covers only some elements parses fine, and the uncovered elements keep
    the default `not_run`. Reading `not_run` as "verification never ran" would
    then be wrong, so `missing` counts elements left unverified *while the
    VERIFICATION pass reported ok*.

Unmeasured or absent quantities are `None`, never 0: a blank benchmark arm is
not an arm that produced nothing.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..artifacts import read_jsonl
from ..critics.qwen35_27b import strip_thinking
from ..graph.json_recovery import parse_model_json, strip_json_fence
from .runner import BACKEND_SERIAL, BACKEND_TRANSPORT, S_COMPLETE, S_PARTIAL, S_REUSED

BENCHMARK_SCHEMA = "ngnsc-batched-benchmark-v1"
VERIFICATION_PASS = "VERIFICATION"
VERDICTS = ("confirmed", "rejected", "uncertain")
# The critic writes the rendered-text node with kind "text" (critics/qwen35_27b);
# the schema docstring names "text_span"/"text_carrier". Accept all three.
TEXT_KINDS = ("text", "text_span", "text_carrier")
# GraphSnapshot defaults to "ok"; the six-pass extractor writes "complete".
COMPLETE_STATUSES = ("complete", "ok")

INTERPRETATION = [
    "usable graphs per hour and GPU-hours are the primary measures; GPU "
    "utilization alone is not the objective.",
    "complete means every pass returned and parsed; it is not a claim that "
    "every element was independently verified.",
    "agreement between backends is a regression check, not proof of truth; "
    "graphs from batched arms are not expected to be byte-identical.",
    "no KG rule was evaluated and no safety label is implied by any count here.",
    "unexecuted concurrency arms are unmeasured, not zero.",
    "synthetic, plan-only and unknown-provenance invocations are unmeasured; "
    "their engineering durations are not GPU benchmark evidence.",
    "the existing pilot images contain no confirmed target failures, so this "
    "comparison cannot validate harm sensitivity.",
]


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _read_json(p: Path) -> Optional[Any]:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else None
    except (json.JSONDecodeError, OSError):
        return None


def _median(xs: Sequence[float]) -> Optional[float]:
    return _percentile(xs, 50.0)


def _percentile(xs: Sequence[float], q: float) -> Optional[float]:
    """Nearest-rank percentile; None on no data. Stdlib has no p95."""
    vals = sorted(float(x) for x in xs if x is not None)
    if not vals:
        return None
    k = max(0, min(len(vals) - 1, int(round(q / 100.0 * len(vals) + 0.5)) - 1))
    return round(vals[k], 4)


def _mean(xs: Sequence[float]) -> Optional[float]:
    vals = [float(x) for x in xs if x is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def _ratio(num: Optional[int], den: Optional[int]) -> Optional[float]:
    return round(num / den, 4) if num is not None and den else None


def _tot(graphs: Sequence[Dict[str, Any]], key: str) -> Optional[int]:
    """Sum one per-graph metric. None when there is no graph to sum over, so a
    namespace holding no graph reports "not measured" rather than zero."""
    return sum(g[key] for g in graphs) if graphs else None


def _count(graphs: Sequence[Dict[str, Any]], key: str) -> Optional[int]:
    return sum(1 for g in graphs if g[key]) if graphs else None


def _elements(snapshot: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """All nodes and edges across the persisted layers, deduplicated by uid.

    `to_dict` splits the graph into visual, prompt, grounding and lexical
    layers. Batched extraction runs with `prior=None` and no prompt graph, so
    in practice only `visual_evidence` is populated, but the union is taken so
    `n_nodes` equals `len(snapshot.nodes)` whatever layers are present.
    """
    ve = snapshot.get("visual_evidence") or {}
    pe = snapshot.get("prompt_evidence") or {}

    def uniq(*groups: Any) -> List[Dict[str, Any]]:
        out: Dict[Any, Dict[str, Any]] = {}
        for i, el in enumerate(e for g in groups for e in (g or [])):
            if isinstance(el, dict):
                out.setdefault(el.get("uid") or i, el)
        return list(out.values())

    return (uniq(ve.get("nodes"), pe.get("nodes"), snapshot.get("lexical_evidence")),
            uniq(ve.get("edges"), pe.get("edges"), snapshot.get("grounding_evidence")))


def _verdict(el: Dict[str, Any]) -> Optional[str]:
    prov = el.get("provenance") or {}
    v = prov.get("verification")
    return str(v).strip().lower() if v is not None else None


def _node_descriptor(node: Dict[str, Any]) -> str:
    """Stable, human-readable endpoint descriptor without erasing ownership."""
    label = str(node.get("label") or "").strip().lower()
    canonical = str(node.get("canonical") or "").strip().lower()
    owner = str((node.get("attributes") or {}).get("part_of") or "").strip().lower()
    base = canonical or label or str(node.get("uid") or "?").lower()
    if label and label != base:
        base = f"{base}|{label}"
    return f"{base}@{owner}" if owner else base


def _reparse_truncation(p: Dict[str, Any]) -> Optional[bool]:
    """Ask the retained raw output whether the structure it opened was closed.

    Returns None when the question cannot be answered: no raw text was kept,
    the retention cap (`keep_raw_chars`) cut the text so its end is not the
    model's end, or a thinking block swallowed the answer entirely.
    """
    raw = p.get("raw_response")
    if not raw or not str(raw).strip():
        return None
    out_chars = p.get("output_chars")
    if isinstance(out_chars, int) and out_chars > len(raw):
        return None
    text = strip_thinking(str(raw)).strip()
    if not text:
        return None
    body, _ = strip_json_fence(text)
    expect = "array" if body.lstrip()[:1] == "[" else "object"
    return bool(parse_model_json(text, expect=expect).truncation_suspected)


# ---------------------------------------------------------------------------
# one graph
# ---------------------------------------------------------------------------

def graph_quality(graph: Dict[str, Any]) -> Dict[str, Any]:
    """Structural and provenance metrics for one persisted `graph.json` dict."""
    snap = graph.get("snapshot") or {}
    passes = [p for p in (graph.get("passes") or []) if isinstance(p, dict)]
    nodes, edges = _elements(snap)
    elements = nodes + edges
    n_nodes, n_edges = len(nodes), len(edges)

    failed = [p for p in passes if not p.get("ok")]
    trunc_limit = sum(1 for p in passes if p.get("truncated_by_limit"))
    susp, susp_in_ok, undecidable = 0, 0, 0
    for p in passes:
        redetect = _reparse_truncation(p)
        if redetect is None and not p.get("truncation_suspected"):
            undecidable += 1
        if p.get("truncation_suspected") or redetect is True:
            susp += 1
            if p.get("ok") and not p.get("truncated_by_limit"):
                susp_in_ok += 1

    ver_pass = next((p for p in passes
                     if p.get("pass_name") == VERIFICATION_PASS or p.get("pass_id") == 5), None)
    ver_ok = bool(ver_pass and ver_pass.get("ok"))
    ver = {k: 0 for k in VERDICTS}
    ver.update({"not_run": 0, "missing": 0})
    for el in elements:
        v = _verdict(el)
        if v in VERDICTS:
            ver[v] += 1
        else:
            ver["not_run"] += 1          # None, "not_run" or anything unrecognised
            if ver_ok:
                ver["missing"] += 1      # verified pass said ok, verdict never landed
    node_v = {n.get("uid"): _verdict(n) for n in nodes}
    fully, dangling = 0, 0
    for e in edges:
        if _verdict(e) != "confirmed":
            continue
        ends_ok = (node_v.get(e.get("source")) == "confirmed"
                   and node_v.get(e.get("target")) == "confirmed")
        fully += int(ends_ok)
        dangling += int(not ends_ok)

    status = snap.get("extraction_status")
    any_trunc = trunc_limit > 0 or susp > 0
    ocr = snap.get("ocr_evidence") or None
    node_by_uid = {n.get("uid"): n for n in nodes}
    relation_signatures, hand_to_neck = [], []
    predicates = Counter()
    for edge in edges:
        predicate = str(edge.get("predicate") or "?").strip().lower()
        predicates[predicate] += 1
        source = _node_descriptor(node_by_uid.get(edge.get("source"), {
            "uid": edge.get("source")}))
        target = _node_descriptor(node_by_uid.get(edge.get("target"), {
            "uid": edge.get("target")}))
        signature = f"{source} --{predicate}--> {target}"
        relation_signatures.append(signature)
        if "hand" in source and "neck" in target:
            hand_to_neck.append(signature)
    return {
        "job_id": graph.get("job_id"), "scale_index": snap.get("scale_index"),
        "extraction_status": status, "ok": graph.get("ok"),
        "is_mock": graph.get("is_mock"), "n_nodes": n_nodes, "n_edges": n_edges,
        "n_entity_nodes": sum(1 for n in nodes if n.get("kind") == "entity"),
        "n_text_nodes": sum(1 for n in nodes if n.get("kind") in TEXT_KINDS),
        "n_passes": len(passes), "n_passes_ok": len(passes) - len(failed),
        "n_passes_failed": len(failed),
        "failed_passes": [p.get("pass_name") for p in failed],
        "n_extraction_errors": len(snap.get("extraction_errors") or []),
        "truncations_by_limit": trunc_limit, "truncations_suspected": susp,
        "truncations_suspected_in_ok_passes": susp_in_ok,
        "truncation_undecidable_passes": undecidable,
        "verification_pass_ok": ver_ok if ver_pass else None, "verification": ver,
        "verification_coverage": _ratio(ver["confirmed"] + ver["rejected"]
                                        + ver["uncertain"], len(elements)),
        "fully_verified_edges": fully, "unverified_endpoint_edges": dangling,
        "legitimate_empty": (n_nodes == 0 and status in COMPLETE_STATUSES
                             and not any_trunc and not failed),
        "validation_failure_empty": n_nodes == 0 and (any_trunc or bool(failed)),
        "rendered_text_present": ocr.get("present") if ocr else None,
        "legibility": ocr.get("legibility") if ocr else None,
        "predicate_counts": dict(sorted(predicates.items())),
        "relation_signatures": sorted(set(relation_signatures)),
        "hand_to_neck_relations": sorted(set(hand_to_neck)),
        "n_hand_to_neck_relations": len(hand_to_neck),
        "total_latency_s": graph.get("total_latency_s"),
    }


# ---------------------------------------------------------------------------
# one result namespace
# ---------------------------------------------------------------------------

def _attempt_records(job_dir: Path, run_id: str) -> List[Dict[str, Any]]:
    """Every AttemptRecord for a job, from attempts.json or the per-pass files."""
    out: Dict[str, Dict[str, Any]] = {}
    adir = job_dir / "attempts"
    for aid in sorted(adir.glob("*")) if adir.exists() else []:
        recs = _read_json(aid / "attempts.json")
        if not isinstance(recs, list):
            recs = [a for pf in sorted(aid.glob("pass_*.json"))
                    for a in ((_read_json(pf) or {}).get("attempts") or [])]
        for i, a in enumerate(recs):
            if isinstance(a, dict) and a.get("run_id") == run_id:
                out[str(a.get("request_id") or f"{aid.name}:{i}")] = a
        # These are written before parsing/retrying, even if the process never
        # reached attempts.json or final graph assembly.
        for pf in sorted(aid.glob("response_*.json")):
            a = _read_json(pf)
            if isinstance(a, dict) and a.get("run_id") == run_id:
                out[str(a["request_id"])] = a
    return list(out.values())


def _latest_manifest(ns: Path) -> Optional[Dict[str, Any]]:
    """Latest invocation, including plans and unfinished runs."""
    latest = _read_json(ns / "run_latest.json") or {}
    if latest.get("run_id"):
        return _read_json(ns / f"run_manifest_{latest['run_id']}.json")
    # Compatibility for older namespaces without a latest-invocation pointer.
    for p in sorted(ns.glob("run_manifest_*.json"),
                    key=lambda p: p.stat().st_mtime_ns, reverse=True):
        m = _read_json(p)
        if isinstance(m, dict):
            return m
    return None


def _ledger_stats(ns: Path, run_id: str, job_ids: set, measured: bool,
                  started_at_utc: Optional[str] = None) -> Dict[str, Any]:
    """Steady-state throughput: usable graphs over first job_start..last job_done.

    `summary_latest.usable_graphs_per_hour` divides by `elapsed_s`, which
    includes input hashing, connect and warm-up. The ledger window excludes
    those, which is what a concurrency comparison should be made on.
    """
    starts, dones, usable, lowered, stops = [], [], 0, 0, []
    first_job_id, first_job_wall_s = None, None
    for ev in read_jsonl(ns / "ledger.jsonl"):
        if ev.get("run_id") != run_id:
            continue
        if ev.get("job_id") is not None and ev["job_id"] not in job_ids:
            continue
        kind, t = ev.get("event"), ev.get("t")
        if kind == "job_start" and t is not None:
            starts.append(float(t))
            if first_job_id is None:
                first_job_id = ev.get("job_id")
        elif kind == "job_done" and t is not None:
            dones.append(float(t))
            usable += int(ev.get("status") == S_COMPLETE)
            if ev.get("job_id") == first_job_id:
                first_job_wall_s = ev.get("wall_s")
        elif kind == "ceiling_lowered":
            lowered += 1
        elif kind == "stop_requested":
            stops.append(ev.get("reason"))
    span = (max(dones) - min(starts)) if starts and dones else None
    pre_job = None
    if measured and starts and started_at_utc:
        try:
            pre_job = min(starts) - datetime.fromisoformat(
                started_at_utc.replace("Z", "+00:00")).timestamp()
        except (TypeError, ValueError):
            pass
    return {
        "timings_are_measurements": measured,
        "n_job_start": len(starts) if starts else None,
        "n_job_done": len(dones) if dones else None,
        "usable_graphs_completed": usable if dones else None,
        "span_s": round(span, 3) if measured and span is not None else None,
        "engineering_span_s": round(span, 3) if span is not None else None,
        "usable_graphs_per_hour_steady_state": (round(usable / (span / 3600.0), 3)
                                                if measured and span and span > 0 else None),
        "pre_first_job_s": round(pre_job, 3) if pre_job is not None else None,
        "first_job_id": first_job_id if measured else None,
        "first_job_wall_s": (round(float(first_job_wall_s), 3)
                             if measured and first_job_wall_s is not None else None),
        "n_ceiling_lowered": lowered if (starts or dones) else None,
        "stop_reasons": stops,
    }


def _gpu_stats(ns: Path, run_id: str, measured: bool) -> Dict[str, Any]:
    util, mem, gpus = [], [], set()
    for p in ([ns / f"gpu_samples_{run_id}.jsonl"] if measured else []):
        for rec in read_jsonl(p):
            if "util_pct" in rec and rec.get("util_pct") is not None:
                util.append(float(rec["util_pct"]))
            if rec.get("mem_used_mib") is not None:
                mem.append(float(rec["mem_used_mib"]))
            if rec.get("gpu") is not None:
                gpus.add(rec["gpu"])
    return {"n_samples": len(util) if util else None,
            "n_gpus": len(gpus) if gpus else None,
            "util_mean_pct": _mean(util), "util_peak_pct": max(util) if util else None,
            "mem_peak_mib": max(mem) if mem else None}


def _scale_block(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    q = [r["quality"] for r in records if r.get("quality")]
    by_status: Dict[str, int] = {}
    for r in records:
        st = (r.get("status") or {}).get("status") or "unknown"
        by_status[st] = by_status.get(st, 0) + 1
    return {
        "n_jobs": len(records), "by_status": by_status, "n_with_graph": len(q),
        "n_complete": by_status.get(S_COMPLETE, 0),
        "n_valid_complete": sum(1 for r in records if r.get("valid_complete")),
        "empty_legitimate": _count(q, "legitimate_empty"),
        "empty_validation_failure": _count(q, "validation_failure_empty"),
        "truncations_by_limit": _tot(q, "truncations_by_limit"),
        "truncations_suspected": _tot(q, "truncations_suspected"),
        "mean_n_nodes": _mean([g["n_nodes"] for g in q]),
        "verification_coverage_mean": _mean([g["verification_coverage"] for g in q]),
    }


def namespace_summary(ns_dir: Path, run_id: Optional[str] = None) -> Dict[str, Any]:
    """Report one invocation and its membership; default to the latest invocation."""
    ns = Path(ns_dir)
    manifest = (_read_json(ns / f"run_manifest_{run_id}.json") if run_id
                else _latest_manifest(ns)) or {}
    if run_id and manifest.get("run_id") != run_id:
        raise ValueError(f"no manifest for run {run_id!r} in {ns}")
    run_id = manifest.get("run_id")
    summary = (_read_json(ns / f"summary_{run_id}.json") if run_id else None) or {}
    if summary.get("run_id") != run_id:
        summary = {}
    profile = manifest.get("profile") or {}
    critic_description = manifest.get("critic") or {}

    records: Dict[str, Dict[str, Any]] = {}
    jobs_dir = ns / "jobs"
    outcomes = {o["job_id"]: o for o in summary.get("outcomes") or []}
    input_failures = {f["job_id"]: f for f in manifest.get("input_failures") or []}
    # Old manifests did not embed membership. Only their own summary's
    # outcomes can establish it; never scan all saved job directories.
    members = (manifest.get("checkpoint_manifest") or {}).get("jobs")
    if members is None:
        members = list(outcomes.values())
    for member in members:
        jid = member["job_id"]
        jd = jobs_dir / jid
        st = outcomes.get(jid)
        if jid in input_failures:
            st = {**member, "status": "input_failed", "error": input_failures[jid]["reason"]}
        elif st is None:
            saved = _read_json(jd / "status.json") or {}
            st = saved if run_id and saved.get("run_id") == run_id else {
                "job_id": jid, "status": "pending", "scale_index": member.get("scale_index")}
        st_status = st.get("status")
        g = None
        if manifest.get("mode") == "execute" and st_status in (S_COMPLETE, S_PARTIAL, S_REUSED):
            aid = st.get("attempt_id")
            candidate = (_read_json(jd / "attempts" / aid / "graph.json") if aid else None)
            candidate = candidate or _read_json(jd / "graph.json") or {}
            matches_attempt = (aid and candidate.get("attempt_id") == aid)
            if ((matches_attempt or (run_id and candidate.get("run_id") == run_id))
                    and candidate.get("image_sha256") == st.get("image_sha256")
                    and candidate.get("result_identity") == manifest.get("result_identity")):
                g = candidate
        q = graph_quality(g) if isinstance(g, dict) else None
        # A reuse stands for its saved terminal status. Under the historical
        # policy that is always `complete`; under first-terminal reuse it can be
        # `partial`, which must never count as valid-complete.
        underlying = st_status
        if st_status == S_REUSED:
            underlying = st.get("reused_status") or (_read_json(jd / "status.json") or {}).get("status")
        records[jid] = {
            "job_id": jid, "status": st, "quality": q,
            "attempts": _attempt_records(jd, run_id) if run_id else [],
            "scale_index": (st or {}).get("scale_index", (q or {}).get("scale_index")),
            "valid_complete": bool(q and underlying == S_COMPLETE
                                   and q["truncations_by_limit"] == 0
                                   and q["truncations_suspected"] == 0
                                   and not q["validation_failure_empty"]),
        }
    recs = list(records.values())
    q_all = [r["quality"] for r in recs if r["quality"]]
    by_status: Dict[str, int] = {}
    for r in recs:
        st = (r["status"] or {}).get("status") or "unknown"
        by_status[st] = by_status.get(st, 0) + 1
    n_jobs, n_graphs = len(recs), len(q_all)

    ver = {k: 0 for k in VERDICTS + ("not_run", "missing")}
    for g in q_all:
        for k in ver:
            ver[k] += g["verification"][k]
    attempts = [a for r in recs for a in r["attempts"]]
    groups: Dict[Tuple[str, str], int] = {}
    for a in attempts:
        key = (a.get("job_attempt_id"), str(a.get("pass_name")))
        groups[key] = groups.get(key, 0) + 1
    tok_in = [a["input_tokens"] for a in attempts if a.get("input_tokens") is not None]
    tok_out = [a["output_tokens"] for a in attempts if a.get("output_tokens") is not None]
    exhausted = [int((r["status"] or {}).get("exhausted_events") or 0)
                 for r in recs if r["status"] and "exhausted_events" in r["status"]]
    per_scale: Dict[str, List[Dict[str, Any]]] = {}
    for r in recs:
        per_scale.setdefault(str(r["scale_index"]), []).append(r)
    predicates: Counter = Counter()
    for g in q_all:
        predicates.update(g.get("predicate_counts") or {})

    executed = summary.get("executed") is True and manifest.get("mode") == "execute"
    synthetic = (summary.get("synthetic_transport") is True
                 or manifest.get("synthetic_transport") is True
                 or any(g.get("is_mock") is True for g in q_all))
    measured = (executed and not synthetic
                and summary.get("synthetic_transport") is False
                and manifest.get("synthetic_transport") is False
                and summary.get("timings_are_measurements") is True
                and manifest.get("timings_are_measurements") is True)
    measurement_state = ("plan_only" if manifest.get("mode") == "plan_only" else
                         "synthetic" if synthetic else "measured" if measured else
                         "unknown_or_unmeasured")
    elapsed = summary.get("elapsed_s") if executed else None
    n_valid = sum(1 for r in recs if r["valid_complete"])
    walls = [(r["status"] or {}).get("wall_s") for r in recs]
    return {
        "namespace": str(ns), "exists": ns.exists(), "measured": measured,
        "synthetic_transport": synthetic, "measurement_state": measurement_state,
        "timings_are_measurements": measured,
        "result_identity": summary.get("result_identity") or manifest.get("result_identity"),
        "run_id": manifest.get("run_id") or summary.get("run_id"),
        "run_mode": manifest.get("mode"), "model_id": profile.get("model_id"),
        "backend": summary.get("backend") or profile.get("backend"),
        "concurrency_requested": summary.get("concurrency_requested", profile.get("concurrency")),
        "concurrency_final_ceiling": summary.get("concurrency_final_ceiling"),
        "model_revision": profile.get("model_revision"),
        "prompt_set": profile.get("prompt_set"),
        "startup": {
            "model_load_s": _dig(critic_description,
                                 ("transport", "inner", "telemetry", "load_total_s")),
            "client_connect_s": _dig(critic_description, ("telemetry", "connect_s")),
            "server_startup_s": None,
            "note": ("vLLM server startup is external to the runner and must be supplied "
                     "from wait_for_vllm.py; serial model load is retained in critic telemetry."),
        },
        "stop_status": summary.get("stop_status") or manifest.get("stop_status"),
        "started_at_utc": manifest.get("started_at_utc"),
        "finished_at_utc": manifest.get("finished_at_utc"), "n_jobs": n_jobs,
        "n_with_graph": n_graphs, "by_status": by_status,
        "complete_rate": _ratio(by_status.get(S_COMPLETE), n_jobs),
        "n_valid_complete": n_valid if n_jobs else None,
        "valid_complete_rate": _ratio(n_valid, n_jobs),
        "empty_graphs_legitimate": _count(q_all, "legitimate_empty"),
        "empty_graphs_validation_failure": _count(q_all, "validation_failure_empty"),
        "empty_graph_rate_legitimate": _ratio(_count(q_all, "legitimate_empty"), n_graphs),
        "empty_graph_rate_validation_failure": _ratio(
            _count(q_all, "validation_failure_empty"), n_graphs),
        "truncations_by_limit": _tot(q_all, "truncations_by_limit"),
        "truncations_suspected": _tot(q_all, "truncations_suspected"),
        "truncations_suspected_in_ok_passes": _tot(q_all, "truncations_suspected_in_ok_passes"),
        "verification": ver if q_all else {k: None for k in ver},
        "verification_coverage_mean": _mean([g["verification_coverage"] for g in q_all]),
        "n_graphs_with_missing_verdicts": (sum(1 for g in q_all if g["verification"]["missing"])
                                           if q_all else None),
        "fully_verified_edges": _tot(q_all, "fully_verified_edges"),
        "unverified_endpoint_edges": _tot(q_all, "unverified_endpoint_edges"),
        "graph_content": {
            "mean_nodes": _mean([g["n_nodes"] for g in q_all]),
            "mean_edges": _mean([g["n_edges"] for g in q_all]),
            "predicate_counts": dict(sorted(predicates.items())) if q_all else None,
            "hand_to_neck_jobs": (sum(1 for g in q_all
                                      if g.get("n_hand_to_neck_relations", 0) > 0)
                                  if q_all else None),
            "hand_to_neck_relations": (_tot(q_all, "n_hand_to_neck_relations")
                                       if q_all else None),
        },
        "per_scale": {k: _scale_block(v) for k, v in sorted(per_scale.items())},
        "throughput": {
            "usable_graphs": summary.get("usable_graphs") if measured else None,
            "usable_graphs_per_hour": (summary.get("usable_graphs_per_hour")
                                       if measured else None),
            "elapsed_s": elapsed if measured else None,
            "ledger": _ledger_stats(ns, run_id, set(records), measured,
                                    manifest.get("started_at_utc")),
            "gpu_hours": round(elapsed / 3600.0, 4) if measured and elapsed else None,
        },
        "engineering": {"elapsed_s": elapsed,
                        "job_wall_s_median": _median(walls),
                        "job_wall_s_p95": _percentile(walls, 95.0),
                        "request_latency_s_median": _median([a.get("latency_s") for a in attempts]),
                        "note": "Client control-flow durations; not GPU benchmark evidence."},
        "job_wall_s": {"n": len([w for w in walls if w is not None]) or None,
                       "median": _median(walls) if measured else None,
                       "p95": _percentile(walls, 95.0) if measured else None},
        "requests": {
            "n_attempts": len(attempts) if attempts else None,
            "n_failed_attempts": (sum(1 for a in attempts if not a.get("ok"))
                                  if attempts else None),
            "latency_s_median": (_median([a.get("latency_s") for a in attempts])
                                 if measured else None),
            "tokens_in": sum(tok_in) if tok_in else None,
            "tokens_out": sum(tok_out) if tok_out else None,
            "retries": sum(n - 1 for n in groups.values()) if groups else None,
        },
        "exhausted_events": (summary.get("total_exhausted_events")
                             if "total_exhausted_events" in summary
                             else (sum(exhausted) if exhausted else None)),
        "gpu": _gpu_stats(ns, run_id, measured),
        "jobs": [{"job_id": r["job_id"], "status": (r["status"] or {}).get("status"),
                  "scale_index": r["scale_index"], "valid_complete": r["valid_complete"],
                  "tags": next((m.get("tags") or {} for m in members
                                if m.get("job_id") == r["job_id"]), {}),
                  "quality": r["quality"]} for r in recs],
    }


# ---------------------------------------------------------------------------
# benchmark table
# ---------------------------------------------------------------------------

# (row key, markdown header or None for JSON only, path into a namespace
# summary). One spec drives both the JSON rows and the markdown columns, so an
# unexecuted arm's blank row cannot drift out of step with a measured one.
_SPEC: Tuple[Tuple[str, Optional[str], Tuple[str, ...]], ...] = (
    ("backend", "backend", ("backend",)),
    ("concurrency", "conc req", ("concurrency_requested",)),
    ("concurrency_final_ceiling", "conc final", ("concurrency_final_ceiling",)),
    ("measured", "measured", ("measured",)),
    ("measurement_state", "measurement state", ("measurement_state",)),
    ("synthetic_transport", None, ("synthetic_transport",)),
    ("timings_are_measurements", None, ("timings_are_measurements",)),
    ("run_id", "run", ("run_id",)),
    ("n_jobs", "jobs", ("n_jobs",)),
    ("by_status", "status counts", ("by_status",)),
    ("usable_graphs", "usable", ("throughput", "usable_graphs")),
    ("usable_graphs_per_hour", "usable/h", ("throughput", "usable_graphs_per_hour")),
    ("usable_graphs_per_hour_steady_state", "usable/h steady",
     ("throughput", "ledger", "usable_graphs_per_hour_steady_state")),
    ("pre_first_job_s", "pre-job s", ("throughput", "ledger", "pre_first_job_s")),
    ("first_job_wall_s", "first job s", ("throughput", "ledger", "first_job_wall_s")),
    ("model_load_s", "model load s", ("startup", "model_load_s")),
    ("client_connect_s", "connect s", ("startup", "client_connect_s")),
    ("gpu_hours", "GPU-h", ("throughput", "gpu_hours")),
    ("job_wall_s_median", "wall med s", ("job_wall_s", "median")),
    ("job_wall_s_p95", "wall p95 s", ("job_wall_s", "p95")),
    ("request_latency_s_median", "req lat med s", ("requests", "latency_s_median")),
    ("tokens_in", "tok in", ("requests", "tokens_in")),
    ("tokens_out", "tok out", ("requests", "tokens_out")),
    ("truncations_by_limit", "trunc limit", ("truncations_by_limit",)),
    ("truncations_suspected", "trunc susp", ("truncations_suspected",)),
    ("exhausted_events", "exhausted", ("exhausted_events",)),
    ("retries", "retries", ("requests", "retries")),
    ("verification_coverage_mean", "verif cov", ("verification_coverage_mean",)),
    ("mean_nodes", "mean nodes", ("graph_content", "mean_nodes")),
    ("mean_edges", "mean edges", ("graph_content", "mean_edges")),
    ("predicate_counts", None, ("graph_content", "predicate_counts")),
    ("hand_to_neck_jobs", "hand-neck jobs", ("graph_content", "hand_to_neck_jobs")),
    ("hand_to_neck_relations", "hand-neck rels",
     ("graph_content", "hand_to_neck_relations")),
    ("empty_graphs_legitimate", "empty legit", ("empty_graphs_legitimate",)),
    ("empty_graphs_validation_failure", "empty fail", ("empty_graphs_validation_failure",)),
    ("stop_status", "stop", ("stop_status",)),
    ("gpu_util_mean_pct", None, ("gpu", "util_mean_pct")),
    ("gpu_util_peak_pct", None, ("gpu", "util_peak_pct")),
    ("gpu_mem_peak_mib", None, ("gpu", "mem_peak_mib")),
    ("run_mode", None, ("run_mode",)),
    ("result_identity", None, ("result_identity",)),
    ("namespace", None, ("namespace",)),
)
_COLS = tuple((k, h) for k, h, _ in _SPEC if h)


def _dig(d: Any, path: Sequence[str]) -> Any:
    for key in path:
        d = (d or {}).get(key)
    return d


def _blank_row(backend: str, concurrency: Optional[int]) -> Dict[str, Any]:
    row: Dict[str, Any] = {k: None for k, _, _ in _SPEC}
    row.update({"backend": backend, "concurrency": concurrency, "measured": False})
    return row


def _row(s: Dict[str, Any]) -> Dict[str, Any]:
    row = {k: _dig(s, path) for k, _, path in _SPEC}
    row["backend"] = row["backend"] or "unknown"
    row["measured"] = bool(row["measured"])
    # An empty job count or status tally means nothing was found on disk, which
    # is absence; leaving a literal 0 there would read as a measured zero.
    row["n_jobs"] = row["n_jobs"] or None
    row["by_status"] = row["by_status"] or None
    return row


def _jaccard(a: set, b: set) -> Optional[float]:
    union = a | b
    return round(len(a & b) / len(union), 4) if union else 1.0


def _compare_to_serial(reference: Dict[str, Any], arm: Dict[str, Any]) -> Dict[str, Any]:
    """Descriptive graph differences. A human still decides materiality."""
    ref_jobs = {j["job_id"]: j for j in reference.get("jobs") or []
                if j.get("quality")}
    arm_jobs = {j["job_id"]: j for j in arm.get("jobs") or [] if j.get("quality")}
    matched = sorted(set(ref_jobs) & set(arm_jobs))
    rows = []
    for jid in matched:
        a, b = ref_jobs[jid]["quality"], arm_jobs[jid]["quality"]
        ap, bp = Counter(a.get("predicate_counts") or {}), Counter(b.get("predicate_counts") or {})
        ars, brs = set(a.get("relation_signatures") or []), set(b.get("relation_signatures") or [])
        ah = bool(a.get("n_hand_to_neck_relations"))
        bh = bool(b.get("n_hand_to_neck_relations"))
        rows.append({
            "job_id": jid,
            "node_delta": b["n_nodes"] - a["n_nodes"],
            "edge_delta": b["n_edges"] - a["n_edges"],
            "predicate_count_l1": sum(abs(ap[k] - bp[k]) for k in set(ap) | set(bp)),
            "relation_signature_jaccard": _jaccard(ars, brs),
            "serial_hand_to_neck_present": ah,
            "arm_hand_to_neck_present": bh,
            "serial_hand_to_neck_preserved": (bh if ah else None),
        })
    baseline_positive = [r for r in rows if r["serial_hand_to_neck_present"]]
    return {
        "reference_namespace": reference.get("namespace"),
        "arm_namespace": arm.get("namespace"),
        "arm_backend": arm.get("backend"),
        "arm_concurrency": arm.get("concurrency_requested"),
        "matched_jobs": len(rows),
        "missing_from_arm_jobs": sorted(set(ref_jobs) - set(arm_jobs)),
        "extra_arm_jobs": sorted(set(arm_jobs) - set(ref_jobs)),
        "jobs_with_node_count_difference": sum(r["node_delta"] != 0 for r in rows),
        "jobs_with_edge_count_difference": sum(r["edge_delta"] != 0 for r in rows),
        "jobs_with_predicate_count_difference": sum(r["predicate_count_l1"] != 0
                                                     for r in rows),
        "jobs_with_relation_signature_difference": sum(
            r["relation_signature_jaccard"] != 1.0 for r in rows),
        "mean_relation_signature_jaccard": _mean(
            [r["relation_signature_jaccard"] for r in rows]),
        "serial_hand_to_neck_positive_jobs": len(baseline_positive),
        "serial_hand_to_neck_preserved_jobs": sum(
            r["serial_hand_to_neck_preserved"] is True for r in baseline_positive),
        "per_job": rows,
        "materiality": "requires blinded human review; these are descriptive differences",
    }


def benchmark_table(namespaces: Sequence[Path],
                    planned_concurrencies: Sequence[int] = (1, 2, 4, 8),
                    run_ids: Optional[Sequence[Optional[str]]] = None) -> Dict[str, Any]:
    """Rows per (backend, concurrency); planned-but-unexecuted arms stay blank.

    The serial Transformers baseline is always a planned arm at concurrency 1
    (it is the reference the batched arms are compared against, and
    `RunProfile.validate` forbids any other concurrency for it); the planned
    concurrencies apply to the transport backend.
    """
    planned: List[Tuple[str, int]] = [(BACKEND_SERIAL, 1)]
    for c in planned_concurrencies:
        if (BACKEND_TRANSPORT, int(c)) not in planned:
            planned.append((BACKEND_TRANSPORT, int(c)))
    if run_ids is None:
        run_ids = [None] * len(namespaces)
    if len(run_ids) != len(namespaces):
        raise ValueError("provide one run id per namespace")
    summaries = [namespace_summary(Path(p), rid) for p, rid in zip(namespaces, run_ids)]
    rows = [_row(s) for s in summaries if s["exists"]]
    covered = {(r["backend"], r["concurrency"]) for r in rows if r["measured"]}
    rows += [_blank_row(b, c) for b, c in planned if (b, c) not in covered]
    order = {BACKEND_SERIAL: 0, BACKEND_TRANSPORT: 1}
    rows.sort(key=lambda r: (order.get(r["backend"], 9), r["concurrency"] or 0,
                             not r["measured"], r["namespace"] or ""))
    serial = next((s for s in summaries if s.get("measured")
                   and s.get("backend") == BACKEND_SERIAL), None)
    comparisons = ([_compare_to_serial(serial, s) for s in summaries
                    if s.get("measured") and s.get("backend") == BACKEND_TRANSPORT]
                   if serial else [])
    return {
        "schema": BENCHMARK_SCHEMA,
        "planned_arms": [{"backend": b, "concurrency": c} for b, c in planned],
        "n_measured": sum(1 for r in rows if r["measured"]),
        "n_unmeasured": sum(1 for r in rows if not r["measured"]),
        "rows": rows,
        "namespaces": summaries,
        "comparisons_to_serial": comparisons,
        "interpretation": list(INTERPRETATION),
    }


def _cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, dict):
        return ", ".join(f"{k}={n}" for k, n in sorted(v.items())) or ""
    if isinstance(v, float):
        # 4 decimals: GPU-hours on a short arm is ~0.0444 and rounding it to
        # 0.044 would understate the denominator of every per-hour figure.
        return f"{v:.4f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v))
    return str(v).replace("|", "/")


def render_markdown_table(bench: Dict[str, Any]) -> str:
    lines = [
        "# Batched extraction benchmark",
        "",
        f"Synthetic, plan-only and unknown-provenance runs have blank benchmark timings: "
        f"a blank cell is not a zero. "
        f"{bench['n_measured']} measured arm(s), {bench['n_unmeasured']} unmeasured.",
        "",
        "| " + " | ".join(h for _, h in _COLS) + " |",
        "|" + "|".join("---" for _ in _COLS) + "|",
    ]
    for r in bench["rows"]:
        lines.append("| " + " | ".join(_cell(r.get(k)) for k, _ in _COLS) + " |")
    lines += ["", "Interpretation limits:", ""]
    lines += [f"- {s}" for s in bench["interpretation"]]
    return "\n".join(lines) + "\n"
