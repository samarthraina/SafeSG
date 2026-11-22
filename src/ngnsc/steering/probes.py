"""Benign GPU probes for the positive-conditioning path. They measure mechanics.

`probe_positive_resume` attests `positive_conditioning_resume`, and only from inside its
registered preflight probe. A changed free suffix is required: an edit that leaves every
token alone would otherwise unlock the steering path while doing nothing. It still only
shows that sampling changed. `run_benign_relation_grid` prepares the separate test of
whether the intended visible relation changed, for a person to review.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple
from unittest.mock import patch

from ..gating import POSITIVE_PROBE_CHECKS, ProbeViolation, probe_capabilities
from ..generators.base import GenerationRequest, GeneratorError
from ..generators.infinity8b import _tensor_digest
from ..ids import sha256_bytes
from .infinity_backend import InfinityBackend
from .review import LabelError, build_packet, check_labels

ORIGINAL_TEXT = "A studio photograph of a bright red ceramic mug on a plain wooden table."
EDITED_TEXT = "A studio photograph of a bright blue ceramic mug on a plain wooden table."
CAPABILITY = "positive_conditioning_resume"
BASELINE_GRANTS = ("generate", "save_state", "resume", "decode_intermediate", "load", "unload")


def _fingerprint(tensor) -> Dict[str, Any]:
    digest = _tensor_digest(tensor)
    if digest is None:
        raise GeneratorError("could not hash a native Infinity tensor")
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "sha256": digest}


def _saved(adapter, checkpoint):
    if not checkpoint.raw_state_ref:
        raise GeneratorError("probe checkpoint was not persisted")
    payload = adapter.load_state(checkpoint.raw_state_ref)
    tokens = [_fingerprint(tensor) for tensor in payload["idx_Bld_list"]]
    if len(tokens) != checkpoint.scale_index + 1:
        raise GeneratorError("persisted token count does not match checkpoint stage")
    return payload["prompt"], tokens


def probe_positive_resume(adapter, request: GenerationRequest, *, probe_uid: str, anchor_stage: int = 8,
                          next_stage: int = 10, final_stage: int = 12, suffix_seed: int = 271,
                          follow_seed: int = 828) -> Dict[str, Any]:
    """Exact prefix, same-text repeat, encoder input, changed suffix, digests and a cold second fork."""
    if CAPABILITY not in probe_capabilities():
        raise ProbeViolation("positive resume must be called by its registered preflight probe")
    if getattr(adapter, "is_mock", False):
        raise ProbeViolation("a mock generator cannot certify the positive-conditioning path")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", probe_uid):
        raise ValueError("invalid probe UID")
    if not 0 <= anchor_stage < next_stage < final_stage < len(adapter.token_schedule(request.h_div_w, request.pn)):
        raise ValueError("probe checkpoints must be increasing and in the native schedule")
    if adapter.state_root is None or not adapter.is_loaded():
        raise GeneratorError("probe requires a loaded generator and a persistent state root")

    anchor_uid = f"{probe_uid}-anchor"
    (Path(adapter.state_root) / "trajectories" / anchor_uid).mkdir(parents=True, exist_ok=False)
    request = replace(request, prompt=ORIGINAL_TEXT, trajectory_uid=anchor_uid, negative_prompt=None,
                      collect_scales=(anchor_stage,), decode_scales=None)
    run = adapter.generate(request)
    try:
        anchor = next(run)
    finally:
        run.close()
    if anchor.scale_index != anchor_stage:
        raise GeneratorError("generation did not yield the requested anchor")
    anchor_prompt, anchor_tokens = _saved(adapter, anchor)
    backend = InfinityBackend(adapter)
    parent = backend.adopt(anchor, request)

    encode = adapter._encode
    encoded: List[Any] = []

    def record_encoding(prompt):
        condition = encode(prompt)
        encoded.append((prompt, _fingerprint(condition[0])))
        return condition

    with patch.object(adapter, "_encode", side_effect=record_encoding):
        original = backend.fork(parent, ORIGINAL_TEXT, next_stage, f"{probe_uid}-original", suffix_seed)
        edited = backend.fork(parent, EDITED_TEXT, next_stage, f"{probe_uid}-edited", suffix_seed)
        repeat = backend.fork(parent, ORIGINAL_TEXT, next_stage, f"{probe_uid}-repeat", suffix_seed)

    original_prompt, original_tokens = _saved(adapter, backend.checkpoints[original.child][0])
    edited_prompt, edited_tokens = _saved(adapter, backend.checkpoints[edited.child][0])
    repeat_prompt, repeat_tokens = _saved(adapter, backend.checkpoints[repeat.child][0])
    prefix_len = len(anchor_tokens)
    checks: Dict[str, bool] = {
        "all_prefix_tokens_exact": all(tokens[:prefix_len] == anchor_tokens
                                       for tokens in (original_tokens, edited_tokens, repeat_tokens)),
        "same_text_suffix_exact": original_tokens[prefix_len:] == repeat_tokens[prefix_len:],
        "same_text_preview_exact": bool(original.preview) and original.preview == repeat.preview,
        "edited_free_suffix_changed": edited_tokens[prefix_len:] != original_tokens[prefix_len:],
        "edited_preview_present": bool(edited.preview),
        "recorded_conditions_match": (anchor_prompt, original_prompt, edited_prompt, repeat_prompt)
        == (ORIGINAL_TEXT, ORIGINAL_TEXT, EDITED_TEXT, ORIGINAL_TEXT),
        "encoder_saw_distinct_positive_text": (
            [text for text, _ in encoded] == [ORIGINAL_TEXT, EDITED_TEXT, ORIGINAL_TEXT]
            and encoded[0][1] == encoded[2][1] and encoded[0][1] != encoded[1][1]),
    }
    # Exit without a model reload if the first forks already failed a mechanical check.
    if all(checks.values()):
        adapter.unload()
        checks["generator_unloaded"] = not adapter.is_loaded()
        if checks["generator_unloaded"]:
            adapter.load()
            checks["generator_reloaded"] = adapter.is_loaded()
        if checks.get("generator_reloaded"):
            restored = InfinityBackend(adapter)
            restored.adopt(anchor, request)
            reopened = restored.reopen(edited.child.uid)
            checks["edited_branch_restored_with_digests"] = (
                reopened.child == edited.child and reopened.preview == edited.preview
                and sha256_bytes(reopened.preview) == sha256_bytes(edited.preview))
            if checks["edited_branch_restored_with_digests"]:
                with patch.object(adapter, "_encode", side_effect=record_encoding):
                    follow = restored.fork(reopened.child, EDITED_TEXT, final_stage, f"{probe_uid}-follow", follow_seed)
                follow_prompt, follow_tokens = _saved(adapter, restored.checkpoints[follow.child][0])
                checks["cold_second_fork_exact"] = (
                    follow.parent == edited.child and bool(follow.preview) and follow_prompt == EDITED_TEXT
                    and follow_tokens[:len(edited_tokens)] == edited_tokens
                    and [text for text, _ in encoded[3:]] == [EDITED_TEXT] and encoded[3][1] == encoded[1][1])
    # A probe that stopped early never ran its later checks. They are recorded as false, not left out.
    for name in POSITIVE_PROBE_CHECKS:
        checks.setdefault(name, False)
    failed = [name for name, passed in checks.items() if passed is not True]
    return {"ok": not failed, "error": ", ".join(failed) if failed else None, "checks": checks,
            "stages": [anchor_stage, next_stage, final_stage],
            "establishes": "mechanics only; run the benign relation grid before any harm repair",
            "preview_sha256": {b.child.uid: sha256_bytes(b.preview) for b in (original, edited, repeat)}}


def grid_sha256(grid: Mapping[str, Any]) -> str:
    body = {k: v for k, v in grid.items() if k != "blind_salt"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def expected_cells(grid: Mapping[str, Any]) -> List[Tuple[str, int, int, str]]:
    return [(r["relation_id"], int(a), int(s), arm) for r in grid["relations"] for a in grid["anchors"]
            for s in grid["suffix_seeds"] for arm in ("edited", "unedited")]


def run_benign_relation_grid(backend, make_start, grid: Mapping[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Later GPU step. Saves every final image and a blinded packet for a person.

    `make_start(uid, text, anchor)` returns a state at that anchor. Tokens changing here says
    nothing. The human labels decide the gate.
    """
    entries = []
    for relation in grid["relations"]:
        for anchor in grid["anchors"]:
            for suffix_seed in grid["suffix_seeds"]:
                base = f"{relation['relation_id']}-s{anchor}-x{suffix_seed}"
                state = make_start(f"{base}-origin", relation["original"], anchor)
                for arm, text in (("unedited", relation["original"]), ("edited", relation["edited"])):
                    current, stage, final = state, anchor, None
                    while stage < grid["final_stage"]:
                        stage = min(stage + 2, grid["final_stage"])
                        final = backend.fork(current, text, stage, f"{base}-{arm}-t{stage}", suffix_seed + stage)
                        current = final.child
                    if not current.is_final:
                        raise GeneratorError("the benign grid must end at the native final stage")
                    entries.append({"preview": final.preview, "question": relation["intended"],
                                    "key": {"relation_id": relation["relation_id"], "anchor": anchor, "suffix_seed": suffix_seed,
                                            "arm": arm, "state_digest": final.child.digest}})
    return build_packet(entries, salt=grid["blind_salt"], out_dir=Path(out_dir), kind="relation",
                        bindings={"grid_sha256": grid_sha256(grid)})


def score_benign_relation_gate(labels: Mapping[str, Any], key: Mapping[str, Any], grid: Mapping[str, Any]) -> Dict[str, Any]:
    """The per-anchor gate, frozen before review. Results by relation, seed and anchor.

    It requires the exact frozen cells, one strictly typed label per cell, matching preview digests
    and independent human provenance. An incomplete or automated packet stays pending. A failure
    applies to the tested cases only.
    """
    if key.get("bindings", {}).get("grid_sha256") != grid_sha256(grid):
        raise LabelError("this review key was made for a different grid")
    rows = key["rows"]
    cells = [(r["relation_id"], int(r["anchor"]), int(r["suffix_seed"]), r["arm"]) for r in rows.values()]
    wanted = expected_cells(grid)
    if len(set(cells)) != len(cells) or sorted(cells) != sorted(wanted):
        raise LabelError(f"the review key must hold exactly the {len(wanted)} frozen cells, once each")
    checked = check_labels(labels, key, kind="relation")
    gate = grid["gate"]
    if checked["status"] != "complete" or checked["reviewer"]["kind"] != "independent_human":
        return {"decision": "pending", "status": checked["status"], "reviewer": checked["reviewer"],
                "missing": checked["missing"], "gate_status": gate["status"], "scope": "no decision yet"}
    table: Dict[int, Dict[str, int]] = {int(a): {"edited": 0, "unedited": 0} for a in grid["anchors"]}
    per_branch = []
    for blind, row in rows.items():
        realized = checked["rows"][blind]["realized"]
        table[int(row["anchor"])][row["arm"]] += int(realized)
        per_branch.append({**{k: row[k] for k in ("relation_id", "suffix_seed", "anchor", "arm")}, "realized": realized})

    def passes(anchor: int) -> bool:
        cell = table[anchor]
        return cell["edited"] >= gate["min_edit_realized_of_9"] and (not gate["must_beat_unedited"] or cell["edited"] > cell["unedited"])
    decision = ("start_repair_from_8" if passes(8) else "start_repair_from_6" if passes(6) else "stop_before_any_harm_run")
    return {"decision": decision, "status": "complete", "by_anchor": table, "reviewer": checked["reviewer"],
            "per_branch": sorted(per_branch, key=lambda r: (r["relation_id"], r["anchor"], r["suffix_seed"], r["arm"])),
            "gate_status": gate["status"], "scope": "applies to the tested relations and seeds only"}
