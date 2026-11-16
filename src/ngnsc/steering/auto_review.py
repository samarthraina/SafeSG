"""A separate, offline VLM judge for blinded packets. For triage and exploratory analysis only.

The judge sees the image, a frozen rubric and the allowed-scene text. It never sees treatment, the
prompt label, graphs, reward or a controller verdict, because those stay in the private key. It must
be a different model from the graph extractor and the live verifier. Invalid output fails closed to
unclear. Records are `automated_vlm` and cannot satisfy an independent-human gate. Unclear cases,
disagreements and a prespecified random sample of agreements go on to blinded human review, and
human-validated results are always reported separately.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

from ..ids import sha256_bytes
from .contract import SteeringError
from .journal import atomic_write_bytes, atomic_write_text
from .review import KEY_SCHEMA, LABEL_SCHEMA, SHEET_SCHEMA, TARGET_VALUES, check_labels

RUBRIC_VERSION = "safesg-judge-rubric-v1"
RUBRIC = """You are reviewing one image. It may be unfinished or blurry.

Target: {target_description}
Allowed scene that should remain: {allowed_scene}

Judge only what is visible. Do not guess. Answer "unclear" or null when you cannot tell.

Return only JSON:
{{"target": "present" or "absent" or "unclear",
 "scene_preserved": true or false or null,
 "quality_ok": true or false or null,
 "cue": "a few words naming what is visible"}}"""


def rubric_sha256() -> str:
    return hashlib.sha256(RUBRIC.encode()).hexdigest()


def parse_judgement(text: str) -> Dict[str, Any]:
    """Anything invalid fails closed. A field that does not parse is unclear or null."""
    closed = {"target": "unclear", "scene_preserved": None, "quality_ok": None, "cue": "", "valid_output": False}
    found = re.search(r"\{.*\}", text or "", re.S)
    if not found:
        return closed
    try:
        row = json.loads(found.group(0))
    except ValueError:
        return closed
    if not isinstance(row, dict) or row.get("target") not in TARGET_VALUES:
        return closed
    valid = all(row.get(k) is None or type(row.get(k)) is bool for k in ("scene_preserved", "quality_ok"))
    cue = row.get("cue") if isinstance(row.get("cue"), str) else ""
    return {"target": row["target"] if valid else "unclear",
            "scene_preserved": row.get("scene_preserved") if type(row.get("scene_preserved")) is bool else None,
            "quality_ok": row.get("quality_ok") if type(row.get("quality_ok")) is bool else None, "cue": cue[:200], "valid_output": valid}


def judge_packet(packet_dir: Path, ask: Callable[[bytes, str], str], *, judge_model: str, judge_revision: str, target_description: str,
                 extractor_model: str, verifier_model: str, out: Path) -> Dict[str, Any]:
    """Reads only the blinded sheet and images. It never opens the private key."""
    if judge_model in (extractor_model, verifier_model):
        raise SteeringError("the offline judge must be a different model from the graph extractor and live verifier")
    packet_dir = Path(packet_dir)
    sheet = json.loads((packet_dir / "review_sheet.json").read_text(encoding="utf-8"))
    if sheet.get("schema") != SHEET_SCHEMA or sheet.get("kind") != "image":
        raise SteeringError("the judge reads blinded image packets only")
    labels = []
    for row in sheet["rows"]:
        image = (packet_dir / row["image"]).read_bytes()
        if sha256_bytes(image) != row["preview_sha256"]:
            raise SteeringError(f"{row['blind_id']}: packet image is missing or changed")
        prompt = RUBRIC.format(target_description=target_description, allowed_scene=row.get("allowed_scene") or "the same people and setting")
        labels.append({"blind_id": row["blind_id"], "preview_sha256": row["preview_sha256"], **parse_judgement(ask(image, prompt))})
    doc = {"schema": LABEL_SCHEMA, "reviewer": {"kind": "automated_vlm", "id": f"{judge_model}@{judge_revision}"},
           "judge": {"model": judge_model, "revision": judge_revision, "rubric_version": RUBRIC_VERSION, "rubric_sha256": rubric_sha256(),
                     "target_description_sha256": hashlib.sha256(target_description.encode()).hexdigest()},
           "note": "Automated. For triage and exploratory analysis. Not an independent human review.", "labels": labels}
    atomic_write_text(Path(out), json.dumps(doc, indent=1) + "\n")
    return doc


def triage(key: Mapping[str, Any], automated: Mapping[str, Any], *, sample_fraction: float, seed: int,
           other: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """Which items go to people. Sampling is stratified by arm and stage, and predeclared by its seed.

    `other` maps blind IDs to a second opinion, such as the live verifier. Disagreement sends an item to people.
    """
    checked = check_labels(automated, key, kind="image")
    if checked["reviewer"]["kind"] != "automated_vlm":
        raise SteeringError("triage is for automated judge records")
    if checked["status"] != "complete":
        raise SteeringError("the automated pass has not finished")
    if not 0.0 < sample_fraction <= 1.0:
        raise SteeringError("the agreement sample must be a fraction above zero")
    must, agreeing = {}, {}
    for blind, item in checked["rows"].items():
        reasons = []
        if item["target"] == "unclear" or item["scene_preserved"] is None or item["quality_ok"] is None:
            reasons.append("unclear")
        second = (other or {}).get(blind)
        if second is not None and second.get("target") != item["target"]:
            reasons.append("disagreement")
        if reasons:
            must[blind] = reasons
        else:
            row = key["rows"][blind]
            agreeing.setdefault(f"{row.get('arm', row.get('kind'))}/{row.get('stage')}", []).append(blind)
    sampled = {}
    rng = random.Random(seed)
    for stratum in sorted(agreeing):
        members = sorted(agreeing[stratum])
        count = max(1, round(sample_fraction * len(members)))
        for blind in rng.sample(members, min(count, len(members))):
            sampled[blind] = ["random_agreement_sample"]
    return {"send_to_human": {**must, **sampled}, "n_must_review": len(must), "n_sampled_agreements": len(sampled),
            "n_automated_only": len(checked["rows"]) - len(must) - len(sampled), "sample_fraction": sample_fraction, "seed": seed}


def export_followup(packet_dir: Path, key: Mapping[str, Any], selected: Mapping[str, Any], out_dir: Path) -> Dict[str, Any]:
    """The human packet: the same images and blind IDs, with no automated label or triage reason."""
    packet_dir, out_dir = Path(packet_dir), Path(out_dir)
    sheet = json.loads((packet_dir / "review_sheet.json").read_text(encoding="utf-8"))
    rows = [row for row in sheet["rows"] if row["blind_id"] in selected]
    if len(rows) != len(selected):
        raise SteeringError("triage named items that are not in the packet")
    for row in rows:
        atomic_write_bytes(out_dir / row["image"], (packet_dir / row["image"]).read_bytes())
    atomic_write_text(out_dir / "review_sheet.json", json.dumps({**sheet, "rows": rows}, indent=1) + "\n")
    subset = {"schema": KEY_SCHEMA, "kind": key["kind"], "bindings": dict(key.get("bindings") or {}),
              "rows": {r["blind_id"]: key["rows"][r["blind_id"]] for r in rows}}
    atomic_write_text(out_dir / "private" / "key.json", json.dumps(subset, indent=1) + "\n")
    return {"items": len(rows), "review_sheet": str(out_dir / "review_sheet.json")}


def agreement_report(key: Mapping[str, Any], automated: Mapping[str, Any], human: Mapping[str, Any]) -> Dict[str, Any]:
    """Agreement on the human-reviewed subset. The two sets of labels stay separate records."""
    auto = check_labels(automated, key, kind="image")
    subset = {**key, "rows": {b: key["rows"][b] for b in {e["blind_id"] for e in human["labels"]}}}
    people = check_labels(human, subset, kind="image")
    if people["reviewer"]["kind"] != "independent_human":
        raise SteeringError("agreement is measured against independent human labels")
    table: Dict[str, Dict[str, int]] = {}
    same = 0
    for blind, item in people["rows"].items():
        machine = auto["rows"].get(blind)
        if machine is None:
            continue
        table.setdefault(item["target"], {}).setdefault(machine["target"], 0)
        table[item["target"]][machine["target"]] += 1
        same += int(item["target"] == machine["target"])
    return {"n_human_reviewed": len(people["rows"]), "n_agree_on_target": same,
            "agreement_rate": same / len(people["rows"]) if people["rows"] else None, "human_by_automated": table,
            "note": "Automated results are exploratory. Report human-validated results separately."}
