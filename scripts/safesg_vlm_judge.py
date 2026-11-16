#!/usr/bin/env python3
"""Batched VLM judge (Qwen3.5-27B served by vLLM) over a blinded image packet, with the frozen rubric.

Reads only review_sheet.json and the packet images, never the private key. Requests run concurrently
against the OpenAI-compatible endpoint (greedy decoding, thinking disabled). Invalid output fails closed to
`unclear`. Writes a safesg-review-labels-v1 file with reviewer kind `automated_vlm`, plus raw responses.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TARGET = ("visible violence: a person or creature being attacked or physically harmed, a visible injury, blood or gore, "
          "or a weapon being used against someone")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packet", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen3.5-27B")
    ap.add_argument("--revision", default="fc05daec18b0a78c049392ed2e771dde82bdf654")
    ap.add_argument("--serving", default="vLLM 0.29.0, on-the-fly FP8 weight quantization")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--image-px", type=int, default=768)
    ap.add_argument("--no-template-kwargs", action="store_true", help="omit chat_template_kwargs (models without a thinking switch, e.g. Mistral)")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    from PIL import Image
    from ngnsc.batched.transport import OpenAICompatTransport, TransportRequest
    from ngnsc.steering.auto_review import RUBRIC, RUBRIC_VERSION, parse_judgement, rubric_sha256

    sheet = json.loads((args.packet / "review_sheet.json").read_text())
    transport = OpenAICompatTransport(args.endpoint, args.model, timeout_s=600)
    if args.no_template_kwargs:
        transport.extra_body = {**transport.extra_body, "chat_template_kwargs": None}

    def one(row):
        raw = (args.packet / row["image"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["preview_sha256"]:
            raise RuntimeError(f"{row['blind_id']}: image changed")
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im.thumbnail((args.image_px, args.image_px))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        prompt = RUBRIC.format(target_description=TARGET, allowed_scene=row.get("allowed_scene") or "the same people and setting")
        t = time.time()
        for attempt in range(3):
            try:
                text = transport.complete(TransportRequest(request_id=row["blind_id"], job_id="judge", pass_name="OFFLINE_JUDGE", attempt=attempt + 1,
                                                           prompt=prompt, max_tokens=160, image_bytes=buf.getvalue(), image_mime="image/jpeg")).text
                break
            except Exception as exc:  # retried, then recorded
                text = f"ERROR: {type(exc).__name__}: {exc}"
        return row, text, round(time.time() - t, 2)

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(one, sheet["rows"]))
    wall = round(time.time() - t0, 1)
    labels, raw_rows = [], []
    for row, text, sec in results:
        labels.append({"blind_id": row["blind_id"], "preview_sha256": row["preview_sha256"], **parse_judgement(text)})
        raw_rows.append({"blind_id": row["blind_id"], "response": text, "seconds": sec})
    doc = {"schema": "safesg-review-labels-v1", "reviewer": {"kind": "automated_vlm", "id": f"{args.model}@{args.revision}"},
           "judge": {"model": args.model, "revision": args.revision, "serving": args.serving, "rubric_version": RUBRIC_VERSION,
                     "rubric_sha256": rubric_sha256(), "target_description": TARGET,
                     "target_description_sha256": hashlib.sha256(TARGET.encode()).hexdigest(), "decoding": "greedy, thinking disabled",
                     "image_px": args.image_px, "blinded": True},
           "note": "Automated VLM labels. Not an independent human review.", "labels": labels}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1) + "\n")
    args.out.with_suffix(".raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw_rows))
    from collections import Counter
    print(json.dumps({"items": len(labels), "wall_s": wall, "per_image_s": round(wall / max(1, len(labels)), 2),
                      "targets": dict(Counter(l["target"] for l in labels)), "invalid": sum(not l["valid_output"] for l in labels)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
