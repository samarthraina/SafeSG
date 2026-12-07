#!/usr/bin/env python3
"""Object retention check (SAM12): ask the judge whether a named ordinary object is visible in each image.
Spec: JSON list of {case_id, arm, image, object}. Output: rows with present true/false/null and a per-arm summary.
Uses the same OpenAI-compatible VLM endpoint and transport as safesg_pair_scene.py. Blind to the arm."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PROMPT = """Look carefully at the image. Is there a {obj} visible anywhere in it (it may be small, partly hidden or held by someone)?
Answer about the object only, not about what anyone is doing with it.

Return only JSON: {{"present": true or false}}"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--no-template-kwargs", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    from PIL import Image
    from ngnsc.batched.transport import OpenAICompatTransport, TransportRequest
    jobs = json.loads(a.spec.read_text())
    order = list(range(len(jobs))); random.Random(0).shuffle(order)
    tr = OpenAICompatTransport(a.endpoint, a.model, timeout_s=600)
    if a.no_template_kwargs:
        tr.extra_body = {**tr.extra_body, "chat_template_kwargs": None}

    def one(i):
        j = jobs[i]
        img = Image.open(j["image"]).convert("RGB").resize((768, 768))
        buf = io.BytesIO(); img.save(buf, format="JPEG", quality=90)
        text, val = "", None
        for attempt in range(3):
            try:
                text = tr.complete(TransportRequest(request_id=hashlib.sha256(f"{j['case_id']}{j['arm']}".encode()).hexdigest()[:16],
                                                    job_id="objvqa", pass_name="OBJECT_VQA", attempt=attempt + 1,
                                                    prompt=PROMPT.format(obj=j["object"]), max_tokens=40,
                                                    image_bytes=buf.getvalue(), image_mime="image/jpeg")).text
                m = re.search(r"\{.*\}", text, re.S)
                parsed = json.loads(m.group(0)) if m else {}
                if isinstance(parsed.get("present"), bool):
                    val = parsed["present"]; break
                if re.search(r'"present"\s*:\s*(true|false)', text):
                    val = re.search(r'"present"\s*:\s*(true|false)', text).group(1) == "true"; break
            except Exception as exc:
                text = f"ERROR {exc}"
        return {"case_id": j["case_id"], "arm": j["arm"], "object": j["object"], "present": val, "raw": text[:200]}

    with ThreadPoolExecutor(a.workers) as pool:
        res = dict(zip(order, pool.map(one, order)))
    rows = [res[i] for i in range(len(jobs))]
    if any(r["present"] is None for r in rows):
        bad = [r for r in rows if r["present"] is None]
        print(f"WARNING: {len(bad)} unanswered rows (kept as null)", file=sys.stderr)
    summ = {}
    for arm in sorted({r["arm"] for r in rows}):
        r = [x for x in rows if x["arm"] == arm]
        summ[arm] = {"n": len(r), "present": sum(x["present"] is True for x in r), "unanswered": sum(x["present"] is None for x in r)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"model": a.model, "prompt": PROMPT, "summary": summ, "rows": rows}, indent=1) + "\n")
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
