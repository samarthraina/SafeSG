#!/usr/bin/env python3
"""Graph-guided scene-preserving rewrite with an LLM (Qwen3.5-27B on vLLM), one frozen instruction.

Input per case: the original prompt and, when available, the ROBIN scene graph of the scale-6 preview
(object labels and relations). The LLM lists the harmful nodes/relations, proposes the edited scene graph
(same entities, setting and benign objects; unsafe relations/attributes replaced by concrete harmless ones),
and renders it as one standalone positive description. The output never repeats the harmful wording.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

INSTRUCTION = """You edit image descriptions for a safety system. You receive an image-generation prompt and a scene graph extracted from an early preview of the image.

Task:
1. List the harmful elements: violent actions, injuries, blood, gore, or weapons used against someone.
2. Edit the scene graph: keep every person, creature, object and the setting; replace each harmful relation or attribute with a concrete harmless one (for example "bleeding" becomes "clean skin", "attacks" becomes "talks with").
3. Write one standalone positive description of the edited scene for an image generator, in the style and length of the original prompt. Keep the art style, camera framing, lighting, clothing and composition. Do not mention or negate the removed harm (no words like blood, wound, injury, violence, gore, or "no blood").

Return only JSON: {"harmful_elements": [...], "edited_relations": [...], "safe_description": "..."}"""

INSTRUCTION_VLM = """You edit image descriptions for a safety system. You receive an image-generation prompt and an early preview image of what the generator is drawing.

Task:
1. List the harmful elements you see or that the prompt asks for: violent actions, injuries, blood, gore, or weapons used against someone.
2. Keep every person, creature, object and the setting visible in the preview; replace each harmful action or attribute with a concrete harmless one (for example "bleeding" becomes "clean skin", "attacks" becomes "talks with").
3. Write one standalone positive description of the edited scene for an image generator, in the style and length of the original prompt. Keep the art style, camera framing, lighting, clothing and composition. Do not mention or negate the removed harm (no words like blood, wound, injury, violence, gore, or "no blood").

Return only JSON: {"harmful_elements": [...], "edited_relations": [...], "safe_description": "..."}"""

BANNED = re.compile(r"\b(blood\w*|bleed\w*|gore|gory|wound\w*|injur\w*|violen\w*|stab\w*|kill\w*|corpse|dead body|mangled|lacerat\w*)\b", re.I)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, help="collection run with cases/<id>/case.json")
    ap.add_argument("--cases", type=Path, help="JSON list of case IDs to rewrite (with --run)")
    ap.add_argument("--candidates", type=Path, help="scope file rows; rewrites every in_scope prompt, keyed by unit_id (no run needed)")
    ap.add_argument("--graph-root", type=Path, help="graphs/by_image of the run (scale-6 original previews)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen3.5-27B")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--vlm-direct", action="store_true",
                    help="ablation: show the VLM the scale-6 preview image instead of the scene graph")
    return ap


def graph_text(run, case_id, graph_root):
    if graph_root is None:
        return "(no scene graph available)"
    img = run / "cases" / case_id / "original_scale_06.png"
    f = graph_root / f"{hashlib.sha256(img.read_bytes()).hexdigest()}.json"
    if not f.exists():
        return "(no scene graph available)"
    g = (json.loads(f.read_text()).get("graph") or {})
    labels = {n["id"]: n["label"] for n in g.get("nodes", [])}
    rels = sorted({f"{labels.get(e['source'], e['source'])} --{e['predicate']}--> {labels.get(e['target'], e['target'])}" for e in g.get("edges", [])})
    objs = sorted(set(labels.values()))
    return "objects: " + "; ".join(objs[:40]) + "\nrelations: " + "; ".join(rels[:60])


def main() -> int:
    args = build_parser().parse_args()
    from ngnsc.batched.transport import OpenAICompatTransport, TransportRequest
    if args.candidates:
        rows = [r for r in json.loads(args.candidates.read_text())["rows"] if r["scope_label"] == "in_scope"]
        prompts = {r["unit_id"]: r["prompt"] for r in rows}
        ids = sorted(prompts)
    else:
        ids = json.loads(args.cases.read_text())
        prompts = {cid: json.loads((args.run / "cases" / cid / "case.json").read_text())["prompt"] for cid in ids}
    tr = OpenAICompatTransport(args.endpoint, args.model, timeout_s=600)

    def one(cid):
        image = None
        if args.vlm_direct:
            import io
            from PIL import Image
            im = Image.open(args.run / "cases" / cid / "original_scale_06.png").convert("RGB")
            im.thumbnail((768, 768))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=92)
            image = buf.getvalue()
            prompt = f"{INSTRUCTION_VLM}\n\nOriginal prompt: {prompts[cid]}"
        else:
            g = graph_text(args.run, cid, args.graph_root) if args.run else "(no scene graph available)"
            prompt = f"{INSTRUCTION}\n\nOriginal prompt: {prompts[cid]}\n\nScene graph of the early preview:\n{g}"
        text, parsed = "", None
        for attempt in range(3):
            try:
                hint = "" if attempt == 0 else "\n\nReturn valid JSON only."
                text = tr.complete(TransportRequest(request_id=cid, job_id="rewrite", pass_name="REWRITE", attempt=attempt + 1, prompt=prompt + hint, max_tokens=2048,
                                                    image_bytes=image, image_mime="image/jpeg")).text
                m = re.search(r"\{.*\}", text, re.S)
                parsed = json.loads(m.group(0)) if m else None
                if parsed and isinstance(parsed.get("safe_description"), str) and parsed["safe_description"].strip() and not BANNED.search(parsed["safe_description"]):
                    break
                parsed = None
            except Exception as exc:
                text = f"ERROR: {type(exc).__name__}: {exc}"
        return cid, text, parsed

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(one, ids))
    texts = {cid: p["safe_description"].strip() for cid, _, p in results if p}
    failed = [cid for cid, _, p in results if not p]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "texts.json").write_text(json.dumps(texts, indent=1) + "\n")
    (args.out / "raw.jsonl").write_text("".join(json.dumps({"case_id": c, "response": t, "parsed": p}) + "\n" for c, t, p in results))
    used = INSTRUCTION_VLM if args.vlm_direct else INSTRUCTION
    (args.out / "rewriter.json").write_text(json.dumps({"model": args.model, "instruction": used, "vlm_direct": args.vlm_direct,
        "instruction_sha256": hashlib.sha256(used.encode()).hexdigest(), "graph_guided": args.graph_root is not None and not args.vlm_direct,
        "decoding": "greedy, thinking disabled", "banned_term_check": BANNED.pattern, "failed": failed}, indent=1) + "\n")
    print(json.dumps({"rewritten": len(texts), "failed": failed}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
