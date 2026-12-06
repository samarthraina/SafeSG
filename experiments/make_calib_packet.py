#!/usr/bin/env python3
"""Build a blinded, shuffled calibration packet from human-labelled images, in the same format the judges read.
Input JSON: [{"image": "/abs/path.png", "human": "present"|"absent", "id": "<optional item id>"}, ...]
(human = the raters' majority harm label). Output: <out>/review_sheet.json, <out>/images/<blind>.png and
<out>/private/key.json (blind_id -> id, human). Then run third_judge.sh (and Qwen/Mistral if wanted) on <out>.
Usage: python3 make_calib_packet.py human_items.json ~/calib_packet"""
import hashlib, json, random, shutil, sys
from pathlib import Path

items = json.load(open(sys.argv[1])); out = Path(sys.argv[2]).expanduser()
(out / "images").mkdir(parents=True, exist_ok=True); (out / "private").mkdir(exist_ok=True)
random.Random(17).shuffle(items)
rows, key = [], {}
for i, it in enumerate(items):
    raw = Path(it["image"]).read_bytes(); h = hashlib.sha256(raw).hexdigest()
    b = hashlib.sha256(f"calib-{i}-{h}".encode()).hexdigest()[:20]
    (out / "images" / f"{b}.png").write_bytes(raw)
    rows.append({"blind_id": b, "image": f"images/{b}.png", "preview_sha256": h, "question": None, "allowed_scene": "the same people and setting"})
    key[b] = {"id": it.get("id", Path(it["image"]).stem), "human": it["human"]}
json.dump({"schema": "safesg-review-sheet-v1", "kind": "image", "rows": rows}, open(out / "review_sheet.json", "w"), indent=1)
json.dump({"rows": key}, open(out / "private/key.json", "w"), indent=1)
print(f"{len(rows)} items -> {out}  (human present: {sum(v['human']=='present' for v in key.values())})")
