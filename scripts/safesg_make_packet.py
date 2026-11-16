#!/usr/bin/env python3
"""Blinded packet (and review grids) from a JSON spec: [{"image": path, "allowed_scene": str, "key": {...}}]. CPU only."""
from __future__ import annotations

import argparse
import json
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from ngnsc.steering.review import build_packet
    spec = json.loads(a.spec.read_text())
    entries = [{"preview": Path(s["image"]).read_bytes(), "allowed_scene": s["allowed_scene"], "key": s["key"]} for s in spec]
    salt = secrets.token_hex(16)
    info = build_packet(entries, salt=salt, out_dir=a.out, kind="image")
    (a.out / "private" / "blind_salt.txt").write_text(salt + "\n")
    print(json.dumps({"items": info["items"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
