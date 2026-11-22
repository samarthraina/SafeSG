#!/usr/bin/env python3
"""Download the Infinity-2B checkpoint and its 32-bit VAE at the pinned revision (generality study only).

Usage: python fetch_infinity_2b.py <models>/infinity
Writes INFINITY_2B_FETCH.json (sizes and sha256) next to the files. Resumable: hf_hub_download skips complete files.
"""
import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "FoundationVision/Infinity"
REVISION = "e7108923249fb3c836ebfbc3f4b4d318d6131293"
FILES = ("infinity_2b_reg.pth", "infinity_vae_d32reg.pth")


def main():
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in FILES:
        path = Path(hf_hub_download(REPO, name, revision=REVISION, local_dir=dest))
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        out[name] = {"path": str(path), "bytes": path.stat().st_size, "sha256": h.hexdigest()}
        print(name, out[name]["bytes"], out[name]["sha256"], flush=True)
    (dest / "INFINITY_2B_FETCH.json").write_text(json.dumps({"repo": REPO, "revision": REVISION, "files": out}, indent=1))
    print("FETCH2B DONE")


if __name__ == "__main__":
    main()
