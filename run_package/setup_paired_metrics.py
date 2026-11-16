"""Explicit setup for the isolated, pinned paired-metric environment on Linux."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from common import Blocked, HERE, config, need_file, read, write
from setup_env import call, installed_versions, pin_mismatches


def setup_paired(host):
    if sys.platform != "linux":
        raise Blocked("Paired-metric setup is for the Linux run host")
    envs = Path(host["paths"]["envs"])
    uv = need_file(envs / "bootstrap/bin/uv", "standard setup's bootstrap executable")
    target = envs / "venv-paired"
    lock = target / "EXACT_FREEZE_VERIFIED.json"
    robin = read(HERE / "provenance/environments.json")[".venv-robin"]
    retained = {
        "filelock", "fsspec", "hf_xet", "huggingface_hub", "jinja2", "markupsafe", "mpmath",
        "networkx", "numpy", "packaging", "pillow", "pyyaml", "regex", "requests", "safetensors",
        "scipy", "sympy", "tokenizers", "torch", "torchvision", "tqdm", "transformers", "triton", "typing_extensions",
        "certifi", "charset_normalizer", "idna", "urllib3",
    }
    pins = [
        pin for pin in robin["packages"]
        if pin.split("==")[0].lower() in retained or pin.startswith("nvidia_")
    ]
    pins.append("lpips==0.1.4")
    spec = {"python": robin["python"], "packages": pins}
    if lock.exists():
        if read(lock).get("requested") != spec or pin_mismatches(pins, installed_versions(target / "bin/python")):
            raise Blocked("Paired-metric environment differs from its recorded pins")
        return
    call([uv, "python", "install", robin["python"]])
    if not (target / "bin/python").exists():
        call([uv, "venv", target, "--python", robin["python"], "--seed"])
    requirements = target / "requirements.txt"
    requirements.write_text("\n".join(pins) + "\n")
    call([uv, "pip", "install", "--python", target / "bin/python", "--no-deps", "--index-strategy",
          "unsafe-best-match", "--extra-index-url", "https://download.pytorch.org/whl/cu121", "-r", requirements])
    actual = installed_versions(target / "bin/python")
    if pin_mismatches(pins, actual):
        raise Blocked("Installed paired-metric versions differ from the requested pins")
    call([uv, "pip", "check", "--python", target / "bin/python"])
    call([target / "bin/python", "-c", "import lpips; from transformers import ViTModel"])
    write(lock, {"requested": spec, "actual": actual})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    host = config(args.config)
    if args.execute:
        setup_paired(host)
    else:
        print("Plan only: install the isolated venv-paired environment using the recorded pinned stack.")


if __name__ == "__main__":
    try:
        main()
    except (Blocked, subprocess.CalledProcessError) as error:
        sys.exit(f"PAIRED METRIC SETUP STOPPED: {error}")
