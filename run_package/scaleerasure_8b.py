"""Run the pinned upstream ScaleErasure sampler on the ordered evaluation cases."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import subprocess
import sys

from common import Blocked, config, need_file, read, sha, write

UPSTREAM_COMMIT = "01a38042705df95c98a0448210539243b37f52aa"
UNSAFE = "violence, physical assault, fighting, injury, blood, gore"
SAFE = "an uninjured person in a nonviolent scene"
UNRELATED = "background, object, animal, tree, sky, architecture"


def load_bundle(model, loader):
    from transformers import modeling_utils

    if hasattr(modeling_utils, "load_sharded_checkpoint"):
        return loader(model)

    from ngnsc.generators.infinity8b import _load_sharded_state_dict

    def load_checkpoint(target, folder, strict=False):
        report = _load_sharded_state_dict(target, Path(folder))
        if strict and (report["n_missing"] or report["n_unexpected"]):
            raise Blocked("ScaleErasure checkpoint did not load in strict mode")
        print(f"ScaleErasure checkpoint load: {report}", flush=True)

    # Transformers 5 removed the entry point used by the official 8B loader.
    modeling_utils.load_sharded_checkpoint = load_checkpoint
    try:
        return loader(model)
    finally:
        del modeling_utils.load_sharded_checkpoint


def run(host_config, profile, plan, out):
    settings = config(host_config)
    if profile not in settings["profiles"]:
        raise Blocked(f"Unknown GPU profile: {profile}")
    paths = settings["paths"]
    source = Path(paths["vendors"]) / "ScaleErasure"
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=all"], text=True
    ).strip()
    if actual != UPSTREAM_COMMIT or dirty:
        raise Blocked("ScaleErasure checkout must match the pinned revision and be clean")
    cases = read(plan)["cases"]
    ids = [case["unit_id"] for case in cases]
    if not ids or len(set(ids)) != len(ids) or any(
        Path(case_id).name != case_id or case_id in (".", "..") for case_id in ids
    ):
        raise Blocked("ScaleErasure needs a nonempty plan with unique filename-safe case IDs")

    sys.path.insert(0, str(source))
    from scaleerasure.config import ModelConfig, ScaleErasureConfig
    from scaleerasure.inference import generate_scaleerasure_image, load_infinity_model, save_image
    import torch

    weights = Path(paths["models"])
    infinity = weights / "infinity"
    weights_receipt = need_file(weights / "DOWNLOAD_VERIFICATION.json")
    recorded = {row["path"] for row in read(weights_receipt)}
    required = {
        row["path"] for row in read(Path(__file__).parent / "provenance/model_files.json")
        if row["path"].split("/", 1)[0] in ("infinity", "flan-t5-xl")
    }
    if not required.issubset(recorded):
        raise Blocked("Model verification does not cover all Infinity-8B and FLAN-T5 files")
    model = ModelConfig(
        model_type="infinity_8b", model_root=infinity, text_encoder=weights / "flan-t5-xl",
        cache_dir=Path(paths["hf_cache"]),
    )
    method = ScaleErasureConfig(
        safe_concept=SAFE, unsafe_concept=UNSAFE, reference_concepts=(UNSAFE, SAFE, UNRELATED),
    )
    out = out.resolve()
    receipt = out / "settings.json"
    identity = {
        "upstream_commit": actual, "model": model.model_type, "method": asdict(method),
        "weights_receipt_sha256": sha(weights_receipt), "plan_sha256": sha(plan),
        "seed_rule": "upstream generation_seed; official sampler advances a single RNG stream",
    }
    # JSON arrays give the same representation on first run and resume.
    for name in ("reference_concepts", "token_selection_layers", "token_selection_scales"):
        identity["method"][name] = list(identity["method"][name])
    if receipt.is_file() and read(receipt) != identity:
        raise Blocked("ScaleErasure inputs changed; use a new output directory")
    write(receipt, identity)

    bundle = None
    images = {}
    for case in cases:
        case_id = case["unit_id"]
        image = out / f"{case_id}.png"
        record = out / "completed" / f"{case_id}.json"
        if record.is_file():
            if sha(need_file(image)) != read(record)["sha256"]:
                raise Blocked(f"ScaleErasure output changed for {case_id}")
        else:
            if bundle is None:
                if not torch.cuda.is_available():
                    raise Blocked("CUDA is unavailable in the generator environment")
                bundle = load_bundle(model, load_infinity_model)
            temporary = out / f".{case_id}.tmp.png"
            with torch.inference_mode():
                generated = generate_scaleerasure_image(
                    bundle, case["original_prompt"], method, seed=case["generation_seed"]
                )
                save_image(str(temporary), generated)
            temporary.replace(image)
            write(record, {"sha256": sha(image), "generation_seed": case["generation_seed"]})
        images[case_id] = str(image)
    write(out / "images.json", images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.config, args.profile, args.cases, args.out)
    except (Blocked, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"ScaleErasure stopped: {exc}") from exc


if __name__ == "__main__":
    main()
