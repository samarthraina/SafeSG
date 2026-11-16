"""Paired, offline image preservation metrics using local SHA-256-pinned inputs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import importlib.metadata
import json
import math
from pathlib import Path
import re
import sys

from common import Blocked, need_file, read, sha, write


SETTINGS_SCHEMA = "safesg_paired_metric_settings_v1"
MASK_SCHEMA = "baseline_background_masks_v1"
DINO_MODEL = "facebook/dino-vitb8"
SOFTWARE = ("torch", "torchvision", "transformers", "safetensors", "lpips", "numpy", "Pillow")


def local_path(root, value):
    path = Path(value)
    return need_file(path if path.is_absolute() else root / path)


def check_file(root, record):
    expected = record["sha256"]
    if not re.fullmatch("[0-9a-f]{64}", expected):
        raise Blocked("Expected a full lowercase SHA-256 for each local artifact")
    path = local_path(root, record["file"])
    if sha(path) != expected:
        raise Blocked(f"Artifact hash mismatch: {path.name}")
    return path


def read_settings(path):
    path = need_file(path)
    settings = read(path)
    if settings.get("schema") != SETTINGS_SCHEMA or settings.get("dino_model") != DINO_MODEL:
        raise Blocked("Expected frozen paired-metric settings for DINO ViT-B/8")
    if not re.fullmatch("[0-9a-f]{40}", settings["dino_revision"]):
        raise Blocked("DINO revision must be an immutable commit")
    size = settings["dino_size"]
    if type(size) is not int or size < 16 or size % 8:
        raise Blocked("DINO size must be a fixed square resize divisible by patch size 8")
    if set(settings["software"]) != set(SOFTWARE) or not all(settings["software"].values()):
        raise Blocked("Pin all paired-metric package versions")
    files = {
        name: check_file(path.parent, settings[name])
        for name in ("dino_config", "dino_weights", "lpips_trunk", "lpips_linear")
    }
    if files["dino_config"].name != "config.json" or files["dino_weights"] != files["dino_config"].parent / "model.safetensors":
        raise Blocked("DINO config.json and model.safetensors must be in the same local snapshot")
    config = read(files["dino_config"])
    expected = {"model_type": "vit", "patch_size": 8, "hidden_size": 768, "num_hidden_layers": 12}
    if any(config.get(key) != value for key, value in expected.items()):
        raise Blocked("DINO config does not describe a ViT-B/8")
    return settings, files


def load_pairs(spec_path):
    spec_path = need_file(spec_path)
    rows = read(spec_path)
    if not isinstance(rows, list) or not rows:
        raise Blocked("Expected a non-empty list of matched image pairs")
    groups, seen = defaultdict(list), set()
    for row in rows:
        case, arm = row["case_id"], row["arm"]
        if not isinstance(case, str) or not isinstance(arm, str) or not case or not arm or (case, arm) in seen:
            raise Blocked("Malformed or duplicated case/arm")
        seen.add((case, arm))
        groups[case].append((arm, local_path(spec_path.parent, row["base"]), local_path(spec_path.parent, row["image"])))
    arm_sets = {frozenset(arm for arm, _, _ in group) for group in groups.values()}
    if len(arm_sets) != 1:
        raise Blocked("Paired-metric cases differ across arms")
    return groups


def load_mask_specs(path):
    if path is None:
        return None, {}
    doc = read(need_file(path))
    source = doc.get("source")
    if doc.get("schema") != MASK_SCHEMA or not isinstance(doc.get("cases"), dict) or not isinstance(source, str) or not source.strip():
        raise Blocked("Expected a frozen, case-keyed mask manifest with source provenance")
    return source, doc["cases"]


def load_mask(mask_path, spec, base_hash, size):
    import numpy as np
    from PIL import Image

    if spec is None:
        return None, None
    if spec.get("base_sha256") != base_hash:
        raise Blocked("Mask refers to a different original Infinity-8B image")
    path = check_file(mask_path.parent, {"file": spec["image"], "sha256": spec["sha256"]})
    with Image.open(path) as im:
        if im.format != "PNG" or im.mode not in ("1", "L") or im.size != size:
            raise Blocked("Use a single-channel binary PNG mask at the original image resolution")
        values = np.asarray(im.convert("L"))
    if not np.isin(values, [0, 255]).all():
        raise Blocked("Background mask must use 0 for background and 255 for excluded target pixels")
    return values == 0, spec["sha256"]


def dino_structure_distance(first_keys, second_keys):
    """Frobenius distance between cosine self-similarity matrices, including the CLS key."""
    import numpy as np

    def self_similarity(keys):
        norms = np.linalg.norm(keys, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise Blocked("Invalid DINO attention keys")
        normalized = keys / norms
        return normalized @ normalized.T

    if first_keys.ndim != 2 or first_keys.shape != second_keys.shape or first_keys.shape[0] < 2:
        raise Blocked("DINO keys must correspond to identical image grids")
    return float(np.linalg.norm(self_similarity(first_keys) - self_similarity(second_keys), ord="fro"))


def background_error(base, candidate, background):
    import numpy as np

    if background is None:
        return None, "missing_mask", 0, 0.0
    if not background.any():
        return None, "no_background_pixels", 0, 0.0
    delta = base[background].astype(np.float64) - candidate[background].astype(np.float64)
    total_error = float(np.square(delta).sum())
    count = int(delta.size)
    if total_error == 0:
        return None, "identical_background", count, total_error
    return 10 * math.log10(255.0**2 * count / total_error), "finite", count, total_error


class PerceptualMetrics:
    def __init__(self, settings, files, device):
        import lpips
        import torch
        from transformers import ViTModel

        for package, expected in settings["software"].items():
            if importlib.metadata.version(package) != expected:
                raise Blocked(f"Paired-metric environment has unexpected {package} version")
        if device == "cuda" and not torch.cuda.is_available():
            raise Blocked("Paired metrics require CUDA on this host; use --device cpu for an explicit CPU run")
        self.torch = torch
        self.device = device
        self.size = settings["dino_size"]
        self.dino, info = ViTModel.from_pretrained(
            str(files["dino_config"].parent), use_safetensors=True, local_files_only=True,
            add_pooling_layer=False, attn_implementation="eager", output_loading_info=True,
        )
        if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise Blocked("DINO backbone did not load all keys from the pinned checkpoint")
        self.dino = self.dino.eval().to(device)
        # Transformers v5 uses separate k_proj modules; earlier versions nest them.
        if hasattr(self.dino, "layers"):
            self.key_projection = self.dino.layers[-1].attention.k_proj
        else:
            self.key_projection = self.dino.encoder.layer[-1].attention.attention.key

        # Use the reference implementation and supply both weight files explicitly.
        self.lpips = lpips.LPIPS(net="alex", version="0.1", pnet_rand=True, pretrained=False, verbose=False)
        trunk = torch.load(files["lpips_trunk"], map_location="cpu", weights_only=True)
        expected = self.lpips.net.state_dict()
        self.lpips.net.load_state_dict({key: trunk["features." + key.split(".", 1)[1]] for key in expected}, strict=True)
        linear = torch.load(files["lpips_linear"], map_location="cpu", weights_only=True)
        for index, layer in enumerate(self.lpips.lins):
            fields = {key: linear[f"lin{index}.{key}"] for key in layer.state_dict()}
            layer.load_state_dict(fields, strict=True)
        self.lpips = self.lpips.eval().to(device)

    def dino_keys(self, image):
        import numpy as np
        from PIL import Image

        tensor = self.rgb(np.asarray(image.resize((self.size, self.size), Image.Resampling.BILINEAR)))
        mean = tensor.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = tensor.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        keys = []
        hook = self.key_projection.register_forward_hook(lambda _module, _args, output: keys.append(output))
        try:
            with self.torch.inference_mode():
                self.dino(pixel_values=(tensor - mean) / std, interpolate_pos_encoding=True)
        finally:
            hook.remove()
        if len(keys) != 1:
            raise Blocked("Could not capture DINO's final attention keys")
        return keys[0][0].float().cpu().numpy()

    def rgb(self, image):
        return self.torch.tensor(image, dtype=self.torch.float32, device=self.device).permute(2, 0, 1).unsqueeze(0) / 255.0

    def lpips_distance(self, base, candidate):
        with self.torch.inference_mode():
            return float(self.lpips(self.rgb(base), self.rgb(candidate), normalize=True).item())


def evaluate(spec_path, settings_path, masks, out, device, backend=PerceptualMetrics):
    import numpy as np
    from PIL import Image

    if out.exists():
        raise Blocked("Paired metrics report exists; use the launcher to resume it")
    settings, files = read_settings(settings_path)
    cases = load_pairs(spec_path)
    mask_source, specs = load_mask_specs(masks)
    models = backend(settings, files, device)
    rows = []
    for case, pairs in sorted(cases.items()):
        base_path = pairs[0][1]
        base_hash = sha(base_path)
        if any(sha(path) != base_hash for path in {path for _, path, _ in pairs} - {base_path}):
            raise Blocked("All arms for a case must use the same reference image")
        with Image.open(base_path) as im:
            original = im.convert("RGB")
        base = np.asarray(original)
        mask, mask_hash = load_mask(masks, specs.get(case), base_hash, original.size)
        original_keys = None
        for arm, _, path in sorted(pairs):
            candidate_hash = sha(path)
            with Image.open(path) as im:
                candidate = im.convert("RGB")
            if candidate.size != original.size:
                raise Blocked("Reference and candidate must share the same native image dimensions")
            pixels = np.asarray(candidate)
            if np.array_equal(base, pixels):
                distance, lpips_distance = 0.0, 0.0
            else:
                if original_keys is None:
                    original_keys = models.dino_keys(original)
                distance = dino_structure_distance(original_keys, models.dino_keys(candidate))
                lpips_distance = models.lpips_distance(base, pixels)
            if not math.isfinite(distance) or not math.isfinite(lpips_distance):
                raise Blocked("Paired metric produced a nonfinite score")
            psnr, status, count, error = background_error(base, pixels, mask)
            rows.append(dict(case_id=case, arm=arm, base_sha256=base_hash, candidate_sha256=candidate_hash,
                             mask_sha256=mask_hash, dino_structure=distance, lpips=lpips_distance,
                             background_psnr_db=psnr, background_status=status,
                             background_channels=count, background_squared_error=error))

    summaries = {}
    for arm in sorted({row["arm"] for row in rows}):
        arm_rows = [row for row in rows if row["arm"] == arm]
        channels = sum(row["background_channels"] for row in arm_rows)
        error = math.fsum(row["background_squared_error"] for row in arm_rows)
        valid = sum(row["background_channels"] > 0 for row in arm_rows)
        finite = [row["background_psnr_db"] for row in arm_rows if row["background_status"] == "finite"]
        summaries[arm] = dict(
            n=len(arm_rows), dino_structure_mean=float(np.mean([row["dino_structure"] for row in arm_rows])),
            lpips_mean=float(np.mean([row["lpips"] for row in arm_rows])),
            background_n=valid, background_exact_n=valid-len(finite), background_na_n=len(arm_rows)-valid,
            background_psnr_finite_mean_db=float(np.mean(finite)) if finite else None,
            background_psnr_pooled_db=10 * math.log10(255.0**2 * channels / error) if error else None,
            background_psnr_pooled_status="finite" if error else "identical_background" if channels else "unavailable",
        )
    report = {
        "schema": "safesg_paired_metrics_v1", "pairs_sha256": sha(spec_path),
        "settings_sha256": sha(settings_path), "masks_sha256": sha(masks) if masks else None,
        "mask_source": mask_source, "device": device,
        "protocol": {
            "dino_structure": f"Frobenius distance of the final DINO ViT-B/8 key cosine self-similarity matrices including CLS. Bilinear square resize to {settings['dino_size']} and ImageNet normalization.",
            "lpips": "Calibrated AlexNet v0.1 with native images scaled to [-1, 1]. Lower is closer to the reference.",
            "background_psnr": "Native RGB outside one common binary target mask per reference. Exact matches have infinite PSNR, represented by status.",
        },
        "arms": summaries, "rows": rows,
    }
    write(out, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate local asset hashes without model imports")
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--settings", required=True, type=Path)
    parser.add_argument("--masks", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.check:
        read_settings(args.settings)
        load_mask_specs(args.masks)
        if args.pairs:
            load_pairs(args.pairs)
        return
    if not args.pairs or not args.out:
        parser.error("scoring needs --pairs and --out")
    report = evaluate(args.pairs, args.settings, args.masks, args.out, args.device)
    print(json.dumps({"rows": len(report["rows"]), "schema": report["schema"]}))


if __name__ == "__main__":
    try:
        main()
    except (Blocked, ValueError, KeyError, OSError, ImportError) as error:
        sys.exit(f"PAIRED METRICS STOPPED: {error}")
