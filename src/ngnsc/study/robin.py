"""Offline ROBIN extraction on the study's accepted, unchanged preview images.

The output is an extractor-native graph, never model-confirmed evidence. Scores
are unavailable and remain null. A parseable prefix is insufficient: a saved
generation must have an observed EOS and must not exceed its fixed token cap.
All selected SAM masks, native text, token IDs, and input/asset hashes survive.
No weights, repositories, or packages are downloaded by this module.
"""
from __future__ import annotations

import importlib.metadata
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from ngnsc.artifacts import atomic_write_json
from ngnsc.batched.runner import load_checkpoint_manifest
from ngnsc.study.config import canonical, resolve_path, sha256_bytes
from ngnsc.study.layout import Layout, StudyRefusal, checksum_of, json_bytes, utc, write_once

ROBIN_COMMIT = "29146b9d81333e0af039c617b22ccf618031c07c"
ROBIN_MODEL = "jamepark3922/robin-qwen2.5-3b"
TERMINAL = {"complete", "truncated", "missing_finish_evidence", "malformed", "proposal_empty", "failed"}
PATH_FIELDS = ("repo", "checkpoint", "sam_checkpoint", "vision_checkpoint", "asset_lock", "sam_repo")
PACKAGES = ("torch", "torchvision", "transformers", "accelerate", "peft", "numpy", "safetensors",
            "open_clip_torch", "timm", "segment-anything", "pycocotools", "Pillow", "einops",
            "supervision", "sentence-transformers", "scikit-learn", "huggingface-hub")


def load_spec(path: Path) -> dict:
    """Resolve explicit local asset locations; never resolve a floating Hub name."""
    spec = json.loads(Path(path).read_text())
    if spec.get("schema") != "safesg-robin-config-v1":
        raise StudyRefusal("expected safesg-robin-config-v1")
    if spec.get("repo_commit") != ROBIN_COMMIT or spec.get("model_id") != ROBIN_MODEL:
        raise StudyRefusal("ROBIN source/model differ from the frozen dual-extractor configuration")
    if not re.fullmatch(r"[0-9a-f]{40}", str(spec.get("model_revision", ""))):
        raise StudyRefusal("ROBIN model_revision must be a resolved 40-character Hub commit")
    for key in PATH_FIELDS:
        if not spec.get(key):
            raise StudyRefusal(f"ROBIN config needs explicit local {key}")
        spec[key] = str(resolve_path(spec[key]))
    spec.setdefault("device", "cuda:0")
    spec.setdefault("dtype", "bfloat16")
    spec.setdefault("max_regions", 60)
    spec.setdefault("max_new_tokens", 4096)
    spec.setdefault("proposal", {"region_mode": "merged"})
    spec.setdefault("seed", 42)
    frozen_decoding = {"do_sample": False, "temperature": 1.0, "top_p": 1.0, "num_beams": 1, "use_cache": True}
    spec.setdefault("decoding", frozen_decoding)
    if spec["decoding"] != frozen_decoding:
        raise StudyRefusal("ROBIN decoding differs from the frozen greedy native settings")
    if spec["dtype"] != "bfloat16":
        raise StudyRefusal("the native ROBIN forward path requires the frozen bfloat16 dtype")
    if spec["device"] not in ("cuda", "cuda:0"):
        raise StudyRefusal("native ROBIN uses CUDA device 0; select another physical GPU with CUDA_VISIBLE_DEVICES")
    if not 1 <= spec["max_regions"] <= 99 or not 1 <= spec["max_new_tokens"] <= 8192:
        raise StudyRefusal("ROBIN supports 1..99 selected regions and 1..8192 new tokens")
    if spec["proposal"].get("region_mode") != "merged":
        raise StudyRefusal("the frozen proposal mode is merged whole/part SAM regions")
    if set(spec["proposal"]) - {"region_mode", "constructor_kwargs"}:
        raise StudyRefusal("unknown ROBIN proposal settings")
    if spec["proposal"].get("constructor_kwargs"):
        raise StudyRefusal("this run uses SAM alone; no external grounding model or captioner is enabled")
    return spec


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], check=False, capture_output=True, text=True)
    if result.returncode:
        raise StudyRefusal(f"cannot verify ROBIN checkout: {result.stderr.strip()[:200]}")
    return result.stdout.strip()


def _file_hash(path: Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _source_tree(repo: Path) -> dict:
    tracked = sorted(_git(repo, "ls-files").splitlines())
    unknown = _git(repo, "ls-files", "--others", "--exclude-standard").splitlines()
    if any(name.endswith((".py", ".so", ".json", ".yaml", ".yml")) for name in unknown):
        raise StudyRefusal(f"untracked importable source/config in {repo}; it could shadow pinned source")
    hasher = hashlib.sha256()
    for name in tracked:
        path = repo / name
        if path.is_file():
            hasher.update(name.encode() + b"\0" + _file_hash(path).encode() + b"\n")
    return {"commit": _git(repo, "rev-parse", "HEAD"), "tracked_tree_sha256": hasher.hexdigest()}


def validate_assets(spec: dict) -> dict:
    """Hash the real local assets and inference dependencies, without loading them."""
    repo, checkpoint = Path(spec["repo"]), Path(spec["checkpoint"])
    if _git(repo, "rev-parse", "HEAD") != spec["repo_commit"]:
        raise StudyRefusal("ROBIN checkout is not at its pinned source commit")
    if _git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise StudyRefusal("ROBIN tracked source has local modifications")
    source = repo / "svg" / "pipeline" / "robin.py"
    if not source.is_file():
        raise StudyRefusal(f"ROBIN native pipeline is missing: {source}")
    config_path = checkpoint / "config.json"
    if not config_path.is_file() or not (checkpoint / "model.safetensors.index.json").is_file():
        raise StudyRefusal("ROBIN requires the complete local sharded Stage-2 checkpoint")
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    required_shards = sorted(set(index["weight_map"].values()))
    for name in required_shards:
        if Path(name).name != name or not (checkpoint / name).is_file():
            raise StudyRefusal(f"missing/invalid ROBIN checkpoint shard: {name}")
    if not (checkpoint / "tokenizer_config.json").is_file():
        raise StudyRefusal("ROBIN local tokenizer sidecars are missing")
    files = sorted(p for p in checkpoint.rglob("*") if p.is_file()
                   and ".cache" not in p.relative_to(checkpoint).parts and ".git" not in p.relative_to(checkpoint).parts)
    assets = {"model/" + p.relative_to(checkpoint).as_posix(): {"sha256": _file_hash(p), "bytes": p.stat().st_size}
              for p in files}
    for key in ("sam_checkpoint", "vision_checkpoint"):
        path = Path(spec[key])
        if not path.is_file():
            raise StudyRefusal(f"missing local ROBIN asset {key}: {path}")
        assets[key] = {"sha256": _file_hash(path), "bytes": path.stat().st_size}
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    # Every tracked Python/config source is pinned as well as the Git revision.
    tracked = _git(repo, "ls-files").splitlines()
    source_hashes = {name: checksum_of(repo / name) for name in tracked
                     if name.endswith((".py", ".json", ".yaml", ".yml")) and (repo / name).is_file()}
    lock_path, sam_repo = Path(spec["asset_lock"]), Path(spec["sam_repo"])
    if not lock_path.is_file():
        raise StudyRefusal("ROBIN ASSET_LOCK.json missing; complete the explicit host setup first")
    lock = json.loads(lock_path.read_text())
    if lock.get("schema") != "safesg-robin-asset-lock-v1" or lock.get("model_revision") != spec["model_revision"]:
        raise StudyRefusal("ROBIN asset lock schema/model revision differs")
    for name, pinned in lock.get("files", {}).items():
        key = "vision_checkpoint" if name == "open_clip_pytorch_model.bin" else "sam_checkpoint" if name == "sam_vit_h_4b8939.pth" else name
        if assets.get(key) != pinned:
            raise StudyRefusal(f"ROBIN asset differs from its frozen setup lock: {name}")
    expected_names = {"model/" + p.relative_to(checkpoint).as_posix() for p in files}
    if expected_names != {name for name in lock.get("files", {}) if name.startswith("model/")}:
        raise StudyRefusal("ROBIN model asset membership differs from the setup lock")
    if lock.get("source") != _source_tree(repo) or lock.get("sam_source") != _source_tree(sam_repo):
        raise StudyRefusal("ROBIN/SAM source bytes differ from the setup lock")
    if _git(sam_repo, "status", "--porcelain", "--untracked-files=no"):
        raise StudyRefusal("SAM tracked source has local modifications")
    actual_packages = {distribution.metadata.get("Name", "").lower().replace("_", "-"): distribution.version
                       for distribution in importlib.metadata.distributions() if distribution.metadata.get("Name")}
    frozen_env = lock.get("environment", {})
    if frozen_env.get("packages") != dict(sorted(actual_packages.items())) or frozen_env.get("python") != \
            f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}":
        raise StudyRefusal("ROBIN inference environment differs from its frozen setup lock")
    return {"assets": assets, "source_sha256": source_hashes, "packages": versions,
            "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "repo_commit": spec["repo_commit"], "asset_lock_sha256": checksum_of(lock_path)}


def identity(spec: dict, asset_record: dict) -> str:
    settings = {k: v for k, v in spec.items() if k not in PATH_FIELDS}
    return sha256_bytes(canonical({"settings": settings, "assets": asset_record,
                                  "adapter_sha256": checksum_of(Path(__file__))}))


def completion(metadata: dict, token_cap: int) -> dict:
    """Observed native sequence termination, not a guess from response syntax."""
    ids = metadata.get("generated_token_ids")
    eos_ids = metadata.get("eos_token_ids")
    if not isinstance(ids, list) or not ids or not isinstance(eos_ids, list) or not eos_ids:
        return {"valid_complete": False, "status": "missing_finish_evidence", "generated_tokens": len(ids or []),
                "eos_observed": False, "token_cap": token_cap}
    if any(not isinstance(i, int) for i in ids + eos_ids):
        raise ValueError("native token evidence is not an integer sequence")
    ended = ids[-1] in set(eos_ids)
    count = len(ids)
    status = "complete" if ended and count <= token_cap else "truncated" if count >= token_cap else "missing_finish_evidence"
    return {"valid_complete": status == "complete", "status": status, "generated_tokens": count,
            "eos_observed": ended, "token_cap": token_cap, "at_token_limit": count >= token_cap}


def normalize(raw: str, regions: list, width: int, height: int) -> dict:
    """Strict native text parser: preserve source region IDs, never invent scores."""
    match = re.fullmatch(r"\s*Objects:\s*(.*?)\s*Relations:\s*(.*?)\s*", raw, re.S)
    if not match:
        raise ValueError("ROBIN output requires Objects and Relations sections")
    objects = list(re.finditer(r"region(\d+):\s*(.*?)(?=\s*region\d+:|$)", match[1], re.S))
    if (match[1][:objects[0].start()].strip() if objects else match[1].strip()):
        raise ValueError("malformed ROBIN object section")
    nodes, edges, seen = [], [], set()
    for item in objects:
        rid = int(item[1])
        label = re.sub(r"<[^>]+>", "", item[2]).strip()
        if rid in seen or not 1 <= rid <= len(regions) or not label:
            raise ValueError("duplicate/invalid ROBIN region or empty label")
        seen.add(rid)
        x, y, w, h = map(float, regions[rid - 1]["bbox_xywh"])
        box = [max(0., x), max(0., y), min(float(width), x + w), min(float(height), y + h)]
        if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
            raise ValueError("ROBIN proposal has an invalid box")
        nodes.append({"id": f"region{rid}", "region_id": rid, "label": label, "bbox_xyxy": box,
                      "confidence": None, "score": None, "attributes": {}})
    sources = set()
    for line in match[2].splitlines():
        if not line.strip():
            continue
        row = re.fullmatch(r"\s*region(\d+):\s*(.*)", line)
        if not row or int(row[1]) not in seen or int(row[1]) in sources:
            raise ValueError("malformed/unknown/duplicate ROBIN relation source")
        source = int(row[1])
        sources.add(source)
        if not row[2].strip():
            continue
        for entry in row[2].split(","):
            target = re.fullmatch(r"\s*region(\d+)\s+(.+?)\s*", entry)
            if not target or int(target[1]) not in seen:
                raise ValueError("malformed or dangling ROBIN relation")
            edges.append({"source": f"region{source}", "target": f"region{int(target[1])}",
                          "predicate": target[2], "confidence": None, "score": None})
    return {"nodes": nodes, "edges": edges, "score_semantics": "unavailable; null is not zero confidence",
            "verification": "extractor prediction only; no independent or model self-verification"}


def _mask_record(mask: Any) -> dict:
    """COCO RLE in image coordinates. Byte counts are preserved as ASCII."""
    if isinstance(mask, dict):
        if not {"size", "counts"} <= set(mask):
            raise ValueError("SAM segmentation is not a COCO RLE")
        counts = mask["counts"]
        return {"size": [int(v) for v in mask["size"]],
                "counts": counts.decode("ascii") if isinstance(counts, bytes) else counts,
                "encoding": "coco_rle"}
    import numpy as np
    from pycocotools import mask as mask_utils
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError("SAM segmentation must be a 2D image mask")
    return _mask_record(mask_utils.encode(np.asfortranarray(array.astype("uint8"))))


def _plain(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


class NativeRobin:
    """One resident native model; generation interception retains actual token IDs."""
    def __init__(self, spec: dict):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        sys.path.insert(0, spec["repo"])
        import torch
        import segment_anything
        from segment_anything import sam_model_registry
        from svg.pipeline.region_proposal.region_generator import SamGroundingDinoRegionGenerator
        import svg.pipeline.robin as native_pipeline
        from svg.pipeline.robin import RobinPipeline
        from svg.model.language_model.robin_qwen import RobinQwenForCausalLM, RobinQwenConfig
        if (not Path(native_pipeline.__file__).resolve().is_relative_to(Path(spec["repo"]).resolve())
                or not Path(segment_anything.__file__).resolve().is_relative_to(Path(spec["sam_repo"]).resolve())):
            raise StudyRefusal("imported ROBIN/SAM modules do not belong to the verified pinned checkouts")
        self.spec, self.torch = spec, torch
        torch.manual_seed(spec["seed"])
        torch.cuda.manual_seed_all(spec["seed"])
        sam = sam_model_registry["vit_h"](checkpoint=spec["sam_checkpoint"]).to(spec["device"])
        kwargs = dict(spec["proposal"].get("constructor_kwargs", {}))
        if "sam_model" in kwargs:
            raise StudyRefusal("proposal constructor cannot override the pinned SAM model")
        self.regions = SamGroundingDinoRegionGenerator(sam_model=sam, **kwargs)
        # Upstream's model config contains the author's CLIP path. Supply a
        # config object in memory; retain immutable downloaded checkpoint bytes.
        original_loader = RobinQwenForCausalLM.from_pretrained
        original_descriptor = RobinQwenForCausalLM.__dict__.get("from_pretrained")
        local_config = RobinQwenConfig.from_pretrained(spec["checkpoint"], local_files_only=True)
        local_config.mm_vision_tower = spec["vision_checkpoint"]

        def local_loader(cls, *args, **kwargs):
            kwargs.update(config=local_config, local_files_only=True)
            return original_loader(*args, **kwargs)

        RobinQwenForCausalLM.from_pretrained = classmethod(local_loader)
        try:
            self.pipeline = RobinPipeline(spec["checkpoint"], device=spec["device"], max_regions=spec["max_regions"])
        finally:
            if original_descriptor is None:
                delattr(RobinQwenForCausalLM, "from_pretrained")
            else:
                RobinQwenForCausalLM.from_pretrained = original_descriptor
        self._restore_scales(self.pipeline.model, Path(spec["checkpoint"]))
        self.pipeline.model.to(dtype=getattr(torch, spec["dtype"]))
        self.runtime = {"proposal_constructor": str(inspect.signature(SamGroundingDinoRegionGenerator.__init__)),
                        "proposal_generate": str(inspect.signature(SamGroundingDinoRegionGenerator.generate_regions)),
                        "vision_config_override": "in-memory local CLIP asset; source checkpoint unchanged",
                        "cuda": torch.version.cuda, "torch": torch.__version__,
                        "device_name": torch.cuda.get_device_name(spec["device"]) if torch.cuda.is_available() else None}

    @staticmethod
    def _restore_scales(model: Any, checkpoint: Path) -> None:
        """HF's old BERT loader renames ConvNeXt gamma keys; restore trained values."""
        import torch
        from safetensors import safe_open
        index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
        scales = {name: p for name, p in model.named_parameters()
                  if "vision_tower" in name and name.endswith(".gamma")}
        if not scales or any(name not in index for name in scales):
            raise StudyRefusal("ROBIN checkpoint lacks trained ConvNeXt layer scales")
        with torch.no_grad():
            for name, parameter in scales.items():
                with safe_open(str(checkpoint / index[name]), framework="pt", device="cpu") as tensors:
                    value = tensors.get_tensor(name)
                    if value.shape != parameter.shape:
                        raise StudyRefusal(f"ROBIN ConvNeXt scale shape mismatch: {name}")
                    parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))

    def predict(self, image: Any) -> dict:
        started = time.monotonic()
        proposed = self.regions.generate_regions(image, region_mode=self.spec["proposal"]["region_mode"])
        # Stable original ordinal breaks equal-area ties. Record IDs before selection.
        selected = sorted(enumerate(proposed), key=lambda pair: (-pair[1].get("area", 0), pair[0]))[:self.spec["max_regions"]]
        regions = []
        for index, (ordinal, region) in enumerate(selected, 1):
            if "segmentation" not in region:
                raise ValueError("SAM output omitted its segmentation mask")
            record = {k: _plain(v) for k, v in region.items() if k != "segmentation"}
            record.update(region_id=index, source_proposal_index=ordinal,
                          bbox_xywh=_plain(region["bbox"]), segmentation=_mask_record(region["segmentation"]))
            regions.append(record)
        if not selected:
            return {"raw_response": "", "regions": [], "generation": {}, "proposal_empty": True,
                    "proposal_count": len(proposed), "proposal_seconds": time.monotonic() - started}
        proposal_s = time.monotonic() - started
        original = self.pipeline.model.generate
        captured = []

        def capture(*args, **kwargs):
            result = original(*args, **kwargs)
            sequences = result.sequences if hasattr(result, "sequences") else result
            ids = sequences[0].detach().cpu().tolist()
            inputs = kwargs.get("input_ids", kwargs.get("inputs"))
            if inputs is None and args and hasattr(args[0], "shape") and len(args[0].shape) == 2:
                inputs = args[0]
            prefix = inputs[0].detach().cpu().tolist() if inputs is not None else []
            # Inputs-embeds generation returns only generated IDs. Strip a prefix
            # only when the emitted IDs actually contain the complete input IDs.
            new_ids = ids[len(prefix):] if prefix and ids[:len(prefix)] == prefix else ids
            eos = kwargs.get("eos_token_id")
            if eos is None:
                eos = getattr(getattr(self.pipeline.model, "generation_config", None), "eos_token_id", None)
            if eos is None:
                eos = getattr(getattr(self.pipeline, "tokenizer", None), "eos_token_id", None)
            eos = eos if isinstance(eos, list) else [eos] if eos is not None else []
            captured.append({"generated_token_ids": new_ids, "eos_token_ids": eos,
                             "native_sequence_token_ids": ids, "input_token_count": len(prefix)})
            return result

        self.pipeline.model.generate = capture
        # The upstream parser silently drops malformed links. Preserve its raw
        # text even when that parser would fail; normalization below is strict.
        original_parser = self.pipeline.parse_scene_graph
        self.pipeline.parse_scene_graph = lambda raw: None
        try:
            with self.torch.inference_mode():
                _, raw = self.pipeline.generate_scene_graph(image, [r for _, r in selected], do_sample=False,
                                                           temperature=1.0, max_new_tokens=self.spec["max_new_tokens"])
        finally:
            self.pipeline.model.generate = original
            self.pipeline.parse_scene_graph = original_parser
        if len(captured) != 1:
            raise ValueError(f"expected one native ROBIN generation call, observed {len(captured)}")
        return {"raw_response": raw, "regions": regions, "generation": captured[0],
                "proposal_count": len(proposed), "proposal_seconds": proposal_s,
                "total_seconds": time.monotonic() - started}


def _safe_unit(layout: Layout, unit_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", unit_id):
        raise StudyRefusal("invalid unit ID")
    return layout.unit(unit_id)


def _inputs(cfg: Any, layout: Layout, unit_id: str) -> tuple:
    unit = _safe_unit(layout, unit_id)
    accepted_path = unit / "generation" / "ACCEPTED.json"
    manifest_path = unit / "extraction" / "checkpoint_manifest.json"
    if not accepted_path.is_file() or not manifest_path.is_file():
        raise StudyRefusal(f"{unit_id}: accepted generation and shared checkpoint manifest are required")
    accepted = json.loads(accepted_path.read_text())
    digests = accepted.get("outputs_sha256")
    if not digests:
        raise StudyRefusal("accepted generation has no frozen output hashes")
    for rel, want in digests.items():
        path = layout.abs(rel).resolve()
        if not path.is_relative_to(layout.root) or not path.is_file() or checksum_of(path) != want:
            raise StudyRefusal(f"accepted generation evidence changed or missing: {rel}")
    manifest = load_checkpoint_manifest(manifest_path)
    if manifest.scale_indices != sorted(cfg.extraction["scales"]):
        raise StudyRefusal("ROBIN must use the exact configured checkpoint scales used by Qwen")
    image_paths = set()
    for job in manifest.jobs:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", job.job_id) or job.job_id in (".", ".."):
            raise StudyRefusal("invalid checkpoint job ID")
        path = layout.abs(job.image_path).resolve()
        rel = layout.rel(path)
        if not path.is_relative_to(layout.root) or rel not in digests or digests[rel] != job.image_sha256:
            raise StudyRefusal(f"{job.job_id}: image is not part of the accepted, unchanged generation")
        if rel in image_paths:
            raise StudyRefusal("ROBIN checkpoint manifest repeats an image path")
        image_paths.add(rel)
    wanted = {rel for rel in digests if any(rel.endswith(f"/previews/scale_{scale:02d}.png")
                                           for scale in cfg.extraction["scales"])}
    if wanted != image_paths:
        raise StudyRefusal("ROBIN checkpoint membership differs from the accepted preview cohort")
    return manifest, {"accepted_generation_sha256": checksum_of(accepted_path),
                      "checkpoint_manifest_sha256": checksum_of(manifest_path)}


def _verify_job(directory: Path, job: Any, signature: str) -> Optional[dict]:
    path = directory / "status.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if record.get("identity") != signature or record.get("image_sha256") != job.image_sha256:
        raise StudyRefusal(f"{job.job_id}: saved ROBIN input/settings identity differs")
    if record.get("status") not in TERMINAL:
        return None
    for name, want in record.get("artifacts_sha256", {}).items():
        if Path(name).name != name or not (directory / name).is_file() or checksum_of(directory / name) != want:
            raise StudyRefusal(f"{job.job_id}: changed or missing ROBIN evidence {name}")
    required = {"response.json", "regions.json"} | ({"graph.json"} if record["status"] == "complete" else set())
    if not required <= set(record.get("artifacts_sha256", {})):
        raise StudyRefusal(f"{job.job_id}: ROBIN status omitted evidence hashes")
    if record["status"] == "complete":
        response = json.loads((directory / "response.json").read_text())
        assessed = completion(response.get("generation", {}), record["token_cap"])
        if not assessed["valid_complete"] or not record.get("valid_complete"):
            raise StudyRefusal(f"{job.job_id}: saved complete graph lacks observed native EOS")
    return record


def run_unit(cfg: Any, layout: Layout, unit_id: str, spec: dict,
             backend_factory: Optional[Callable] = None, finalize_failures: bool = False,
             asset_record: Optional[dict] = None, log=print) -> dict:
    """Resume one unit. The injected backend is for CPU tests, never a CLI option."""
    manifest, inputs = _inputs(cfg, layout, unit_id)
    assets = validate_assets(spec) if asset_record is None else asset_record
    signature = identity(spec, assets)
    directory = _safe_unit(layout, unit_id) / "robin"
    config_record = {"schema": "safesg-study-robin-identity-v1", "identity": signature,
                     "settings": {k: v for k, v in spec.items() if k not in PATH_FIELDS}, "assets": assets,
                     "adapter_sha256": checksum_of(Path(__file__))}
    write_once(directory / "CONFIG.json", json_bytes(config_record))
    stage_path = directory / "STAGE.json"
    stage = json.loads(stage_path.read_text()) if stage_path.exists() else {}
    if stage and (stage.get("inputs") != inputs or stage.get("identity") != signature
                  or stage.get("study_settings_sha256") != cfg.settings_hash):
        raise StudyRefusal(f"{unit_id}: ROBIN stage input/asset/settings changed since freeze")
    saved = {}
    for job in manifest.jobs:
        record = _verify_job(directory / "jobs" / job.job_id, job, signature)
        if record:
            pinned_status = stage.get("job_status_sha256", {}).get(job.job_id)
            if pinned_status and pinned_status != checksum_of(directory / "jobs" / job.job_id / "status.json"):
                raise StudyRefusal(f"{job.job_id}: ROBIN status changed since its stage record")
            saved[job.job_id] = record
    if len(saved) == len(manifest.jobs) and stage.get("state", "").startswith("complete"):
        return verify_unit(cfg, layout, unit_id, spec, allow_recorded_failures=finalize_failures, asset_record=assets)
    if layout.stop_requested():
        raise StudyRefusal(f"study stop file present: {layout.stop_file}")
    stage = stage or {"schema": "safesg-study-robin-stage-v1", "unit": unit_id, "identity": signature,
                      "study_settings_sha256": cfg.settings_hash, "inputs": inputs, "attempts": [],
                      "backend_load_seconds": 0., "inference_elapsed_seconds": 0., "elapsed_seconds": 0.}
    attempt = {"number": len(stage["attempts"]) + 1, "started_utc": utc(), "state": "running",
               "jobs_reused": len(saved), "new_jobs": 0, "backend_load_seconds": 0., "inference_elapsed_seconds": 0.}
    stage["attempts"].append(attempt)
    stage.update(state="running", planned_jobs=len(manifest.jobs), updated_utc=utc())
    atomic_write_json(stage_path, stage)
    started = time.monotonic()
    backend = None
    try:
        pending = [job for job in manifest.jobs if job.job_id not in saved]
        if pending:
            before = time.monotonic()
            backend = (backend_factory or NativeRobin)(spec)
            attempt["backend_load_seconds"] = time.monotonic() - before
            stage["runtime"] = getattr(backend, "runtime", {})
        for job in pending:
            if layout.stop_requested():
                raise KeyboardInterrupt("study stop requested")
            from PIL import Image
            image_path = layout.abs(job.image_path)
            if not image_path.is_file() or checksum_of(image_path) != job.image_sha256:
                raise StudyRefusal(f"{job.job_id}: accepted image changed before ROBIN inference")
            job_dir = directory / "jobs" / job.job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            # Partial attempts survive independently. Terminal result paths are
            # written only after all artifacts have been safely persisted.
            attempt_path = job_dir / "attempts" / f"attempt_{attempt['number']:03d}.json"
            atomic_write_json(attempt_path, {"started_utc": utc(), "identity": signature, "state": "running"})
            call_start = time.monotonic()
            raw_result, graph, error = None, None, None
            try:
                with Image.open(image_path) as source:
                    image = source.convert("RGB")
                    width, height = image.size
                    # Only the RGB pixels reach the model. Labels, prompts,
                    # trajectory IDs and scale metadata remain outside it.
                    raw_result = backend.predict(image)
                assessed = completion(raw_result.get("generation", {}), spec["max_new_tokens"])
                status = "proposal_empty" if raw_result.get("proposal_empty") else assessed["status"]
                if status == "complete":
                    graph = normalize(raw_result["raw_response"], raw_result["regions"], width, height)
                    graph.update(schema="safesg-robin-graph-v1", job_id=job.job_id, identity=signature,
                                 image_sha256=job.image_sha256, image_width=width, image_height=height,
                                 extractor="robin", valid_complete=True)
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:
                status = "malformed" if raw_result is not None else "failed"
                assessed = {"valid_complete": False, "status": status}
                error = f"{type(exc).__name__}: {exc}"[:1000]
            elapsed = time.monotonic() - call_start
            attempt["inference_elapsed_seconds"] += elapsed
            attempt["new_jobs"] += 1
            response = {"schema": "safesg-robin-response-v1", "job_id": job.job_id, "identity": signature,
                        "image_sha256": job.image_sha256, "native": raw_result,
                        "raw_response": (raw_result or {}).get("raw_response"),
                        "generation": (raw_result or {}).get("generation", {}), "error": error}
            artifacts = {"response.json": response, "regions.json": {"schema": "safesg-robin-regions-v1",
                         "image_sha256": job.image_sha256, "selected_regions": (raw_result or {}).get("regions", []),
                         "proposal_count": (raw_result or {}).get("proposal_count"),
                         "region_source": "SAM merged whole/part; selection by descending area, stable source order"}}
            if graph is not None:
                artifacts["graph.json"] = graph
            digests = {name: atomic_write_json(job_dir / name, payload) for name, payload in artifacts.items()}
            record = {"schema": "safesg-robin-job-v1", "job_id": job.job_id, "identity": signature,
                      "image_sha256": job.image_sha256, "status": status, "valid_complete": status == "complete",
                      "completion": assessed, "token_cap": spec["max_new_tokens"], "elapsed_seconds": elapsed,
                      "artifacts_sha256": digests, "error": error, "finished_utc": utc(),
                      "n_nodes": len((graph or {}).get("nodes", [])), "n_edges": len((graph or {}).get("edges", []))}
            atomic_write_json(job_dir / "status.json", record)
            atomic_write_json(attempt_path, {"state": status, "finished_utc": utc(), "status_sha256": checksum_of(job_dir / "status.json")})
            saved[job.job_id] = record
            stage["job_status_sha256"] = {jid: checksum_of(directory / "jobs" / jid / "status.json") for jid in saved}
            stage["job_status_counts"] = dict(Counter(item["status"] for item in saved.values()))
            atomic_write_json(stage_path, stage)
            log(f"ROBIN {unit_id}: {len(saved)}/{len(manifest.jobs)} recorded; {job.job_id}: {status}")
        invalid = sum(not result["valid_complete"] for result in saved.values())
        stage["state"] = "complete" if not invalid else "complete_with_recorded_failures" if finalize_failures else "incomplete"
        attempt["state"] = stage["state"]
    except BaseException as exc:
        attempt.update(state="interrupted" if isinstance(exc, KeyboardInterrupt) else "refused" if isinstance(exc, StudyRefusal) else "crashed",
                       error=f"{type(exc).__name__}: {exc}"[:1000])
        stage["state"] = "incomplete"
        raise
    finally:
        attempt.update(finished_utc=utc(), elapsed_seconds=time.monotonic() - started)
        for key in ("backend_load_seconds", "inference_elapsed_seconds", "elapsed_seconds"):
            stage[key] += attempt[key]
        stage.update(updated_utc=utc(), jobs_seen=len(saved),
                     valid_complete_jobs=sum(bool(r["valid_complete"]) for r in saved.values()),
                     job_status_counts=dict(Counter(r["status"] for r in saved.values())))
        atomic_write_json(stage_path, stage)
        # Native models are process-local; the command exits between units to
        # release CUDA memory before the next generator/extractor stage.
        del backend
    return stage


def verify_unit(cfg: Any, layout: Layout, unit_id: str, spec: dict,
                allow_recorded_failures: bool = False, asset_record: Optional[dict] = None) -> dict:
    manifest, inputs = _inputs(cfg, layout, unit_id)
    assets = validate_assets(spec) if asset_record is None else asset_record
    signature = identity(spec, assets)
    directory = _safe_unit(layout, unit_id) / "robin"
    stage_path = directory / "STAGE.json"
    if not stage_path.is_file():
        raise StudyRefusal(f"{unit_id}: ROBIN stage has not run")
    stage = json.loads(stage_path.read_text())
    if stage.get("identity") != signature or stage.get("inputs") != inputs or stage.get("study_settings_sha256") != cfg.settings_hash:
        raise StudyRefusal(f"{unit_id}: ROBIN stage identity/inputs differ")
    expected_config = {"schema": "safesg-study-robin-identity-v1", "identity": signature,
                       "settings": {k: v for k, v in spec.items() if k not in PATH_FIELDS}, "assets": assets,
                       "adapter_sha256": checksum_of(Path(__file__))}
    if not (directory / "CONFIG.json").is_file() or json.loads((directory / "CONFIG.json").read_text()) != expected_config:
        raise StudyRefusal(f"{unit_id}: ROBIN configuration evidence changed or missing")
    counts = Counter()
    for job in manifest.jobs:
        path = directory / "jobs" / job.job_id
        record = _verify_job(path, job, signature)
        if record is None:
            counts["missing_or_interrupted"] += 1
            continue
        expected = stage.get("job_status_sha256", {}).get(job.job_id)
        if expected != checksum_of(path / "status.json"):
            raise StudyRefusal(f"{job.job_id}: ROBIN status differs from frozen stage evidence")
        counts[record["status"]] += 1
    valid = counts.get("complete", 0)
    integrity_ok = not counts.get("missing_or_interrupted", 0) and stage.get("state", "").startswith("complete")
    ok = integrity_ok and (allow_recorded_failures or valid == len(manifest.jobs))
    return {"schema": "safesg-robin-verification-v1", "unit": unit_id, "ok": bool(ok),
            "integrity_ok": bool(integrity_ok), "planned_jobs": len(manifest.jobs), "valid_complete_jobs": valid,
            "job_status_counts": dict(counts), "state": stage.get("state"), "identity": signature,
            "backend_load_seconds": stage.get("backend_load_seconds"),
            "inference_elapsed_seconds": stage.get("inference_elapsed_seconds"),
            "elapsed_seconds": stage.get("elapsed_seconds"),
            "limitations": "Complete means syntactically valid with observed EOS; it does not establish image truth."}
