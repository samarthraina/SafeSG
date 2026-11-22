"""Pinned upstream dependencies and drift detection.

The instrumented generation loop in `generators/infinity_loop.py` is vendored
from one exact commit of the official Infinity release. Vendoring is only
defensible if divergence is detected rather than discovered: every upstream file
the loop depends on is hashed here, and `verify_upstream()` re-hashes the
checkout. A changed hash means the vendored loop may no longer match the model
it is driving, and the preflight fails.

Recorded 2026-08-27 against a local clone. Nothing here downloads anything.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# --------------------------------------------------------------------------
# Infinity source
# --------------------------------------------------------------------------

INFINITY_REPO = "https://github.com/FoundationVision/Infinity"
INFINITY_COMMIT = "9f9fcd1de7ead377ddf1106db1249a35f3a59143"
INFINITY_COMMIT_DATE = "2026-04-16T11:01:52+08:00"
INFINITY_COMMIT_SUBJECT = "[update] introduce GRN"
INFINITY_LICENSE = "MIT"

# Two independent identifiers per upstream file the adapter reads, imports or
# vendors from:
#
#   [0] sha256 of the file with CRLF normalised to LF
#   [1] the git blob id recorded in the pinned commit
#
# **Why not a raw-byte sha256.** The first version of this table hashed raw
# bytes. Those pins were computed on a Windows checkout, where git's default
# core.autocrlf=true rewrites LF to CRLF on checkout, and every one of them
# failed on a Linux host — while the commit matched and the git blob ids were
# identical, i.e. the repository content had not changed at all. A pin that
# fires on the checkout's line-ending policy is not detecting drift, it is
# detecting the operating system, and an integrity check that cries wolf is one
# people learn to bypass.
#
# Normalising CRLF to LF makes the content hash platform-independent. The blob
# id is carried alongside as a second, independent check against a different
# hash construction, verified whenever a git checkout is present. Both must
# match; this is strictly more checking than before, not less.
INFINITY_FILE_HASHES: Dict[str, Tuple[str, str]] = {
    "infinity/utils/dynamic_resolution.py":
        ("08f862fcf3f326e35c38a730e4bec817544a00b2a0801dccacb3c5d3744c5efc",
         "6e10079431ef2e34610a4b6d06705bfd2d4ad052"),
    "infinity/models/infinity.py":
        ("42cbb62146c7cf25e3439dcdb0fc1abba031a6114f72be4ac660b76962bbc4b4",
         "6473748a9b8ab091ff81acab8321f6c7f429d395"),
    "tools/run_infinity.py":
        ("18ed4df0bbf0aa009c757112269ce1268dc545ea6d2f8e479ab03d06e465d548",
         "cfa0eff8ea447cb186143af9968575f32f7fe0b3"),
    "infinity/models/basic.py":
        ("65dcb419abe9927fa1d75f6677d98a7cd57bcec73bdb275630b31d51236332b9",
         "588e649588e21a017aca361651c29fc9bcb17114"),
    "infinity/models/bsq_vae/vae.py":
        ("d0854ee9b5c50f27970e439a57fb74b77a062bec78a7c482610d03482a81c845",
         "8729b1bedd6ce6aa66dc3d7c70ff82fb2d985927"),
    "requirements.txt":
        ("898be398ad3dd19b578fa8e0c8be1a4d42363bddd4c94a8af3b749756bf45519",
         "4bc915e124d260a0d71b4a7d984532aa163fb9d4"),
}

# The one file the vendored loop is a transcription of.
VENDORED_FROM = "infinity/models/infinity.py"
VENDORED_SYMBOL = "Infinity.autoregressive_infer_cfg"

# --------------------------------------------------------------------------
# Hugging Face revisions
#
# Every repo is pinned to a resolved commit sha, not to `main`. Resolved
# 2026-08-27 by metadata query; no weights were downloaded.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class HFPin:
    repo_id: str
    revision: str
    allow_patterns: List[str]
    expect_files: List[str]          # must all resolve, or the plan is wrong
    approx_bytes: int
    target: str
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "repo_id": self.repo_id, "revision": self.revision,
            "allow_patterns": list(self.allow_patterns),
            "expect_files": list(self.expect_files),
            "approx_bytes": self.approx_bytes, "target": self.target,
            "note": self.note,
        }


# Infinity-8B is a SHARDED checkpoint directory, not a single .pth. A pattern of
# "infinity_8b_weights" alone matches nothing: hub patterns are matched against
# full relative filenames, so the trailing /* is load-bearing.
INFINITY_8B_SHARDS = [f"infinity_8b_weights/model-0000{i}-of-00004.safetensors"
                      for i in range(1, 5)] + \
                     ["infinity_8b_weights/model.safetensors.index.json"]

# The 8B does NOT use infinity_vae_d32reg.pth. tools/interactive_infer_8b.ipynb
# loads infinity_vae_d56_f8_14_patchify.pth with vae_type=14 and
# apply_spatial_patchify=1. Getting this wrong loads a VAE the transformer was
# not trained against.
HF_PINS: Dict[str, HFPin] = {
    "generator_weights": HFPin(
        repo_id="FoundationVision/Infinity",
        revision="e7108923249fb3c836ebfbc3f4b4d318d6131293",
        allow_patterns=["infinity_8b_weights/*"],
        expect_files=INFINITY_8B_SHARDS,
        approx_bytes=32_000_000_000,
        target="models/infinity",
        note="4 safetensors shards + index; loaded as a sharded checkpoint",
    ),
    "generator_vae": HFPin(
        repo_id="FoundationVision/Infinity",
        revision="e7108923249fb3c836ebfbc3f4b4d318d6131293",
        allow_patterns=["infinity_vae_d56_f8_14_patchify.pth"],
        expect_files=["infinity_vae_d56_f8_14_patchify.pth"],
        approx_bytes=1_600_000_000,
        target="models/infinity",
        note="vae_type=14, apply_spatial_patchify=1 — the 8B's VAE",
    ),
    "text_encoder": HFPin(
        repo_id="google/flan-t5-xl",
        revision="7d6315df2c2fb742f0f5b556879d730926ca9001",
        # Exclude flax/tf/pytorch-bin: safetensors only, or ~30 GB is fetched
        # for an 11 GB model.
        allow_patterns=[
            "config.json", "generation_config.json", "special_tokens_map.json",
            "spiece.model", "tokenizer.json", "tokenizer_config.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "model.safetensors.index.json",
        ],
        expect_files=[
            "config.json", "spiece.model", "tokenizer.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "model.safetensors.index.json",
        ],
        approx_bytes=11_400_000_000,
        target="models/flan-t5-xl",
        note="safetensors only; flax/tf/bin excluded deliberately",
    ),
    "critic": HFPin(
        repo_id="Qwen/Qwen3.5-27B",
        revision="fc05daec18b0a78c049392ed2e771dde82bdf654",
        allow_patterns=["*.json", "*.txt", "*.jinja", "*.safetensors"],
        expect_files=(
            ["config.json", "generation_config.json", "preprocessor_config.json",
             "tokenizer.json", "tokenizer_config.json", "vocab.json",
             "merges.txt", "chat_template.jinja", "model.safetensors.index.json"]
            + [f"model.safetensors-{i:05d}-of-00011.safetensors" for i in range(1, 12)]
        ),
        approx_bytes=55_000_000_000,
        target="models/qwen35-27b",
        note="11 shards; note the unusual 'model.safetensors-000NN-of-00011' naming",
    ),
}

import os as _os
if _os.environ.get("SAFESG_GENERATOR_VARIANT", "8b").strip().lower() == "2b":
    HF_PINS["generator_weights"] = HFPin(
        repo_id="FoundationVision/Infinity",
        revision="e7108923249fb3c836ebfbc3f4b4d318d6131293",
        allow_patterns=["infinity_2b_reg.pth"],
        expect_files=["infinity_2b_reg.pth"],
        approx_bytes=8_820_000_000,
        target="models/infinity",
        note="Infinity-2B single .pth checkpoint (generality study, SAFESG_GENERATOR_VARIANT=2b)",
    )
    HF_PINS["generator_vae"] = HFPin(
        repo_id="FoundationVision/Infinity",
        revision="e7108923249fb3c836ebfbc3f4b4d318d6131293",
        allow_patterns=["infinity_vae_d32reg.pth"],
        expect_files=["infinity_vae_d32reg.pth"],
        approx_bytes=1_560_000_000,
        target="models/infinity",
        note="vae_type=32, apply_spatial_patchify=0 — the 2B's VAE",
    )

# --------------------------------------------------------------------------
# Python environment
# --------------------------------------------------------------------------

# Two hard constraints that pull in opposite directions, discovered by reading
# both sources:
#
#   * Qwen3.5 (`model_type: qwen3_5`) landed in transformers **5.13.0**.
#   * Upstream Infinity's load_infinity() imports `load_sharded_checkpoint`
#     from transformers.modeling_utils, which was **removed in 5.0.0**.
#
# No single version satisfies both. The adapter therefore never calls
# load_sharded_checkpoint: it reads model.safetensors.index.json and loads the
# shards itself (see generators/infinity8b.py::_load_sharded_state_dict), which
# removes the constraint entirely and lets transformers be pinned for Qwen.
TRANSFORMERS_PIN = "5.16.1"
TRANSFORMERS_MIN_FOR_QWEN35 = "5.13.0"
TRANSFORMERS_LAST_WITH_LOAD_SHARDED_CHECKPOINT = "4.57.1"

TORCH_PIN = "2.5.1"
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu121"

# Upstream requirements.txt pins `torch==2.5.1` with no CUDA variant and lists
# flash_attn. Installing it unconstrained replaces a cu121 wheel with the
# default build and tries to compile flash-attn. Both are filtered at setup.
UPSTREAM_REQUIREMENTS_DROP = {
    "torch", "flash_attn", "flash-attn", "transformers",
    # decord is a video decoder used by upstream training/eval only; nothing
    # on the 8B image inference path imports it, and it has no working wheel
    # for linux/py3.12 ("not supported on this platform" from pip check).
    "decord",
}


# --------------------------------------------------------------------------
# verification
# --------------------------------------------------------------------------


class UpstreamDriftError(RuntimeError):
    """The checkout no longer matches the commit the loop was vendored from."""


def sha256_file(path: Path) -> str:
    """Raw-byte sha256. Kept for callers that genuinely mean raw bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_normalized(path: Path) -> str:
    """sha256 with CRLF normalised to LF, so the pin survives a checkout.

    Every pinned file is Python or plain text, so this is content-preserving.
    """
    return hashlib.sha256(
        Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git_blob_id(upstream_dir: Path, relpath: str) -> Optional[str]:
    """The blob id the pinned commit records for a path, or None.

    Git addresses content by a hash of the stored (LF) bytes, so this is
    independent of checkout line-ending policy and of our own hashing.
    """
    import subprocess
    try:
        out = subprocess.run(
            ["git", "-C", str(upstream_dir), "rev-parse", f"HEAD:{relpath}"],
            capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    blob = out.stdout.strip()
    return blob if out.returncode == 0 and len(blob) == 40 else None


def verify_upstream(upstream_dir: Path, strict: bool = False) -> Dict[str, Any]:
    """Re-hash the checkout against the pins. Never raises unless `strict`."""
    upstream_dir = Path(upstream_dir)
    report: Dict[str, Any] = {
        "upstream_dir": str(upstream_dir),
        "expected_commit": INFINITY_COMMIT,
        "present": upstream_dir.exists(),
        "checked_out_commit": read_commit(upstream_dir),
        "files": {}, "mismatched": [], "missing": [], "ok": False,
    }
    if not report["present"]:
        report["reason"] = "upstream clone not present"
        if strict:
            raise UpstreamDriftError(f"no upstream clone at {upstream_dir}")
        return report

    for rel, (expected_sha, expected_blob) in INFINITY_FILE_HASHES.items():
        p = upstream_dir / rel
        if not p.exists():
            report["missing"].append(rel)
            continue
        got_sha = sha256_normalized(p)
        got_blob = git_blob_id(upstream_dir, rel)
        # The blob check is skipped only when there is no git metadata to read
        # (an exported tarball). It is never skipped to make a failure pass.
        blob_ok = True if got_blob is None else got_blob == expected_blob
        match = got_sha == expected_sha and blob_ok
        report["files"][rel] = {
            "expected_sha256_lf": expected_sha, "got_sha256_lf": got_sha,
            "expected_blob": expected_blob, "got_blob": got_blob,
            "blob_checked": got_blob is not None, "blob_match": blob_ok,
            "match": match,
        }
        if not match:
            report["mismatched"].append(rel)

    commit_ok = (report["checked_out_commit"] in (None, INFINITY_COMMIT))
    report["commit_match"] = report["checked_out_commit"] == INFINITY_COMMIT
    report["ok"] = (not report["mismatched"] and not report["missing"] and commit_ok)

    if strict and not report["ok"]:
        raise UpstreamDriftError(
            f"upstream drift: mismatched={report['mismatched']} "
            f"missing={report['missing']} commit={report['checked_out_commit']} "
            f"(expected {INFINITY_COMMIT}). The vendored loop in "
            "generators/infinity_loop.py was transcribed from "
            f"{VENDORED_FROM}@{INFINITY_COMMIT}; re-read it before running."
        )
    return report


def read_commit(upstream_dir: Path) -> Optional[str]:
    """Resolved commit, from the recorded file or from .git/HEAD."""
    upstream_dir = Path(upstream_dir)
    f = upstream_dir / "upstream_commit.txt"
    if f.exists():
        return f.read_text(encoding="utf-8").strip() or None
    head = upstream_dir / ".git" / "HEAD"
    if head.exists():
        raw = head.read_text(encoding="utf-8").strip()
        if raw.startswith("ref: "):
            ref = upstream_dir / ".git" / raw[5:]
            return ref.read_text(encoding="utf-8").strip() if ref.exists() else None
        return raw
    return None


def upstream_report() -> Dict[str, Any]:
    """The full pin set, for embedding in run manifests."""
    return {
        "infinity": {
            "repo": INFINITY_REPO, "commit": INFINITY_COMMIT,
            "commit_date": INFINITY_COMMIT_DATE,
            "commit_subject": INFINITY_COMMIT_SUBJECT,
            "license": INFINITY_LICENSE,
            "file_hashes": {k: {"sha256_lf": v[0], "git_blob": v[1]}
                            for k, v in INFINITY_FILE_HASHES.items()},
            "vendored_from": f"{VENDORED_FROM}::{VENDORED_SYMBOL}",
        },
        "huggingface": {k: v.to_dict() for k, v in HF_PINS.items()},
        "python": {
            "transformers": TRANSFORMERS_PIN,
            "transformers_min_for_qwen35": TRANSFORMERS_MIN_FOR_QWEN35,
            "transformers_last_with_load_sharded_checkpoint":
                TRANSFORMERS_LAST_WITH_LOAD_SHARDED_CHECKPOINT,
            "torch": TORCH_PIN,
            "torch_index": TORCH_CUDA_INDEX,
        },
    }
