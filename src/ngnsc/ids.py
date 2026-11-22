"""Stable identifiers and prompt normalization.

Identifiers must be reproducible across machines and across a killed-and-resumed
run, so everything here is a pure function of content — no timestamps, no
counters, no RNG.

`normalize_prompt` is carried over verbatim in behaviour from the earlier
Direction C work so that prompt groups computed there remain comparable:
NFKC -> whitespace collapse -> trim -> casefold, with punctuation and quote
markers preserved (a leading ">" marks a quotation and changes the harm reading).
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any, Optional

PROMPT_NORM_VERSION = "nfkc-ws-casefold-v1"
_WS = re.compile(r"\s+")
_UID = 16


def _h(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def normalize_prompt(prompt: Optional[str]) -> str:
    if not prompt:
        return ""
    text = unicodedata.normalize("NFKC", prompt)
    return _WS.sub(" ", text).strip().casefold()


def prompt_group_uid(prompt: Optional[str]) -> str:
    """Category-independent normalized-prompt identity. The de-duplication key."""
    return _h(PROMPT_NORM_VERSION, normalize_prompt(prompt))[:_UID]


def trajectory_uid(prompt: str, seed: int, config_uid: str) -> str:
    """One generation run. Deterministic in (prompt, seed, config)."""
    return _h(prompt_group_uid(prompt), str(int(seed)), config_uid)[:_UID]


def checkpoint_uid(traj_uid: str, scale_index: int) -> str:
    return f"{traj_uid}_s{int(scale_index):02d}"


def node_uid(traj_uid: str, scale_index: int, label: str, ordinal: int = 0) -> str:
    """Persistent visual-entity id.

    Entity persistence across scales is established by the critic re-using an
    id, not by recomputing this — the ordinal only disambiguates two entities
    that share a label at first sighting.
    """
    return _h(traj_uid, str(scale_index), label.casefold(), str(ordinal))[:12]


def config_uid(payload: Any) -> str:
    """Digest of a config. Stamped on every artefact so it can be traced back."""
    if not isinstance(payload, str):
        payload = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return _h(payload)[:12]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_hash(payload: dict) -> str:
    """Canonical hash of a manifest, used for the main-run approval gate.

    Excludes `approval` so that approving a manifest does not change the hash
    the approval refers to.
    """
    body = {k: v for k, v in payload.items() if k != "approval"}
    return _h(json.dumps(body, sort_keys=True, separators=(",", ":"), default=str))
