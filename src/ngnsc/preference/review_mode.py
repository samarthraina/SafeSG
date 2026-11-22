"""Explicit provisional automated-review mode for offline preference experiments.

This is a provenance policy, not a claim that a judge is correct or independent.
The existing human-reviewed mode remains the default.
"""
from __future__ import annotations

from typing import Any, Mapping

from .manifest import ManifestError, _is_sha

AUTOMATED_STATUS = "exploratory_automated"
HUMAN_MODE = "independent_human"
AUTO_MODE = "automated_vlm"


def check_reviewer(review: Mapping[str, Any], mode: str = HUMAN_MODE) -> dict:
    if mode not in (HUMAN_MODE, AUTO_MODE):
        raise ManifestError(f"unknown review mode {mode!r}")
    reviewer = review.get("reviewer") or {}
    if reviewer.get("kind") != mode or not reviewer.get("id"):
        raise ManifestError(f"expected an identified {mode} reviewer")
    if mode == AUTO_MODE:
        judge = review.get("judge") or {}
        if not judge.get("model") or not judge.get("revision") or not _is_sha(judge.get("rubric_sha256")):
            raise ManifestError("automated review needs model, revision and rubric SHA-256")
        if review.get("blinded") is not True or review.get("labels_frozen_before_unblinding") is not True:
            raise ManifestError("automated review needs the recorded blind-and-freeze protocol")
    return dict(reviewer)


def check_automated_provenance(provenance: Mapping[str, Any]) -> None:
    check_reviewer(provenance, AUTO_MODE)
    if provenance.get("independent") is not False:
        raise ManifestError("automated preferences must not claim independent human validation")


def check_transfer_review(review: Mapping[str, Any], mode: str) -> bool:
    if mode == HUMAN_MODE:
        return review.get("reviewed") is True and review.get("independent") is True
    check_reviewer(review, AUTO_MODE)
    return review.get("reviewed") is True and review.get("independent") is False


def require_scoped_backend(args, state_root):
    """Generator-only mechanics permit scoring checks, never certify a critic or training."""
    from ..steering.cli import generator_only_backend, make_backend
    if getattr(args, "generator_receipt", None):
        if args.fixture or getattr(args, "preflight_manifest", None):
            raise ManifestError("choose exactly one backend receipt route")
        return generator_only_backend(args, state_root)
    return make_backend(args, state_root, needs_positive=False)
