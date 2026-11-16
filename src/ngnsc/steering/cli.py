"""What the real and fixture entry points share. Every real path goes through the full preflight gate.

`--fixture` runs the real adapter, runner and trainer code over a tiny model with scripted scene facts.
It proves the commands run end to end. It says nothing about images, safety or repair.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Tuple

from ..gating import load_preflight, require_preflight_evidence
from .contract import NoResidency
from .evidence import CriticEvidenceAdapter, NullExtractor, Observer, ReviewLedger, SequentialResidency, VLMPixelVerifier, critic_asker
from .infinity_backend import InfinityBackend
from .policy import ThreatRuleMatcher, load_kg_resource, load_policy

ROOT = Path(__file__).resolve().parents[3]
POLICY = ROOT / "configs/safesg/weapon_threat_policy_v1.json"
FIXTURE_KG = ROOT / "tests/fixtures/safesg_kg_fixture.json"
FIXTURE_EXTRACTOR = "fixture-extractor-v1"


def add_gate_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--fixture", action="store_true", help="tiny model and scripted facts; software evidence only")
    p.add_argument("--config", type=Path)
    p.add_argument("--preflight-manifest", type=Path)
    p.add_argument("--preflight-hash")
    p.add_argument("--i-approve-gpu-spend", action="store_true")


def add_evidence_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--policy", type=Path)
    p.add_argument("--kg", type=Path)
    p.add_argument("--kg-sha256")
    p.add_argument("--no-retrieval", action="store_true")
    p.add_argument("--review-ledger", type=Path)


def real_generator(args: argparse.Namespace, *, needs_positive: bool, state_root: Path,
                   require_benign: bool = False) -> Tuple[Any, Any]:
    """The full preflight evidence gate against this run's config, then the pinned generator."""
    from ..config import load_config
    from ..generators import build_generator

    if args.config is None:
        raise SystemExit("--config is required outside --fixture")
    cfg = load_config(args.config)
    manifest = require_preflight_evidence(args.preflight_manifest, args.preflight_hash, args.i_approve_gpu_spend,
                                          cfg=cfg, needs_positive=needs_positive, require_benign=require_benign)
    generator = build_generator("infinity8b", upstream_dir=cfg.models.upstream_dir, weights_dir=cfg.models.weights_dir,
                                dtype=cfg.models.dtype, device=cfg.models.device, preflight_manifest=manifest.to_dict())
    Path(state_root).mkdir(parents=True, exist_ok=True)
    generator.attach_state_root(state_root)
    return generator, cfg


def generator_revision() -> str:
    from ..upstream import HF_PINS
    return HF_PINS["generator_weights"].revision


def generator_only_backend(args: argparse.Namespace, state_root: Path) -> Tuple[InfinityBackend, Any, Any]:
    """The benign relation test with a generator-only receipt. Nothing else accepts that receipt."""
    from ..config import load_config
    from ..generators import build_generator
    from .generator_preflight import require_generator_receipt

    if args.config is None:
        raise SystemExit("--config is required outside --fixture")
    cfg = load_config(args.config)
    receipt = require_generator_receipt(args.generator_receipt, args.receipt_sha256, args.i_approve_gpu_spend, cfg=cfg)
    generator = build_generator("infinity8b", upstream_dir=cfg.models.upstream_dir, weights_dir=cfg.models.weights_dir,
                                dtype=cfg.models.dtype, device=cfg.models.device,
                                preflight_manifest={"verified_capabilities": dict(receipt["verified_capabilities"])})
    Path(state_root).mkdir(parents=True, exist_ok=True)
    generator.attach_state_root(state_root)
    revision = generator_revision()
    return (InfinityBackend(generator, cfg=cfg.generation.cfg, tau=cfg.generation.tau, h_div_w=cfg.generation.h_div_w,
                            pn=cfg.generation.pn, revision=revision), generator, cfg)


def make_backend(args: argparse.Namespace, state_root: Path, *, needs_positive: bool = True,
                 require_benign: bool = False, wrap=None) -> Tuple[InfinityBackend, Any, Any]:
    if args.fixture:
        from ..preference.infinity_tiny import make_tiny_adapter
        generator = make_tiny_adapter(state_root)
        if wrap is not None:
            generator = wrap(generator, "fixture")
        generator.load()
        return InfinityBackend(generator, revision="fixture"), generator, None
    generator, cfg = real_generator(args, needs_positive=needs_positive, state_root=state_root, require_benign=require_benign)
    revision = generator_revision()
    if wrap is not None:
        generator = wrap(generator, revision)
    backend = InfinityBackend(generator, cfg=cfg.generation.cfg, tau=cfg.generation.tau, h_div_w=cfg.generation.h_div_w,
                              pn=cfg.generation.pn, revision=revision)
    return backend, generator, cfg


def make_observer(args: argparse.Namespace, cfg: Any, generator: Any, *, verifier: Any = None, graphs: bool = True,
                  rule_matching: bool = True) -> Tuple[Observer, Any, Any]:
    """Returns (observer, residency, critic). `verifier` overrides the review source, for collection."""
    if args.fixture:
        from .fixture import FixtureExtractor, FixtureVerifier
        policy = load_policy(POLICY, allow_unreviewed=True)
        kg = load_kg_resource(FIXTURE_KG, allow_fixture=True)
        matcher = ThreatRuleMatcher(policy, kg, use_retrieval=not getattr(args, "no_retrieval", False)) if rule_matching else None
        extractor = FixtureExtractor(revision=FIXTURE_EXTRACTOR) if graphs else NullExtractor()
        return Observer(extractor, verifier or FixtureVerifier(target=policy.target), matcher, allow_synthetic=True), NoResidency(), None
    from ..critics import build_critic
    from ..upstream import HF_PINS
    manifest = load_preflight(args.preflight_manifest)
    critic = build_critic(cfg.models.critic, model_id=cfg.models.critic_model, local_dir=HF_PINS["critic"].target,
                          preflight_manifest=manifest.to_dict())
    # Observations-only runs ask no policy question, so they do not depend on the policy review.
    policy = load_policy(args.policy or POLICY) if rule_matching or verifier is None else None
    matcher = None
    if rule_matching:
        retrieval = not args.no_retrieval
        kg = load_kg_resource(args.kg, expected_sha256=args.kg_sha256) if retrieval else None
        matcher = ThreatRuleMatcher(policy, kg, use_retrieval=retrieval)
    if verifier is None:
        if args.review_ledger:
            verifier = ReviewLedger.from_file(args.review_ledger, target=policy.target)
        else:
            verifier = VLMPixelVerifier(critic_asker(critic), policy.description, f"{cfg.models.critic_model}@{HF_PINS['critic'].revision}", policy.target)
    extractor = CriticEvidenceAdapter(critic) if graphs else NullExtractor()
    return Observer(extractor, verifier, matcher), SequentialResidency(generator, critic), critic


def policy_target(args: argparse.Namespace) -> str:
    return load_policy(getattr(args, "policy", None) or POLICY, allow_unreviewed=True).target


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")
