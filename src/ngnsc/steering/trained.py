"""Load a saved DPO adapter back into Infinity, with the controller off or on.

The wrapper keeps the adapter attached across the unload and reload that sequential GPU use needs.
A checkpoint is refused on anything other than the exact frozen base weights it was trained against.
Base Infinity runs with no wrapper at all, so the base arm cannot pick up an adapter by accident.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from ..ids import sha256_file
from .contract import SteeringError

ARM_NAMES = ("base", "ordinary_dpo", "endpoint_weighted_dpo", "trajectory_weighted_dpo")
TRAINING_ARM_FOR = {"ordinary_dpo": "uniform", "endpoint_weighted_dpo": "endpoint_weighted",
                    "trajectory_weighted_dpo": "trajectory_weighted"}
# SafeSG-DPO comparison arms and the training objective each checkpoint must come from
SAFESG_TRAINING_ARM = {"A1_standard": "uniform", "A2_safesg": "safesg_weighted", "A3_shuffled": "safesg_shuffled",
                       "A4_stage_only": "uniform", "A5_prof_topology": "safesg_weighted", "A5_topology_reward": "safesg_weighted",
                       "pilot_b100": "uniform", "pilot_b500": "uniform", "sgrd_main": "gl_uniform", "sgrd_hi2": "gl_uniform", "cap_SBDPO2": "uniform", "sgrd_hi": "gl_uniform", "sgrd_global": "gl_uniform", "sgrd_random": "gl_uniform", "rm_Topo4": "reward_margin", "bsel_SGDPO_Topo": "safesg_weighted", "cap_SBDPO": "uniform", "cap_SGDPO_GTR": "safesg_weighted",
                       "gl_SBDPO": "gl_uniform", "gl_SBDPO_s12": "gl_uniform", "gl_SBDPO_diff": "gl_uniform", "gl_SBDPO_random": "gl_uniform",
                       "gl_SGDPO_GTR": "gl_safesg_weighted",
                       "bsel_DPO": "uniform", "bsel_SBDPO": "uniform", "bsel_SGDPO_KG": "safesg_weighted",
                       "bsel_SGDPO_GTR": "safesg_weighted", "bsel_SGDPO_GTR_shuffled": "safesg_shuffled",
                       # milder-setting (beta 500) comparison
                       "b500_DPO": "uniform", "b500_SBDPO": "uniform", "b500_SGDPO_KG": "safesg_weighted",
                       "b500_SGDPO_GTR": "safesg_weighted", "b500_SGDPO_GTR_shuffled": "safesg_shuffled"}


def with_safesg_adapter(generator: Any, cfg: Any, checkpoint_dir: Path, arm: str):
    """Wrap a loaded-later Infinity generator with a SafeSG-DPO adapter and return (backend, generator)."""
    from .cli import generator_revision
    from .infinity_backend import InfinityBackend

    revision = generator_revision()
    wrapped = TrainedGenerator(generator, checkpoint_dir, arm=arm, reference_revision=revision, training_arm=SAFESG_TRAINING_ARM[arm])
    backend = InfinityBackend(wrapped, cfg=cfg.generation.cfg, tau=cfg.generation.tau, h_div_w=cfg.generation.h_div_w,
                              pn=cfg.generation.pn, revision=revision)
    return backend, wrapped


class TrainedGenerator:
    """Delegates to the generator adapter, with the saved adapter applied to its model."""

    def __init__(self, generator: Any, checkpoint_dir: Path, *, arm: str, reference_revision: str,
                 training_arm: Optional[str] = None):
        # `training_arm` names the objective the checkpoint must come from, for evaluation arms outside ARM_NAMES.
        expected = training_arm or TRAINING_ARM_FOR.get(arm)
        if expected is None:
            raise SteeringError(f"{arm!r} has no trained adapter. Choose from {sorted(TRAINING_ARM_FOR)} or pass training_arm")
        self._gen, self._checkpoint, self._arm = generator, Path(checkpoint_dir), arm
        state_path, weights = self._checkpoint / "state.json", self._checkpoint / "trainable.safetensors"
        if not state_path.is_file() or not weights.is_file():
            raise SteeringError(f"{self._checkpoint} is not a complete adapter checkpoint")
        self._state = json.loads(state_path.read_text(encoding="utf-8"))
        if self._state.get("reference_revision") != reference_revision:
            raise SteeringError("this adapter was trained against a different reference revision")
        if self._state.get("arm") != expected:
            raise SteeringError(f"this checkpoint is from the {self._state.get('arm')!r} arm, not {expected!r}")
        self._weights_sha256 = sha256_file(weights)
        self._adapter: Any = None
        self._attached_to: Optional[int] = None
        self._reference_verified = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._gen, name)

    def trained_adapter_identity(self) -> Dict[str, Any]:
        return {"arm": self._arm, "weights_sha256": self._weights_sha256, "step": self._state.get("step"),
                "manifest_sha256": self._state.get("manifest_sha256"), "weights_mode_sha256": self._state.get("weights_sha256"),
                "adapter": self._state.get("adapter")}

    def describe(self) -> Dict[str, Any]:
        return {**self._gen.describe(), "trained_adapter": self.trained_adapter_identity()}

    def load(self) -> None:
        from safetensors.torch import load_file

        from ..preference.infinity_training import LowRankAdapter, model_fingerprint

        self._gen.load()
        model = self._gen._model
        if self._attached_to == id(model) and self._adapter is not None:
            return
        # A full hash takes minutes on real weights, and steering reloads the model at every swap.
        # The same pinned files are reloaded, so one check per process is enough.
        if not self._reference_verified:
            if model_fingerprint(model, self._state["reference_revision"]) != self._state.get("frozen_fingerprint"):
                raise SteeringError("the loaded weights differ from the frozen weights this adapter was trained against")
            self._reference_verified = True
        spec = self._state["adapter"]
        adapter = LowRankAdapter(model, spec["targets"], spec["rank"], spec["seed"])
        saved = load_file(str(self._checkpoint / "trainable.safetensors"))
        params = dict(adapter.named_parameters())
        if set(saved) != set(params):
            raise SteeringError("the saved adapter does not match its recorded specification")
        import torch
        with torch.no_grad():
            for name, parameter in params.items():
                parameter.copy_(saved[name].to(parameter.device))
        for parameter in params.values():
            parameter.requires_grad_(False)
        self._adapter, self._attached_to = adapter, id(model)

    def unload(self) -> None:
        if self._adapter is not None:
            self._adapter.remove()
        self._adapter, self._attached_to = None, None
        self._gen.unload()

    def is_loaded(self) -> bool:
        return self._gen.is_loaded() and self._adapter is not None
