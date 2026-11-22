"""Per-example diffusion-DPO objective with optional frozen preference weights.

The baseline is the same-prompt form used by the cached DETONATE SDXL trainer
(``sdxl_ddpo_trainer.py``, commit e6c32149, lines about 397-412):

    inside = -0.5 * beta * ((mse_pref - mse_rej) - (ref_pref - ref_rej))
    loss   = -logsigmoid(inside)

Per-element MSE means carry the baseline's scale, so ``likelihood_scale=0.5``
reproduces it. This is not an exact conditional image likelihood. The weight
multiplies a model-dependent per-pair loss, so it changes generator gradients;
adding a detached graph scalar to the finished loss would not.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def per_example_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).pow(2).mean(dim=tuple(range(1, pred.ndim)))


def inside_term(model_pref: torch.Tensor, model_rej: torch.Tensor, ref_pref: torch.Tensor, ref_rej: torch.Tensor,
                beta: float, likelihood_scale: float = 0.5) -> torch.Tensor:
    if not (beta > 0 and likelihood_scale > 0):
        raise ValueError("beta and likelihood_scale must be positive")
    if not (model_pref.requires_grad or model_rej.requires_grad):
        raise ValueError("policy denoising errors must retain generator gradients")
    return -beta * likelihood_scale * ((model_pref - model_rej) - (ref_pref.detach() - ref_rej.detach()))


def per_pair_loss(inside: torch.Tensor) -> torch.Tensor:
    return F.softplus(-inside)       # identical to -logsigmoid(inside), stable at both tails


def weighted_loss(per_pair: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Mean of weight x per-pair loss. Weights must already have mean 1 over the training set."""
    if weights is None:
        return per_pair.mean()
    weights = weights.detach().to(per_pair.device, per_pair.dtype)
    if weights.shape != per_pair.shape or not torch.isfinite(weights).all() or torch.any(weights <= 0):
        raise ValueError("aligned, finite, positive weights required")
    return (weights * per_pair).mean()
