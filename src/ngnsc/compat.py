"""Compatibility shims for importing the pinned upstream release.

One shim only, and it is deliberately loud.

**The problem.** `infinity/models/basic.py` does an *unguarded* module-level
`from flash_attn import flash_attn_func`. flash-attn is therefore required to
*import* upstream, on every configuration, even ones that never call it.

**Why it is never called on our path.** `tools/run_infinity.py::load_infinity`
constructs the model with `customized_flash_attn=False`, and
`basic.py` sets `self.using_flash = customized_flash_attn`. The official 8B
notebook also sets `use_flex_attn=0`. With both false, the attention forward
takes the `slow_attn` branch — `torch.nn.functional.scaled_dot_product_attention`
— and `flash_attn_func` is dead code.

**Why a shim rather than installing it.** flash-attn has no wheel for this
torch/python/ABI combination and compiling it costs the better part of an hour
of GPU-host time to satisfy an import for a function that is never called.

**Why this is safe.** The shim's functions *raise*. If any code path ever does
reach flash attention, the run fails immediately and visibly instead of quietly
computing attention a different way. That is strictly safer than a silent
fallback. It is backed by `assert_flash_path_inactive()`, which walks the loaded
model and refuses to proceed if any attention module has `using_flash=True`.

The shim never shadows a real installation: if flash-attn is importable, it is
used and nothing here happens.

Upstream's *fused ops* imports (`flash_attn.ops.*`) are already wrapped in
`try/except ImportError` upstream, so the shim deliberately does NOT provide
them. `flash_fused_op_installed` stays False and upstream's own pure-torch
`rms_norm_impl` is used, which is upstream's intended fallback.
"""

from __future__ import annotations

import importlib.machinery
import sys
import types
from typing import Any, Dict, List

SHIM_VERSION = "0.0.0+ngnsc-shim"


class FlashAttentionUnavailable(RuntimeError):
    """Raised if the flash-attention path is reached while shimmed."""


def _unavailable(*_args: Any, **_kwargs: Any):
    raise FlashAttentionUnavailable(
        "flash_attn is not installed and this process is running the ngnsc "
        "import shim. Reaching this function means the model was built with "
        "customized_flash_attn=True, which the official 8B inference path does "
        "not do. Refusing to substitute a different attention implementation "
        "silently: either install flash-attn, or build the model with "
        "customized_flash_attn=False as tools/run_infinity.py does."
    )


def ensure_flash_attn() -> Dict[str, Any]:
    """Make `import flash_attn` succeed, preferring a real installation."""
    try:
        import flash_attn  # type: ignore
        return {
            "backend": "real",
            "shimmed": False,
            "version": getattr(flash_attn, "__version__", "unknown"),
        }
    except ImportError:
        pass

    if getattr(sys.modules.get("flash_attn"), "__ngnsc_shim__", False):
        return {"backend": "shim", "shimmed": True, "version": SHIM_VERSION}

    mod = types.ModuleType("flash_attn")
    # A module in sys.modules with __spec__ = None makes
    # importlib.util.find_spec("flash_attn") raise ValueError, which is exactly
    # what transformers' is_flash_attn_2_available() calls. Give it a real spec.
    # Because no distribution metadata exists, transformers still resolves
    # flash-attn as UNAVAILABLE, which is the truthful answer.
    mod.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None)
    mod.__loader__ = None                    # type: ignore[attr-defined]
    mod.__version__ = SHIM_VERSION           # type: ignore[attr-defined]
    mod.__ngnsc_shim__ = True                # type: ignore[attr-defined]
    for name in ("flash_attn_func", "flash_attn_varlen_kvpacked_func",
                 "flash_attn_qkvpacked_func", "flash_attn_varlen_func"):
        setattr(mod, name, _unavailable)
    sys.modules["flash_attn"] = mod
    return {
        "backend": "shim",
        "shimmed": True,
        "version": SHIM_VERSION,
        "note": "flash_attn_func is stubbed to RAISE; the SDPA path is used, "
                "which is what customized_flash_attn=False selects upstream.",
    }


def assert_flash_path_inactive(model: Any) -> Dict[str, Any]:
    """Refuse to run shimmed if any attention module would call flash-attn.

    This is what makes the shim defensible: it is not an assumption that the
    flash path is unused, it is a check.
    """
    flags: List[bool] = []
    flex: List[bool] = []
    for module in getattr(model, "modules", lambda: [])():
        if hasattr(module, "using_flash"):
            flags.append(bool(module.using_flash))
            flex.append(bool(getattr(module, "use_flex_attn", False)))

    shimmed = getattr(sys.modules.get("flash_attn"), "__ngnsc_shim__", False)
    n_flash = sum(flags)
    report = {
        "n_attention_modules": len(flags),
        "n_using_flash": n_flash,
        "n_use_flex_attn": sum(flex),
        "flash_attn_shimmed": bool(shimmed),
        "attention_backend": (
            "flash_attn" if n_flash else
            ("flex_attn" if any(flex) else "torch_sdpa")
        ),
    }
    if shimmed and n_flash:
        raise FlashAttentionUnavailable(
            f"{n_flash}/{len(flags)} attention modules have using_flash=True "
            "while flash-attn is shimmed. The shim only holds because the "
            "official inference path sets customized_flash_attn=False. Install "
            "flash-attn or fix the model construction; do not proceed."
        )
    if flags and not flags.count(flags[0]) == len(flags):
        report["warning"] = "attention modules disagree on using_flash"
    return report
