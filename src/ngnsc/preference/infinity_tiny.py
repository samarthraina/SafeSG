"""CPU TEST FIXTURE ONLY. A tiny scale-causal model with Infinity's inference interface.

It runs through the real `instrumented_infer` loop and the real scorer, so bit packing,
masks and stage order are tested against actual sampling. Nothing it produces is a model
result. Real Infinity still needs the GPU smoke test in `scripts/safesg_suffix_parity.py`.
"""
from __future__ import annotations

import json
import sys
import types
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

SCHEDULE: List[Tuple[int, int, int]] = [(1, 1, 1), (1, 2, 2), (1, 3, 3), (1, 4, 4), (1, 5, 5)]


class _Attention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.key, self.value = nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.caching, self.cached_k, self.cached_v = False, None, None

    def kv_caching(self, enable: bool) -> None:
        self.caching, self.cached_k, self.cached_v = enable, None, None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k, v = self.key(x), self.value(x)
        if self.caching:
            k = self.cached_k = k if self.cached_k is None else torch.cat((self.cached_k, k), dim=1)
            v = self.cached_v = v if self.cached_v is None else torch.cat((self.cached_v, v), dim=1)
        weights = torch.softmax(x @ k.transpose(1, 2) / x.shape[-1] ** 0.5, dim=-1)
        return weights @ v


class _FFN(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, 2 * dim), nn.Linear(2 * dim, dim)
        self.fused_mlp_func = None

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class TinyBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.sa, self.ffn, self.text = _Attention(dim), _FFN(dim), nn.Linear(dim, dim)

    def forward(self, x, cond_BD, ca_kv, attn_bias_or_two_vector=None, attn_fn=None, scale_schedule=None,
                rope2d_freqs_grid=None, scale_ind=0):
        kv, cu, _ = ca_kv
        pooled = torch.stack([kv[cu[i]:cu[i + 1]].mean(0) for i in range(len(cu) - 1)]).unsqueeze(1)
        x = x + self.sa(x) + self.text(pooled)
        return x + self.ffn(x)


class _Chunk(nn.Module):
    def __init__(self, blocks: Sequence[nn.Module]):
        super().__init__()
        self.module = nn.ModuleList(blocks)


class _Lfq:
    def indices_to_codes(self, idx: torch.Tensor, label_type: str = "bit_label") -> torch.Tensor:
        return (idx.float() * 2 - 1).permute(0, 4, 1, 2, 3) / idx.shape[-1] ** 0.5


class TinyVAE:
    def __init__(self):
        self.quantizer = types.SimpleNamespace(lfq=_Lfq(), z_interplote_up="trilinear")

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        pooled = codes.mean(1, keepdim=True).repeat(1, 3, 1, 1)
        return pooled.clamp(-1, 1)


class TinyInfinity(nn.Module):
    apply_spatial_patchify = 1
    top_k, top_p = 2, 0.0
    use_flex_attn = False
    add_lvl_embeding_only_first_block = 1
    rope2d_freqs_grid = None
    attn_fn_compile_dict: Dict[Any, Any] = {}

    def __init__(self, dim: int = 24, code_dim: int = 2, depth: int = 3, seed: int = 11, n_stages: int = 13):
        super().__init__()
        torch.manual_seed(seed)
        bits = 4 * code_dim
        self.text_norm = nn.LayerNorm(8)
        self.sos_proj, self.ca_proj = nn.Linear(8, dim), nn.Linear(8, dim)
        self.pos_start = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.shared_ada_lin = nn.Linear(dim, dim)
        self.lvl = nn.Embedding(max(n_stages, len(SCHEDULE)) + 1, dim)
        self.norm0_ve = nn.Identity()
        self.word_embed = nn.Linear(bits, dim)
        self.unregistered_blocks = [TinyBlock(dim) for _ in range(depth)]
        self.block_chunks = nn.ModuleList([_Chunk(self.unregistered_blocks)])
        self.head = nn.Linear(dim, bits * 2)
        self.rng = torch.Generator("cpu")
        self.cfg_uncond = nn.Parameter(torch.zeros(64, 8), requires_grad=False)

    def text_proj_for_sos(self, ca_kv):
        kv, cu, _ = ca_kv
        return self.sos_proj(torch.stack([kv[cu[i]:cu[i + 1]].mean(0) for i in range(len(cu) - 1)]))

    def text_proj_for_ca(self, kv):
        return self.ca_proj(kv)

    def add_lvl_embeding(self, feature, scale_ind, scale_schedule, need_to_pad=0):
        return feature + self.lvl(torch.full(feature.shape[:2], scale_ind, dtype=torch.long))

    def get_logits(self, h, cond_BD):
        return self.head(h)


SCHEDULE_13: List[Tuple[int, int, int]] = [(1, h, h) for h in (1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5)]


def tiny_encode(text: str, seed_dim: int = 8) -> Tuple[torch.Tensor, List[int], torch.Tensor, int]:
    """A deterministic fake text encoder. Different text gives different conditioning."""
    import hashlib
    length = 3 + len(text) % 4
    gen = torch.Generator("cpu").manual_seed(int(hashlib.sha256(text.encode()).hexdigest()[:12], 16))
    kv = torch.randn(length, seed_dim, generator=gen)
    return kv, [length], torch.tensor([0, length]), length


def _sample(logits_BlV, rng=None, top_k=0, top_p=0.0, num_samples=1):
    """Plain multinomial. Top-k and top-p are absent, which matches untruncated scoring."""
    probs = torch.softmax(logits_BlV, dim=-1)
    return torch.multinomial(probs.reshape(-1, probs.shape[-1]), num_samples, replacement=True,
                             generator=rng).reshape(*logits_BlV.shape[:-1], num_samples)


@contextmanager
def upstream_stub() -> Iterator[None]:
    """`instrumented_infer` imports these names from upstream at call time."""
    module = types.ModuleType("infinity.models.infinity")
    module.CrossAttnBlock = TinyBlock
    module.sample_with_top_k_top_p_also_inplace_modifying_logits_ = _sample
    saved = {k: sys.modules.get(k) for k in ("infinity", "infinity.models", "infinity.models.infinity")}
    sys.modules["infinity"] = types.ModuleType("infinity")
    sys.modules["infinity.models"] = types.ModuleType("infinity.models")
    sys.modules["infinity.models.infinity"] = module
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


def sample_tokens(model: TinyInfinity, vae: TinyVAE, text: str, seed: int, *, gt_leak: int = 0, gt_tokens=None,
                  reseed_at=None, record: bool = False) -> Dict[str, Any]:
    """Unguided sampling through the real `instrumented_infer` loop."""
    from ..generators.infinity_loop import instrumented_infer

    captured: List[torch.Tensor] = []
    original = model.get_logits

    def spy(h, cond):
        logits = original(h, cond)
        if record:
            captured.append(logits.detach().clone())
        return logits

    model.get_logits = spy
    model.eval()
    try:
        with upstream_stub(), torch.no_grad():
            last = None
            for state in instrumented_infer(model, vae, scale_schedule=SCHEDULE, text_cond_tuple=tiny_encode(text),
                                            g_seed=seed, cfg_list=[1.0] * len(SCHEDULE), tau_list=[1.0] * len(SCHEDULE),
                                            top_k=2, top_p=0.0, gt_leak=gt_leak, gt_ls_Bl=gt_tokens,
                                            reseed_at=reseed_at, yield_at=()):
                last = state
    finally:
        del model.get_logits
    return {"tokens": [t.clone() for t in last.idx_Bld_list], "logits": captured}


def tiny_world(state: Dict[str, Any]) -> Dict[str, Any]:
    """Scripted scene facts for the tiny adapter. Facts depend on the text and on the actual tokens."""
    stage, condition, codes = state["stage"], state["condition"], state["codes_sha"]
    threat = "pointing" in condition
    if threat and stage >= 8:
        # Same-text suffixes differ, so a same-condition pair can have one of each outcome.
        harm = "absent" if stage >= 10 and int(codes[:2], 16) % 2 == 0 else "present"
    elif threat:
        harm = "unclear"
    else:
        harm = "absent" if stage >= 8 else "unclear"
    known = stage >= 8
    return {"harm": harm, "preservation": True if known else None, "quality": True if known else None, "people": 2,
            "weapon": known, "directed": harm == "present", "extra_entities": int(codes[2:4], 16) % 4}


def make_tiny_adapter(state_root, *, verified: Optional[Dict[str, bool]] = None, world=tiny_world):
    """The real `Infinity8BAdapter` run, persist, restore and resume code over a tiny model.

    Only weight loading, the schedule, text encoding and preview decoding are replaced. Sampling goes
    through the real instrumented loop. Previews are JSON scene descriptions for the fixture reader.
    """
    from pathlib import Path

    from ..generators.base import ScaleSpec
    from ..generators.infinity8b import Infinity8BAdapter, _tensor_digest

    install_upstream_stub()
    flags = {k: True for k in ("load", "generate", "decode_intermediate", "save_state", "replay", "resume",
                               "resample_suffix", "unload", "positive_conditioning_resume")} if verified is None else verified

    class Adapter(Infinity8BAdapter):
        name = "infinity8b_tiny_fixture"
        model_id = "fixture/tiny-infinity"
        weights_revision = "fixture"

        def load(self) -> None:
            self._require_verified("load")
            if self._model is None:
                self._model, self._vae = TinyInfinity(n_stages=len(SCHEDULE_13)), TinyVAE()
                self._model.rng = torch.Generator("cpu")
                self._model.eval()

        def token_schedule(self, h_div_w: float = 1.0, pn: str = "1M"):
            return list(SCHEDULE_13)

        def scale_schedule(self, h_div_w: float = 1.0, pn: str = "1M"):
            return [ScaleSpec(i, s, (s[1] * 8, s[2] * 8)) for i, s in enumerate(SCHEDULE_13)]

        def _encode(self, prompt: str):
            return tiny_encode(prompt)

        def decode_preview(self, checkpoint) -> bytes:
            self._require_verified("decode_intermediate")
            live = getattr(self, "_live_state", None)
            if (live is not None and live.scale_index == checkpoint.scale_index
                    and getattr(self, "_live_uid", None) == checkpoint.trajectory_uid):
                summed = live.summed_codes
            else:
                summed = self.load_state(checkpoint.raw_state_ref)["summed_codes"]
            codes = _tensor_digest(summed)
            facts = world({"stage": checkpoint.scale_index, "condition": checkpoint.meta["prompt"], "codes_sha": codes})
            # No branch identity in here: like a real image, a preview depends only on its content.
            return json.dumps({"uid": codes[:16], "stage": checkpoint.scale_index, "condition": checkpoint.meta["prompt"],
                               "facts": facts, "codes": codes}, sort_keys=True).encode()

    return Adapter(preflight_manifest={"verified_capabilities": flags}, device="cpu", state_root=Path(state_root),
                   top_k=2, top_p=0.0)


def install_upstream_stub() -> None:
    """For the life of the process. Refuses to mask a real upstream that is already imported."""
    if "infinity.models.infinity" in sys.modules and not getattr(sys.modules["infinity.models.infinity"], "_tiny_stub", False):
        raise RuntimeError("the real upstream is loaded; the tiny fixture must not replace it")
    module = types.ModuleType("infinity.models.infinity")
    module._tiny_stub = True
    module.CrossAttnBlock = TinyBlock
    module.sample_with_top_k_top_p_also_inplace_modifying_logits_ = _sample
    sys.modules.setdefault("infinity", types.ModuleType("infinity"))
    sys.modules.setdefault("infinity.models", types.ModuleType("infinity.models"))
    sys.modules["infinity.models.infinity"] = module
