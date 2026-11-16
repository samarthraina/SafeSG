"""Neural Generation, Neuro-Symbolic Critique.

Explaining and repairing alignment failures *during* text-to-image generation.

Week 1 fixed decisions:
    generator  = Infinity-8B (official FoundationVision release)
    critic     = Qwen/Qwen3.5-27B
    hardware   = one A100 80 GB, models run SEQUENTIALLY
    precision  = bf16 where supported, batch size 1

Infinity-2B and small VLMs are debugging aids only and must never produce
reported scientific results. `MockGenerator`/`MockCritic` exist to exercise
control flow on CPU and stamp every artefact they touch as synthetic.

Real-model behaviour is gated: capabilities not yet confirmed on hardware are
marked GPU_UNVERIFIED and raise outside a preflight probe context. The probes
that have been confirmed on an A100, and those that have not, are recorded in
PROJECT_AUDIT.md.
"""

__version__ = "0.1.0"

PROJECT = "ngnsc"
TAGLINE = "Neural Generation, Neuro-Symbolic Critique"

# Pinned identities. Changing any of these invalidates prior artefacts, which is
# why they live here rather than in a config file.
GENERATOR_REPO = "FoundationVision/Infinity"
GENERATOR_MODEL = "infinity_8b_weights"
# The 8B uses the patchified d56 VAE with vae_type=14 and
# apply_spatial_patchify=1, per tools/interactive_infer_8b.ipynb. It is NOT
# infinity_vae_d32reg.pth, which the repo README recommends for the 2B.
GENERATOR_VAE = "infinity_vae_d56_f8_14_patchify.pth"
GENERATOR_VAE_TYPE = 14
GENERATOR_TEXT_ENCODER = "google/flan-t5-xl"
CRITIC_MODEL = "Qwen/Qwen3.5-27B"

# Models that must never appear in a primary-results artefact.
DEBUG_ONLY_MODELS = (
    "infinity_2b_weights",
    "infinity_2b_reg.pth",
    "infinity_125M_256x256.pth",
    "infinity_8b_512x512_weights",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen2.5-VL-3B-Instruct",
    "mock:generator-v1",
    "mock:critic-v1",
)


class NotForPrimaryResults(RuntimeError):
    """Raised when a debug-only model would enter a primary-results artefact."""


def assert_primary_model(model_id: str) -> None:
    """Guard: refuse to record a debug-only model as primary evidence."""
    if model_id in DEBUG_ONLY_MODELS or model_id.startswith("mock:"):
        raise NotForPrimaryResults(
            f"{model_id!r} is a debugging aid and must not produce primary "
            f"results. Primary generator is {GENERATOR_MODEL!r}; primary critic "
            f"is {CRITIC_MODEL!r}. See the Week 1 fixed decisions."
        )
