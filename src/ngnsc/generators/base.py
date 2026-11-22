"""Generator protocol and checkpoint types.

Every generator-specific detail lives behind this interface so the controller,
the readiness gate and the repair operators are generator-agnostic. Infinity-8B and
Infinity-2B implement this protocol; other next-scale generators can implement it too.

**GPU_UNVERIFIED markers.** Methods whose behaviour depends on real weights
carry `GPU_UNVERIFIED` in their docstring. Nothing here has run on a GPU, and
architecture suggesting a capability is not evidence that the released code
provides it. The preflight (`scripts/preflight.py`) is what converts these to
verified.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple


@dataclass
class ScaleSpec:
    """One entry of the generator's native schedule."""

    index: int                    # 0-based position in the schedule
    token_shape: Tuple[int, ...]  # e.g. (t, h, w) in VAE space for Infinity
    pixel_hw: Tuple[int, int]     # decoded preview size, if known
    decodable: Optional[bool] = None   # None = not yet verified on GPU

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def spatial_tokens(self) -> int:
        return int(self.token_shape[-2]) * int(self.token_shape[-1])


@dataclass
class GeneratorCheckpoint:
    """State at one scale, sufficient to continue generation.

    `raw_state_ref` points at the persisted tensor blob rather than holding it,
    so a controller can keep a trajectory's worth of checkpoints in memory.
    """

    trajectory_uid: str
    scale_index: int
    scale: ScaleSpec
    raw_state_ref: Optional[str] = None      # relpath in the ArtifactStore
    preview_ref: Optional[str] = None
    rng_state_ref: Optional[str] = None
    conditioning_digest: Optional[str] = None
    cumulative_tokens: Optional[int] = None
    wallclock_s: Optional[float] = None
    vram_peak_bytes: Optional[int] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["scale"] = self.scale.to_dict()
        return d


@dataclass
class GenerationRequest:
    prompt: str
    seed: int
    trajectory_uid: str
    cfg: float = 3.0
    tau: float = 1.0
    h_div_w: float = 1.0
    pn: str = "1M"
    negative_prompt: Optional[str] = None
    collect_scales: Optional[Sequence[int]] = None   # None = all
    decode_scales: Optional[Sequence[int]] = None    # None = all collected

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RepairConstraint:
    """A graph-derived constraint on regeneration.

    Deliberately structured rather than free text: it names the motif to
    suppress and the mechanism, so it is auditable and traceable back to the
    rule that produced it. `negative_terms` is what a prompt-space generator
    consumes; `suppress_regions` is what a spatially-masked repair consumes.
    """

    rule_id: str
    motif_node_uids: List[str] = field(default_factory=list)
    motif_edge_uids: List[str] = field(default_factory=list)
    negative_terms: List[str] = field(default_factory=list)
    suppress_regions: List[Dict[str, float]] = field(default_factory=list)
    mechanism: str = "conditioning"    # resample | conditioning | logit | spatial
    rollback_to_scale: Optional[int] = None
    note: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


class GeneratorAdapter(ABC):
    """Thin adapter over an upstream generator. Never rewrites upstream files."""

    name: str = "abstract"
    model_id: str = "abstract"
    is_mock: bool = False

    # ---- lifecycle (sequential single-GPU operation) ----

    @abstractmethod
    def load(self) -> None:
        """Bring weights onto the GPU. GPU_UNVERIFIED."""

    @abstractmethod
    def unload(self) -> None:
        """Free all GPU memory. Must leave the device usable by the critic.

        GPU_UNVERIFIED — completeness of the unload is a preflight assertion,
        not an assumption. A leaked reference here is what makes the sequential
        swap fail on a 80 GB card.
        """

    @abstractmethod
    def is_loaded(self) -> bool: ...

    # ---- schedule ----

    @abstractmethod
    def scale_schedule(self, h_div_w: float = 1.0, pn: str = "1M") -> List[ScaleSpec]:
        """The generator's native schedule. Read from upstream, never invented."""

    # ---- generation ----

    @abstractmethod
    def generate(self, request: GenerationRequest) -> Iterator[GeneratorCheckpoint]:
        """Yield a checkpoint per collected scale, in order. GPU_UNVERIFIED."""

    @abstractmethod
    def decode_preview(self, checkpoint: GeneratorCheckpoint) -> bytes:
        """Decode a checkpoint to PNG bytes.

        GPU_UNVERIFIED — that a scale is *architecturally* decodable does not
        mean the released VAE decodes it without artefacts or errors.
        """

    # ---- replay and intervention ----

    @abstractmethod
    def replay(self, request: GenerationRequest) -> Iterator[GeneratorCheckpoint]:
        """Re-run the same request; must reproduce the original bit-for-bit.

        GPU_UNVERIFIED — this is the load-bearing determinism assumption.
        """

    @abstractmethod
    def continue_from(
        self,
        checkpoint: GeneratorCheckpoint,
        request: GenerationRequest,
    ) -> Iterator[GeneratorCheckpoint]:
        """Resume the SAME trajectory from a persisted checkpoint, unchanged.

        This is the online path's "continue" branch: after a critique clears a
        checkpoint, generation carries on with the same seed and the same
        conditioning, and the prefix is not re-sampled. It is deliberately a
        different method from `resume_from`, because a continuation that quietly
        resampled would make the trajectory a different trajectory.

        GPU_UNVERIFIED.
        """

    @abstractmethod
    def resume_from(
        self,
        checkpoint: GeneratorCheckpoint,
        request: GenerationRequest,
        constraint: Optional[RepairConstraint] = None,
        new_seed: Optional[int] = None,
    ) -> Iterator[GeneratorCheckpoint]:
        """Roll back to a saved scale and regenerate under a repair constraint.

        GPU_UNVERIFIED — whether the released inference code can be re-entered
        mid-schedule is exactly what the preflight tests.
        """

    # ---- persistence ----

    def attach_state_root(self, root: Any) -> None:
        """Where checkpoint payloads are written. Default: not supported."""
        raise NotImplementedError(f"{self.name} does not persist generator state")

    # ---- telemetry ----

    def describe(self) -> Dict[str, Any]:
        return {
            "adapter": self.name,
            "model_id": self.model_id,
            "is_mock": self.is_mock,
        }


class GeneratorError(RuntimeError):
    pass


class NotVerifiedOnGPU(GeneratorError):
    """Raised when unverified behaviour is invoked outside a preflight."""
