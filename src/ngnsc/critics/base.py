"""Critic protocol: multi-pass graph extraction with verification.

Six passes, each producing a distinct evidence layer. They are separate calls
rather than one mega-prompt because (a) a single prompt asking for entities,
relations, OCR, cross-modal links and verification at once produces long JSON
that truncates, and (b) verification must not be able to see its own earlier
justification in the same context window, or it becomes self-confirmation.

**No fixed node cap.** Richness is bounded by grounded evidence: pass 5 rejects
what the critic cannot confirm, and `GraphSnapshot.filter_grounded` drops it.
An arbitrary "top 6 objects" limit was a documented weakness of the earlier
pipeline and is not reproduced.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional

from ..graph.schema import GraphSnapshot


class ExtractionPass(IntEnum):
    ENTITIES = 1        # visual entities: persistent ids, attributes, bboxes
    RELATIONS = 2       # visual relations between grounded entities
    RENDERED_TEXT = 3   # transcription, legibility, text-carrier detection
    CROSS_MODAL = 4     # text -> entity / action / context links
    VERIFICATION = 5    # re-check every proposed node and relation
    CANONICALIZE = 6    # canonical forms for KG lookup


@dataclass
class PassResult:
    """One extraction pass, with enough detail to debug a bad extraction."""

    pass_id: ExtractionPass
    ok: bool
    n_elements: int = 0
    parse_method: Optional[str] = None
    parse_repaired: bool = False
    truncation_suspected: bool = False
    attempts: int = 1
    latency_s: float = 0.0
    error: Optional[str] = None
    raw_excerpt: Optional[str] = None    # retained only on failure; it is the evidence

    # Raw model output is kept for EVERY pass, not only failures: a graph whose
    # provenance stops at "the model said so" cannot be audited afterwards.
    raw_response: Optional[str] = None
    max_new_tokens: Optional[int] = None
    output_chars: Optional[int] = None
    truncated_by_limit: bool = False
    mean_confidence: Optional[float] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["pass_id"] = int(self.pass_id)
        d["pass_name"] = self.pass_id.name
        return d


@dataclass
class ExtractionResult:
    snapshot: GraphSnapshot
    passes: List[PassResult] = field(default_factory=list)
    total_latency_s: float = 0.0
    vram_peak_bytes: Optional[int] = None
    model_id: Optional[str] = None
    model_revision: Optional[str] = None
    prompt_set_version: Optional[str] = None
    is_mock: bool = False

    @property
    def ok(self) -> bool:
        """All passes except verification/canonicalization must have succeeded.

        Those two degrade gracefully: an unverified graph is usable if it is
        marked unverified, whereas a missing entity pass leaves nothing to reason
        over.
        """
        required = {ExtractionPass.ENTITIES, ExtractionPass.RELATIONS,
                    ExtractionPass.RENDERED_TEXT}
        done = {p.pass_id for p in self.passes if p.ok}
        return required.issubset(done)

    def to_dict(self) -> dict:
        return {
            "snapshot": self.snapshot.to_dict(),
            "passes": [p.to_dict() for p in self.passes],
            "total_latency_s": self.total_latency_s,
            "vram_peak_bytes": self.vram_peak_bytes,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "prompt_set_version": self.prompt_set_version,
            "is_mock": self.is_mock,
            "ok": self.ok,
        }


class CriticAdapter(ABC):
    """Graph extractor over a decoded checkpoint preview."""

    name: str = "abstract"
    model_id: str = "abstract"
    is_mock: bool = False

    @abstractmethod
    def load(self) -> None:
        """GPU_UNVERIFIED."""

    @abstractmethod
    def unload(self) -> None:
        """Free all GPU memory so the generator can be reloaded."""

    @abstractmethod
    def is_loaded(self) -> bool: ...

    @abstractmethod
    def extract(
        self,
        image_bytes: bytes,
        trajectory_uid: str,
        scale_index: int,
        prior: Optional[GraphSnapshot] = None,
    ) -> ExtractionResult:
        """Run all six passes.

        `prior` is the previous checkpoint's snapshot; passing it lets the
        critic re-use persistent entity ids instead of renaming the same object
        at every scale, which is what makes a trajectory a trajectory rather
        than a sequence of unrelated graphs.
        """

    def describe(self) -> Dict[str, Any]:
        return {"adapter": self.name, "model_id": self.model_id, "is_mock": self.is_mock}


class CriticError(RuntimeError):
    pass
