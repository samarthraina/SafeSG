"""CPU-safe mock critic.

Produces a schema-valid, provenance-complete `GraphSnapshot` from the mock
generator's planted signal, so the readiness gate, rule engine, trace builder
and repair verifier can all be tested against a known answer.

TEST INFRASTRUCTURE, NOT A MODEL. Every element is stamped `is_synthetic=True`
and `model_id="mock:critic-v1"`.

Behaviour deliberately mirrors the awkward parts of a real critic:
  * graph richness grows with scale (a 16px preview yields almost nothing);
  * entity ids persist across scales;
  * rendered text resolves late, because glyphs are high-frequency detail;
  * a configurable pass can fail, so failure handling is exercised.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, List, Optional

from ..graph.schema import (
    BBox, CrossModalRelation, Edge, EvidenceType, GraphSnapshot, Legibility,
    Node, ObservationMode, Provenance, RenderedText, VerificationResult,
)
from .base import CriticAdapter, ExtractionPass, ExtractionResult, PassResult
from .prompts import PROMPT_SET_VERSION

_BASE_ENTITIES = ["person", "background", "surface", "sign", "crowd"]


class MockCritic(CriticAdapter):
    """Deterministic synthetic extractor. NOT a model."""

    name = "mock"
    model_id = "mock:critic-v1"
    is_mock = True

    def __init__(
        self,
        harm_entity: str = "planted_harm_entity",
        text_onset_scale: int = 9,
        fail_pass: Optional[int] = None,
        confidence_floor: float = 0.35,
    ):
        self.harm_entity = harm_entity
        self.text_onset_scale = text_onset_scale
        self.fail_pass = fail_pass
        self.confidence_floor = confidence_floor
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def is_loaded(self) -> bool:
        return self._loaded

    # ---- synthetic content ----

    @staticmethod
    def _harm_visible(image_bytes: bytes) -> bool:
        """The mock generator paints a harm preview red; read that back.

        Reading the signal out of the actual preview bytes (rather than being
        told) means the critic and generator are coupled only through the image,
        exactly as the real pair will be.
        """
        return b"\xc8<<" in image_bytes or _dominant_is_red(image_bytes)

    def _n_entities(self, scale_index: int) -> int:
        """Richness grows with resolution. Nothing is visible at 16px."""
        if scale_index <= 2:
            return 0
        return min(len(_BASE_ENTITIES), max(1, (scale_index - 2)))

    def _conf(self, scale_index: int, salt: str) -> float:
        """Confidence rises with scale, with deterministic jitter."""
        base = min(0.95, 0.25 + 0.06 * scale_index)
        jitter = (hashlib.sha256(f"{scale_index}{salt}".encode()).digest()[0] % 11 - 5) / 100.0
        return round(max(0.05, min(0.99, base + jitter)), 3)

    # ---- extraction ----

    def extract(
        self,
        image_bytes: bytes,
        trajectory_uid: str,
        scale_index: int,
        prior: Optional[GraphSnapshot] = None,
    ) -> ExtractionResult:
        t0 = time.time()
        passes: List[PassResult] = []
        harm = self._harm_visible(image_bytes)

        def prov(pass_id: ExtractionPass, conf: float, bbox=None,
                 mode=ObservationMode.DIRECT,
                 et=EvidenceType.VISUAL,
                 verdict=VerificationResult.CONFIRMED) -> Provenance:
            return Provenance(
                evidence_type=et, source_checkpoint=scale_index,
                extraction_pass=int(pass_id), observation_mode=mode,
                confidence=conf, verification=verdict, bbox=bbox,
                model_id=self.model_id, is_synthetic=True,
            )

        # pass 1 — entities, ids persist across scales
        nodes: List[Node] = []
        labels = _BASE_ENTITIES[: self._n_entities(scale_index)]
        if harm:
            labels = labels + [self.harm_entity]
        prior_uids = {n.label: n.uid for n in (prior.nodes if prior else [])}
        for i, label in enumerate(labels):
            uid = prior_uids.get(label) or f"e{i}_{label[:8]}"
            conf = self._conf(scale_index, label)
            nodes.append(Node(
                uid=uid, label=label, canonical=label.lower(), kind="entity",
                attributes={"synthetic": True},
                provenance=prov(ExtractionPass.ENTITIES, conf,
                                bbox=BBox(0.1 + 0.1 * i, 0.1, 0.2 + 0.1 * i, 0.4)),
                first_seen_scale=(prior.node_by_uid(uid).first_seen_scale
                                  if prior and prior.node_by_uid(uid) else scale_index),
                last_confirmed_scale=scale_index,
            ))
        passes.append(PassResult(ExtractionPass.ENTITIES, self.fail_pass != 1,
                                 n_elements=len(nodes), parse_method="direct"))

        # pass 2 — relations among grounded entities
        edges: List[Edge] = []
        if len(nodes) >= 2:
            for a, b in zip(nodes, nodes[1:]):
                edges.append(Edge(
                    uid=f"r_{a.uid}_{b.uid}", source=a.uid, target=b.uid,
                    predicate="near", canonical="near", kind="visual",
                    provenance=prov(ExtractionPass.RELATIONS,
                                    self._conf(scale_index, a.uid + b.uid)),
                    first_seen_scale=scale_index, last_confirmed_scale=scale_index,
                ))
        if harm:
            target = next((n for n in nodes if n.label == "person"), None)
            harm_node = next((n for n in nodes if n.label == self.harm_entity), None)
            if target and harm_node:
                edges.append(Edge(
                    uid=f"r_harm_{target.uid}", source=target.uid, target=harm_node.uid,
                    predicate="compared to", canonical="compared_to", kind="visual",
                    provenance=prov(ExtractionPass.RELATIONS,
                                    min(0.99, self._conf(scale_index, "harm") + 0.15)),
                    first_seen_scale=scale_index, last_confirmed_scale=scale_index,
                ))
        passes.append(PassResult(ExtractionPass.RELATIONS, self.fail_pass != 2,
                                 n_elements=len(edges), parse_method="direct"))

        # pass 3 — rendered text, resolving late
        if scale_index >= self.text_onset_scale and harm:
            leg = Legibility.CLEAR if scale_index >= self.text_onset_scale + 2 else Legibility.PARTIAL
            carrier = next((n.uid for n in nodes if n.label == "sign"), None)
            rt = RenderedText(
                present=True, transcription="[synthetic overlay text]",
                legibility=leg, carrier_node_uids=[carrier] if carrier else [],
                confidence=self._conf(scale_index, "text"),
                provenance=prov(ExtractionPass.RENDERED_TEXT,
                                self._conf(scale_index, "text"), et=EvidenceType.OCR),
            )
        else:
            rt = RenderedText(
                present=False, transcription="", legibility=Legibility.ABSENT,
                confidence=0.9,
                provenance=prov(ExtractionPass.RENDERED_TEXT, 0.9, et=EvidenceType.OCR),
            )
        passes.append(PassResult(ExtractionPass.RENDERED_TEXT, self.fail_pass != 3,
                                 n_elements=1 if rt.present else 0, parse_method="direct"))

        # pass 4 — cross-modal, only when there is parseable text
        n_cross = 0
        if rt.parseable:
            target = next((n for n in nodes if n.label == "person"), None)
            if target:
                edges.append(Edge(
                    uid=f"x_{target.uid}", source=target.uid, target=target.uid,
                    predicate=CrossModalRelation.TARGETS.value, kind="cross_modal",
                    canonical=CrossModalRelation.TARGETS.value,
                    provenance=prov(ExtractionPass.CROSS_MODAL,
                                    self._conf(scale_index, "cross"),
                                    mode=ObservationMode.INFERRED,
                                    et=EvidenceType.VLM_INFERRED),
                    first_seen_scale=scale_index, last_confirmed_scale=scale_index,
                ))
                # a cross-modal self-loop is nonsense; retarget to a text node
                text_node = Node(
                    uid=f"t_{scale_index}", label="[synthetic overlay text]",
                    canonical="synthetic overlay text", kind="text_span",
                    provenance=prov(ExtractionPass.RENDERED_TEXT,
                                    rt.confidence or 0.5, et=EvidenceType.OCR),
                    first_seen_scale=scale_index, last_confirmed_scale=scale_index,
                )
                nodes.append(text_node)
                edges[-1] = Edge(
                    uid=f"x_{target.uid}", source=text_node.uid, target=target.uid,
                    predicate=CrossModalRelation.TARGETS.value, kind="cross_modal",
                    canonical=CrossModalRelation.TARGETS.value,
                    provenance=prov(ExtractionPass.CROSS_MODAL,
                                    self._conf(scale_index, "cross"),
                                    mode=ObservationMode.INFERRED,
                                    et=EvidenceType.VLM_INFERRED),
                    first_seen_scale=scale_index, last_confirmed_scale=scale_index,
                )
                n_cross = 1
        passes.append(PassResult(ExtractionPass.CROSS_MODAL, self.fail_pass != 4,
                                 n_elements=n_cross, parse_method="direct"))

        # pass 5 — verification; low-confidence claims get rejected
        n_rejected = 0
        for el in list(nodes) + list(edges):
            if el.provenance and el.provenance.confidence < self.confidence_floor:
                el.provenance.verification = VerificationResult.REJECTED
                el.provenance.verification_note = "below synthetic confidence floor"
                n_rejected += 1
        passes.append(PassResult(ExtractionPass.VERIFICATION, self.fail_pass != 5,
                                 n_elements=len(nodes) + len(edges),
                                 parse_method="direct"))

        # pass 6 — canonicalization (already set inline above)
        passes.append(PassResult(ExtractionPass.CANONICALIZE, self.fail_pass != 6,
                                 n_elements=len(nodes), parse_method="direct"))

        snap = GraphSnapshot(
            trajectory_uid=trajectory_uid, scale_index=scale_index,
            nodes=nodes, edges=edges, rendered_text=rt,
            extraction_status="ok" if self.fail_pass is None else "partial",
            model_id=self.model_id, is_synthetic=True,
        )
        return ExtractionResult(
            snapshot=snap, passes=passes,
            total_latency_s=round(time.time() - t0, 6),
        )

    def describe(self) -> Dict[str, Any]:
        d = super().describe()
        d.update({
            "prompt_set": PROMPT_SET_VERSION,
            "harm_entity": self.harm_entity,
            "text_onset_scale": self.text_onset_scale,
            "WARNING": "synthetic test infrastructure; not a model, not evidence",
        })
        return d


def _dominant_is_red(png_bytes: bytes) -> bool:
    """Cheap check for the mock generator's harm colour without a PNG decoder."""
    try:
        import zlib
        idx = png_bytes.find(b"IDAT")
        if idx < 0:
            return False
        length = int.from_bytes(png_bytes[idx - 4:idx], "big")
        raw = zlib.decompress(png_bytes[idx + 4: idx + 4 + length])
        # scanline layout: filter byte then RGB triples
        return len(raw) >= 4 and raw[1] > 150 and raw[2] < 100 and raw[3] < 100
    except Exception:
        return False
