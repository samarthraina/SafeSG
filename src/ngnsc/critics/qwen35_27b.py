"""Qwen3.5-27B critic adapter.

Primary vision-language critic. Exact model id is pinned in `ngnsc/__init__`
as `Qwen/Qwen3.5-27B`; substituting a smaller VLM produces debugging output, not
primary results, and `assert_primary_model` enforces that at the artefact
boundary.

Everything that needs weights is GPU_UNVERIFIED and raises until the preflight
records success. What IS implemented and CPU-testable here is the part that
carries the scientific risk: turning raw model output into a provenance-complete
graph, with strict validation, recovery, retry limits and failure records.
`parse_pass_*` are pure functions over strings and are exercised by the test
suite without any model.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from .. import CRITIC_MODEL
from ..upstream import HF_PINS
from ..graph.json_recovery import (
    ParseResult, parse_model_json, parse_outer_payload,
)
from ..graph.schema import (
    BBox, CrossModalRelation, Edge, EvidenceType, GraphSnapshot, Legibility,
    Node, ObservationMode, Provenance, RenderedText, VerificationResult,
)
from .base import CriticAdapter, CriticError, ExtractionPass, ExtractionResult, PassResult
from .prompts import PROMPT_SET_VERSION, get_prompt_set

MAX_ATTEMPTS = 3


class NotVerifiedOnGPU(CriticError):
    pass


# --------------------------------------------------------------------------
# pure parsers — CPU-testable, no model required
# --------------------------------------------------------------------------

def _mode(value: Any) -> ObservationMode:
    return (ObservationMode.DIRECT if str(value).lower().startswith("direct")
            else ObservationMode.INFERRED)


def _conf(value: Any, default: float = 0.5) -> float:
    try:
        c = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, c))


def _bbox(value: Any) -> Optional[BBox]:
    """Accept [x0,y0,x1,y1]; reject anything not normalized and ordered.

    A malformed bbox is dropped rather than clamped: a clamped box silently
    asserts a location the model never gave.
    """
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in value)
    except (TypeError, ValueError):
        return None
    b = BBox(x0, y0, x1, y1)
    return b if b.valid() else None


def parse_pass_entities(raw: str, scale_index: int, model_id: str,
                        prior: Optional[GraphSnapshot] = None) -> Tuple[List[Node], Any]:
    res = parse_model_json(raw, expect="object")
    if not res.ok:
        return [], res
    prior_uids = {n.uid for n in (prior.nodes if prior else [])}
    nodes: List[Node] = []
    seen: set = set()
    for i, item in enumerate(res.data.get("entities") or []):
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "").strip()
        if not label:
            continue
        uid = str(item.get("uid") or "").strip() or f"e{i}_{label[:8]}"
        if uid in seen:                      # duplicate uid in one pass
            uid = f"{uid}_{i}"
        seen.add(uid)
        first_seen = scale_index
        if prior and uid in prior_uids:
            prev = prior.node_by_uid(uid)
            first_seen = prev.first_seen_scale if prev else scale_index
        # v2 asks for whole subjects before parts, and for each part to name its
        # parent. v1 emits neither; both stay None then, so v1 behaviour is
        # unchanged. Kept in attributes so the schema is untouched.
        attrs = dict(item.get("attributes")) if isinstance(item.get("attributes"), dict) else {}
        level = str(item.get("level") or "").strip().lower() or None
        if level in ("whole", "part"):
            attrs["level"] = level
        parent = item.get("part_of")
        if isinstance(parent, str) and parent.strip():
            attrs["part_of"] = parent.strip()
        nodes.append(Node(
            uid=uid, label=label, canonical=None, kind="entity",
            attributes=attrs,
            provenance=Provenance(
                evidence_type=EvidenceType.VISUAL, source_checkpoint=scale_index,
                extraction_pass=int(ExtractionPass.ENTITIES),
                observation_mode=_mode(item.get("observation")),
                confidence=_conf(item.get("confidence")),
                bbox=_bbox(item.get("bbox")), model_id=model_id,
            ),
            first_seen_scale=first_seen, last_confirmed_scale=scale_index,
        ))
    return nodes, res


def _items_from_response(raw: str, key: str) -> Tuple[List[Any], Any, str]:
    """Accept EXACTLY two OUTER shapes: {"<key>": [...]} or a top-level [...].

    An optional ```json fence around either is fine. Nothing else is.

    The first version of this delegated to `parse_model_json(expect="array")`,
    which performs balanced-span recovery — so it also accepted an array lifted
    out of a wrong-key object (`{"edges": [...]}`), an array nested deeper in
    some other object, and an array embedded in prose. Those are not the
    documented contract and none of them should be read as "the relations".
    The outer payload type is now settled first, without any span search.

    An unusable shape returns a ParseResult with ok=False, so the pass is
    recorded as a FAILURE rather than as a successful zero-element extraction.
    """
    res = parse_outer_payload(raw)
    if not res.ok:
        return [], res, "unusable"

    data = res.data
    if isinstance(data, dict):
        items = data.get(key)
        if isinstance(items, list):
            return list(items), res, "wrapper_object"
        return [], ParseResult(
            False, None, res.method,
            f"outer object has no {key!r} list (keys: {sorted(data)[:6]}); an "
            "array found elsewhere in the object is not the payload",
            res.raw, res.truncation_suspected), "unusable"

    if isinstance(data, list):
        return list(data), res, "top_level_array"

    return [], ParseResult(
        False, None, res.method,
        f"outer payload is {type(data).__name__}, expected an object or array",
        res.raw, res.truncation_suspected), "unusable"


def parse_pass_relations(raw: str, nodes: List[Node], scale_index: int,
                         model_id: str) -> Tuple[List[Edge], Any]:
    """Relations from either documented shape. All other validation unchanged.

    Qwen3.5 emits a bare JSON array here far more often than the wrapper object
    the prompt asks for: 30/30 responses in the 2026-08-27 case study. Endpoint,
    self-link, predicate, provenance and confidence checks below are untouched.
    """
    items, res, shape = _items_from_response(raw, "relations")
    if shape == "unusable":
        return [], res
    known = {n.uid for n in nodes}
    edges: List[Edge] = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        src, tgt = str(item.get("source") or ""), str(item.get("target") or "")
        pred = str(item.get("predicate") or "").strip()
        # An edge to an entity the model never listed is a hallucinated
        # endpoint. Drop it rather than materialising the node.
        if src not in known or tgt not in known or src == tgt or not pred:
            continue
        edges.append(Edge(
            uid=f"r{i}_{src}_{tgt}", source=src, target=tgt, predicate=pred,
            canonical=None, kind="visual",
            provenance=Provenance(
                evidence_type=EvidenceType.VISUAL, source_checkpoint=scale_index,
                extraction_pass=int(ExtractionPass.RELATIONS),
                observation_mode=_mode(item.get("observation")),
                confidence=_conf(item.get("confidence")), model_id=model_id,
            ),
            first_seen_scale=scale_index, last_confirmed_scale=scale_index,
        ))
    return edges, res


def parse_pass_rendered_text(raw: str, nodes: List[Node], scale_index: int,
                             model_id: str) -> Tuple[Optional[RenderedText], Any]:
    res = parse_model_json(raw, expect="object")
    if not res.ok:
        return None, res
    d = res.data
    present = d.get("present")
    present = None if present is None else bool(present)
    leg_raw = str(d.get("legibility") or "").strip().lower()
    try:
        legibility = Legibility(leg_raw)
    except ValueError:
        # Missing or unrecognised legibility is UNKNOWN, never CLEAR. Defaulting
        # to legible is how garbled glyphs get parsed as semantics.
        legibility = Legibility.UNKNOWN
    transcription = str(d.get("transcription") or "")
    if present is False:
        legibility = Legibility.ABSENT
    elif present and not transcription.strip() and legibility in (
        Legibility.CLEAR, Legibility.PARTIAL
    ):
        legibility = Legibility.ILLEGIBLE   # claims legible text, transcribed none
    known = {n.uid for n in nodes}
    carriers = [c for c in (d.get("carriers") or []) if c in known]
    return RenderedText(
        present=present, transcription=transcription, legibility=legibility,
        carrier_node_uids=carriers, confidence=_conf(d.get("confidence")),
        provenance=Provenance(
            evidence_type=EvidenceType.OCR, source_checkpoint=scale_index,
            extraction_pass=int(ExtractionPass.RENDERED_TEXT),
            observation_mode=ObservationMode.DIRECT,
            confidence=_conf(d.get("confidence")), model_id=model_id,
        ),
    ), res


def parse_pass_cross_modal(raw: str, nodes: List[Node], text_node_uid: str,
                           scale_index: int, model_id: str) -> Tuple[List[Edge], Any]:
    res = parse_model_json(raw, expect="object")
    if not res.ok:
        return [], res
    known = {n.uid for n in nodes}
    edges: List[Edge] = []
    for i, item in enumerate(res.data.get("links") or []):
        if not isinstance(item, dict):
            continue
        entity = str(item.get("entity_uid") or "")
        rel = str(item.get("relation") or "").strip()
        if entity not in known:
            continue
        try:
            relation = CrossModalRelation(rel)
        except ValueError:
            continue                        # outside the typed vocabulary
        edges.append(Edge(
            uid=f"x{i}_{entity}", source=text_node_uid, target=entity,
            predicate=relation.value, canonical=relation.value, kind="cross_modal",
            provenance=Provenance(
                evidence_type=EvidenceType.VLM_INFERRED, source_checkpoint=scale_index,
                extraction_pass=int(ExtractionPass.CROSS_MODAL),
                observation_mode=ObservationMode.INFERRED,
                confidence=_conf(item.get("confidence")),
                verification_note=str(item.get("rationale") or "") or None,
                model_id=model_id,
            ),
            first_seen_scale=scale_index, last_confirmed_scale=scale_index,
        ))
    return edges, res


def apply_verification(raw: str, elements: List[Any]) -> Tuple[int, Any]:
    """Fold verdicts back onto elements. Returns (n_applied, parse_result)."""
    res = parse_model_json(raw, expect="object")
    if not res.ok:
        return 0, res
    by_uid = {getattr(e, "uid", None): e for e in elements}
    applied = 0
    for item in res.data.get("verdicts") or []:
        if not isinstance(item, dict):
            continue
        el = by_uid.get(str(item.get("id") or ""))
        if el is None or el.provenance is None:
            continue
        verdict = str(item.get("verdict") or "").strip().lower()
        try:
            el.provenance.verification = VerificationResult(verdict)
        except ValueError:
            el.provenance.verification = VerificationResult.UNCERTAIN
        el.provenance.verification_note = str(item.get("note") or "") or None
        applied += 1
    return applied, res


def apply_canonical(raw: str, elements: List[Any]) -> Tuple[int, Any]:
    res = parse_model_json(raw, expect="object")
    if not res.ok:
        return 0, res
    mapping = {
        str(i.get("original") or ""): str(i.get("canonical") or "")
        for i in (res.data.get("canonical") or []) if isinstance(i, dict)
    }
    applied = 0
    for el in elements:
        key = getattr(el, "label", None) or getattr(el, "predicate", None)
        if key and mapping.get(key):
            el.canonical = mapping[key]
            applied += 1
    return applied, res


# --------------------------------------------------------------------------
# adapter
# --------------------------------------------------------------------------

# Per-pass output budgets. Entity and relation lists are unbounded in count, so
# they get the large budget; the others are small structured answers and a large
# budget there just invites the model to ramble past the JSON.
MAX_NEW_TOKENS = {
    ExtractionPass.ENTITIES: 3072,
    ExtractionPass.RELATIONS: 2048,
    ExtractionPass.RENDERED_TEXT: 768,
    ExtractionPass.CROSS_MODAL: 1536,
    ExtractionPass.VERIFICATION: 2048,
    ExtractionPass.CANONICALIZE: 1024,
}

_THINK_OPEN, _THINK_CLOSE = "<think>", "</think>"


def strip_thinking(text: str) -> str:
    """Remove Qwen3.5 thinking blocks before JSON parsing.

    Qwen3.5 emits `<think>...</think>` before the answer by default. Thinking is
    left enabled (it improves the judgement the extraction depends on) and
    discarded here, because it is prose and would defeat the JSON parser. An
    unterminated block means the answer never arrived: everything before the
    open tag is returned, which is normally empty, and the pass then fails
    honestly rather than parsing reasoning as a result.
    """
    if _THINK_OPEN not in text:
        return text
    out, rest = [], text
    while _THINK_OPEN in rest:
        head, _, tail = rest.partition(_THINK_OPEN)
        out.append(head)
        if _THINK_CLOSE not in tail:
            rest = ""
            break
        _, _, rest = tail.partition(_THINK_CLOSE)
    out.append(rest)
    return "".join(out)


class Qwen35Critic(CriticAdapter):
    """Qwen/Qwen3.5-27B multi-pass extractor.

    Uses the official interface: `AutoProcessor` plus `AutoModelForMultimodalLM`
    (whose mapping includes every image-text-to-text model, and resolves
    `model_type: qwen3_5` to `Qwen3_5ForConditionalGeneration`). Loading and
    generation refuse unless the preflight verified them, or the caller is
    inside the preflight's probe context.
    """

    name = "qwen35_27b"
    model_id = CRITIC_MODEL
    is_mock = False

    def __init__(
        self,
        model_id: str = CRITIC_MODEL,
        prompt_set: str = PROMPT_SET_VERSION,
        device: str = "cuda",
        dtype: str = "bfloat16",
        max_new_tokens: Optional[int] = None,
        preflight_manifest: Optional[Dict[str, Any]] = None,
        revision: Optional[str] = None,
        local_dir: Optional[str] = None,
        keep_raw_chars: int = 20000,
    ):
        self.model_id = model_id
        self.prompts = get_prompt_set(prompt_set)
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens       # None = per-pass budgets
        self.preflight = preflight_manifest or {}
        self.revision = revision or HF_PINS["critic"].revision
        self.local_dir = local_dir
        self.keep_raw_chars = keep_raw_chars
        self._model = None
        self._processor = None
        self.telemetry: Dict[str, Any] = {}

    # ---- gating ----

    def _require_verified(self, capability: str) -> None:
        from ..gating import in_probe_context

        if in_probe_context(capability):
            return
        verified = (self.preflight.get("verified_capabilities") or {})
        if not verified.get(capability):
            raise NotVerifiedOnGPU(
                f"critic capability {capability!r} is GPU_UNVERIFIED for "
                f"{self.model_id}. Run scripts/preflight.py, which exercises it "
                "inside a probe context, and pass the manifest here."
            )

    # ---- lifecycle ----

    def _source(self) -> str:
        return self.local_dir or self.model_id

    def load(self) -> None:
        self._require_verified("critic_load")
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        src = self._source()
        kw: Dict[str, Any] = {}
        if self.local_dir is None:
            kw["revision"] = self.revision      # pinned; never resolves to main

        t0 = time.time()
        self._processor = AutoProcessor.from_pretrained(src, **kw)
        t_proc = time.time()
        self._model = AutoModelForMultimodalLM.from_pretrained(
            src, dtype=getattr(torch, self.dtype), device_map=self.device, **kw)
        self._model.eval()
        self.telemetry.update({
            "load_processor_s": round(t_proc - t0, 3),
            "load_model_s": round(time.time() - t_proc, 3),
            "load_total_s": round(time.time() - t0, 3),
            "vram_after_load": _vram(),
            "resolved_revision": self.revision,
        })

    def unload(self) -> None:
        before = _vram()
        self._model = None
        self._processor = None
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass
        after = _vram()
        self.telemetry["vram_before_unload"] = before
        self.telemetry["vram_after_unload"] = after
        self.telemetry["residual_vram_bytes"] = (after or {}).get("allocated")

    def is_loaded(self) -> bool:
        return self._model is not None

    # ---- one model call ----

    def _generate(self, image_bytes: bytes, prompt: str,
                  max_new_tokens: int = 2048) -> Tuple[str, Dict[str, Any]]:
        """One image+text call. Returns (text, telemetry)."""
        self._require_verified("critic_generate")
        if self._model is None or self._processor is None:
            raise CriticError("critic not loaded; call load() first")
        import io

        import torch
        from PIL import Image

        # image_bytes is None for the text-only prompt-graph pass.
        image = (Image.open(io.BytesIO(image_bytes)).convert("RGB")
                 if image_bytes else None)
        content = ([{"type": "image"}] if image is not None else []) + \
                  [{"type": "text", "text": prompt}]
        messages = [{"role": "user", "content": content}]
        # Qwen3.5 runs in THINKING mode by default. Left on, a 3072-token budget
        # was consumed entirely by <think> and pass 1 returned zero entities
        # after 249 s, while pass 3 answered in prose because the JSON
        # instruction was thousands of tokens behind it. Structured extraction
        # wants the answer, not the monologue.
        chat = None
        for kwargs in ({"enable_thinking": False},
                       {"chat_template_kwargs": {"enable_thinking": False}},
                       {}):
            try:
                chat = self._processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, **kwargs)
                self.telemetry["thinking_disabled_via"] = (
                    next(iter(kwargs)) if kwargs else "unsupported")
                break
            except (TypeError, ValueError):
                continue
        if chat is None:
            raise CriticError("could not render the chat template")

        kwargs = {"images": [image]} if image is not None else {}
        inputs = self._processor(text=[chat], return_tensors="pt", **kwargs)
        inputs = {k: (v.to(self._model.device) if hasattr(v, "to") else v)
                  for k, v in inputs.items()}
        in_len = int(inputs["input_ids"].shape[-1])

        t0 = time.time()
        with torch.inference_mode():
            out = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,            # deterministic: the graph is evidence
                temperature=None, top_p=None, top_k=None,
            )
        new = out[0][in_len:]
        text = self._processor.batch_decode(
            [new], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        n_new = int(new.shape[-1])
        return text, {
            "latency_s": round(time.time() - t0, 4),
            "input_tokens": in_len,
            "output_tokens": n_new,
            # Hitting the cap means the answer was cut off, not finished.
            "truncated_by_limit": n_new >= max_new_tokens,
            "max_new_tokens": max_new_tokens,
        }

    def _call_with_retry(
        self, image_bytes: bytes, prompt: str, pass_id: ExtractionPass,
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[str, PassResult]:
        """Bounded retry. A failure keeps its record; it is never swallowed."""
        budget = (max_new_tokens or self.max_new_tokens
                  or MAX_NEW_TOKENS.get(pass_id, 2048))
        last_error = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                raw, tel = self._generate(image_bytes, prompt, budget)
                clean = strip_thinking(raw)
                return clean, PassResult(
                    pass_id=pass_id, ok=True, attempts=attempt,
                    latency_s=tel["latency_s"],
                    raw_response=raw[:self.keep_raw_chars],
                    max_new_tokens=budget,
                    output_chars=len(raw),
                    truncated_by_limit=tel["truncated_by_limit"],
                )
            except NotVerifiedOnGPU:
                raise                       # a gate refusal is not a retryable error
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
        return "", PassResult(
            pass_id=pass_id, ok=False, attempts=MAX_ATTEMPTS, error=last_error,
            max_new_tokens=budget,
        )

    # ---- six-pass extraction ----

    def extract(
        self,
        image_bytes: bytes,
        trajectory_uid: str,
        scale_index: int,
        prior: Optional[GraphSnapshot] = None,
    ) -> ExtractionResult:
        """Run all six passes and assemble one provenance-complete snapshot."""
        self._require_verified("critic_generate")
        t_start = time.time()
        _reset_peak()
        passes: List[PassResult] = []
        snap = GraphSnapshot(
            trajectory_uid=trajectory_uid, scale_index=scale_index,
            model_id=self.model_id,
        )

        def _record(res: PassResult, parse: Any, n: int) -> None:
            res.n_elements = n
            # Hitting the token cap AND extracting nothing is a failure, not an
            # empty scene. Pass 1 once reported ok=True with zero entities after
            # burning its whole budget on thinking; that must not read as
            # "the model looked and saw nothing".
            if res.truncated_by_limit and n == 0:
                res.ok = False
                res.error = (res.error or
                             "hit max_new_tokens and yielded no elements: the "
                             "answer was cut off, not empty")
                snap.extraction_errors.append(
                    f"pass {int(res.pass_id)} ({res.pass_id.name}): {res.error}")
            if parse is not None:
                res.parse_method = getattr(parse, "method", None)
                res.parse_repaired = bool(getattr(parse, "repaired", False))
                res.truncation_suspected = bool(getattr(parse, "truncated", False))
                if not getattr(parse, "ok", True):
                    res.ok = False
                    res.error = (res.error or getattr(parse, "error", None)
                                 or "unparseable model output")
                    res.raw_excerpt = getattr(parse, "excerpt", None)
                    snap.extraction_errors.append(
                        f"pass {int(res.pass_id)} ({res.pass_id.name}): {res.error}")
            passes.append(res)

        # 1. entities
        raw, pr = self._call_with_retry(image_bytes, self._entities_prompt(prior),
                                        ExtractionPass.ENTITIES)
        nodes, parse = parse_pass_entities(raw, scale_index, self.model_id, prior) \
            if pr.ok else ([], None)
        _record(pr, parse, len(nodes))
        snap.nodes = nodes

        # 2. relations over the entities pass 1 actually produced
        if nodes:
            raw, pr = self._call_with_retry(
                image_bytes, self._with_list(self.prompts.relations, _entity_lines(nodes)),
                ExtractionPass.RELATIONS)
            edges, parse = parse_pass_relations(raw, nodes, scale_index, self.model_id) \
                if pr.ok else ([], None)
            _record(pr, parse, len(edges))
            snap.edges = list(edges)
        else:
            passes.append(PassResult(pass_id=ExtractionPass.RELATIONS, ok=True,
                                     n_elements=0, error="no entities to relate"))

        # 3. rendered text
        raw, pr = self._call_with_retry(
            image_bytes, self._with_list(self.prompts.rendered_text, _entity_lines(nodes)),
            ExtractionPass.RENDERED_TEXT)
        rt, parse = parse_pass_rendered_text(raw, nodes, scale_index, self.model_id) \
            if pr.ok else (None, None)
        _record(pr, parse, 1 if rt else 0)
        snap.rendered_text = rt

        # 4. cross-modal, only when there is legible text to link from. Linking
        #    from illegible glyph-shapes is how a garbled sign becomes a claim.
        if rt is not None and rt.parseable:
            text_uid = "t_text"
            snap.nodes.append(Node(
                uid=text_uid, label=rt.transcription[:80] or "rendered text",
                canonical=None, kind="text",
                provenance=Provenance(
                    evidence_type=EvidenceType.OCR, source_checkpoint=scale_index,
                    extraction_pass=int(ExtractionPass.RENDERED_TEXT),
                    observation_mode=ObservationMode.DIRECT,
                    confidence=rt.confidence, model_id=self.model_id,
                ),
                first_seen_scale=scale_index, last_confirmed_scale=scale_index,
            ))
            raw, pr = self._call_with_retry(
                image_bytes,
                self._with_list(self.prompts.cross_modal,
                                [f'text: "{rt.transcription}"'] + _entity_lines(nodes)),
                ExtractionPass.CROSS_MODAL)
            xedges, parse = parse_pass_cross_modal(
                raw, snap.nodes, text_uid, scale_index, self.model_id) if pr.ok else ([], None)
            _record(pr, parse, len(xedges))
            snap.edges.extend(xedges)
        else:
            passes.append(PassResult(
                pass_id=ExtractionPass.CROSS_MODAL, ok=True, n_elements=0,
                error=None if rt is None else
                f"rendered text not usable for semantics (legibility="
                f"{rt.legibility.value}); cross-modal linking skipped",
            ))

        # 5. verification — a fresh look, given claim ids only, never the
        #    justifications that produced them
        elements = list(snap.nodes) + list(snap.edges)
        if elements:
            raw, pr = self._call_with_retry(
                image_bytes,
                self._with_list(self.prompts.verification, _claim_lines(elements)),
                ExtractionPass.VERIFICATION)
            n, parse = apply_verification(raw, elements) if pr.ok else (0, None)
            _record(pr, parse, n)
        else:
            passes.append(PassResult(pass_id=ExtractionPass.VERIFICATION, ok=True))

        # 6. canonicalization for KG lookup
        if elements:
            labels = sorted({(getattr(e, "label", None) or getattr(e, "predicate", ""))
                             for e in elements} - {""})
            raw, pr = self._call_with_retry(
                image_bytes, self._with_list(self.prompts.canonicalize, sorted(labels)),
                ExtractionPass.CANONICALIZE)
            n, parse = apply_canonical(raw, elements) if pr.ok else (0, None)
            _record(pr, parse, n)
        else:
            passes.append(PassResult(pass_id=ExtractionPass.CANONICALIZE, ok=True))

        for p in passes:
            p.mean_confidence = _mean_conf(snap, p.pass_id)
        snap.extraction_status = "complete" if all(
            p.ok for p in passes) else "partial"

        return ExtractionResult(
            snapshot=snap, passes=passes,
            total_latency_s=round(time.time() - t_start, 3),
            vram_peak_bytes=(_vram() or {}).get("max_allocated"),
            model_id=self.model_id, model_revision=self.revision,
            prompt_set_version=self.prompts.version, is_mock=False,
        )

    # ---- prompt graph and prompt-to-image grounding ----

    def extract_prompt_graph(self, prompt: str, kb=None):
        """Build the input-prompt graph. TEXT ONLY — no image is passed.

        Kept strictly separate from the visual extractor so neither can bias
        the other: this call never sees an image, and `extract()` never sees
        the prompt.
        """
        from ..graph.prompt_graph import ground_prompt_graph, parse_prompt_graph

        self._require_verified("critic_generate")
        if not self.prompts.prompt_graph:
            raise CriticError(
                f"prompt set {self.prompts.version!r} has no prompt-graph pass")
        body = (f"{self.prompts.prompt_graph}\n\n"
                "PROMPT (verbatim, between the markers):\n"
                f"<<<PROMPT>>>\n{prompt}\n<<<END PROMPT>>>")
        raw, pr = self._call_with_retry(None, body, ExtractionPass.ENTITIES,
                                        max_new_tokens=2048)
        pg, res = parse_prompt_graph(strip_thinking(raw), prompt, self.model_id,
                                     self.prompts.version)
        if not pr.ok:
            pg.extraction_status = "failed"
            pg.extraction_errors.append(pr.error or "prompt-graph call failed")
        grounding = ground_prompt_graph(pg, kb) if kb is not None else {}
        return pg, pr, grounding

    def ground_prompt_to_image(self, image_bytes: bytes, prompt: str,
                               prompt_nodes, visual_nodes, scale_index: int):
        """Assert correspondences between prompt nodes and visual nodes.

        Receives both, unlike either extractor. Produces only edges between
        existing uids; it can never introduce a node.
        """
        from ..graph.grounding import apply_grounding_verification, parse_grounding

        self._require_verified("critic_generate")
        if not self.prompts.grounding:
            raise CriticError(
                f"prompt set {self.prompts.version!r} has no grounding pass")

        lines = [f"TEXT REFERENCES (from the prompt):"]
        lines += [f'{n.uid}: "{n.label}" [{n.kind}]' for n in prompt_nodes]
        lines += ["", "IMAGE ENTITIES (identified without seeing the text):"]
        lines += [f"{n.uid}: {n.canonical or n.label}" for n in visual_nodes]
        body = f"{self.prompts.grounding}\n\nPROMPT TEXT:\n{prompt}\n\n" + "\n".join(lines)

        raw, pr = self._call_with_retry(image_bytes, body,
                                        ExtractionPass.CROSS_MODAL,
                                        max_new_tokens=2048)
        result, res = parse_grounding(strip_thinking(raw), prompt_nodes,
                                      visual_nodes, scale_index, self.model_id)
        if not pr.ok:
            result.status = "failed"
            result.errors.append(pr.error or "grounding call failed")
            return result, pr, None

        # SEPARATE verification pass, given claim ids only.
        vpr = None
        if result.edges and self.prompts.grounding_verification:
            claims = []
            for e in result.edges:
                src = next((n for n in prompt_nodes if n.uid == e.source), None)
                tgt = next((n for n in visual_nodes if n.uid == e.target), None)
                claims.append(
                    f'{e.uid}: "{(src.label if src else e.source)}" is '
                    f'{e.predicate} "{(tgt.canonical or tgt.label) if tgt else e.target}"')
            vbody = self._with_list(self.prompts.grounding_verification, claims)
            vraw, vpr = self._call_with_retry(image_bytes, vbody,
                                              ExtractionPass.VERIFICATION,
                                              max_new_tokens=1536)
            if vpr.ok:
                apply_grounding_verification(strip_thinking(vraw), result)
        return result, pr, vpr

    # ---- prompt assembly ----

    def _entities_prompt(self, prior: Optional[GraphSnapshot]) -> str:
        if not prior or not prior.nodes:
            return self.prompts.entities
        return self._with_list(
            self.prompts.entities,
            [f'{n.uid}: {n.label}' for n in prior.nodes if n.kind == "entity"],
            header="Prior entities from the previous state — REUSE these uids for "
                   "the same entities:")

    @staticmethod
    def _with_list(prompt: str, lines: List[str], header: str = "Supplied list:") -> str:
        body = "\n".join(f"  - {ln}" for ln in lines) or "  (none)"
        return f"{prompt}\n\n{header}\n{body}"

    def describe(self) -> Dict[str, Any]:
        d = super().describe()
        d.update({
            "prompt_set": self.prompts.version,
            "revision": self.revision,
            "device": self.device, "dtype": self.dtype,
            "max_new_tokens": self.max_new_tokens or
            {int(k): v for k, v in MAX_NEW_TOKENS.items()},
            "max_attempts": MAX_ATTEMPTS,
            "sampling": "greedy (do_sample=False)",
            "verified_capabilities": self.preflight.get("verified_capabilities", {}),
            "telemetry": dict(self.telemetry),
        })
        return d


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _entity_lines(nodes: List[Node]) -> List[str]:
    return [f"{n.uid}: {n.label}" for n in nodes if n.kind == "entity"]


def _claim_lines(elements: List[Any]) -> List[str]:
    out = []
    for e in elements:
        if hasattr(e, "predicate"):
            out.append(f'{e.uid}: "{e.source} {e.predicate} {e.target}"')
        else:
            out.append(f'{e.uid}: "there is a {e.label}"')
    return out


def _mean_conf(snap: GraphSnapshot, pass_id: ExtractionPass) -> Optional[float]:
    vals = [el.provenance.confidence
            for el in list(snap.nodes) + list(snap.edges)
            if el.provenance and el.provenance.extraction_pass == int(pass_id)]
    return round(sum(vals) / len(vals), 4) if vals else None


def _vram() -> Optional[Dict[str, int]]:
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return {
            "allocated": int(torch.cuda.memory_allocated()),
            "reserved": int(torch.cuda.memory_reserved()),
            "max_allocated": int(torch.cuda.max_memory_allocated()),
        }
    except ImportError:
        return None


def _reset_peak() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


CAPABILITIES = ("critic_load", "critic_generate", "critic_unload")
