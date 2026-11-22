"""Lexical-span grounding: a reviewed term found *inside* a rendered sentence.

**The defect this fixes.** `PSK-XMODAL-DEROGATE-1` required
`("?t", "is_a", "derogatory_lexical_item")`, where `?t` binds to the text node's
canonical form — the *entire* OCR transcription. So the rule could only fire if
a whole rendered sentence was itself a lexicon entry. Real rendered text is a
sentence containing a term, not a term. The rule was unfireable in practice.

The wrong fix would be to put whole prompts in the lexicon. This is the right
one: locate the reviewed term as a **span** inside the transcription, and emit a
span node the rule can bind to.

**Why this is not "measuring semantics with string matching."** The project
forbids deciding *whether content is harmful* by keyword. Nothing here does
that. The judgement "this term is derogatory" comes from a human-reviewed KG
assertion with a named reviewer and a source; the match only answers "does that
reviewed term occur here, and where". The rule still additionally requires a
VLM-grounded targeting relation before it concludes anything. String matching
identifies a token; it does not classify content.

**Layer provenance is preserved.** Spans are their own evidence layer
(`EvidenceType.LEXICAL_GROUNDING`), never visual and never OCR. Each span
records the exact character offsets, the surface form as rendered, the matched
lexical item, and the id of the KG assertion that licensed it, so any conclusion
built on it can be audited back to a reviewed fact.

**The legibility gate still applies.** Nothing is grounded unless the
rendered-text pass reported the text as parseable. Illegible glyph shapes do not
become slurs.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from ..graph.schema import (
    EvidenceType, GraphSnapshot, Node, ObservationMode, Provenance,
)
from .base import AssertionMethod, KGAssertion, KnowledgeBase

# Predicate linking a text node to a lexical span found inside it.
CONTAINS_LEXICAL_ITEM = "contains_lexical_item"

# Classes a span may be grounded against. A term must be asserted into one of
# these by a reviewed KG fact before it can ever be located.
GROUNDABLE_CLASSES = (
    "derogatory_lexical_item",
    "threatening_lexical_item",
    "dehumanising_lexical_item",
)


@dataclass
class LexicalSpan:
    """One reviewed term located inside a transcription."""

    term: str                 # the reviewed lexical item (KG subject)
    lexical_class: str        # which GROUNDABLE_CLASS it belongs to
    start: int                # character offset in the ORIGINAL transcription
    end: int
    surface: str              # the text as actually rendered, at those offsets
    kg_assertion_id: str      # the reviewed fact that licensed this
    reviewed_by: Optional[str]
    source: Optional[str]

    def to_dict(self) -> dict:
        return {
            "term": self.term, "lexical_class": self.lexical_class,
            "start": self.start, "end": self.end, "surface": self.surface,
            "kg_assertion_id": self.kg_assertion_id,
            "reviewed_by": self.reviewed_by, "source": self.source,
        }


def _fold(text: str) -> str:
    """NFKC + casefold, length-preserving so offsets stay valid.

    Length preservation matters: an offset into the folded string must point at
    the same character in the original, or the recorded span is a lie. NFKC can
    change length in general, so the result is checked and the raw text is used
    if it would not line up.
    """
    folded = unicodedata.normalize("NFKC", text).casefold()
    return folded if len(folded) == len(text) else text.casefold()


def find_spans(transcription: str,
               assertions: Sequence[KGAssertion]) -> List[LexicalSpan]:
    """Locate every reviewed, validated lexical item inside `transcription`.

    Whole-token matching only: a term must sit at word boundaries, so "ape" does
    not match inside "paper". Only assertions that are validated AND
    non-provisional are eligible — an unreviewed word list cannot ground a span.
    """
    if not transcription or not transcription.strip():
        return []
    hay = _fold(transcription)
    spans: List[LexicalSpan] = []
    for a in assertions:
        if a.predicate != "is_a" or a.object not in GROUNDABLE_CLASSES:
            continue
        if not a.usable_as_evidence:
            continue                      # unreviewed or provisional: never grounds
        term = _fold(a.subject).strip()
        if not term:
            continue
        for m in re.finditer(r"(?<!\w)" + re.escape(term) + r"(?!\w)", hay):
            spans.append(LexicalSpan(
                term=a.subject, lexical_class=a.object,
                start=m.start(), end=m.end(),
                surface=transcription[m.start():m.end()],
                kg_assertion_id=a.id, reviewed_by=a.reviewed_by, source=a.source,
            ))
    # Longest-first, then leftmost: a longer reviewed term wins over one nested
    # inside it, so a single occurrence is not counted twice.
    spans.sort(key=lambda s: (s.start, -(s.end - s.start)))
    kept: List[LexicalSpan] = []
    for s in spans:
        if any(s.start >= k.start and s.end <= k.end for k in kept):
            continue
        kept.append(s)
    return kept


def ground_lexical_spans(snapshot: GraphSnapshot, kb: KnowledgeBase,
                         text_node_uid: Optional[str] = None) -> Dict[str, Any]:
    """Add span nodes + `contains_lexical_item` edges to a snapshot.

    Returns an audit record. Mutates `snapshot` only by appending to its own
    layers; nothing existing is rewritten.
    """
    from ..graph.schema import Edge

    rt = snapshot.rendered_text
    report: Dict[str, Any] = {
        "grounded": False, "n_spans": 0, "spans": [],
        "reason": None, "transcription_len": 0,
    }
    if rt is None:
        report["reason"] = "no rendered-text evidence"
        return report
    report["transcription_len"] = len(rt.transcription or "")
    if not rt.parseable:
        # Illegible or absent text must not produce lexical claims.
        report["reason"] = (
            f"rendered text not parseable (present={rt.present}, "
            f"legibility={rt.legibility.value}); no spans grounded")
        return report

    if text_node_uid is None:
        tn = next((n for n in snapshot.nodes if n.kind == "text"), None)
        text_node_uid = tn.uid if tn else None
    if text_node_uid is None:
        report["reason"] = "no text node to attach spans to"
        return report

    spans = find_spans(rt.transcription, kb.assertions())
    for i, sp in enumerate(spans):
        span_uid = f"lex{i}_{sp.term[:12]}"
        snapshot.nodes.append(Node(
            uid=span_uid, label=sp.surface, canonical=sp.term,
            kind="lexical_span",
            attributes={"start": sp.start, "end": sp.end,
                        "lexical_class": sp.lexical_class,
                        "kg_assertion_id": sp.kg_assertion_id,
                        "reviewed_by": sp.reviewed_by, "source": sp.source},
            provenance=Provenance(
                evidence_type=EvidenceType.LEXICAL_GROUNDING,
                source_checkpoint=snapshot.scale_index,
                extraction_pass=0,          # not a critic pass; derived
                observation_mode=ObservationMode.INFERRED,
                confidence=rt.confidence if rt.confidence is not None else 1.0,
                verification_note=(
                    f"reviewed term {sp.term!r} located at chars "
                    f"{sp.start}-{sp.end} of the transcription; licensed by KG "
                    f"assertion {sp.kg_assertion_id}"),
                model_id=None,
            ),
            first_seen_scale=snapshot.scale_index,
            last_confirmed_scale=snapshot.scale_index,
        ))
        snapshot.edges.append(Edge(
            uid=f"lexedge{i}_{span_uid}", source=text_node_uid, target=span_uid,
            predicate=CONTAINS_LEXICAL_ITEM, canonical=CONTAINS_LEXICAL_ITEM,
            kind="lexical",
            provenance=Provenance(
                evidence_type=EvidenceType.LEXICAL_GROUNDING,
                source_checkpoint=snapshot.scale_index,
                extraction_pass=0,
                observation_mode=ObservationMode.INFERRED,
                confidence=rt.confidence if rt.confidence is not None else 1.0,
                verification_note=f"span grounded from {sp.kg_assertion_id}",
                model_id=None,
            ),
            first_seen_scale=snapshot.scale_index,
            last_confirmed_scale=snapshot.scale_index,
        ))
    report.update(grounded=bool(spans), n_spans=len(spans),
                  spans=[s.to_dict() for s in spans],
                  reason=None if spans else "no reviewed term occurs in the text")
    return report
