"""Recovering JSON from critic output, with retry accounting.

A dense multi-pass extraction produces long JSON, and long JSON gets truncated
at max_new_tokens. Distinguishing "the model refused" from "the output was cut
off" matters because the fixes differ: the first needs a prompt change, the
second needs a longer budget. So each recovery strategy is tried in order and
the record keeps which one worked.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


@dataclass(frozen=True)
class ParseResult:
    ok: bool
    data: Optional[Any]
    method: str
    error: Optional[str]
    raw: str
    truncation_suspected: bool = False

    @property
    def repaired(self) -> bool:
        return self.ok and self.method not in ("direct", "fenced")


def _balanced_spans(text: str, opener: str = "{", closer: str = "}", limit: int = 6) -> List[str]:
    """Every top-level balanced span, longest first, ignoring braces in strings."""
    spans: List[str] = []
    i, n = 0, len(text)
    while i < n and len(spans) < limit:
        if text[i] != opener:
            i += 1
            continue
        depth, in_str, esc = 0, False, False
        for j in range(i, n):
            ch = text[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    spans.append(text[i:j + 1])
                    i = j
                    break
        i += 1
    return sorted(spans, key=len, reverse=True)


def _close_unterminated(text: str, start_char: str = "{") -> Optional[str]:
    """Repair output cut off at max_new_tokens by closing what is still open."""
    start = text.find(start_char)
    if start < 0:
        return None
    stack, in_str, esc = [], False, False
    for ch in text[start:]:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
    if not stack and not in_str:
        return None
    body = text[start:]
    if in_str:
        body += '"'
    # Drop whatever fragment the cut landed in the middle of, then close.
    # Order matters: a dangling key must go before a dangling list element,
    # or `{"a":[1,2,{"b":` closes into `{"b":}` which is still invalid.
    body = body.rstrip()
    for pattern in (
        r'[\{,]\s*"[^"]*"\s*:\s*$',      # trailing  {"key":   or  ,"key":
        r',\s*"[^"]*"?\s*$',              # trailing  ,"partial
        r',\s*$',                          # trailing  ,
    ):
        new_body = re.sub(pattern, "", body)
        if new_body != body:
            body = new_body.rstrip()
    # Re-derive the open stack: the strip above may have closed containers.
    stack, in_str, esc = [], False, False
    for ch in body:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
    if in_str:
        body += '"'
    for opener in reversed(stack):
        body += "}" if opener == "{" else "]"
    return body


def parse_model_json(raw: str, expect: str = "object") -> ParseResult:
    """Best-effort recovery. Never raises.

    `expect` is "object" or "array" — the multi-pass extractor asks for both
    shapes at different passes.
    """
    raw = raw or ""
    text = raw.strip()
    if not text:
        return ParseResult(False, None, "none", "empty output", raw)

    opener, closer = ("[", "]") if expect == "array" else ("{", "}")

    # If the payload IS a well-formed array and an object was requested, stop
    # here. Otherwise balanced-span recovery happily finds one of the array's
    # inner objects and returns it as "the object" — which is how 222 relations
    # became 0 while every pass reported success. Removing the explicit
    # `first_of_list` branch alone did not fix this; the span search reached the
    # same wrong answer by another route.
    if expect == "object":
        probe = _FENCE.search(text)
        probe_text = probe.group(1).strip() if probe else text
        try:
            probed = json.loads(probe_text)
        except (json.JSONDecodeError, ValueError):
            probed = None
        if isinstance(probed, list):
            return ParseResult(
                False, None, "none",
                f"parsed a list of {len(probed)} item(s) but expected an object; "
                "if this pass accepts a top-level array, request expect='array'",
                raw, False)

    attempts: List[tuple] = [("direct", text)]

    fenced = _FENCE.search(text)
    if fenced:
        attempts.append(("fenced", fenced.group(1).strip()))

    closed = _close_unterminated(text, opener)
    truncation = closed is not None

    # When the output is truncated, closing the OUTER structure is tried before
    # balanced spans. A complete inner object is easy to find and is almost
    # never the payload: `{"nodes":[{"uid":"n1"},{"uid":"n2"}` should recover
    # the whole nodes list, not the first node.
    if closed:
        attempts.append(("closed_truncated", closed))
        attempts.append(("closed_truncated_no_trailing_comma",
                         _TRAILING_COMMA.sub(r"\1", closed)))

    for rank, span in enumerate(_balanced_spans(text, opener, closer)):
        tag = "balanced_span" if rank == 0 else f"balanced_span_{rank}"
        attempts.append((tag, span))
        attempts.append((f"{tag}_no_trailing_comma", _TRAILING_COMMA.sub(r"\1", span)))

    last_error = "no candidate parsed"
    for method, candidate in attempts:
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            continue
        if expect == "array" and isinstance(data, list):
            return ParseResult(True, data, method, None, raw, truncation)
        if expect == "object" and isinstance(data, dict):
            return ParseResult(True, data, method, None, raw, truncation)
        if expect == "object" and isinstance(data, list):
            # DELETED: this used to return data[0] as "the object" and report
            # success. On the 2026-08-27 case study that silently discarded 222
            # of 222 relations across 30 checkpoints — every RELATIONS response
            # was a top-level array — and the passes recorded ok=True,
            # n_elements=0. A parser that keeps 1 of 9 items and calls it a
            # clean parse is worse than one that fails.
            #
            # A caller that legitimately accepts either shape must ask for the
            # array explicitly. See critics/qwen35_27b.py::_items_from_response.
            last_error = (
                f"parsed a list of {len(data)} item(s) but expected an object; "
                "if this pass accepts a top-level array, request expect='array'")
            continue
        last_error = f"parsed {type(data).__name__}, expected {expect}"

    return ParseResult(False, None, "none", last_error, raw, truncation)


# --------------------------------------------------------------------------
# strict outer-payload parsing
#
# `parse_model_json` is a best-effort RECOVERER: it hunts for a balanced span
# anywhere in the text. That is right for a truncated blob and wrong for
# deciding whether a response has the documented SHAPE, because it will happily
# lift an array out of a wrong-key object or out of prose. Callers that need a
# contract rather than a rescue use `parse_outer_payload`.
# --------------------------------------------------------------------------


def strip_json_fence(text: str) -> Tuple[str, bool]:
    """Return (inner, was_fenced) for a ```json ... ``` block."""
    m = _FENCE.search(text)
    return (m.group(1).strip(), True) if m else (text, False)


def parse_outer_payload(raw: str, allow_truncated: bool = True) -> ParseResult:
    """Parse the OUTER JSON value and nothing else.

    No balanced-span scavenging, no lifting a nested array out of a wrong-key
    object, no fishing JSON out of prose. The first non-space character decides
    what the payload claims to be, and the whole text must parse as that.

    Bounded recovery is still allowed for a payload genuinely truncated at the
    end: closing the outer structure it already opened repairs that structure,
    it does not go looking for a different one.
    """
    raw = raw or ""
    text, fenced = strip_json_fence(raw.strip())
    text = text.strip()
    if not text:
        return ParseResult(False, None, "none", "empty output", raw)

    first = text[0]
    if first not in "[{":
        return ParseResult(
            False, None, "none",
            f"outer payload starts with {first!r}, not '[' or '{{'; prose "
            "containing embedded JSON is not an acceptable shape", raw)

    prefix = "fenced_" if fenced else ""
    try:
        return ParseResult(True, json.loads(text), prefix + "direct", None, raw, False)
    except (json.JSONDecodeError, ValueError) as exc:
        last = f"{type(exc).__name__}: {exc}"

    if allow_truncated:
        closed = _close_unterminated(text, first)
        no_comma = _TRAILING_COMMA.sub(r"\1", closed) if closed else None
        for tag, cand in (("closed_truncated", closed),
                          ("closed_truncated_no_trailing_comma", no_comma)):
            if not cand:
                continue
            try:
                return ParseResult(True, json.loads(cand), prefix + tag, None,
                                   raw, True)
            except (json.JSONDecodeError, ValueError) as exc:
                last = f"{type(exc).__name__}: {exc}"

    return ParseResult(False, None, "none", last, raw, allow_truncated)
