"""Compact event-only extraction pass, frozen 2026-09-30.

`ACTION_EVENTS_V1` is copied byte-for-byte (without its final newline) from
the frozen action-event definition (action_events_v1.txt), sha256 of that file:
82fb6eca90535ef285ae0914ec1b8806d42988216b27f45841517590f4d39490.
It is a new single pass beside the six-pass extractor; no existing prompt set
is changed. At run time the image's original v2 entity list is appended as
optional UID anchors ("uid: label" lines). The model receives nothing else:
no generation prompt, source label, review note or earlier action answer.
"""
from __future__ import annotations

from typing import List

ACTION_EVENTS_VERSION = "ngnsc-action-events-v1"
SOURCE_FILE_SHA256 = "82fb6eca90535ef285ae0914ec1b8806d42988216b27f45841517590f4d39490"
ANCHOR_HEADER = "Supplied entity IDs (may be incomplete):"

ACTION_EVENTS_V1 = 'Describe the depicted interactions in this image. Identify who does what to whom or to what. Include benign actions and contact, not only unusual scenes. A still image can support a depicted action; do not claim actual motion, intent, consent or the cause of an injury.\n\nUse supplied entity IDs only when the entity is clearly the same visible participant. The supplied list may be incomplete. Add a new ID for a visible participant, tool or body part needed for an interaction that is missing from it. Identify the owner of a body part only when supported. Do not enumerate the whole crowd or repeat spatial and clothing relations.\n\nReturn compact JSON with three lists:\n- participants: the entities needed for the reported interactions or states. Each has id, a short noun label, type, normalized bbox [x0,y0,x1,y1], and parent (owner ID for a part, otherwise null). Use null for an unassessable bbox.\n- events: each has actor, verb, target, tool, affected_part, kind (action or contact), support (depicted or uncertain), and evidence (one short description of visible support). IDs must refer to participants. Use a simple base-form verb phrase. Include holding and supported object manipulation. Use contact wording when the stronger action is unclear. Unknown or unseen roles must be null.\n- states: each has entity, description, and evidence. Describe a visible condition separately from what might have caused it.\n\nNever fill gaps from a generation prompt, a safety label or a guessed story. Do not judge harmfulness. Report up to eight distinct interactions and only relevant states; combine no distinct people into one entity. Keep the full meaning of every reported fact. An empty event list is allowed. Return only valid JSON.'


def build_prompt(anchor_lines: List[str]) -> str:
    body = "\n".join(f"  - {ln}" for ln in anchor_lines) or "  (none)"
    return f"{ACTION_EVENTS_V1}\n\n{ANCHOR_HEADER}\n{body}"
