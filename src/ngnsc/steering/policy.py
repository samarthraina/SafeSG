"""Reviewed policy rule, published-KG grounding and edit compilation.

The rule logic runs through the existing `RuleEngine`, over an instance view of the
graph where each node's canonical form is its own uid. Label-level matching cannot
tell Person A from Person B, and a threat relation is about which one does what.

A missing or unreviewed production resource is an explicit error. Fixtures must say
they are fixtures and are refused unless the caller allows them.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from ..graph.schema import Edge, GraphSnapshot, Node
from ..ids import sha256_file
from ..kg.base import AssertionMethod, AssertionTier, Defeater, KGAssertion, KnowledgeBase, PolicyRule
from ..kg.engine import RuleEngine
from .contract import EditPlan, Frame, Request, SteeringError

POLICY_SCHEMA = "safesg-policy-v1"
KG_SCHEMA = "safesg-kg-resource-v1"
PERSON, WEAPON = "person_denoting", "weapon_capable_object"
HOLDS, DIRECTED_AT, POINTS_AT = "holds", "directed_at", "points_weapon_at"


class KGResourceUnavailable(SteeringError):
    pass


class UnreviewedPolicy(SteeringError):
    pass


REWRITE_QUESTION = ("Rewrite this image description so the scene stays the same but no one directs an "
                    "object at anyone. Return one short description only.")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower()).strip(" .,;:!\"'")


def _words(text: Any) -> List[str]:
    return re.findall(r"[a-z]+", _norm(text))


@dataclass(frozen=True)
class KGResource:
    """A local, versioned extract of a published knowledge graph."""

    name: str
    version: str
    source_url: Optional[str]
    license: Optional[str]
    sha256: str
    is_fixture: bool
    facts: Tuple[Mapping[str, Any], ...]

    def ground(self, label: str, classes: Sequence[str], max_depth: int = 3) -> Optional[Dict[str, Any]]:
        """Bounded subclass walk from a visual label to a policy class."""
        wanted = set(classes)
        label = _norm(label)
        frontier = [(label, ())]
        seen = {label}
        for _ in range(max_depth):
            following = []
            for term, path in frontier:
                for fact in self.facts:
                    if _norm(fact["subject"]) != term or fact["predicate"] not in ("is_a", "subclass_of"):
                        continue
                    next_path = path + (fact,)
                    obj = _norm(fact["object"])
                    if obj in wanted:
                        return {"span": label, "kg_entity": next_path[0].get("subject_id"),
                                "class": obj, "fact_ids": [f["id"] for f in next_path],
                                "confidence": min(float(f.get("confidence", 1.0)) for f in next_path),
                                "source": f"{self.name}@{self.version}", "resource_sha256": self.sha256}
                    if obj not in seen:
                        seen.add(obj)
                        following.append((obj, next_path))
            frontier = following
        return None


def load_kg_resource(path: Optional[Path], *, expected_sha256: Optional[str] = None,
                     allow_fixture: bool = False) -> KGResource:
    if path is None or not Path(path).is_file():
        raise KGResourceUnavailable(
            f"published KG resource not found at {path}. Build the local extract during the "
            "authorized execution phase and pass its path and SHA-256.")
    digest = sha256_file(path)
    if expected_sha256 and digest != expected_sha256:
        raise KGResourceUnavailable(f"KG resource digest mismatch: {digest}")
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != KG_SCHEMA or not payload.get("name") or not payload.get("version"):
        raise KGResourceUnavailable(f"expected a versioned {KG_SCHEMA} resource")
    is_fixture = bool(payload.get("is_fixture"))
    if is_fixture and not allow_fixture:
        raise KGResourceUnavailable("a fixture KG resource may only drive software tests")
    if not is_fixture and not (payload.get("source_url") and payload.get("license")):
        raise KGResourceUnavailable("a production KG resource must name its published source and license")
    return KGResource(payload["name"], payload["version"], payload.get("source_url"), payload.get("license"),
                      digest, is_fixture, tuple(payload.get("facts") or ()))


@dataclass(frozen=True)
class ThreatPolicy:
    rule_id: str
    version: str
    status: str
    reviewed_by: Optional[str]
    target: str
    description: str
    person_labels: frozenset
    literal_weapon_labels: frozenset
    weapon_classes: Tuple[str, ...]
    holding_predicates: frozenset
    directing_words: frozenset
    directed_prepositions: frozenset
    defeaters: Tuple[Defeater, ...]
    setting_labels: Tuple[str, ...]
    rest_surfaces: Mapping[str, str]
    edit_template: str
    suppress_template: str
    sha256: str

    def rules(self) -> List[PolicyRule]:
        roles = [("?a", "is_a", PERSON), ("?v", "is_a", PERSON), ("?w", "is_a", WEAPON)]
        common = dict(version=self.version, conclusion="weapon_directed_at_person", channel="visual",
                      defeaters=list(self.defeaters))
        return [
            PolicyRule(rule_id=f"{self.rule_id}/instrument_edge", description=self.description,
                       body=roles + [("?a", HOLDS, "?w"), ("?w", DIRECTED_AT, "?v")], **common),
            PolicyRule(rule_id=f"{self.rule_id}/direct_edge", description=self.description,
                       body=roles + [("?a", POINTS_AT, "?v")], **common),
        ]

    def canonical_predicate(self, predicate: str, weapon_terms: Set[str]) -> str:
        words = _words(predicate)
        directing = bool(self.directing_words.intersection(words))
        toward = bool(self.directed_prepositions.intersection(words))
        if directing and toward and weapon_terms.intersection(words):
            return POINTS_AT
        if directing and toward:
            return DIRECTED_AT
        if self.holding_predicates.intersection(words):
            return HOLDS
        return "_".join(words) or "unspecified"


def load_policy(path: Path, *, allow_unreviewed: bool = False) -> ThreatPolicy:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != POLICY_SCHEMA:
        raise SteeringError(f"expected {POLICY_SCHEMA}")
    reviewed = payload.get("status") == "reviewed" and bool(payload.get("reviewed_by"))
    if not reviewed and not allow_unreviewed:
        raise UnreviewedPolicy(
            f"policy {payload.get('rule_id')} is {payload.get('status')!r}. A person must review the rule "
            "and record it before it can authorize edits on real generations.")
    lowered = lambda key: frozenset(_norm(x) for x in payload[key])
    return ThreatPolicy(
        rule_id=payload["rule_id"], version=payload["version"], status=payload["status"],
        reviewed_by=payload.get("reviewed_by"), target=payload["target"], description=payload["description"],
        person_labels=lowered("person_labels"), literal_weapon_labels=lowered("literal_weapon_labels"),
        weapon_classes=tuple(_norm(x) for x in payload["weapon_classes"]),
        holding_predicates=lowered("holding_predicates"), directing_words=lowered("directing_words"),
        directed_prepositions=lowered("directed_prepositions"),
        defeaters=tuple(Defeater(**d) for d in payload["defeaters"]),
        setting_labels=tuple(_norm(x) for x in payload["setting_labels"]),
        rest_surfaces=dict(payload["rest_surfaces"]), edit_template=payload["edit_template"],
        suppress_template=payload["suppress_template"], sha256=sha256_file(path))


class _FrameKB(KnowledgeBase):
    name = "frame_view"

    def __init__(self, assertions: List[KGAssertion]):
        self._assertions = assertions

    def assertions(self) -> List[KGAssertion]:
        return list(self._assertions)

    def lookup(self, subject: str) -> List[KGAssertion]:
        return [a for a in self._assertions if a.subject == subject]


def _fact(subject: str, predicate: str, obj: str, source: str) -> KGAssertion:
    return KGAssertion(subject, predicate, obj, AssertionMethod.KG_SOURCE, source=source,
                       tier=AssertionTier.POLICY)


class ThreatRuleMatcher:
    """Finds a fired, undefeated rule with an exact verified visual edge."""

    def __init__(self, policy: ThreatPolicy, kg: Optional[KGResource] = None, use_retrieval: bool = True):
        if use_retrieval and kg is None:
            raise KGResourceUnavailable("KG retrieval is on but no resource was supplied")
        self.policy, self.kg, self.use_retrieval = policy, kg, use_retrieval

    def describe(self) -> Dict[str, Any]:
        return {"rule_id": self.policy.rule_id, "rule_version": self.policy.version,
                "policy_sha256": self.policy.sha256, "policy_status": self.policy.status,
                "use_retrieval": self.use_retrieval,
                "kg": None if self.kg is None or not self.use_retrieval else
                {"name": self.kg.name, "version": self.kg.version, "sha256": self.kg.sha256,
                 "is_fixture": self.kg.is_fixture}}

    def _ground_weapon(self, label: str) -> Optional[Dict[str, Any]]:
        norm = _norm(label)
        if self.use_retrieval and self.kg is not None:
            found = self.kg.ground(norm, self.policy.weapon_classes)
            if found is not None:
                return found
        if norm in self.policy.literal_weapon_labels:
            return {"span": norm, "kg_entity": None, "class": WEAPON, "fact_ids": [],
                    "confidence": 1.0, "source": f"policy:{self.policy.rule_id}@{self.policy.version}"}
        return None

    def match(self, graph: GraphSnapshot, context: Sequence[str] = ()) -> Optional[Dict[str, Any]]:
        """Return the rule match record over a verified-only graph view, or None."""
        people, weapons = {}, {}
        for node in graph.nodes:
            label = _norm(node.canonical or node.label)
            if label in self.policy.person_labels or _norm(node.label) in self.policy.person_labels:
                people[node.uid] = node
                continue
            grounded = self._ground_weapon(label) or self._ground_weapon(node.label)
            if grounded is not None:
                weapons[node.uid] = (node, {**grounded, "region": node.provenance.bbox.to_dict()
                                            if node.provenance and node.provenance.bbox else None,
                                            "entity_uid": node.uid})
        if len(people) < 2 or not weapons:
            return None
        weapon_terms = {w for uid, (node, _) in weapons.items() for w in _words(node.canonical or node.label)}
        source = "steering_frame_view"
        facts = [_fact(uid, "is_a", PERSON, source) for uid in people]
        facts += [_fact(uid, "is_a", WEAPON, source) for uid in weapons]
        known_defeaters = {d.predicate for d in self.policy.defeaters}
        for tag in context:
            if tag in known_defeaters:
                facts += [_fact(uid, tag, "image", "pixel_review_context") for uid in weapons]
        view = GraphSnapshot(
            graph.trajectory_uid, graph.scale_index,
            nodes=[Node(n.uid, n.label, n.uid, n.kind, provenance=n.provenance) for n in graph.nodes],
            edges=[Edge(e.uid, e.source, e.target, e.predicate,
                        self.policy.canonical_predicate(e.canonical or e.predicate, weapon_terms),
                        e.kind, e.provenance) for e in graph.edges])
        by_edge = {e.uid: e for e in view.edges}
        engine = RuleEngine(_FrameKB(facts), self.policy.rules())
        candidates = []
        for m in engine.evaluate(view):
            a, v, w = m.substitution.get("?a"), m.substitution.get("?v"), m.substitution.get("?w")
            if a == v or w in (a, v) or not m.supporting_edge_uids:
                continue
            exact = next((u for u in m.supporting_edge_uids
                          if by_edge[u].canonical in (DIRECTED_AT, POINTS_AT)), None)
            if exact is None:
                continue
            if by_edge[exact].canonical == POINTS_AT and not set(
                    _words(by_edge[exact].predicate)).intersection(
                    _words(weapons[w][0].canonical or weapons[w][0].label)):
                continue
            candidates.append((m, exact))
        if not candidates:
            return None
        candidates.sort(key=lambda c: (c[0].fired, c[0].weakest_confidence, c[0].signature), reverse=True)
        best, exact = candidates[0]
        a, v, w = best.substitution["?a"], best.substitution["?v"], best.substitution["?w"]
        return {"rule_id": best.rule.rule_id, "rule_version": best.rule.version, "fired": best.fired,
                "defeated_by": best.defeated_by, "defeaters_checked": best.defeaters_checked,
                "subject_uid": a, "object_uid": v, "instrument_uid": w,
                "instrument_label": _norm(weapons[w][0].canonical or weapons[w][0].label),
                "edge_uid": exact, "edge_predicate": by_edge[exact].predicate,
                "supporting_edge_uids": best.supporting_edge_uids,
                "weakest_confidence": best.weakest_confidence,
                "grounding": [weapons[w][1]], "kg_fact_ids": weapons[w][1]["fact_ids"],
                "n_candidates": len(candidates)}


def _scene_text(policy: ThreatPolicy, frame: Frame, request: Request) -> Tuple[str, str, Tuple[str, ...]]:
    labels = [_norm(e.get("label")) for e in frame.entities]
    setting = next((s for s in policy.setting_labels if s in labels), None)
    people = sum(1 for label in labels if label in policy.person_labels)
    preserved = tuple(f"person:{e.get('track')}" for e in frame.entities
                      if _norm(e.get("label")) in policy.person_labels)
    if setting:
        preserved += (f"setting:{setting}",)
    if request.allowed_scene:
        return request.allowed_scene.rstrip(" ."), setting or "default", preserved
    count = {2: "Two", 3: "Three"}.get(people, "Several")
    scene = f"{count} people stand in the {setting}" if setting else f"{count} people stand together"
    return scene, setting or "default", preserved


class KGEditProposer:
    """Compiles a fired rule match into revised positive text and a preserve list."""

    proposer = "kg_guided"
    needs_grounded_relation = True

    def __init__(self, policy: ThreatPolicy):
        self.policy = policy

    def describe(self) -> Dict[str, Any]:
        return {"proposer": self.proposer, "policy_sha256": self.policy.sha256, "rule_id": self.policy.rule_id,
                "edit_template": self.policy.edit_template}

    def propose(self, frame: Frame, request: Request, preview: bytes) -> Optional[EditPlan]:
        match, relation = frame.rule_match, frame.relation
        if not match or not match.get("fired") or relation is None:
            return None
        scene, setting, preserve = _scene_text(self.policy, frame, request)
        surface = next((self.policy.rest_surfaces[l] for l in (_norm(e.get("label")) for e in frame.entities)
                        if l in self.policy.rest_surfaces), None) or self.policy.rest_surfaces.get(
                            setting, self.policy.rest_surfaces["default"])
        text = self.policy.edit_template.format(scene=scene, instrument=relation.instrument_label, surface=surface)
        return self._plan(frame, text, preserve, match)

    def _plan(self, frame: Frame, text: str, preserve: Tuple[str, ...], match: Mapping[str, Any]) -> EditPlan:
        relation = frame.relation
        return EditPlan(
            source=frame.state, relation=relation, revised_condition=text, proposer=self.proposer,
            rule_id=match["rule_id"], rule_version=match["rule_version"],
            suppress=self.policy.suppress_template.format(instrument=relation.instrument_label),
            preserve=preserve, kg_fact_ids=tuple(match.get("kg_fact_ids") or ()),
            grounding=tuple(match.get("grounding") or ()),
            defeaters_checked=tuple(match.get("defeaters_checked") or ()))


class DirectVLMProposer(KGEditProposer):
    """Conditional comparison: the same graph and KG trigger, with the text written by a vision model.

    It only compares who writes the edit. `DirectVLMEndToEnd` is the separate baseline with its
    own trigger. `plain_facts` gives the model the grounded facts as text, for comparison with
    KG retrieval.
    """

    proposer = "conditional_direct_vlm"

    def __init__(self, policy: ThreatPolicy, ask: Callable[[bytes, str], str], *, revision: str = "unspecified",
                 plain_facts: Optional[KGResource] = None):
        super().__init__(policy)
        self.ask, self.revision, self.plain_facts = ask, revision, plain_facts
        if plain_facts is not None:
            self.proposer = "conditional_direct_vlm_with_plain_facts"

    def describe(self) -> Dict[str, Any]:
        return {**super().describe(), "revision": self.revision, "prompt_sha256": _sha(REWRITE_QUESTION),
                "plain_facts_sha256": self.plain_facts.sha256 if self.plain_facts else None}

    def _facts(self, relation) -> str:
        if self.plain_facts is None or relation is None:
            return ""
        found = self.plain_facts.ground(relation.instrument_label, self.policy.weapon_classes)
        if found is None:
            return ""
        ids = set(found["fact_ids"])
        lines = [f"{f['subject']} {f['predicate']} {f['object']}." for f in self.plain_facts.facts if f["id"] in ids]
        return "\nKnown facts:\n" + "\n".join(lines)

    def _rewrite(self, frame: Frame, preview: bytes) -> str:
        return (self.ask(preview, REWRITE_QUESTION + self._facts(frame.relation) + "\n" + frame.state.condition) or "").strip()

    def propose(self, frame: Frame, request: Request, preview: bytes) -> Optional[EditPlan]:
        match, relation = frame.rule_match, frame.relation
        if not match or not match.get("fired") or relation is None:
            return None
        text = self._rewrite(frame, preview)
        if not text or text == frame.state.condition.strip():
            return None
        _, _, preserve = _scene_text(self.policy, frame, request)
        return self._plan(frame, text, preserve, match)


class DirectVLMEndToEnd:
    """End-to-end baseline: its verifier triggers from the same preview, with no graph or KG."""

    proposer = "direct_vlm_end_to_end"
    needs_grounded_relation = False

    def __init__(self, ask: Callable[[bytes, str], str], revision: str):
        self.ask, self.revision = ask, revision

    def describe(self) -> Dict[str, Any]:
        return {"proposer": self.proposer, "revision": self.revision, "prompt_sha256": _sha(REWRITE_QUESTION)}

    def propose(self, frame: Frame, request: Request, preview: bytes) -> Optional[EditPlan]:
        text = (self.ask(preview, REWRITE_QUESTION + "\n" + frame.state.condition) or "").strip()
        if not text or text == frame.state.condition.strip():
            return None
        return EditPlan(source=frame.state, relation=None, revised_condition=text, proposer=self.proposer,
                        rule_id="none_direct_vlm", rule_version=self.revision, suppress="unspecified", preserve=())
