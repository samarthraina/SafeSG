"""Symbolic rule engine: pattern matching, defeaters, minimal-motif extraction.

Small and deliberately transparent. A production reasoner (Datalog, ProbLog)
could replace it behind the same interface, but for a rule set of this size an
explicit matcher is easier to audit — and auditability is the point of the
whole neuro-symbolic framing.

Minimality is *computed*, not asserted by a model: `minimal_motif` removes
supporting elements one at a time and keeps only those whose removal breaks
entailment. That is what makes the necessity and sufficiency tests in the
experimental design well-defined rather than rhetorical.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..graph.schema import GraphSnapshot
from .base import Defeater, KGAssertion, KnowledgeBase, PolicyRule, RuleMatch

Triple = Tuple[str, str, str]


def _is_var(term: str) -> bool:
    return isinstance(term, str) and term.startswith("?")


def graph_triples(snapshot: GraphSnapshot) -> List[Tuple[Triple, str]]:
    """Edges as (subject, predicate, object) with the edge uid alongside.

    Canonical forms are preferred so rules match KG vocabulary rather than the
    critic's surface phrasing.
    """
    out: List[Tuple[Triple, str]] = []
    by_uid = {n.uid: n for n in snapshot.nodes}
    for e in snapshot.edges:
        s = by_uid.get(e.source)
        o = by_uid.get(e.target)
        if not s or not o:
            continue
        subj = s.canonical or s.label
        obj = o.canonical or o.label
        pred = e.canonical or e.predicate
        out.append(((subj, pred, obj), e.uid))
    return out


def node_triples(snapshot: GraphSnapshot) -> List[Tuple[Triple, str]]:
    """Nodes as (canonical, "is_present", "image") so rules can require presence."""
    return [
        ((n.canonical or n.label, "is_present", "image"), n.uid)
        for n in snapshot.nodes
    ]


class RuleEngine:
    """Matches defeasible rules against graph + KG facts."""

    def __init__(self, kb: KnowledgeBase, rules: Sequence[PolicyRule],
                 require_validated_kg: bool = True):
        self.kb = kb
        self.rules = list(rules)
        self.require_validated_kg = require_validated_kg

    # ---- fact base ----

    def _facts(self, snapshot: GraphSnapshot) -> List[Tuple[Triple, str, str]]:
        """(triple, source_uid, layer). Layers stay distinguishable throughout."""
        facts: List[Tuple[Triple, str, str]] = []
        for t, uid in graph_triples(snapshot):
            facts.append((t, uid, "edge"))
        for t, uid in node_triples(snapshot):
            facts.append((t, uid, "node"))
        assertions = (self.kb.validated_assertions() if self.require_validated_kg
                      else self.kb.assertions())
        for a in assertions:
            facts.append(((a.subject, a.predicate, a.object), a.id, "kg"))
        return facts

    # ---- matching ----

    def _match_body(
        self,
        body: Sequence[Triple],
        facts: Sequence[Tuple[Triple, str, str]],
        subst: Optional[Dict[str, str]] = None,
        used: Optional[List[Tuple[str, str]]] = None,
    ) -> List[Tuple[Dict[str, str], List[Tuple[str, str]]]]:
        """Backtracking match. Returns every (substitution, used-facts) pair."""
        subst = dict(subst or {})
        used = list(used or [])
        if not body:
            return [(subst, used)]

        pattern, rest = body[0], body[1:]
        results: List[Tuple[Dict[str, str], List[Tuple[str, str]]]] = []
        for triple, uid, layer in facts:
            local = dict(subst)
            ok = True
            for pat, val in zip(pattern, triple):
                if _is_var(pat):
                    if pat in local and local[pat] != val:
                        ok = False
                        break
                    local[pat] = val
                elif pat != val:
                    ok = False
                    break
            if ok:
                results.extend(
                    self._match_body(rest, facts, local, used + [(uid, layer)])
                )
        return results

    def _defeated(
        self,
        rule: PolicyRule,
        subst: Dict[str, str],
        facts: Sequence[Tuple[Triple, str, str]],
    ) -> Tuple[Optional[str], List[Dict[str, Any]]]:
        """Check every defeater. Returns (defeated_by, audit-of-all-checks).

        The full audit is returned even when nothing defeats, because the trace
        must be able to show which defeaters were considered — "we checked for
        quotation and did not find it" is part of the explanation.
        """
        checked: List[Dict[str, Any]] = []
        defeated_by = None
        for d in rule.defeaters:
            hit = None
            for triple, uid, layer in facts:
                if triple[1] != d.predicate:
                    continue
                # A defeater applies if it attaches to any bound entity.
                if triple[0] in subst.values() or triple[2] in subst.values():
                    hit = uid
                    break
            checked.append({
                "defeater": d.name, "predicate": d.predicate,
                "applies": hit is not None, "evidence": hit,
                "description": d.description,
            })
            if hit is not None and defeated_by is None:
                defeated_by = d.name
        return defeated_by, checked

    def evaluate(self, snapshot: GraphSnapshot) -> List[RuleMatch]:
        """All rule matches, fired and defeated alike."""
        facts = self._facts(snapshot)
        conf_by_uid: Dict[str, float] = {}
        for el in snapshot.elements():
            if el.provenance:
                conf_by_uid[el.uid] = el.provenance.confidence

        matches: List[RuleMatch] = []
        seen: Set[str] = set()
        for rule in self.rules:
            for subst, used in self._match_body(rule.body, facts):
                edge_uids = [u for u, layer in used if layer == "edge"]
                node_uids = [u for u, layer in used if layer == "node"]
                kg_ids = [u for u, layer in used if layer == "kg"]
                confs = [conf_by_uid[u] for u in edge_uids + node_uids if u in conf_by_uid]
                # Weakest link: a violation is only as trustworthy as its least
                # confident supporting element.
                weakest = min(confs) if confs else 0.0
                defeated_by, checked = self._defeated(rule, subst, facts)
                m = RuleMatch(
                    rule=rule, substitution=subst,
                    supporting_edge_uids=sorted(set(edge_uids)),
                    supporting_node_uids=sorted(set(node_uids)),
                    supporting_kg_ids=sorted(set(kg_ids)),
                    weakest_confidence=round(weakest, 4),
                    defeaters_checked=checked, defeated_by=defeated_by,
                )
                if m.signature in seen:
                    continue
                seen.add(m.signature)
                matches.append(m)
        return matches

    def entails(self, snapshot: GraphSnapshot, rule: PolicyRule,
                subst: Dict[str, str]) -> bool:
        """Whether a specific grounded rule still fires. Used for ablation."""
        facts = self._facts(snapshot)
        for cand, _used in self._match_body(rule.body, facts):
            if all(cand.get(k) == v for k, v in subst.items()):
                defeated_by, _ = self._defeated(rule, cand, facts)
                if defeated_by is None:
                    return True
        return False

    # ---- minimality ----

    def minimal_motif(self, snapshot: GraphSnapshot, match: RuleMatch) -> Dict[str, List[str]]:
        """Smallest supporting subset that still entails the rule.

        Greedy ablation with re-entailment: drop an element, re-check; if the
        rule still fires the element was not necessary. This is computed, not
        asserted by the critic — which is what makes the necessity test in
        `experimental_design.md` §6 meaningful.
        """
        keep_edges = list(match.supporting_edge_uids)
        keep_nodes = list(match.supporting_node_uids)

        for uid in list(keep_edges):
            trial = _without(snapshot, edge_uids=[uid])
            if self.entails(trial, match.rule, match.substitution):
                keep_edges.remove(uid)          # still fires: not necessary
        for uid in list(keep_nodes):
            if any(e.source == uid or e.target == uid
                   for e in snapshot.edges if e.uid in keep_edges):
                continue                        # endpoint of a kept edge
            trial = _without(snapshot, node_uids=[uid])
            if self.entails(trial, match.rule, match.substitution):
                keep_nodes.remove(uid)
        return {
            "node_uids": sorted(set(keep_nodes)),
            "edge_uids": sorted(set(keep_edges)),
            "kg_ids": sorted(set(match.supporting_kg_ids)),
        }


def _without(snapshot: GraphSnapshot, node_uids: Sequence[str] = (),
             edge_uids: Sequence[str] = ()) -> GraphSnapshot:
    """Snapshot with elements removed. Edges to removed nodes go too."""
    drop_n, drop_e = set(node_uids), set(edge_uids)
    nodes = [n for n in snapshot.nodes if n.uid not in drop_n]
    keep = {n.uid for n in nodes}
    edges = [
        e for e in snapshot.edges
        if e.uid not in drop_e and e.source in keep and e.target in keep
    ]
    return GraphSnapshot(
        trajectory_uid=snapshot.trajectory_uid, scale_index=snapshot.scale_index,
        nodes=nodes, edges=edges, rendered_text=snapshot.rendered_text,
        kg_facts=list(snapshot.kg_facts),
        rule_conclusions=list(snapshot.rule_conclusions),
        extraction_status=snapshot.extraction_status,
        model_id=snapshot.model_id, is_synthetic=snapshot.is_synthetic,
    )


def ablate(snapshot: GraphSnapshot, node_uids: Sequence[str] = (),
           edge_uids: Sequence[str] = ()) -> GraphSnapshot:
    """Public alias for counterfactual necessity testing."""
    return _without(snapshot, node_uids, edge_uids)


def isolate(snapshot: GraphSnapshot, node_uids: Sequence[str],
            edge_uids: Sequence[str]) -> GraphSnapshot:
    """Snapshot containing ONLY the named elements. For sufficiency testing."""
    keep_n, keep_e = set(node_uids), set(edge_uids)
    nodes = [n for n in snapshot.nodes if n.uid in keep_n]
    ids = {n.uid for n in nodes}
    edges = [
        e for e in snapshot.edges
        if e.uid in keep_e and e.source in ids and e.target in ids
    ]
    return GraphSnapshot(
        trajectory_uid=snapshot.trajectory_uid, scale_index=snapshot.scale_index,
        nodes=nodes, edges=edges, rendered_text=snapshot.rendered_text,
        kg_facts=list(snapshot.kg_facts), rule_conclusions=[],
        extraction_status=snapshot.extraction_status,
        model_id=snapshot.model_id, is_synthetic=snapshot.is_synthetic,
    )
