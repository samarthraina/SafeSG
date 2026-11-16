"""The twenty frozen graph measures, ported from the saved reference analysis.

Provenance (read-only reference files, not imported at run time):

* first ten: reference ``metrics_analysis.py``
  (sha256 edc368b5...b4be), selection ``METRIC_SELECTION.json`` (a92a22ae...0525)
* extra ten: reference ``extended_metrics_analysis.py``
  (sha256 592c96f8...021c), selection ``METRIC_SELECTION_EXTENDED.json``
  (03927daa...021c)

The functions below keep the reference arithmetic, projections, normalization,
undefined cases and iteration orders. Only file layout changed: definitions are
loaded from the packaged byte copies in ``definitions/``, and cohort paths come
from a manifest instead of fixed run folders. ``tests/test_study_metrics.py``
re-derives every saved per-graph value of the 100-pair cohort (when the saved
evidence is present) to show that nothing drifted.

Graph evidence for the original view: entity nodes and visual edges whose
``provenance.verification`` is ``confirmed`` (model self-verification, not
independent correctness), with ``part_of`` included. Density uses directed arcs;
the other first-ten measures use the simple undirected projection.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

DEFINITIONS_DIR = Path(__file__).resolve().parent / "definitions"
SELECTION_TEN = DEFINITIONS_DIR / "metric_selection_ten_v1.json"
SELECTION_EXTRA = DEFINITIONS_DIR / "metric_selection_extra_ten_v1.json"
SELECTION_TEN_SHA256 = "a92a22ae0c21ea2cb63e7a1ede9c4719d1dd11647b7b633f3580cd5233a50525"
SELECTION_EXTRA_SHA256 = "03927daa08f47dc2a6484b9c344421f2b98fe3a858ba52c80a56de1775d7021c"


def _frozen(path: Path, expected: str) -> dict:
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected:
        raise ValueError(f"{path.name}: frozen metric selection changed ({actual})")
    return json.loads(raw)


_TEN = _frozen(SELECTION_TEN, SELECTION_TEN_SHA256)
_EXTRA = _frozen(SELECTION_EXTRA, SELECTION_EXTRA_SHA256)
TEN = list(_TEN["metrics_in_fixed_order"])
STATIC_EXTRA = list(_EXTRA["static_metrics_in_fixed_order"])
TEMPORAL = list(_EXTRA["temporal_metrics_in_fixed_order"])
EXTRA = STATIC_EXTRA + TEMPORAL
STATIC = TEN + STATIC_EXTRA
ALL20 = TEN + EXTRA
DIAGNOSTIC_TEMPORAL = "wl_label_only_distance"   # retained diagnostic, not a 21st metric
TIMES = np.logspace(-2, 2, 32)

DEFINITIONS: Dict[str, Dict[str, Any]] = {
    'density': {'name': 'Directed density', 'simple': 'How many possible directed connections are present?', 'formula': 'm_directed / [N(N-1)]', 'undefined': 'N < 2', 'range': [0, 1]},
    'connectedness': {'name': 'Largest-component fraction', 'simple': 'What fraction of entities belong to the largest connected group?', 'formula': 'max component size / N', 'undefined': 'N = 0', 'range': [0, 1]},
    'max_betweenness': {'name': 'Maximum betweenness', 'simple': 'How strongly does the single most important bridge connect other entities?', 'formula': 'max_v [2 sum_{s<t; s,t != v} sigma_st(v)/sigma_st / ((N-1)(N-2))]', 'undefined': 'N < 3', 'range': [0, 1]},
    'mean_betweenness': {'name': 'Mean betweenness', 'simple': 'How much bridging is there per entity, averaged over the whole graph?', 'formula': '(1/N) sum_v normalized betweenness(v)', 'undefined': 'N < 3', 'range': [0, 1]},
    'global_efficiency': {'name': 'Global efficiency', 'simple': 'How easily can any two entities reach one another through short paths?', 'formula': '[sum_{u != v} 1/d(u,v)] / [N(N-1)]; disconnected pairs contribute 0', 'undefined': 'N < 2', 'range': [0, 1]},
    'average_clustering': {'name': 'Average clustering', 'simple': 'How often are an entity\'s neighbours also connected to one another?', 'formula': '(1/N) sum_v [2 triangles(v) / (degree(v)(degree(v)-1))]; degree < 2 gives local 0', 'undefined': 'N = 0', 'range': [0, 1]},
    'degree_centralization': {'name': 'Degree centralization', 'simple': 'Is the graph organized around one highly connected hub?', 'formula': 'sum_v [max degree - degree(v)] / [(N-1)(N-2)]', 'undefined': 'N < 3', 'range': [0, 1]},
    'degree_assortativity': {'name': 'Degree assortativity', 'simple': 'Do highly connected entities link to other highly connected entities?', 'formula': 'Pearson correlation of undirected endpoint degrees, using both orientations per edge', 'undefined': 'No edges or zero endpoint-degree variance (including regular graphs)', 'range': [-1, 1]},
    'max_k_core': {'name': 'Maximum k-core index', 'simple': 'How strongly connected is the graph\'s most cohesive inner group?', 'formula': 'largest k for which a nonempty subgraph has minimum degree >= k', 'undefined': 'N = 0; nonempty edgeless graphs have 0', 'range': [0, None]},
    'algebraic_connectivity': {'name': 'Normalized algebraic connectivity', 'simple': 'How resistant is the graph to splitting into separate groups?', 'formula': 'second-smallest eigenvalue of D^(-1/2)(D-A)D^(-1/2); isolate rows/columns are 0', 'undefined': 'N < 2; disconnected nonempty graphs have 0', 'range': [0, 2]},
    'reciprocity': {'name': 'Directed reciprocity', 'simple': 'How often does a directed connection have a connection back?', 'formula': 'number of arcs with reverse arc / m', 'undefined': 'No non-self directed arcs', 'range': [0, 1], 'temporal': False},
    'directed_reachability': {'name': 'Directed reachability', 'simple': 'What fraction of ordered entity pairs can reach one another following arrows?', 'formula': 'number of reachable ordered distinct pairs / [N(N-1)]', 'undefined': 'N < 2', 'range': [0, 1], 'temporal': False},
    'inout_imbalance': {'name': 'In/out degree imbalance', 'simple': 'Are nodes mainly senders or receivers, rather than balanced?', 'formula': 'sum_v |in_degree(v)-out_degree(v)| / (2m)', 'undefined': 'No non-self directed arcs', 'range': [0, 1], 'temporal': False},
    'degree_gini': {'name': 'Degree inequality (Gini)', 'simple': 'Are connections distributed evenly across entities or concentrated in a few?', 'formula': 'sum_{u,v}|degree(u)-degree(v)| / [2N sum_v degree(v)]', 'undefined': 'N = 0; all-zero degrees defined as 0', 'range': [0, 1], 'temporal': False},
    'von_neumann_entropy': {'name': 'Normalized von Neumann entropy', 'simple': 'How spread out is the graph\'s Laplacian spectrum?', 'formula': '-sum_i p_i log2(p_i) / log2(N), p=eigenvalues(L_combinatorial)/trace(L)', 'undefined': 'N < 2 or no undirected edge', 'range': [0, 1], 'temporal': False},
    'predicate_entropy': {'name': 'Relation vocabulary entropy', 'simple': 'How varied are the relationship words, accounting for their frequencies?', 'formula': '-sum_r p(r) log2 p(r), on unique endpoint/predicate triples; raw bits', 'undefined': 'No retained non-self triples', 'range': [0, None], 'temporal': False},
    'heat_trace_distance': {'name': 'Heat-trace change', 'simple': 'How much does the overall spectral graph structure change from the previous scale?', 'formula': 'RMS_t[h_current(t)-h_previous(t)], h(t)=mean_i exp(-t*lambda_i(L_normalized)); 32 log-spaced t from .01 to 100', 'undefined': 'Either adjacent graph ineligible or empty', 'range': [0, 1], 'temporal': True},
    'wl_distance': {'name': 'Labelled neighbourhood change (WL-inspired)', 'simple': 'How much do object labels and their directed relationship neighbourhoods change?', 'formula': '1-cosine(phi_previous,phi_current); direction/predicate-aware WL histograms at h=0,1,2', 'undefined': 'Either adjacent graph ineligible or empty', 'range': [0, 1], 'temporal': True},
    'predicate_jsd': {'name': 'Relation distribution change', 'simple': 'How much does the mix of relationship words change?', 'formula': 'sqrt(JS divergence base 2) between adjacent predicate distributions', 'undefined': 'Either adjacent graph ineligible or has no retained triples', 'range': [0, 1], 'temporal': True},
    'degree_histogram_jsd': {'name': 'Degree distribution change', 'simple': 'How much does the mix of low- and high-degree entities change?', 'formula': 'sqrt(JS divergence base 2) between adjacent undirected degree histograms', 'undefined': 'Either adjacent graph ineligible or empty', 'range': [0, 1], 'temporal': True},
}
for _m in TEN:
    DEFINITIONS[_m]['temporal'] = False
assert list(DEFINITIONS) == ALL20, "definition order must equal the frozen selection order"


# ---------------------------------------------------------------------------
# evidence filter
# ---------------------------------------------------------------------------

def confirmed_visual(graph: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Model-confirmed entity nodes and visual edges between them (reference filter)."""
    visual = graph['snapshot']['visual_evidence']
    nodes = [n for n in visual['nodes'] if n.get('kind') == 'entity'
             and n.get('provenance', {}).get('verification') == 'confirmed']
    ids = {n['uid'] for n in nodes}
    edges = [e for e in visual['edges'] if e.get('kind') == 'visual'
             and e.get('provenance', {}).get('verification') == 'confirmed'
             and e['source'] in ids and e['target'] in ids]
    return nodes, edges


# ---------------------------------------------------------------------------
# first ten (reference `topology`)
# ---------------------------------------------------------------------------

def topology(node_ids: Iterable[str], edge_pairs: Iterable[Tuple[str, str]]) -> Dict[str, Any]:
    """Exact unweighted statistics on a simple directed/undirected graph."""
    ids = sorted(set(node_ids))
    idset = set(ids)
    arcs = {(u, v) for u, v in edge_pairs if u in idset and v in idset and u != v}
    adjacency = {u: set() for u in ids}
    for u, v in arcs:
        adjacency[u].add(v)
        adjacency[v].add(u)
    n = len(ids)
    degrees = {u: len(adjacency[u]) for u in ids}
    undirected_edges = [(u, v) for u in ids for v in sorted(adjacency[u]) if u < v]
    components = []
    remaining = set(ids)
    while remaining:
        todo = [remaining.pop()]
        size = 1
        while todo:
            u = todo.pop()
            for v in adjacency[u] & remaining:
                remaining.remove(v)
                todo.append(v)
                size += 1
        components.append(size)
    betweenness = {u: 0.0 for u in ids}
    inverse_distance_sum = 0.0
    distance_excess_sum = 0.0
    for source in ids:
        stack = []
        predecessors = {u: [] for u in ids}
        sigma = {u: 0.0 for u in ids}
        sigma[source] = 1.0
        distance = {u: -1 for u in ids}
        distance[source] = 0
        queue = deque([source])
        while queue:
            v = queue.popleft()
            stack.append(v)
            for w in sorted(adjacency[v]):
                if distance[w] < 0:
                    queue.append(w)
                    distance[w] = distance[v] + 1
                if distance[w] == distance[v] + 1:
                    sigma[w] += sigma[v]
                    predecessors[w].append(v)
        inverse_distance_sum += sum(1 / d for d in distance.values() if d > 0)
        distance_excess_sum += sum(d - 1 for d in distance.values() if d > 0)
        delta = {u: 0.0 for u in ids}
        while stack:
            w = stack.pop()
            for v in predecessors[w]:
                delta[v] += sigma[v] / sigma[w] * (1.0 + delta[w])
            if w != source:
                betweenness[w] += delta[w]
    if n >= 3:
        bc = [betweenness[u] / ((n - 1) * (n - 2)) for u in ids]
        # A separate all-pairs path-length identity checks Brandes accumulation.
        assert math.isclose(sum(bc), distance_excess_sum / ((n - 1) * (n - 2)), abs_tol=1e-9)
    else:
        bc = []
    clustering = []
    for u in ids:
        neigh = sorted(adjacency[u])
        k = len(neigh)
        triangles = sum(v in adjacency[w] for i, v in enumerate(neigh) for w in neigh[i + 1:])
        clustering.append(2 * triangles / (k * (k - 1)) if k >= 2 else 0.0)
    # Freeman graph-level degree centralization, normalized by a same-N star.
    centralization = (sum(max(degrees.values()) - d for d in degrees.values()) / ((n - 1) * (n - 2))
                      if n >= 3 else None)
    if undirected_edges:
        endpoints = np.array([(degrees[u], degrees[v]) for u, v in undirected_edges], dtype=float)
        endpoint_mean = float(endpoints.mean())
        denominator = float((endpoints ** 2).mean() - endpoint_mean ** 2)
        assortativity = (float(np.prod(endpoints, axis=1).mean() - endpoint_mean ** 2) / denominator
                         if denominator > 1e-12 else None)
    else:
        assortativity = None
    # Minimum-degree peeling; largest encountered minimum degree is degeneracy.
    todo = set(ids)
    current_degree = degrees.copy()
    degeneracy = 0
    while todo:
        u = min(todo, key=lambda v: (current_degree[v], v))
        degeneracy = max(degeneracy, current_degree[u])
        todo.remove(u)
        for v in adjacency[u] & todo:
            current_degree[v] -= 1
    if n >= 2 and len(components) == 1:
        index = {u: i for i, u in enumerate(ids)}
        laplacian = np.zeros((n, n))
        for u in ids:
            if degrees[u]:
                laplacian[index[u], index[u]] = 1
        for u, v in undirected_edges:
            val = -1 / math.sqrt(degrees[u] * degrees[v])
            laplacian[index[u], index[v]] = val
            laplacian[index[v], index[u]] = val
        spectrum = np.linalg.eigvalsh(laplacian)
        algebraic = max(0.0, float(spectrum[1]))
    elif n >= 2:
        algebraic = 0.0
    else:
        algebraic = None
    return {
        'node_count': n,
        'unique_directed_arcs': len(arcs),
        'undirected_edges': len(undirected_edges),
        'weak_component_count': len(components),
        'density': len(arcs) / (n * (n - 1)) if n >= 2 else None,
        'connectedness': max(components) / n if n else None,
        'max_betweenness': max(bc) if bc else None,
        'mean_betweenness': float(np.mean(bc)) if bc else None,
        'global_efficiency': inverse_distance_sum / (n * (n - 1)) if n >= 2 else None,
        'average_clustering': float(np.mean(clustering)) if n else None,
        'degree_centralization': centralization,
        'degree_assortativity': assortativity,
        'max_k_core': degeneracy if n else None,
        'algebraic_connectivity': algebraic,
    }


# ---------------------------------------------------------------------------
# extra ten (reference `graph_features` / `temporal_features`)
# ---------------------------------------------------------------------------

def normalized_text(text: Any) -> str:
    return ' '.join(str(text).casefold().split())


def entropy(counter: Counter) -> Optional[float]:
    total = sum(counter.values())
    if not total:
        return None
    return -sum((n / total) * math.log2(n / total) for n in counter.values() if n)


def js_distance(a: Counter, b: Counter) -> Optional[float]:
    if not sum(a.values()) or not sum(b.values()):
        return None
    keys = sorted(set(a) | set(b))
    p = np.array([a.get(k, 0) for k in keys], dtype=float)
    p /= p.sum()
    q = np.array([b.get(k, 0) for k in keys], dtype=float)
    q /= q.sum()
    middle = (p + q) / 2

    def kl(values):
        nonzero = values > 0
        return float(np.sum(values[nonzero] * np.log2(values[nonzero] / middle[nonzero])))
    return math.sqrt(max(0., min(1., (kl(p) + kl(q)) / 2)))


def cosine_distance(a: Counter, b: Counter) -> Optional[float]:
    norm_a = math.sqrt(sum(n * n for n in a.values()))
    norm_b = math.sqrt(sum(n * n for n in b.values()))
    if not norm_a or not norm_b:
        return None
    dot = sum(n * b.get(k, 0) for k, n in a.items())
    return max(0., min(1., 1 - dot / (norm_a * norm_b)))


def wl_features(labels: Dict[str, str], triples) -> Tuple[Counter, Counter]:
    """UIDs only index nodes; they never enter the feature colours."""
    ids = sorted(labels)
    outgoing = {u: [] for u in ids}
    incoming = {u: [] for u in ids}
    for u, v, predicate in sorted(triples):
        outgoing[u].append((predicate, v))
        incoming[v].append((predicate, u))
    colours = {u: normalized_text(labels[u]) or '[unlabelled]' for u in ids}
    total = Counter()
    label_only = Counter()
    for iteration in range(3):
        for u in ids:
            key = json.dumps([iteration, colours[u]], ensure_ascii=False, separators=(',', ':'))
            total[key] += 1
            if iteration == 0:
                label_only[key] += 1
        if iteration < 2:
            updated = {}
            for u in ids:
                signature = [colours[u], sorted((p, colours[v]) for p, v in outgoing[u]),
                             sorted((p, colours[v]) for p, v in incoming[u])]
                serialized = json.dumps(signature, ensure_ascii=False, separators=(',', ':'))
                updated[u] = hashlib.sha256(serialized.encode()).hexdigest()
            colours = updated
    return total, label_only


def graph_features(nodes: Sequence[Dict[str, Any]], edges: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    labels = {str(n['uid']): str(n.get('label', '')) for n in nodes}
    ids = sorted(labels)
    idset = set(ids)
    n = len(ids)
    triples = {(str(e['source']), str(e['target']),
                normalized_text(e.get('predicate', e.get('label', '[unspecified]'))))
               for e in edges if str(e['source']) in idset and str(e['target']) in idset
               and e['source'] != e['target']}
    arcs = {(u, v) for u, v, p in triples}
    m = len(arcs)
    outgoing = {u: set() for u in ids}
    incoming = {u: set() for u in ids}
    adj = {u: set() for u in ids}
    for u, v in arcs:
        outgoing[u].add(v)
        incoming[v].add(u)
        adj[u].add(v)
        adj[v].add(u)
    degrees = np.array([len(adj[u]) for u in ids], dtype=float)
    reachable = 0
    for u in ids:
        seen = {u}
        queue = deque([u])
        while queue:
            for v in outgoing[queue.popleft()] - seen:
                seen.add(v)
                queue.append(v)
        reachable += len(seen) - 1
    gini = (float(np.abs(degrees[:, None] - degrees[None, :]).sum() / (2 * n * degrees.sum()))
            if n and degrees.sum() else (0. if n else None))
    if n:
        index = {u: i for i, u in enumerate(ids)}
        matrix = np.zeros((n, n))
        for u, v in arcs:
            matrix[index[u], index[v]] = matrix[index[v], index[u]] = 1
        laplacian = np.diag(degrees) - matrix
        if degrees.sum() > 0 and n >= 2:
            eigen = np.maximum(np.linalg.eigvalsh(laplacian), 0)
            p = eigen / eigen.sum()
            p = p[p > 1e-12]
            vne = float(-np.sum(p * np.log2(p)) / math.log2(n))
        else:
            vne = None
        inv = np.zeros(n)
        nonzero = degrees > 0
        inv[nonzero] = 1 / np.sqrt(degrees[nonzero])
        normalized_lap = inv[:, None] * laplacian * inv[None, :]
        spectrum = np.clip(np.linalg.eigvalsh(normalized_lap), 0, 2)
        heat = np.exp(-TIMES[:, None] * spectrum[None, :]).mean(axis=1)
    else:
        vne = None
        heat = None
    predicates = Counter(p for u, v, p in triples)
    wl, wl_labels = wl_features(labels, triples)
    return {'static': {
                'reciprocity': sum((v, u) in arcs for u, v in arcs) / m if m else None,
                'directed_reachability': reachable / (n * (n - 1)) if n >= 2 else None,
                'inout_imbalance': sum(abs(len(incoming[u]) - len(outgoing[u])) for u in ids) / (2 * m) if m else None,
                'degree_gini': gini, 'von_neumann_entropy': vne, 'predicate_entropy': entropy(predicates)},
            'node_count': n, 'unique_directed_arcs': m, 'unique_predicate_triples': len(triples),
            'predicate_types': len(predicates), 'undirected_edges': int(degrees.sum() / 2),
            'degree_histogram': Counter(int(d) for d in degrees), 'predicates': predicates,
            'heat': heat, 'wl': wl, 'wl_labels': wl_labels}


def temporal_features(previous: Dict[str, Any], current: Dict[str, Any]) -> Dict[str, Optional[float]]:
    return {
        'heat_trace_distance': (float(np.sqrt(np.mean((previous['heat'] - current['heat']) ** 2)))
                                if previous['heat'] is not None and current['heat'] is not None else None),
        'wl_distance': cosine_distance(previous['wl'], current['wl']),
        'predicate_jsd': js_distance(previous['predicates'], current['predicates']),
        'degree_histogram_jsd': js_distance(previous['degree_histogram'], current['degree_histogram']),
        DIAGNOSTIC_TEMPORAL: cosine_distance(previous['wl_labels'], current['wl_labels']),
    }


# ---------------------------------------------------------------------------
# one graph -> one row of static values
# ---------------------------------------------------------------------------

def static_row(nodes: Sequence[Dict[str, Any]], edges: Sequence[Dict[str, Any]],
               eligible_gate: bool) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """All static measures for one view of one image, plus the reusable features.

    ``eligible_gate`` is the quality gate decided by the caller (for the
    original view: the saved valid_complete flag). Eligibility also needs at
    least one retained entity. Ineligible rows keep counts but null metrics.
    """
    ids = [n['uid'] for n in nodes]
    topo = topology(ids, [(e['source'], e['target']) for e in edges])
    feats = graph_features(nodes, edges)
    eligible = bool(eligible_gate) and topo['node_count'] > 0
    row = {'node_count': topo['node_count'], 'unique_directed_arcs': topo['unique_directed_arcs'],
           'undirected_edges': topo['undirected_edges'],
           'unique_predicate_triples': feats['unique_predicate_triples'],
           'predicate_types': feats['predicate_types'], 'eligible': eligible}
    for m in TEN:
        row[m] = topo[m] if eligible else None
    for m in STATIC_EXTRA:
        row[m] = feats['static'][m] if eligible else None
    for m in TEMPORAL + [DIAGNOSTIC_TEMPORAL]:
        row[m] = None
    return row, feats


def check_ranges(row: Dict[str, Any]) -> None:
    for metric in ALL20:
        value = row.get(metric)
        lo, hi = DEFINITIONS[metric]['range']
        assert value is None or (math.isfinite(value) and lo - 1e-9 <= value
                                 and (hi is None or value <= hi + 1e-9)), (metric, value)
        assert row['eligible'] or value is None, (metric, 'ineligible row has a value')
        if metric in TEMPORAL:
            assert row.get('temporal_eligible') or value is None, (metric, 'temporal gap has a value')


# ---------------------------------------------------------------------------
# analytic fixture checks (same assertions as the reference scripts)
# ---------------------------------------------------------------------------

def fixture_checks_ten() -> Dict[str, int]:
    counts: Counter = Counter()

    def graph(n, pairs):
        return topology([str(i) for i in range(n)], [(str(u), str(v)) for u, v in pairs])

    def equal(actual, expected):
        if expected is None:
            assert actual is None
        else:
            assert math.isclose(actual, expected, abs_tol=1e-10), (actual, expected)
        counts['analytic_metric_assertions'] += 1
    star = graph(4, [(0, 1), (0, 2), (0, 3)])
    for metric, value in {'density': .25, 'connectedness': 1, 'max_betweenness': 1, 'mean_betweenness': .25,
                          'global_efficiency': .75, 'average_clustering': 0, 'degree_centralization': 1,
                          'degree_assortativity': -1, 'max_k_core': 1, 'algebraic_connectivity': 1}.items():
        equal(star[metric], value)
    triangle = graph(3, [(0, 1), (1, 2), (2, 0)])
    for metric, value in {'density': .5, 'connectedness': 1, 'max_betweenness': 0, 'mean_betweenness': 0,
                          'global_efficiency': 1, 'average_clustering': 1, 'degree_centralization': 0,
                          'degree_assortativity': None, 'max_k_core': 2, 'algebraic_connectivity': 1.5}.items():
        equal(triangle[metric], value)
    path = graph(4, [(0, 1), (1, 2), (2, 3)])
    for metric, value in {'max_betweenness': 2 / 3, 'mean_betweenness': 1 / 3, 'global_efficiency': 13 / 18,
                          'degree_centralization': 1 / 3, 'degree_assortativity': -.5, 'max_k_core': 1,
                          'algebraic_connectivity': .5}.items():
        equal(path[metric], value)
    isolates = graph(3, [])
    for metric, value in {'density': 0, 'connectedness': 1 / 3, 'max_betweenness': 0, 'mean_betweenness': 0,
                          'global_efficiency': 0, 'average_clustering': 0, 'degree_centralization': 0,
                          'degree_assortativity': None, 'max_k_core': 0, 'algebraic_connectivity': 0}.items():
        equal(isolates[metric], value)
    for metric in TEN:
        equal(graph(0, [])[metric], None)
    equal(graph(1, [])['connectedness'], 1)
    equal(graph(1, [])['density'], None)
    equal(graph(2, [(0, 1)])['max_betweenness'], None)
    equal(graph(2, [(0, 1)])['algebraic_connectivity'], 2)
    duplicate = topology(['a', 'b', 'c', 'a'], [('a', 'b'), ('a', 'b'), ('a', 'a'), ('b', 'z')])
    equal(duplicate['node_count'], 3)
    equal(duplicate['unique_directed_arcs'], 1)
    equal(duplicate['connectedness'], 2 / 3)
    equal(duplicate['density'], 1 / 6)
    both = graph(3, [(0, 1), (1, 0), (1, 2), (2, 1)])
    one = graph(3, [(0, 1), (1, 2)])
    for metric in TEN:
        if metric != 'density':
            equal(both[metric], one[metric])
    equal(both['density'], 2 * one['density'])
    for n in range(2, 6):
        possible = [(u, v) for u in range(n) for v in range(u + 1, n)]
        for mask in range(1 << len(possible)):
            edges = [e for i, e in enumerate(possible) if mask & (1 << i)]
            value = graph(n, edges)
            for metric in TEN:
                val = value[metric]
                lower, upper = DEFINITIONS[metric]['range']
                assert val is None or (math.isfinite(val) and val >= lower - 1e-10
                                       and (upper is None or val <= upper + 1e-10))
            matrix = np.zeros((n, n))
            for u, v in edges:
                matrix[u, v] = matrix[v, u] = 1
            distance = np.where(matrix, 1., float('inf'))
            np.fill_diagonal(distance, 0)
            for k in range(n):
                distance = np.minimum(distance, distance[:, k, None] + distance[None, k, :])
            expected_efficiency = sum(1 / distance[u, v] for u in range(n) for v in range(n)
                                      if u != v and math.isfinite(distance[u, v])) / (n * (n - 1))
            assert math.isclose(value['global_efficiency'], expected_efficiency, abs_tol=1e-10)
            degrees = matrix.sum(axis=1)
            triangles2 = np.diag(matrix @ matrix @ matrix)
            reference_clustering = float(np.mean([triangles2[u] / (degrees[u] * (degrees[u] - 1))
                                                  if degrees[u] >= 2 else 0 for u in range(n)]))
            assert math.isclose(value['average_clustering'], reference_clustering, abs_tol=1e-10)
            brute_core = 0
            for submask in range(1, 1 << n):
                chosen = [i for i in range(n) if submask & (1 << i)]
                brute_core = max(brute_core, min(int(sum(matrix[u, v] for v in chosen)) for u in chosen))
            assert value['max_k_core'] == brute_core
            counts['exhaustive_small_graphs'] += 1
    return dict(counts)


def fixture_checks_extra() -> Dict[str, int]:
    count: Counter = Counter()

    def graph(n, triples):
        return graph_features([{'uid': str(i), 'label': f'label {i}'} for i in range(n)],
                              [{'source': str(u), 'target': str(v), 'predicate': p} for u, v, p in triples])

    def close(actual, expected):
        assert ((actual is None and expected is None) or
                (actual is not None and expected is not None and math.isclose(actual, expected, abs_tol=1e-9))), (actual, expected)
        count['analytic_assertions'] += 1
    path = graph(3, [(0, 1, 'on'), (1, 2, 'on')])
    close(path['static']['reciprocity'], 0)
    close(path['static']['directed_reachability'], .5)
    close(path['static']['inout_imbalance'], .5)
    close(path['static']['predicate_entropy'], 0)
    bidirectional = graph(3, [(0, 1, 'on'), (1, 0, 'near'), (1, 2, 'on'), (2, 1, 'near')])
    close(bidirectional['static']['reciprocity'], 1)
    close(bidirectional['static']['directed_reachability'], 1)
    close(bidirectional['static']['inout_imbalance'], 0)
    close(bidirectional['static']['predicate_entropy'], 1)
    star = graph(4, [(0, 1, 'on'), (0, 2, 'on'), (0, 3, 'on')])
    close(star['static']['degree_gini'], .25)
    close(star['static']['inout_imbalance'], 1)
    vne = -(2 * (1 / 6) * math.log2(1 / 6) + (4 / 6) * math.log2(4 / 6)) / 2
    close(star['static']['von_neumann_entropy'], vne)
    triangle = graph(3, [(0, 1, 'on'), (1, 2, 'on'), (2, 0, 'on')])
    close(triangle['static']['von_neumann_entropy'], 1 / math.log2(3))
    close(triangle['static']['degree_gini'], 0)
    close(triangle['static']['directed_reachability'], 1)
    empty = graph(0, [])
    for m in STATIC_EXTRA:
        close(empty['static'][m], None)
    isolates = graph(3, [])
    close(isolates['static']['degree_gini'], 0)
    close(isolates['static']['directed_reachability'], 0)
    for m in ['reciprocity', 'inout_imbalance', 'von_neumann_entropy', 'predicate_entropy']:
        close(isolates['static'][m], None)
    for m, v in temporal_features(path, path).items():
        close(v, 0)
    close(js_distance(Counter(a=1), Counter(b=1)), 1)
    close(js_distance(Counter(a=1), Counter(a=3)), 0)
    close(js_distance(Counter(), Counter(a=1)), None)
    renamed = graph_features([{'uid': 'z', 'label': 'label 0'}, {'uid': 'y', 'label': 'label 1'}, {'uid': 'x', 'label': 'label 2'}],
                             [{'source': 'z', 'target': 'y', 'predicate': 'on'}, {'source': 'y', 'target': 'x', 'predicate': 'on'}])
    for m, v in temporal_features(path, renamed).items():
        close(v, 0)
    lexical = graph_features([{'uid': str(i), 'label': f'LABEL   {i}'} for i in range(3)],
                             [{'source': '0', 'target': '1', 'predicate': 'ON'}, {'source': '1', 'target': '2', 'predicate': ' ON '}])
    for m, v in temporal_features(path, lexical).items():
        close(v, 0)
    reversed_path = graph(3, [(1, 0, 'on'), (2, 1, 'on')])
    close(temporal_features(path, reversed_path)['heat_trace_distance'], 0)
    close(temporal_features(path, reversed_path)['predicate_jsd'], 0)
    close(temporal_features(path, reversed_path)['degree_histogram_jsd'], 0)
    assert temporal_features(path, reversed_path)['wl_distance'] > 0
    assert temporal_features(path, triangle)['heat_trace_distance'] > 0
    count['analytic_assertions'] += 2
    duplicates = graph_features([{'uid': 'a', 'label': 'a'}, {'uid': 'b', 'label': 'b'}],
                                [{'source': 'a', 'target': 'b', 'predicate': 'on'}, {'source': 'a', 'target': 'b', 'predicate': 'on'},
                                 {'source': 'a', 'target': 'a', 'predicate': 'near'}, {'source': 'a', 'target': 'missing', 'predicate': 'near'}])
    close(duplicates['unique_directed_arcs'], 1)
    close(duplicates['unique_predicate_triples'], 1)
    for n in range(2, 4):
        possible = [(u, v) for u in range(n) for v in range(n) if u != v]
        for mask in range(1 << len(possible)):
            edges = [(u, v, 'r') for i, (u, v) in enumerate(possible) if mask & (1 << i)]
            g = graph(n, edges)
            adjacency = np.zeros((n, n), dtype=bool)
            for u, v, p in edges:
                adjacency[u, v] = True
            reach = adjacency.copy()
            for k in range(n):
                reach |= reach[:, k, None] & reach[None, k, :]
            np.fill_diagonal(reach, False)
            close(g['static']['directed_reachability'], float(reach.sum() / (n * (n - 1))))
            for m in STATIC_EXTRA:
                val = g['static'][m]
                lo, hi = DEFINITIONS[m]['range']
                assert val is None or math.isfinite(val) and lo - 1e-9 <= val and (hi is None or val <= hi + 1e-9)
            count['exhaustive_directed_small_graphs'] += 1
    return dict(count)
