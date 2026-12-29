"""Tam (exact) yonlu s-t guvenilirlik / erisilebilirlik olasiligi R(G, p).

Bu modul:
1. Gecerli s-t alt grafina indirgeme (izole dugum/kenar, ulasilamayan dugumler,
   oz-donguler, s'ye giren ve t'den cikan kenarlarin temizlenmesi)
2. Guvenli seri-paralel indirgeme (MultiDiGraph uzerinden)
3. Genel yonlu graflar icin tam (exact) memoize sinir-faktorleme (frontier factoring)
4. Dogrulama amacli tam durum sayimi (brute-force enumeration)
5. Ozyinelemeli seri-paralel yapi cozucusu
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import networkx as nx

from core.models import AttackGraph, validate_probability


def _merge_parallel(p1: float, p2: float) -> float:
    return 1.0 - (1.0 - p1) * (1.0 - p2)


def prune_to_relevant_multidigraph(
    graph: AttackGraph,
    probs: Dict[str, float],
    source: str,
    target: str,
) -> Tuple[nx.DiGraph, List[str], List[str]]:
    """s'den t'ye basit yol uzerinde yer alabilecek indirgenmis alt grafi dondurur.

    Donus: (reduced_digraph, kept_edge_ids, removed_edge_ids)
    reduced_digraph kenarlarinda 'p' (float) ozelligi tutulur.
    """
    if source not in graph.nodes or target not in graph.nodes:
        return nx.DiGraph(), [], list(graph.edges.keys())

    # Baslangicta paralel kenarlari birlestirerek DiGraph olustur
    dg = nx.DiGraph()
    for nid in graph.nodes:
        dg.add_node(nid)

    removed_edges: List[str] = []
    edge_pairs: Dict[Tuple[str, str], List[Tuple[str, float]]] = {}

    for eid, e in graph.edges.items():
        p = validate_probability(probs.get(eid, 0.0), f"p[{eid}]")
        if e.source == e.target:
            removed_edges.append(eid)
            continue
        if e.target == source or e.source == target:
            removed_edges.append(eid)
            continue
        if p <= 0.0:
            removed_edges.append(eid)
            continue
        edge_pairs.setdefault((e.source, e.target), []).append((eid, p))

    for (u, v), items in edge_pairs.items():
        p_comb = 0.0
        for _, p in items:
            p_comb = _merge_parallel(p_comb, p)
        dg.add_edge(u, v, p=p_comb, orig_ids=[eid for eid, _ in items])

    # s'den ileri BFS
    fwd = _bfs_reachable(dg, source, reverse=False)
    # t'den geri BFS
    bwd = _bfs_reachable(dg, target, reverse=True)
    relevant_nodes = fwd & bwd

    if source not in relevant_nodes or target not in relevant_nodes:
        return nx.DiGraph(), [], list(graph.edges.keys())

    # Ilgisiz dugumleri cikar
    drop_nodes = [n for n in list(dg.nodes()) if n not in relevant_nodes]
    for n in drop_nodes:
        for _, _, data in list(dg.in_edges(n, data=True)) + list(dg.out_edges(n, data=True)):
            removed_edges.extend(data.get("orig_ids", []))
        dg.remove_node(n)

    kept_edges: List[str] = []
    for _, _, data in dg.edges(data=True):
        kept_edges.extend(data.get("orig_ids", []))

    return dg, sorted(set(kept_edges)), sorted(set(removed_edges))


def _bfs_reachable(dg: nx.DiGraph, start: str, reverse: bool = False) -> set[str]:
    if start not in dg:
        return set()
    visited = {start}
    q = deque([start])
    while q:
        u = q.popleft()
        neighbors = dg.predecessors(u) if reverse else dg.successors(u)
        for v in neighbors:
            if v not in visited:
                visited.add(v)
                q.append(v)
    return visited


def series_parallel_reduce_digraph(
    dg_in: nx.DiGraph,
    source: str,
    target: str,
) -> nx.DiGraph:
    """Guvenli yonlu seri-paralel indirgeme uygular.

    - Paralel kenarlar zaten dg_in icinde birlesik olmalidir.
    - w not in {s, t} icin in_degree(w) == 1 ve out_degree(w) == 1 ise
      (u -> w, p1) ve (w -> v, p2) kenarlari (u -> v, p1*p2) olarak birlestirilir.
      u -> v zaten varsa paralel kural uygulanir: 1 - (1-p_old)(1-p1*p2).
      u == v ise oz-dongu atilir.
    """
    dg = nx.DiGraph()
    for n in dg_in.nodes():
        dg.add_node(n)
    for u, v, d in dg_in.edges(data=True):
        p = float(d["p"])
        if u == v or p <= 0.0:
            continue
        if dg.has_edge(u, v):
            dg[u][v]["p"] = _merge_parallel(dg[u][v]["p"], p)
        else:
            dg.add_edge(u, v, p=p)

    changed = True
    while changed:
        changed = False
        # Dead/non-s-t node cleanup
        if source not in dg or target not in dg:
            return nx.DiGraph()
        fwd = _bfs_reachable(dg, source, reverse=False)
        bwd = _bfs_reachable(dg, target, reverse=True)
        rel = fwd & bwd
        if source not in rel or target not in rel:
            return nx.DiGraph()
        for n in list(dg.nodes()):
            if n not in rel:
                dg.remove_node(n)
                changed = True

        # Safe series reduction
        for w in list(dg.nodes()):
            if w == source or w == target or w not in dg:
                continue
            if dg.in_degree(w) == 1 and dg.out_degree(w) == 1:
                u = next(dg.predecessors(w))
                v = next(dg.successors(w))
                p1 = dg[u][w]["p"]
                p2 = dg[w][v]["p"]
                dg.remove_node(w)
                if u != v and v != source and u != target:
                    p_new = p1 * p2
                    if p_new > 0.0:
                        if dg.has_edge(u, v):
                            dg[u][v]["p"] = _merge_parallel(dg[u][v]["p"], p_new)
                        else:
                            dg.add_edge(u, v, p=p_new)
                changed = True
                break

    return dg


def is_series_parallel_reducible(
    graph: AttackGraph,
    source: Optional[str] = None,
    target: Optional[str] = None,
) -> bool:
    """s-t alt grafinin guvenli yonlu seri-paralel indirgemeyle tek kenara dusup dusmedigini kontrol eder."""
    s = source or graph.source
    t = target or graph.target
    if s == t:
        return True
    probs = {eid: 0.5 for eid in graph.edges}
    dg, _, _ = prune_to_relevant_multidigraph(graph, probs, s, t)
    if dg.number_of_nodes() == 0:
        return True
    red = series_parallel_reduce_digraph(dg, s, t)
    return red.number_of_edges() <= 1


def exact_reliability_frontier(
    dg_reduced: nx.DiGraph,
    source: str,
    target: str,
) -> float:
    """Genel yonlu graflar icin tam (exact) memoize frontier-factoring hesabi.

    Yonlu graflarda hatali yonsuz-kenar-kisma (edge contraction) yerine
    ulasilan dugum kumesi S ve aktif kalan kenarlar uzerinden kosullama yapar.
    """
    if source == target:
        return 1.0
    if source not in dg_reduced or target not in dg_reduced:
        return 0.0
    if dg_reduced.number_of_edges() == 0:
        return 0.0
    if dg_reduced.number_of_edges() == 1:
        if dg_reduced.has_edge(source, target):
            return float(dg_reduced[source][target]["p"])
        return 0.0

    nodes = sorted(dg_reduced.nodes())
    node_idx = {n: i for i, n in enumerate(nodes)}
    s_idx = node_idx[source]
    t_idx = node_idx[target]
    t_bit = 1 << t_idx

    edges: List[Tuple[int, int, float]] = []
    for u, v, d in sorted(dg_reduced.edges(data=True)):
        p = float(d["p"])
        if p > 0.0:
            edges.append((node_idx[u], node_idx[v], p))

    n_nodes = len(nodes)
    n_edges = len(edges)
    if n_edges == 0:
        return 0.0

    u_arr = [e[0] for e in edges]
    v_arr = [e[1] for e in edges]
    p_arr = [e[2] for e in edges]
    u_bit = [1 << u for u in u_arr]
    v_bit = [1 << v for v in v_arr]

    in_edges_mask = [0] * n_nodes
    for ei in range(n_edges):
        in_edges_mask[v_arr[ei]] |= 1 << ei

    full_mask = (1 << n_edges) - 1
    memo: Dict[Tuple[int, int], float] = {}

    def _prune_mask(reached: int, mask: int) -> Tuple[int, int, bool]:
        """Deterministic p=1 adimlari ve ulasilamayan/hedefe varmayan kenarlari temizler."""
        while True:
            # Once p==1 sinir kenarlariyla reached'i genislet
            expanded = False
            m = mask
            while m:
                lsb = m & -m
                ei = lsb.bit_length() - 1
                m ^= lsb
                if (reached & u_bit[ei]) and not (reached & v_bit[ei]) and p_arr[ei] >= 1.0:
                    reached |= v_bit[ei]
                    mask &= ~in_edges_mask[v_arr[ei]]
                    if reached & t_bit:
                        return reached, 0, True
                    expanded = True
            if not expanded:
                break

        # Ileri ulasilabilirlik (reached'den baslayarak mask ile)
        fwd_nodes = reached
        changed = True
        fwd_edges = 0
        while changed:
            changed = False
            m = mask & ~fwd_edges
            while m:
                lsb = m & -m
                ei = lsb.bit_length() - 1
                m ^= lsb
                if fwd_nodes & u_bit[ei]:
                    fwd_edges |= lsb
                    if not (fwd_nodes & v_bit[ei]):
                        fwd_nodes |= v_bit[ei]
                        changed = True

        if not (fwd_nodes & t_bit):
            return reached, 0, False

        # Geri ulasilabilirlik (t'den baslayarak, reached icindeki dugumlerde durarak)
        bwd_nodes = t_bit
        changed = True
        bwd_edges = 0
        while changed:
            changed = False
            m = fwd_edges & ~bwd_edges
            while m:
                lsb = m & -m
                ei = lsb.bit_length() - 1
                m ^= lsb
                if bwd_nodes & v_bit[ei]:
                    bwd_edges |= lsb
                    if not (reached & u_bit[ei]) and not (bwd_nodes & u_bit[ei]):
                        bwd_nodes |= u_bit[ei]
                        changed = True

        # Her iki ucu da reached icinde olan veya hedefe goturmeyen kenarlari at
        new_mask = bwd_edges
        # Ek temizlik: head'i reached icinde olan kenarlari at
        m = new_mask
        while m:
            lsb = m & -m
            ei = lsb.bit_length() - 1
            m ^= lsb
            if reached & v_bit[ei]:
                new_mask ^= lsb

        return reached, new_mask, False

    def _solve(reached: int, mask: int) -> float:
        if reached & t_bit:
            return 1.0
        reached, mask, hit_target = _prune_mask(reached, mask)
        if hit_target:
            return 1.0
        if mask == 0:
            return 0.0

        key = (reached, mask)
        if key in memo:
            return memo[key]

        # Sinir kenari sec (hedefe dogrudan giden kenara oncelik ver)
        chosen_ei = -1
        m = mask
        while m:
            lsb = m & -m
            ei = lsb.bit_length() - 1
            m ^= lsb
            if (reached & u_bit[ei]) and not (reached & v_bit[ei]):
                chosen_ei = ei
                if v_arr[ei] == t_idx:
                    break

        if chosen_ei == -1:
            memo[key] = 0.0
            return 0.0

        ebit = 1 << chosen_ei
        p = p_arr[chosen_ei]

        # X_e = 1 dali
        r_succ = _solve(
            reached | v_bit[chosen_ei],
            (mask ^ ebit) & ~in_edges_mask[v_arr[chosen_ei]],
        )
        # X_e = 0 dali
        r_fail = _solve(reached, mask ^ ebit)

        val = p * r_succ + (1.0 - p) * r_fail
        memo[key] = val
        return val

    return float(max(0.0, min(1.0, _solve(1 << s_idx, full_mask))))


def exact_reliability_with_info(
    graph: AttackGraph,
    probs: Dict[str, float],
    source: Optional[str] = None,
    target: Optional[str] = None,
) -> Tuple[float, str]:
    """Graf uzerinde R(G, p) hesaplar ve kullanilan yontemi dondurur."""
    s = source or graph.source
    t = target or graph.target
    if s not in graph.nodes or t not in graph.nodes:
        return 0.0, "empty"
    if s == t:
        return 1.0, "trivial (s = t)"

    dg, _, _ = prune_to_relevant_multidigraph(graph, probs, s, t)
    if dg.number_of_nodes() == 0 or dg.number_of_edges() == 0:
        return 0.0, "no s-t path"

    reduced = series_parallel_reduce_digraph(dg, s, t)
    if reduced.number_of_edges() == 0:
        return 0.0, "series-parallel reduction (no path)"
    if reduced.number_of_edges() == 1:
        if reduced.has_edge(s, t):
            return float(reduced[s][t]["p"]), "exact series-parallel reduction"
        return 0.0, "series-parallel reduction (no path)"

    r = exact_reliability_frontier(reduced, s, t)
    return r, f"exact frontier factoring ({reduced.number_of_edges()} reduced edges)"


def exact_reliability(
    graph: AttackGraph,
    probs: Dict[str, float],
    source: Optional[str] = None,
    target: Optional[str] = None,
) -> float:
    """R(G, p): Verilen kenar olasiliklari altinda s'den t'ye erisilebilirlik olasiligi."""
    r, _ = exact_reliability_with_info(graph, probs, source, target)
    return r


def exact_reliability_bruteforce(
    graph: AttackGraph,
    probs: Dict[str, float],
    source: Optional[str] = None,
    target: Optional[str] = None,
    max_edges: int = 18,
) -> float:
    """Birim testleri ve akademik capraz dogrulama icin tam durum sayimi (2^|E_rel|)."""
    s = source or graph.source
    t = target or graph.target
    if s == t:
        return 1.0
    if s not in graph.nodes or t not in graph.nodes:
        return 0.0

    # Sadece ilgili kenarlari al (paralel kenarlari birlestirmeden!)
    edge_list = [
        (e.source, e.target, validate_probability(probs.get(eid, 0.0), f"p[{eid}]"))
        for eid, e in sorted(graph.edges.items())
        if e.source != e.target and e.target != s and e.source != t
    ]
    if len(edge_list) > max_edges:
        raise ValueError(
            f"Brute-force sayımı en fazla {max_edges} kenar için desteklenir; mevcut: {len(edge_list)}"
        )

    total = 0.0
    n = len(edge_list)
    for mask in range(1 << n):
        state_prob = 1.0
        adj: Dict[str, List[str]] = {}
        for i, (u, v, p) in enumerate(edge_list):
            if (mask >> i) & 1:
                if p == 0.0:
                    state_prob = 0.0
                    break
                state_prob *= p
                adj.setdefault(u, []).append(v)
            else:
                if p == 1.0:
                    state_prob = 0.0
                    break
                state_prob *= 1.0 - p
        if state_prob == 0.0:
            continue
        # Reachability BFS
        seen = {s}
        q = deque([s])
        reached = False
        while q:
            cur = q.popleft()
            if cur == t:
                reached = True
                break
            for nxt in adj.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        if reached:
            total += state_prob
    return float(max(0.0, min(1.0, total)))


def sp_series(r1: float, r2: float) -> float:
    """Seri bilesim: R_series = R_1 * R_2."""
    return float(r1) * float(r2)


def sp_parallel(r1: float, r2: float) -> float:
    """Paralel bilesim: R_parallel = 1 - (1 - R_1)(1 - R_2)."""
    return 1.0 - (1.0 - float(r1)) * (1.0 - float(r2))


def evaluate_sp_tree(expr: object, probs: Dict[str, float]) -> float:
    """Ozyinelemeli seri-paralel ifade agacini degerlendirir.

    Ifade bicimi:
      - str: edge_id -> probs[edge_id]
      - ("S", child1, child2, ...): seri bilesim
      - ("P", child1, child2, ...): paralel bilesim
    """
    if isinstance(expr, str):
        return validate_probability(probs[expr], f"p[{expr}]")
    if isinstance(expr, tuple) and len(expr) >= 2:
        op = expr[0]
        vals = [evaluate_sp_tree(c, probs) for c in expr[1:]]
        if op == "S":
            acc = 1.0
            for v in vals:
                acc = sp_series(acc, v)
            return acc
        if op == "P":
            acc = 0.0
            for v in vals:
                acc = sp_parallel(acc, v)
            return acc
    raise ValueError(f"Geçersiz seri-paralel ifade: {expr}")


def verify_isolated_edge_invariance(
    graph: AttackGraph,
    probs: Dict[str, float],
    source: Optional[str] = None,
    target: Optional[str] = None,
) -> Dict[str, object]:
    """Izole dugum ve kenar eklemenin R(G, p) degerini degistirmedigini dogrular."""
    s = source or graph.source
    t = target or graph.target
    r_before = exact_reliability(graph, probs, s, t)

    g_ext = graph.copy()
    from core.models import EdgeSpec, NodeSpec

    iso_a = "__iso_u__"
    iso_b = "__iso_v__"
    g_ext.add_node(NodeSpec(iso_a, "İzole A", role="neutral"))
    g_ext.add_node(NodeSpec(iso_b, "İzole B", role="neutral"))
    g_ext.add_edge(EdgeSpec("__iso_e__", iso_a, iso_b, "İzole kenar", p_minus=0.9, p_plus=0.1))
    probs_ext = dict(probs)
    probs_ext["__iso_e__"] = 0.77

    r_after = exact_reliability(g_ext, probs_ext, s, t)
    return {
        "r_before": r_before,
        "r_after": r_after,
        "abs_diff": abs(r_before - r_after),
        "invariant_holds": abs(r_before - r_after) < 1e-12,
    }
