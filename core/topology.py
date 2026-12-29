"""Topoloji analizi: yol ortusmesi, minimal kesit kumeleri, kritik kenar/dugum ve graf buyuklugu.

Notlar:
  - Yol ortusmesi (Jaccard olcusu) basit yonlu s-t yollari uzerinden tanimlanir.
  - Jaccard olcusunun Delta R'yi tek basina belirledigi VARSAYILMAZ; arastirma
    amaciyla hesaplanir.
  - Topolojik kritiklik (kaldirildiginda s-t erisimini sifirlama) ile olasiliksal
    risk katkisi (R(G) - R(G-e)) ayri kavramlardir ve ayri ayri raporlanir.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from core.common_event import compute_common_vs_independent
from core.models import AttackGraph, EdgeSpec, NodeSpec
from core.reliability import exact_reliability


def _all_simple_edge_paths(
    graph: AttackGraph,
    source: str,
    target: str,
    max_paths: int = 200,
) -> List[List[str]]:
    """s'den t'ye basit yonlu yollari kenar kimlikleri (edge_id) listesi olarak dondurur."""
    if source not in graph.nodes or target not in graph.nodes:
        return []
    if source == target:
        return [[]]

    adj: Dict[str, List[Tuple[str, str]]] = {}
    for eid, e in graph.edges.items():
        if e.source != e.target:
            adj.setdefault(e.source, []).append((e.target, eid))

    paths: List[List[str]] = []

    def dfs(u: str, visited_nodes: Set[str], cur_edges: List[str]) -> None:
        if len(paths) >= max_paths:
            return
        if u == target:
            paths.append(list(cur_edges))
            return
        for v, eid in adj.get(u, ()):
            if v not in visited_nodes:
                visited_nodes.add(v)
                cur_edges.append(eid)
                dfs(v, visited_nodes, cur_edges)
                cur_edges.pop()
                visited_nodes.remove(v)

    dfs(source, {source}, [])
    return paths


def simple_st_paths(
    graph: AttackGraph,
    source: Optional[str] = None,
    target: Optional[str] = None,
    max_paths: int = 200,
) -> List[List[str]]:
    """Tum basit yonlu s-t yollarini (edge_id listeleri) bulur."""
    s = source or graph.source
    t = target or graph.target
    return _all_simple_edge_paths(graph, s, t, max_paths=max_paths)


def path_summary_table(
    graph: AttackGraph,
    source: Optional[str] = None,
    target: Optional[str] = None,
    max_paths: int = 200,
) -> pd.DataFrame:
    """Her basit s-t yolu icin kenarlar, dugumler ve E_K kesisim bilgisini dondurur."""
    s = source or graph.source
    t = target or graph.target
    paths = simple_st_paths(graph, s, t, max_paths=max_paths)
    rows = []
    for i, eids in enumerate(paths, start=1):
        nodes = [s] + [graph.edges[eid].target for eid in eids]
        ek_in_path = [eid for eid in eids if graph.edges[eid].affected_by_k]
        rows.append(
            {
                "Yol": f"P{i}",
                "Uzunluk |P_i|": len(eids),
                "Düğüm Dizisi": " → ".join(nodes),
                "Kenar Kümesi": ", ".join(eids),
                "E_K ∩ P_i": ", ".join(ek_in_path) if ek_in_path else "∅",
                "|E_K ∩ P_i|": len(ek_in_path),
                "E_K Oranı": len(ek_in_path) / len(eids) if eids else 0.0,
            }
        )
    return pd.DataFrame(rows)


def path_overlap_matrices(
    graph: AttackGraph,
    source: Optional[str] = None,
    target: Optional[str] = None,
    max_paths: int = 100,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[List[str]]]:
    """|P_i ∩ P_j| ortak kenar matrisi ve J(P_i, P_j) Jaccard matrisini dondurur."""
    s = source or graph.source
    t = target or graph.target
    paths = simple_st_paths(graph, s, t, max_paths=max_paths)
    n = len(paths)
    labels = [f"P{i+1}" for i in range(n)]
    inter_mat = np.zeros((n, n), dtype=int)
    jacc_mat = np.zeros((n, n), dtype=float)
    sets = [set(p) for p in paths]

    for i in range(n):
        for j in range(n):
            inter = len(sets[i] & sets[j])
            union = len(sets[i] | sets[j])
            inter_mat[i, j] = inter
            jacc_mat[i, j] = inter / union if union > 0 else 1.0

    return (
        pd.DataFrame(inter_mat, index=labels, columns=labels),
        pd.DataFrame(jacc_mat, index=labels, columns=labels),
        paths,
    )


def _has_st_path_excluding(
    adj: Dict[str, List[Tuple[str, str]]],
    source: str,
    target: str,
    excluded_edges: Set[str],
) -> bool:
    if source == target:
        return True
    seen = {source}
    q = deque([source])
    while q:
        u = q.popleft()
        for v, eid in adj.get(u, ()):
            if eid in excluded_edges or v in seen:
                continue
            if v == target:
                return True
            seen.add(v)
            q.append(v)
    return False


def minimal_st_cuts(
    graph: AttackGraph,
    source: Optional[str] = None,
    target: Optional[str] = None,
    max_cuts: int = 100,
    max_size: int = 6,
) -> List[List[str]]:
    """Minimal s-t kesit kumelerini bulur.

    Yontem: Tum basit s-t yollari P_1, ..., P_m uzerinden minimal hitting set
    aramasi yapar (oz alt kumesi kesit olmayan en kucuk kenar kumeleri).
    Gerekirse ilgili alt grafin kenar sayisini budayarak hizli calisir.
    """
    s = source or graph.source
    t = target or graph.target
    if s == t or s not in graph.nodes or t not in graph.nodes:
        return []

    paths = simple_st_paths(graph, s, t, max_paths=300)
    if not paths:
        return []

    path_sets = [set(p) for p in paths]
    # Kisa yollar once dallanma faktorunu kucultur
    path_sets.sort(key=len)

    # Kume kapsama icin sira tabanli (kucuk kardinalite oncelikli) minimal hitting set
    found: List[Set[str]] = []

    def is_superset_of_found(cand: Set[str]) -> bool:
        return any(f.issubset(cand) for f in found)

    # Iterative deepening by cut size
    for target_sz in range(1, max_size + 1):
        if len(found) >= max_cuts:
            break

        def backtrack(chosen: Set[str], unc: List[Set[str]]) -> None:
            if len(found) >= max_cuts:
                return
            if not unc:
                if not is_superset_of_found(chosen):
                    found.append(set(chosen))
                return
            if len(chosen) >= target_sz:
                return
            if is_superset_of_found(chosen):
                return

            # En kucuk kapsanmamis yolu sec
            first_path = min(unc, key=len)
            # En cok yolda gecen kenari once dene
            candidates = sorted(
                first_path,
                key=lambda eid: sum(1 for ps in unc if eid in ps),
                reverse=True,
            )
            remaining_candidates = set(first_path)
            for eid in candidates:
                if eid in chosen:
                    continue
                chosen.add(eid)
                next_unc = [ps for ps in unc if eid not in ps]
                backtrack(chosen, next_unc)
                chosen.remove(eid)
                # Bir sonraki dalda bu kenarin secilmeyecegini isaretle
                remaining_candidates.remove(eid)
                if not remaining_candidates:
                    break

        backtrack(set(), path_sets)

    # Ek minimality dogrulamasi (BFS ile oz alt kume kontrolu)
    adj: Dict[str, List[Tuple[str, str]]] = {}
    for eid, e in graph.edges.items():
        if e.source != e.target:
            adj.setdefault(e.source, []).append((e.target, eid))

    verified: List[List[str]] = []
    for c in found:
        if _has_st_path_excluding(adj, s, t, c):
            continue
        is_min = True
        for eid in list(c):
            if not _has_st_path_excluding(adj, s, t, c - {eid}):
                is_min = False
                break
        if is_min:
            verified.append(sorted(c))

    verified.sort(key=lambda x: (len(x), x))
    return verified


def minimal_cuts_table(
    graph: AttackGraph,
    source: Optional[str] = None,
    target: Optional[str] = None,
    max_cuts: int = 100,
    max_size: int = 6,
) -> pd.DataFrame:
    """Minimal kesit kumeleri icin ayrintili analiz tablosu."""
    s = source or graph.source
    t = target or graph.target
    cuts = minimal_st_cuts(graph, s, t, max_cuts=max_cuts, max_size=max_size)
    paths = simple_st_paths(graph, s, t, max_paths=200)
    rows = []
    for idx, c in enumerate(cuts, start=1):
        c_set = set(c)
        ek_inter = [eid for eid in c if graph.edges[eid].affected_by_k]
        blocked_paths = [
            f"P{pi}" for pi, p in enumerate(paths, start=1) if bool(c_set & set(p))
        ]
        key_domains = sorted(
            {
                graph.edges[eid].key_domain or "Ortak K"
                for eid in ek_inter
            }
        )
        rows.append(
            {
                "Kesit": f"C{idx}",
                "Kenarlar": ", ".join(c),
                "|C|": len(c),
                "E_K ∩ C": ", ".join(ek_inter) if ek_inter else "∅",
                "|E_K ∩ C|": len(ek_inter),
                "E_K Oranı": len(ek_inter) / len(c) if c else 0.0,
                "Engellenen Yol Sayısı": f"{len(blocked_paths)}/{len(paths)}",
                "Anahtar Bağımlılıkları": ", ".join(key_domains) if key_domains else "Yok",
            }
        )
    return pd.DataFrame(rows)


def critical_edges_analysis(
    graph: AttackGraph,
    kappa: float,
    source: Optional[str] = None,
    target: Optional[str] = None,
) -> pd.DataFrame:
    """Topolojik olarak kritik kenarlar ve olasiliksal risk katkilarini hesaplar."""
    s = source or graph.source
    t = target or graph.target
    adj: Dict[str, List[Tuple[str, str]]] = {}
    for eid, e in graph.edges.items():
        if e.source != e.target:
            adj.setdefault(e.source, []).append((e.target, eid))

    base_has_path = _has_st_path_excluding(adj, s, t, set())
    base_res = compute_common_vs_independent(graph, kappa, s, t)

    rows = []
    for eid, e in graph.edges.items():
        topo_critical = base_has_path and not _has_st_path_excluding(adj, s, t, {eid})

        g_without = graph.copy()
        g_without.remove_edge(eid)
        res_without = compute_common_vs_independent(g_without, kappa, s, t)
        risk_drop_common = base_res.r_common - res_without.r_common
        risk_drop_ind = base_res.r_ind - res_without.r_ind

        # Birnbaum benzeri olasiliksal duyarlilik: p_e=1 vs p_e=0
        p_marg = dict(base_res.q_marginal)
        p_marg[eid] = 1.0
        r_one = exact_reliability(graph, p_marg, s, t)
        p_marg[eid] = 0.0
        r_zero = exact_reliability(graph, p_marg, s, t)
        birnbaum = r_one - r_zero

        rows.append(
            {
                "Kenar": eid,
                "Geçiş": f"{e.source} → {e.target}",
                "Topolojik Kritik mi?": topo_critical,
                "p_e⁻": e.p_minus,
                "p_e⁺": e.p_plus,
                "q_e": e.marginal_prob(kappa),
                "E_K İçinde mi?": e.affected_by_k,
                "Kaldırıldığında ΔR_common": risk_drop_common,
                "Kaldırıldığında ΔR_ind": risk_drop_ind,
                "Birnbaum Önemi (Ind)": birnbaum,
                "Açıklama": e.description,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            ["Topolojik Kritik mi?", "Kaldırıldığında ΔR_common"],
            ascending=[False, False],
        ).reset_index(drop=True)
    return df


def critical_nodes_analysis(
    graph: AttackGraph,
    kappa: float,
    source: Optional[str] = None,
    target: Optional[str] = None,
) -> pd.DataFrame:
    """s-t ayirici dugumleri (critical nodes) ve yonsuz articulation points analizini yapar."""
    s = source or graph.source
    t = target or graph.target
    base_res = compute_common_vs_independent(graph, kappa, s, t)

    # Yonsuz graf uzerinde articulation points (ek bilgi)
    ug = nx.Graph()
    for nid in graph.nodes:
        ug.add_node(nid)
    for e in graph.edges.values():
        if e.source != e.target:
            ug.add_edge(e.source, e.target)
    art_points = set(nx.articulation_points(ug)) if ug.number_of_nodes() > 2 else set()

    rows = []
    for nid, n in graph.nodes.items():
        if nid == s or nid == t:
            rows.append(
                {
                    "Düğüm": nid,
                    "Etiket": n.label.replace("\n", " "),
                    "Rol": n.role,
                    "s-t Ayırıcı Düğüm": False,
                    "Yönsüz Eklem Noktası": nid in art_points,
                    "Kaldırıldığında R_common": 0.0,
                    "Risk Düşüşü": base_res.r_common,
                    "Not": "Başlangıç veya hedef düğüm",
                }
            )
            continue

        g_wo = graph.copy()
        g_wo.remove_node(nid)
        has_path = nx.has_path(g_wo.to_simple_digraph(), s, t) if (s in g_wo.nodes and t in g_wo.nodes) else False
        res_wo = compute_common_vs_independent(g_wo, kappa, s, t)
        rows.append(
            {
                "Düğüm": nid,
                "Etiket": n.label.replace("\n", " "),
                "Rol": n.role,
                "s-t Ayırıcı Düğüm": (base_res.r_common > 0 or nx.has_path(graph.to_simple_digraph(), s, t)) and not has_path,
                "Yönsüz Eklem Noktası": nid in art_points,
                "Kaldırıldığında R_common": res_wo.r_common,
                "Risk Düşüşü": base_res.r_common - res_wo.r_common,
                "Not": "Zorunlu geçiş noktası" if not has_path else "Alternatif yol mevcut",
            }
        )
    return pd.DataFrame(rows)


def apply_graph_expansion(
    graph: AttackGraph,
    operation: str,
    p_minus: float = 0.35,
    p_plus: float = 0.75,
) -> AttackGraph:
    """Bolum 18 graf genisletme islemlerini uygular."""
    g = graph.copy()
    idx = len(g.nodes) + 1
    eidx = len(g.edges) + 1

    if operation == "series_extend":
        # Mevcut hedefin onune zorunlu yeni bir seri adim ekle
        old_t = g.target
        new_t = f"v_ser_{idx}"
        old_pos = g.nodes[old_t].pos or (6.0, 0.0)
        g.add_node(
            NodeSpec(new_t, f"{new_t} (Yeni Hedef)", role="target", pos=(old_pos[0] + 1.5, old_pos[1]))
        )
        g.nodes[old_t].role = "service"
        g.add_edge(EdgeSpec(f"e_ser_{eidx}", old_t, new_t, "Zorunlu seri genişletme adımı", p_minus=p_minus, p_plus=p_plus))
        g.target = new_t
    elif operation == "parallel_extend":
        # Mevcut yollari koruyarak s -> new -> t alternatif yolu ekle
        mid = f"v_par_{idx}"
        s_pos = g.nodes[g.source].pos or (0.0, 0.0)
        t_pos = g.nodes[g.target].pos or (6.0, 0.0)
        g.add_node(
            NodeSpec(mid, f"{mid} (Alt. Yol)", role="service", pos=((s_pos[0] + t_pos[0]) / 2, max(s_pos[1], t_pos[1]) + 1.6))
        )
        g.add_edge(EdgeSpec(f"e_par_{eidx}", g.source, mid, "Alternatif yol 1. adım", p_minus=p_minus, p_plus=p_plus))
        g.add_edge(EdgeSpec(f"e_par_{eidx+1}", mid, g.target, "Alternatif yol 2. adım", p_minus=p_minus, p_plus=p_plus))
    elif operation == "isolated_node":
        nid = f"v_iso_{idx}"
        g.add_node(NodeSpec(nid, f"{nid} (İzole)", role="neutral", pos=(0.5, -2.5)))
    elif operation == "isolated_edge":
        n1 = f"v_isoe1_{idx}"
        n2 = f"v_isoe2_{idx+1}"
        g.add_node(NodeSpec(n1, f"{n1} (İzole)", role="neutral", pos=(2.0, -2.5)))
        g.add_node(NodeSpec(n2, f"{n2} (İzole)", role="neutral", pos=(3.5, -2.5)))
        g.add_edge(EdgeSpec(f"e_iso_{eidx}", n1, n2, "İzole kenar (risk etkisi 0)", p_minus=p_minus, p_plus=p_plus))
    elif operation == "mixed_sp_extend":
        # s -> a paralel + a -> t yeni adim
        mid = f"v_mix_{idx}"
        s_pos = g.nodes[g.source].pos or (0.0, 0.0)
        t_pos = g.nodes[g.target].pos or (6.0, 0.0)
        g.add_node(NodeSpec(mid, f"{mid} (Karma)", role="service", pos=((s_pos[0] + t_pos[0]) / 2, -1.5)))
        g.add_edge(EdgeSpec(f"e_mix_{eidx}", g.source, mid, "Karma dal A", p_minus=p_minus, p_plus=p_plus))
        g.add_edge(EdgeSpec(f"e_mix_{eidx+1}", g.source, mid, "Karma dal B (paralel)", p_minus=p_minus, p_plus=p_plus))
        g.add_edge(EdgeSpec(f"e_mix_{eidx+2}", mid, g.target, "Karma çıkış", p_minus=p_minus, p_plus=p_plus))
    else:
        raise ValueError(f"Bilinmeyen genişletme işlemi: {operation}")

    return g


def compare_four_edge_topologies(
    p_minus: float = 0.30,
    p_plus: float = 0.75,
    kappa: float = 0.40,
) -> pd.DataFrame:
    """Ayni kenar sayisina (|E|=4) sahip iki farkli topolojiyi karsilastirir."""
    from core.canonical_graphs import build_mixed_series_parallel_structures

    structs = build_mixed_series_parallel_structures(p_minus=p_minus, p_plus=p_plus)
    rows = []
    for key, label in [
        ("A", "A: İki 2-kenarlı seri yolun paralel bağlanması"),
        ("B", "B: İki 2-kenarlı paralel grubun seri bağlanması"),
    ]:
        g: AttackGraph = structs[key]["graph"]  # type: ignore[assignment]
        res = compute_common_vs_independent(g, kappa)
        rows.append(
            {
                "Topoloji": label,
                "|V|": len(g.nodes),
                "|E|": len(g.edges),
                "|E_K|": res.e_k_count,
                "R(K=0)": res.r_k0,
                "R(K=1)": res.r_k1,
                "R_common": res.r_common,
                "R_ind": res.r_ind,
                "ΔR": res.delta_r,
                "|ΔR|": res.abs_delta_r,
            }
        )
    return pd.DataFrame(rows)
