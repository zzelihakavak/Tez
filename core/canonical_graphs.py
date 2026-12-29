"""Seri, paralel, simetrik ozel durum ve karma seri-paralel graf modelleri.

Icerik:
  - Bolum 11: 2 kenarli ve n kenarli (2, 3, 4, 5, 10, 20) seri graflar
  - Bolum 12: 2 kenarli ve n kenarli paralel graflar
  - Bolum 13: Simetrik ozel durum: DeltaR_series = kappa(1-kappa)(p1-p0)^2,
              DeltaR_parallel = -kappa(1-kappa)(p1-p0)^2
  - Bolum 14: Karma seri-paralel yapilar A, B, C, D, E ve ozyinelemeli SP hesabi
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pandas as pd

from core.common_event import compute_common_vs_independent
from core.models import AttackGraph, EdgeSpec, NodeSpec, validate_probability
from core.reliability import evaluate_sp_tree, exact_reliability


def build_series_graph(
    p_minus_list: List[float],
    p_plus_list: List[float],
    name: str = "Seri Graf",
) -> AttackGraph:
    """n kenarli yonlu seri graf olusturur: v0 -> v1 -> ... -> vn."""
    n = len(p_minus_list)
    if n < 1 or len(p_plus_list) != n:
        raise ValueError("p_minus_list ve p_plus_list eşit uzunlukta ve boş olmamalıdır.")
    g = AttackGraph(source="v0", target=f"v{n}", secondary_target=None, name=name)
    for i in range(n + 1):
        role = "attacker" if i == 0 else ("target" if i == n else "service")
        g.add_node(NodeSpec(f"v{i}", f"v{i}", role=role, pos=(float(i) * 1.5, 0.0)))
    for i in range(n):
        g.add_edge(
            EdgeSpec(
                f"e{i+1}",
                f"v{i}",
                f"v{i+1}",
                f"Seri saldırı adımı {i+1}",
                p_minus=validate_probability(p_minus_list[i], f"p_minus[{i}]"),
                p_plus=validate_probability(p_plus_list[i], f"p_plus[{i}]"),
            )
        )
    return g


def build_parallel_graph(
    p_minus_list: List[float],
    p_plus_list: List[float],
    name: str = "Paralel Graf",
) -> AttackGraph:
    """n kenarli yonlu paralel graf olusturur (v0 -> v1 uzerinde n paralel kenar)."""
    n = len(p_minus_list)
    if n < 1 or len(p_plus_list) != n:
        raise ValueError("p_minus_list ve p_plus_list eşit uzunlukta ve boş olmamalıdır.")
    g = AttackGraph(source="s", target="t", secondary_target=None, name=name)
    g.add_node(NodeSpec("s", "s (Başlangıç)", role="attacker", pos=(0.0, 0.0)))
    g.add_node(NodeSpec("t", "t (Hedef)", role="target", pos=(4.0, 0.0)))
    for i in range(n):
        g.add_edge(
            EdgeSpec(
                f"e{i+1}",
                "s",
                "t",
                f"Paralel saldırı yolu {i+1}",
                p_minus=validate_probability(p_minus_list[i], f"p_minus[{i}]"),
                p_plus=validate_probability(p_plus_list[i], f"p_plus[{i}]"),
            )
        )
    return g


def series_two_edge_closed_form(a: float, b: float, c: float, d: float, kappa: float) -> Dict[str, float]:
    """2 kenarli seri graf kapali form hesabi.

    K=0: a, b  |  K=1: c, d
    R_common = (1-kappa)*a*b + kappa*c*d
    R_ind    = [(1-kappa)*a + kappa*c] * [(1-kappa)*b + kappa*d]
    Delta_R  = kappa*(1-kappa)*(a-c)*(b-d)
    """
    for val, nm in [(a, "a"), (b, "b"), (c, "c"), (d, "d"), (kappa, "kappa")]:
        validate_probability(val, nm)
    q1 = (1.0 - kappa) * a + kappa * c
    q2 = (1.0 - kappa) * b + kappa * d
    r_k0 = a * b
    r_k1 = c * d
    r_common = (1.0 - kappa) * r_k0 + kappa * r_k1
    r_ind = q1 * q2
    delta_r_formula = kappa * (1.0 - kappa) * (a - c) * (b - d)
    delta_r_diff = r_common - r_ind
    return {
        "q1": q1,
        "q2": q2,
        "r_k0": r_k0,
        "r_k1": r_k1,
        "r_common": r_common,
        "r_ind": r_ind,
        "delta_r_formula": delta_r_formula,
        "delta_r_diff": delta_r_diff,
        "abs_error": abs(delta_r_formula - delta_r_diff),
    }


def parallel_two_edge_closed_form(a: float, b: float, c: float, d: float, kappa: float) -> Dict[str, float]:
    """2 kenarli paralel graf kapali form hesabi.

    K=0: a, b  |  K=1: c, d
    R_common = (1-kappa)*[1-(1-a)(1-b)] + kappa*[1-(1-c)(1-d)]
    R_ind    = 1 - (1-q1)(1-q2)
    Delta_R  = -kappa*(1-kappa)*(a-c)*(b-d)
    """
    for val, nm in [(a, "a"), (b, "b"), (c, "c"), (d, "d"), (kappa, "kappa")]:
        validate_probability(val, nm)
    q1 = (1.0 - kappa) * a + kappa * c
    q2 = (1.0 - kappa) * b + kappa * d
    r_k0 = 1.0 - (1.0 - a) * (1.0 - b)
    r_k1 = 1.0 - (1.0 - c) * (1.0 - d)
    r_common = (1.0 - kappa) * r_k0 + kappa * r_k1
    r_ind = 1.0 - (1.0 - q1) * (1.0 - q2)
    delta_r_formula = -kappa * (1.0 - kappa) * (a - c) * (b - d)
    delta_r_diff = r_common - r_ind
    return {
        "q1": q1,
        "q2": q2,
        "r_k0": r_k0,
        "r_k1": r_k1,
        "r_common": r_common,
        "r_ind": r_ind,
        "delta_r_formula": delta_r_formula,
        "delta_r_diff": delta_r_diff,
        "abs_error": abs(delta_r_formula - delta_r_diff),
    }


def symmetric_two_edge_comparison(p0: float, p1: float, kappa: float) -> Dict[str, float]:
    """Simetrik ozel durum: p_e^- = p0, p_e^+ = p1 iki kenar icin seri ve paralel."""
    validate_probability(p0, "p0")
    validate_probability(p1, "p1")
    validate_probability(kappa, "kappa")
    q = (1.0 - kappa) * p0 + kappa * p1
    theoretical = kappa * (1.0 - kappa) * ((p1 - p0) ** 2)

    s_res = series_two_edge_closed_form(p0, p0, p1, p1, kappa)
    p_res = parallel_two_edge_closed_form(p0, p0, p1, p1, kappa)

    gs = build_series_graph([p0, p0], [p1, p1], "Simetrik Seri")
    gp = build_parallel_graph([p0, p0], [p1, p1], "Simetrik Paralel")
    gs_sim = compute_common_vs_independent(gs, kappa)
    gp_sim = compute_common_vs_independent(gp, kappa)

    return {
        "p0": p0,
        "p1": p1,
        "kappa": kappa,
        "q": q,
        "p1_minus_p0": p1 - p0,
        "series_formula_delta_r": theoretical,
        "series_closed_delta_r": s_res["delta_r_diff"],
        "series_graph_delta_r": gs_sim.delta_r,
        "series_r_common": gs_sim.r_common,
        "series_r_ind": gs_sim.r_ind,
        "parallel_formula_delta_r": -theoretical,
        "parallel_closed_delta_r": p_res["delta_r_diff"],
        "parallel_graph_delta_r": gp_sim.delta_r,
        "parallel_r_common": gp_sim.r_common,
        "parallel_r_ind": gp_sim.r_ind,
    }


def series_length_experiment(
    lengths: Optional[List[int]] = None,
    p_minus: float = 0.45,
    p_plus: float = 0.80,
    kappa: float = 0.35,
) -> pd.DataFrame:
    """Seri kenar sayisini 2, 3, 4, 5, 10, 20 olarak degistirip riskleri hesaplar."""
    if lengths is None:
        lengths = [2, 3, 4, 5, 10, 20]
    validate_probability(p_minus, "p_minus")
    validate_probability(p_plus, "p_plus")
    validate_probability(kappa, "kappa")
    rows = []
    for n in lengths:
        g = build_series_graph([p_minus] * n, [p_plus] * n, f"Seri n={n}")
        res = compute_common_vs_independent(g, kappa)
        rows.append(
            {
                "Kenar Sayısı (n)": n,
                "Düğüm Sayısı |V|": n + 1,
                "R(K=0)": res.r_k0,
                "R(K=1)": res.r_k1,
                "R_common": res.r_common,
                "R_ind": res.r_ind,
                "ΔR": res.delta_r,
                "|ΔR|": res.abs_delta_r,
            }
        )
    return pd.DataFrame(rows)


def parallel_length_experiment(
    lengths: Optional[List[int]] = None,
    p_minus: float = 0.25,
    p_plus: float = 0.70,
    kappa: float = 0.35,
) -> pd.DataFrame:
    """Paralel kenar sayisini degistirip riskleri hesaplar."""
    if lengths is None:
        lengths = [2, 3, 4, 5, 10, 20]
    validate_probability(p_minus, "p_minus")
    validate_probability(p_plus, "p_plus")
    validate_probability(kappa, "kappa")
    rows = []
    for n in lengths:
        g = build_parallel_graph([p_minus] * n, [p_plus] * n, f"Paralel n={n}")
        res = compute_common_vs_independent(g, kappa)
        rows.append(
            {
                "Kenar Sayısı (n)": n,
                "Düğüm Sayısı |V|": 2,
                "R(K=0)": res.r_k0,
                "R(K=1)": res.r_k1,
                "R_common": res.r_common,
                "R_ind": res.r_ind,
                "ΔR": res.delta_r,
                "|ΔR|": res.abs_delta_r,
            }
        )
    return pd.DataFrame(rows)


def build_mixed_series_parallel_structures(
    p_minus: float = 0.30,
    p_plus: float = 0.75,
) -> Dict[str, Dict[str, object]]:
    """Bolum 14'teki A, B, C, D, E karma seri-paralel graflarini ve SP agaclarini uretir."""
    validate_probability(p_minus, "p_minus")
    validate_probability(p_plus, "p_plus")
    structures: Dict[str, Dict[str, object]] = {}

    # A: Iki seri yolun paralel baglanmasi: P(S(e1, e2), S(e3, e4))
    ga = AttackGraph(source="s", target="t", secondary_target=None, name="A: İki Seri Yolun Paralel Bağlanması")
    for nid, lbl, role, pos in [
        ("s", "s", "attacker", (0, 0)),
        ("u1", "u1", "service", (2, 1)),
        ("u2", "u2", "service", (2, -1)),
        ("t", "t", "target", (4, 0)),
    ]:
        ga.add_node(NodeSpec(nid, lbl, role=role, pos=pos))
    for eid, u, v, desc in [
        ("e1", "s", "u1", "Üst seri yol - Adım 1"),
        ("e2", "u1", "t", "Üst seri yol - Adım 2"),
        ("e3", "s", "u2", "Alt seri yol - Adım 1"),
        ("e4", "u2", "t", "Alt seri yol - Adım 2"),
    ]:
        ga.add_edge(EdgeSpec(eid, u, v, desc, p_minus=p_minus, p_plus=p_plus))
    structures["A"] = {
        "title": "A. İki Seri Yolun Paralel Bağlanması",
        "description": "Her biri 2 kenarlı iki ayrı seri saldırı yolunun paralel birleşimi. SP formülü: 1 - (1 - e1·e2)(1 - e3·e4).",
        "graph": ga,
        "sp_expr": ("P", ("S", "e1", "e2"), ("S", "e3", "e4")),
        "components": "Üst seri: (e1, e2) | Alt seri: (e3, e4) | Birleşim: Paralel",
    }

    # B: Iki paralel kenar grubunun seri baglanmasi: S(P(e1, e2), P(e3, e4))
    gb = AttackGraph(source="s", target="t", secondary_target=None, name="B: İki Paralel Grubun Seri Bağlanması")
    for nid, lbl, role, pos in [
        ("s", "s", "attacker", (0, 0)),
        ("m", "m", "auth", (2.5, 0)),
        ("t", "t", "target", (5, 0)),
    ]:
        gb.add_node(NodeSpec(nid, lbl, role=role, pos=pos))
    for eid, u, v, desc in [
        ("e1", "s", "m", "1. aşama alternatif kenar 1"),
        ("e2", "s", "m", "1. aşama alternatif kenar 2"),
        ("e3", "m", "t", "2. aşama alternatif kenar 1"),
        ("e4", "m", "t", "2. aşama alternatif kenar 2"),
    ]:
        gb.add_edge(EdgeSpec(eid, u, v, desc, p_minus=p_minus, p_plus=p_plus))
    structures["B"] = {
        "title": "B. İki Paralel Kenar Grubunun Seri Bağlanması",
        "description": "İki aşamalı savunma; her aşamada 2 paralel geçiş vardır. SP formülü: [1-(1-e1)(1-e2)] · [1-(1-e3)(1-e4)].",
        "graph": gb,
        "sp_expr": ("S", ("P", "e1", "e2"), ("P", "e3", "e4")),
        "components": "1. paralel grup: (e1, e2) | 2. paralel grup: (e3, e4) | Birleşim: Seri",
    }

    # C: Uc alternatif saldiri yoluna sahip graf
    gc = AttackGraph(source="s", target="t", secondary_target=None, name="C: Üç Alternatif Saldırı Yolu")
    for nid, lbl, role, pos in [
        ("s", "s", "attacker", (0, 0)),
        ("a", "a", "entry", (2, 1.5)),
        ("b", "b", "service", (2, 0.0)),
        ("c", "c", "auth", (2, -1.5)),
        ("t", "t", "target", (4, 0)),
    ]:
        gc.add_node(NodeSpec(nid, lbl, role=role, pos=pos))
    for eid, u, v, desc in [
        ("e1", "s", "a", "Yol 1 - Adım 1"),
        ("e2", "a", "t", "Yol 1 - Adım 2"),
        ("e3", "s", "b", "Yol 2 - Adım 1"),
        ("e4", "b", "t", "Yol 2 - Adım 2"),
        ("e5", "s", "c", "Yol 3 - Adım 1"),
        ("e6", "c", "t", "Yol 3 - Adım 2"),
    ]:
        gc.add_edge(EdgeSpec(eid, u, v, desc, p_minus=p_minus, p_plus=p_plus))
    structures["C"] = {
        "title": "C. Üç Alternatif Saldırı Yoluna Sahip Graf",
        "description": "Üç ayrık 2-kenarlı seri yolun paralel bağlanması.",
        "graph": gc,
        "sp_expr": ("P", ("S", "e1", "e2"), ("S", "e3", "e4"), ("S", "e5", "e6")),
        "components": "Paralel 3 seri dal: (e1,e2) || (e3,e4) || (e5,e6)",
    }

    # D: Ortak baslangic kenarindan sonra iki farkli saldiri yoluna ayrilan graf
    gd = AttackGraph(source="s", target="t", secondary_target=None, name="D: Ortak Başlangıç Sonrası İki Yol")
    for nid, lbl, role, pos in [
        ("s", "s", "attacker", (0, 0)),
        ("a", "a", "entry", (1.6, 0)),
        ("b", "b", "service", (3.2, 1.0)),
        ("c", "c", "auth", (3.2, -1.0)),
        ("t", "t", "target", (4.8, 0)),
    ]:
        gd.add_node(NodeSpec(nid, lbl, role=role, pos=pos))
    gd.add_edge(EdgeSpec("e0", "s", "a", "Ortak başlangıç kenarı", p_minus=0.50, p_plus=0.50))
    gd.add_edge(EdgeSpec("e1", "a", "b", "Üst yol 1. adım", p_minus=p_minus, p_plus=p_plus))
    gd.add_edge(EdgeSpec("e2", "b", "t", "Üst yol 2. adım", p_minus=p_minus, p_plus=p_plus))
    gd.add_edge(EdgeSpec("e3", "a", "c", "Alt yol 1. adım", p_minus=p_minus, p_plus=p_plus))
    gd.add_edge(EdgeSpec("e4", "c", "t", "Alt yol 2. adım", p_minus=p_minus, p_plus=p_plus))
    structures["D"] = {
        "title": "D. Ortak Başlangıç Kenarından Sonra İki Yol",
        "description": "Ortak e0 başlangıç kenarı (etkilenmeyen) ve ardından paralel iki seri dal.",
        "graph": gd,
        "sp_expr": ("S", "e0", ("P", ("S", "e1", "e2"), ("S", "e3", "e4"))),
        "components": "Seri: e0 · [ (e1,e2) || (e3,e4) ]",
    }

    # E: Ortak kenar iceren ve farkli hedeflere ulasan saldiri yollari (t1, t2)
    ge = AttackGraph(source="s", target="t1", secondary_target="t2", name="E: Ortak Kenar ve Farklı Hedefler")
    for nid, lbl, role, pos in [
        ("s", "s", "attacker", (0, 0)),
        ("m", "m (Ortak Servis)", "key_mgmt", (2, 0)),
        ("a", "a (DB Yolu)", "auth", (4, 1.0)),
        ("b", "b (Bulut Yolu)", "auth", (4, -1.0)),
        ("t1", "t1 (Veritabanı)", "target", (6, 1.0)),
        ("t2", "t2 (Bulut)", "target_secondary", (6, -1.0)),
    ]:
        ge.add_node(NodeSpec(nid, lbl, role=role, pos=pos))
    ge.add_edge(EdgeSpec("e0", "s", "m", "Ortak kritik geçiş", p_minus=p_minus, p_plus=p_plus))
    ge.add_edge(EdgeSpec("e1", "m", "a", "t1 yol adımı 1", p_minus=p_minus, p_plus=p_plus))
    ge.add_edge(EdgeSpec("e2", "a", "t1", "t1 yol adımı 2", p_minus=0.60, p_plus=0.60))
    ge.add_edge(EdgeSpec("e3", "m", "b", "t2 yol adımı 1", p_minus=p_minus, p_plus=p_plus))
    ge.add_edge(EdgeSpec("e4", "b", "t2", "t2 yol adımı 2", p_minus=0.45, p_plus=0.75))
    structures["E"] = {
        "title": "E. Ortak Kenar İçeren ve Farklı Hedeflere Ulaşan Yollar",
        "description": "Ortak e0 kenarından sonra ayrılan ve iki farklı hedefe (t1 ve t2) giden yapı.",
        "graph": ge,
        "sp_expr": ("S", "e0", "e1", "e2"),
        "sp_expr_t2": ("S", "e0", "e3", "e4"),
        "components": "t1: S(e0, e1, e2) | t2: S(e0, e3, e4)",
    }

    return structures


def evaluate_mixed_structure(
    structure: Dict[str, object],
    kappa: float,
    target: Optional[str] = None,
) -> Dict[str, float]:
    """Karma seri-paralel yapiyi hem ozyinelemeli SP hem exact cozucu ile degerlendirir."""
    g: AttackGraph = structure["graph"]  # type: ignore[assignment]
    t = target or g.target
    sp_expr = (
        structure.get("sp_expr_t2", structure["sp_expr"])
        if target and target == g.secondary_target and "sp_expr_t2" in structure
        else structure["sp_expr"]
    )
    p_minus = g.p_minus_dict()
    p_plus = g.p_plus_dict()
    q_marg = g.q_marginal_dict(kappa)

    r_k0_sp = evaluate_sp_tree(sp_expr, p_minus)
    r_k1_sp = evaluate_sp_tree(sp_expr, p_plus)
    r_common_sp = (1.0 - kappa) * r_k0_sp + kappa * r_k1_sp
    r_ind_sp = evaluate_sp_tree(sp_expr, q_marg)
    delta_r_sp = r_common_sp - r_ind_sp

    exact_res = compute_common_vs_independent(g, kappa, source=g.source, target=t)
    return {
        "r_k0_sp": r_k0_sp,
        "r_k1_sp": r_k1_sp,
        "r_common_sp": r_common_sp,
        "r_ind_sp": r_ind_sp,
        "delta_r_sp": delta_r_sp,
        "r_common_exact": exact_res.r_common,
        "r_ind_exact": exact_res.r_ind,
        "delta_r_exact": exact_res.delta_r,
        "max_error": max(
            abs(r_common_sp - exact_res.r_common),
            abs(r_ind_sp - exact_res.r_ind),
        ),
    }
