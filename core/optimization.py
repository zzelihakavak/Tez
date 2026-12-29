"""Savunma optimizasyonu modulu (temel tez modelinden ayri genisletme).

Iki amac fonksiyonu desteklenir:
  1. Butce kisitli:   min R(G, x)   s.t.  sum_i c_i x_i <= B
  2. Cezalandirilmis: min [R(G, x) + lambda * sum_i c_i x_i]

x_i in {0, 1}: i. savunma kontrolunun secilip secilmedigi.
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Optional

import pandas as pd

from core.common_event import compute_common_vs_independent
from core.cyber_extensions import apply_defense_controls
from core.models import AttackGraph, DefenseControl


def evaluate_control_bundle(
    graph: AttackGraph,
    kappa: float,
    controls: List[DefenseControl],
    selected_ids: List[str],
    source: Optional[str] = None,
    target: Optional[str] = None,
    lam: float = 0.0,
) -> Dict[str, object]:
    """Secili bir savunma paketi icin risk, maliyet ve amac degerini hesaplar."""
    s = source or graph.source
    t = target or graph.target
    total_cost = sum(c.cost for c in controls if c.control_id in selected_ids)
    g_mod, k_mod = apply_defense_controls(graph, kappa, controls, selected_ids)
    res = compute_common_vs_independent(g_mod, k_mod, s, t)
    return {
        "selected_ids": list(selected_ids),
        "selected_names": [c.name for c in controls if c.control_id in selected_ids],
        "cost": total_cost,
        "kappa_after": k_mod,
        "r_common": res.r_common,
        "r_ind": res.r_ind,
        "delta_r": res.delta_r,
        "objective_penalized": res.r_common + lam * total_cost,
    }


def rank_individual_controls(
    graph: AttackGraph,
    kappa: float,
    controls: List[DefenseControl],
    source: Optional[str] = None,
    target: Optional[str] = None,
) -> pd.DataFrame:
    """Her savunma kontrolunun tek basina risk azaltimini ve maliyet-etkinligini hesaplar."""
    s = source or graph.source
    t = target or graph.target
    base = compute_common_vs_independent(graph, kappa, s, t)
    rows = []
    for c in controls:
        ev = evaluate_control_bundle(graph, kappa, controls, [c.control_id], s, t)
        reduction = base.r_common - float(ev["r_common"])
        rows.append(
            {
                "Kontrol ID": c.control_id,
                "Kontrol": c.name,
                "Tür": "Anahtar İzolasyonu" if c.control_type == "key_isolation" else "Ağ Segmentasyonu",
                "Maliyet": c.cost,
                "Hedef Kenarlar": ", ".join(c.target_edges),
                "R_common (Önce)": base.r_common,
                "R_common (Sonra)": ev["r_common"],
                "Risk Azalışı": reduction,
                "Birim Maliyet Başına Azalış": reduction / c.cost if c.cost > 0 else float("inf"),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Risk Azalışı", ascending=False).reset_index(drop=True)
    return df


def optimize_budgeted(
    graph: AttackGraph,
    kappa: float,
    controls: List[DefenseControl],
    budget: float,
    source: Optional[str] = None,
    target: Optional[str] = None,
    use_metric: str = "r_common",
    max_exact_controls: int = 12,
) -> Dict[str, object]:
    """Butce kisitli optimizasyon: min R(G, x)  s.t. sum c_i x_i <= B."""
    s = source or graph.source
    t = target or graph.target
    base = compute_common_vs_independent(graph, kappa, s, t)
    m = len(controls)

    best_bundle: Optional[Dict[str, object]] = None
    all_rows = []

    if m <= max_exact_controls:
        for bits in itertools.product((0, 1), repeat=m):
            cost = sum(controls[i].cost for i, b in enumerate(bits) if b)
            if cost > budget + 1e-12:
                continue
            sel = [controls[i].control_id for i, b in enumerate(bits) if b]
            ev = evaluate_control_bundle(graph, kappa, controls, sel, s, t)
            metric_val = float(ev[use_metric])
            all_rows.append(
                {
                    "Kontrol Sayısı": len(sel),
                    "Seçilenler": ", ".join(ev["selected_names"]) or "Yok (Başlangıç)",
                    "Maliyet": cost,
                    "R_common": ev["r_common"],
                    "R_ind": ev["r_ind"],
                    "ΔR": ev["delta_r"],
                    "Risk Azalışı": base.r_common - float(ev["r_common"]),
                }
            )
            if best_bundle is None or metric_val < float(best_bundle[use_metric]) - 1e-12 or (
                abs(metric_val - float(best_bundle[use_metric])) <= 1e-12
                and cost < float(best_bundle["cost"])
            ):
                best_bundle = ev
        method = f"Tam Arama (2^{m} kombinasyon)"
    else:
        # Acgozlu (greedy) yaklasim
        selected: List[str] = []
        remaining = list(controls)
        cur_cost = 0.0
        cur_ev = evaluate_control_bundle(graph, kappa, controls, selected, s, t)
        while remaining:
            best_c = None
            best_ratio = 0.0
            best_next_ev = None
            for c in remaining:
                if cur_cost + c.cost > budget + 1e-12:
                    continue
                ev = evaluate_control_bundle(graph, kappa, controls, selected + [c.control_id], s, t)
                gain = float(cur_ev[use_metric]) - float(ev[use_metric])
                ratio = gain / c.cost if c.cost > 0 else gain * 1e9
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_c = c
                    best_next_ev = ev
            if best_c is None or best_next_ev is None:
                break
            selected.append(best_c.control_id)
            remaining.remove(best_c)
            cur_cost += best_c.cost
            cur_ev = best_next_ev
        best_bundle = cur_ev
        method = "Açgözlü Sezgisel (Greedy)"

    df_all = pd.DataFrame(all_rows)
    if not df_all.empty:
        df_all = df_all.sort_values(["R_common", "Maliyet"]).reset_index(drop=True)

    return {
        "method": method,
        "budget": budget,
        "baseline_r_common": base.r_common,
        "baseline_r_ind": base.r_ind,
        "best": best_bundle,
        "risk_reduction": base.r_common - float(best_bundle["r_common"]) if best_bundle else 0.0,
        "feasible_table": df_all,
    }


def optimize_penalized(
    graph: AttackGraph,
    kappa: float,
    controls: List[DefenseControl],
    lam: float,
    source: Optional[str] = None,
    target: Optional[str] = None,
    max_exact_controls: int = 12,
) -> Dict[str, object]:
    """Cezalandirilmis amac: min [R_common(G, x) + lambda * sum c_i x_i]."""
    s = source or graph.source
    t = target or graph.target
    base = compute_common_vs_independent(graph, kappa, s, t)
    m = len(controls)
    if m > max_exact_controls:
        raise ValueError(f"Cezalandırılmış tam arama en fazla {max_exact_controls} kontrol destekler.")

    best_bundle: Optional[Dict[str, object]] = None
    rows = []
    for bits in itertools.product((0, 1), repeat=m):
        sel = [controls[i].control_id for i, b in enumerate(bits) if b]
        ev = evaluate_control_bundle(graph, kappa, controls, sel, s, t, lam=lam)
        rows.append(
            {
                "Kontrol Sayısı": len(sel),
                "Seçilenler": ", ".join(ev["selected_names"]) or "Yok (Başlangıç)",
                "Maliyet": ev["cost"],
                "R_common": ev["r_common"],
                "Amaç (R + λ·C)": ev["objective_penalized"],
            }
        )
        if best_bundle is None or float(ev["objective_penalized"]) < float(best_bundle["objective_penalized"]) - 1e-12:
            best_bundle = ev

    df = pd.DataFrame(rows).sort_values("Amaç (R + λ·C)").reset_index(drop=True)
    return {
        "lambda": lam,
        "baseline_r_common": base.r_common,
        "best": best_bundle,
        "table": df,
    }
