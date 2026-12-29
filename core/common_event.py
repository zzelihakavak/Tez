"""Ortak kriptografik anahtar olayi K, bagimsiz model ve Delta R hesaplamalari.

Temel formuller:
  - p_e^- = P(X_e = 1 | K = 0)
  - p_e^+ = P(X_e = 1 | K = 1)
  - P(K = 1) = kappa, P(K = 0) = 1 - kappa
  - R_common = (1 - kappa) * R(G, p^-) + kappa * R(G, p^+)
  - q_e = (1 - kappa) * p_e^- + kappa * p_e^+
  - R_ind = R(G, q)
  - Delta R = R_common - R_ind
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from core.models import AttackGraph, CommonEventResult, validate_probability
from core.reliability import exact_reliability, exact_reliability_with_info


def compute_conditional_risks(
    graph: AttackGraph,
    source: Optional[str] = None,
    target: Optional[str] = None,
) -> Dict[str, float]:
    """K = 0 ve K = 1 kosullu hedefe erisim risklerini ayri ayri hesaplar."""
    s = source or graph.source
    t = target or graph.target
    r_k0, m0 = exact_reliability_with_info(graph, graph.p_minus_dict(), s, t)
    r_k1, m1 = exact_reliability_with_info(graph, graph.p_plus_dict(), s, t)
    return {
        "r_k0": r_k0,
        "r_k1": r_k1,
        "method_k0": m0,
        "method_k1": m1,
    }


def compute_marginal_probabilities(graph: AttackGraph, kappa: float) -> Dict[str, float]:
    """Her kenar icin marjinal basari olasiligi q_e = (1 - kappa) p_e^- + kappa p_e^+."""
    return graph.q_marginal_dict(kappa)


def compute_common_vs_independent(
    graph: AttackGraph,
    kappa: float,
    source: Optional[str] = None,
    target: Optional[str] = None,
) -> CommonEventResult:
    """Ortak olayli model (R_common), bagimsiz model (R_ind) ve Delta R hesabini yapar."""
    validate_probability(kappa, "kappa")
    s = source or graph.source
    t = target or graph.target

    p_minus = graph.p_minus_dict()
    p_plus = graph.p_plus_dict()
    q_marg = compute_marginal_probabilities(graph, kappa)

    r_k0, m0 = exact_reliability_with_info(graph, p_minus, s, t)
    r_k1, m1 = exact_reliability_with_info(graph, p_plus, s, t)
    r_common = (1.0 - kappa) * r_k0 + kappa * r_k1
    r_ind, m_ind = exact_reliability_with_info(graph, q_marg, s, t)

    delta_r = r_common - r_ind
    return CommonEventResult(
        source=s,
        target=t,
        kappa=float(kappa),
        r_k0=float(r_k0),
        r_k1=float(r_k1),
        r_common=float(r_common),
        r_ind=float(r_ind),
        delta_r=float(delta_r),
        abs_delta_r=float(abs(delta_r)),
        q_marginal=q_marg,
        e_k_count=len(graph.affected_edges()),
        total_edges=len(graph.edges),
        total_nodes=len(graph.nodes),
        method_used=f"K0: {m0} | K1: {m1} | Ind: {m_ind}",
    )


def verify_marginal_equivalence(graph: AttackGraph, kappa: float) -> pd.DataFrame:
    """Ortak olayli model ile bagimsiz modelin marjinal kenar olasiliklarini dogrular.

    Ortak olayli modelde marjinal olasilik:
      P_common(X_e = 1) = (1 - kappa) * P(X_e=1|K=0) + kappa * P(X_e=1|K=1)
    Bagimsiz modelde marjinal olasilik:
      P_ind(X_e = 1) = q_e
    """
    validate_probability(kappa, "kappa")
    rows: List[Dict[str, object]] = []
    for eid, e in graph.edges.items():
        p_common_marg = (1.0 - kappa) * e.p_minus + kappa * e.p_plus
        q_e = e.marginal_prob(kappa)
        diff = abs(p_common_marg - q_e)
        rows.append(
            {
                "Kenar": eid,
                "Kaynak → Hedef": f"{e.source} → {e.target}",
                "p_e⁻": e.p_minus,
                "p_e⁺": e.p_plus,
                "P_common(X_e=1)": p_common_marg,
                "q_e (Bağımsız)": q_e,
                "|Fark|": diff,
                "Eşit mi?": diff < 1e-12,
                "E_K İçinde mi?": e.affected_by_k,
            }
        )
    return pd.DataFrame(rows)


def compare_multiple_targets(
    graph: AttackGraph,
    kappa: float,
    targets: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Birden fazla hedef dugum icin (orn. v9 ve v10) risk karsilastirmasi."""
    if targets is None:
        targets = [graph.target]
        if graph.secondary_target and graph.secondary_target in graph.nodes:
            targets.append(graph.secondary_target)

    rows = []
    for t in targets:
        if t not in graph.nodes:
            continue
        res = compute_common_vs_independent(graph, kappa, source=graph.source, target=t)
        rows.append(
            {
                "Hedef Düğüm": t,
                "Açıklama": graph.nodes[t].label.replace("\n", " "),
                "R(K=0)": res.r_k0,
                "R(K=1)": res.r_k1,
                "R_common": res.r_common,
                "R_ind": res.r_ind,
                "ΔR": res.delta_r,
                "|ΔR|": res.abs_delta_r,
            }
        )
    return pd.DataFrame(rows)


def kappa_sweep(
    graph: AttackGraph,
    kappa_values: List[float],
    source: Optional[str] = None,
    target: Optional[str] = None,
) -> pd.DataFrame:
    """Verilen kappa degerleri icin R_common, R_ind ve Delta R serisini hesaplar.

    Performans notu: R(G, p^-) ve R(G, p^+) kappa'dan bagimsiz oldugu icin bir kez hesaplanir.
    """
    s = source or graph.source
    t = target or graph.target
    r_k0 = exact_reliability(graph, graph.p_minus_dict(), s, t)
    r_k1 = exact_reliability(graph, graph.p_plus_dict(), s, t)

    rows = []
    for k in kappa_values:
        k = validate_probability(k, "kappa")
        r_c = (1.0 - k) * r_k0 + k * r_k1
        q = compute_marginal_probabilities(graph, k)
        r_i = exact_reliability(graph, q, s, t)
        dr = r_c - r_i
        rows.append(
            {
                "kappa": k,
                "R_k0": r_k0,
                "R_k1": r_k1,
                "R_common": r_c,
                "R_ind": r_i,
                "Delta_R": dr,
                "abs_Delta_R": abs(dr),
            }
        )
    return pd.DataFrame(rows)
