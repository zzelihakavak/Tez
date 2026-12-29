"""Kenarlar arasi kovaryans, ortak basari olasiligi ve bagimlilik analizi.

Formuller:
  - Cov(X_e, X_f) = kappa * (1 - kappa) * (p_e^+ - p_e^-) * (p_f^+ - p_f^-)
  - P(X_e = 1, X_f = 1) = (1 - kappa) * p_e^- * p_f^- + kappa * p_e^+ * p_f^+
  - P(X_e = 1) * P(X_f = 1) = q_e * q_f
  - Dikkat: e != f icin Cov(X_e, X_f) = P(X_e=1, X_f=1) - q_e * q_f.
            e == f icin Var(X_e) = q_e * (1 - q_e).
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from core.models import AttackGraph, EdgeSpec, validate_probability


def edge_variance(edge: EdgeSpec, kappa: float) -> float:
    """Var(X_e) = q_e * (1 - q_e)."""
    q = edge.marginal_prob(kappa)
    return q * (1.0 - q)


def pair_covariance_metrics(e: EdgeSpec, f: EdgeSpec, kappa: float) -> Dict[str, float]:
    """Iki kenar (e, f) icin ortak olasilik, marjinal carpim ve kovaryans hesaplar."""
    validate_probability(kappa, "kappa")
    q_e = e.marginal_prob(kappa)
    q_f = f.marginal_prob(kappa)

    if e.edge_id == f.edge_id:
        p_joint = q_e
        cov = q_e * (1.0 - q_e)
        corr = 1.0 if cov > 0 else 0.0
        formula_cov = cov
    else:
        p_joint = (1.0 - kappa) * e.p_minus * f.p_minus + kappa * e.p_plus * f.p_plus
        cov = p_joint - q_e * q_f
        formula_cov = kappa * (1.0 - kappa) * (e.p_plus - e.p_minus) * (f.p_plus - f.p_minus)
        var_e = q_e * (1.0 - q_e)
        var_f = q_f * (1.0 - q_f)
        denom = math.sqrt(var_e * var_f)
        corr = cov / denom if denom > 1e-15 else 0.0

    return {
        "q_e": q_e,
        "q_f": q_f,
        "joint_prob": p_joint,
        "marginal_product": q_e * q_f,
        "joint_minus_prod": p_joint - q_e * q_f,
        "cov_formula": formula_cov,
        "cov_diff": abs(cov - formula_cov),
        "covariance": cov,
        "correlation": corr,
    }


def covariance_matrix(
    graph: AttackGraph,
    kappa: float,
    include_diagonal_variance: bool = False,
) -> pd.DataFrame:
    """Tum kenar ciftleri icin kovaryans matrisi olusturur.

    include_diagonal_variance=True ise kosegende Var(X_e) = q_e(1-q_e),
    False ise yalnizca ortak olay kaynakli capraz kovaryans terimi
    kappa(1-kappa)(p_e^+-p_e^-)^2 gosterilir.
    """
    validate_probability(kappa, "kappa")
    edge_ids = list(graph.edges.keys())
    n = len(edge_ids)
    mat = np.zeros((n, n), dtype=float)

    for i, eid_i in enumerate(edge_ids):
        e = graph.edges[eid_i]
        for j, eid_j in enumerate(edge_ids):
            f = graph.edges[eid_j]
            if i == j:
                if include_diagonal_variance:
                    mat[i, j] = edge_variance(e, kappa)
                else:
                    mat[i, j] = kappa * (1.0 - kappa) * ((e.p_plus - e.p_minus) ** 2)
            else:
                mat[i, j] = (
                    kappa * (1.0 - kappa) * (e.p_plus - e.p_minus) * (f.p_plus - f.p_minus)
                )

    return pd.DataFrame(mat, index=edge_ids, columns=edge_ids)


def correlation_matrix(graph: AttackGraph, kappa: float) -> pd.DataFrame:
    """Kenarlar arasi Pearson korelasyon matrisini hesaplar."""
    validate_probability(kappa, "kappa")
    edge_ids = list(graph.edges.keys())
    n = len(edge_ids)
    mat = np.zeros((n, n), dtype=float)

    for i, eid_i in enumerate(edge_ids):
        e = graph.edges[eid_i]
        for j, eid_j in enumerate(edge_ids):
            f = graph.edges[eid_j]
            m = pair_covariance_metrics(e, f, kappa)
            mat[i, j] = m["correlation"]

    return pd.DataFrame(mat, index=edge_ids, columns=edge_ids)


def covariance_sign_examples(kappa: float = 0.3) -> List[Dict[str, object]]:
    """Pozitif, negatif ve sifir kovaryans ornekleri dondurur."""
    examples = [
        (
            "Pozitif Kovaryans (Aynı Yönlü Etki)",
            EdgeSpec("e1", "s", "m", "Anahtar ele geçince kolaylaşır (+)", p_minus=0.20, p_plus=0.80),
            EdgeSpec("e2", "m", "t", "Anahtar ele geçince kolaylaşır (+)", p_minus=0.25, p_plus=0.75),
            "Her iki kenar da K=1 durumunda güçlenir: (p_e⁺ - p_e⁻) > 0 ve (p_f⁺ - p_f⁻) > 0.",
        ),
        (
            "Negatif Kovaryans (Ters Yönlü Etki)",
            EdgeSpec("e1", "s", "m", "Anahtar ele geçince kolaylaşır (+)", p_minus=0.20, p_plus=0.80),
            EdgeSpec("e2", "m", "t", "K=1 alarm/karantina nedeniyle zorlaşır (-)", p_minus=0.75, p_plus=0.20),
            "Biri K=1 iken artar, diğeri azalır (ör. tespit/otomatik engelleme): işaretler zıttır.",
        ),
        (
            "Sıfır Kovaryans (En Az Biri E_K Dışında)",
            EdgeSpec("e1", "s", "m", "Ortak anahtardan etkilenir", p_minus=0.20, p_plus=0.80),
            EdgeSpec("e2", "m", "t", "Ortak anahtardan etkilenmez", p_minus=0.50, p_plus=0.50),
            "p_f⁺ = p_f⁻ olduğu için K olayı f kenarını etkilemez; Cov(X_e, X_f) = 0.",
        ),
    ]
    results = []
    for title, e, f, note in examples:
        m = pair_covariance_metrics(e, f, kappa)
        results.append(
            {
                "Örnek": title,
                "p_e⁻": e.p_minus,
                "p_e⁺": e.p_plus,
                "p_f⁻": f.p_minus,
                "p_f⁺": f.p_plus,
                "κ": kappa,
                "Cov(X_e, X_f)": m["covariance"],
                "P(X_e=1, X_f=1)": m["joint_prob"],
                "q_e · q_f": m["marginal_product"],
                "Korelasyon": m["correlation"],
                "Açıklama": note,
            }
        )
    return results


def top_covariance_pairs(
    graph: AttackGraph,
    kappa: float,
    top_k: int = 15,
) -> pd.DataFrame:
    """Mutlak kovaryansi en yuksek farkli kenar ciftlerini listeler."""
    edge_ids = list(graph.edges.keys())
    rows = []
    for i in range(len(edge_ids)):
        for j in range(i + 1, len(edge_ids)):
            e = graph.edges[edge_ids[i]]
            f = graph.edges[edge_ids[j]]
            m = pair_covariance_metrics(e, f, kappa)
            rows.append(
                {
                    "Kenar e": e.edge_id,
                    "Kenar f": f.edge_id,
                    "P(X_e=1, X_f=1)": m["joint_prob"],
                    "q_e · q_f": m["marginal_product"],
                    "Cov(X_e, X_f)": m["covariance"],
                    "|Cov|": abs(m["covariance"]),
                    "Korelasyon": m["correlation"],
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("|Cov|", ascending=False).head(top_k).reset_index(drop=True)
    return df
