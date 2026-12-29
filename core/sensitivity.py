"""Parametre duyarlilik analizi (1D tarama ve 2D isi haritalari)."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from core.canonical_graphs import build_parallel_graph, build_series_graph
from core.common_event import compute_common_vs_independent
from core.models import AttackGraph, validate_probability


def sweep_delta_p(
    graph: AttackGraph,
    kappa: float,
    delta_values: List[float],
    source: Optional[str] = None,
    target: Optional[str] = None,
) -> pd.DataFrame:
    """E_K kenarlarinin p_e^+ - p_e^- farkini olcekleyerek Delta R degisimini inceler."""
    s = source or graph.source
    t = target or graph.target
    rows = []
    for d in delta_values:
        g = graph.copy()
        for e in g.affected_edges():
            e.p_plus = max(0.0, min(1.0, e.p_minus + d))
        res = compute_common_vs_independent(g, kappa, s, t)
        # Ilk etkilenen kenar cifti icin kovaryans ornegi
        ek = g.affected_edges()
        sample_cov = (
            kappa * (1.0 - kappa) * (ek[0].p_plus - ek[0].p_minus) * (ek[1].p_plus - ek[1].p_minus)
            if len(ek) >= 2
            else 0.0
        )
        rows.append(
            {
                "delta_p": d,
                "R_common": res.r_common,
                "R_ind": res.r_ind,
                "Delta_R": res.delta_r,
                "abs_Delta_R": res.abs_delta_r,
                "sample_cov": sample_cov,
            }
        )
    return pd.DataFrame(rows)


def sweep_ek_count(
    graph: AttackGraph,
    kappa: float,
    source: Optional[str] = None,
    target: Optional[str] = None,
) -> pd.DataFrame:
    """Ortak olaydan etkilenen kenar sayisi |E_K| arttikca Delta R degisimini inceler.

    Mevcut E_K kenarlari tek tek aktiflestirilerek (0, 1, 2, ..., |E_K|) olculur.
    """
    s = source or graph.source
    t = target or graph.target
    ek_ids = [e.edge_id for e in graph.affected_edges()]
    rows = []
    for k_cnt in range(len(ek_ids) + 1):
        active = set(ek_ids[:k_cnt])
        g = graph.copy()
        for eid in ek_ids:
            if eid not in active:
                g.edges[eid].p_plus = g.edges[eid].p_minus
        res = compute_common_vs_independent(g, kappa, s, t)
        rows.append(
            {
                "|E_K|": k_cnt,
                "Eklenen Kenar": ek_ids[k_cnt - 1] if k_cnt > 0 else "Yok",
                "R_common": res.r_common,
                "R_ind": res.r_ind,
                "Delta_R": res.delta_r,
                "abs_Delta_R": res.abs_delta_r,
            }
        )
    return pd.DataFrame(rows)


def heatmap_kappa_vs_delta_p(
    topology: str,
    p0: float,
    kappa_grid: np.ndarray,
    delta_p_grid: np.ndarray,
    n_edges: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(kappa, p1 - p0) izgarasi uzerinde Delta R isi haritasi matrisi uretir."""
    z = np.zeros((len(delta_p_grid), len(kappa_grid)), dtype=float)
    for i, dp in enumerate(delta_p_grid):
        p1 = max(0.0, min(1.0, p0 + float(dp)))
        if topology == "series":
            g = build_series_graph([p0] * n_edges, [p1] * n_edges)
        else:
            g = build_parallel_graph([p0] * n_edges, [p1] * n_edges)
        for j, k in enumerate(kappa_grid):
            res = compute_common_vs_independent(g, float(k))
            z[i, j] = res.delta_r
    return kappa_grid, delta_p_grid, z


def heatmap_kappa_vs_seg_factor(
    graph: AttackGraph,
    kappa_grid: np.ndarray,
    seg_factors: np.ndarray,
    target: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(kappa, segmentasyon carpani) uzerinde R_common ve Delta R isi haritalari."""
    t = target or graph.target
    z_rc = np.zeros((len(seg_factors), len(kappa_grid)), dtype=float)
    z_dr = np.zeros((len(seg_factors), len(kappa_grid)), dtype=float)

    for i, sf in enumerate(seg_factors):
        g = graph.copy()
        for e in g.edges.values():
            if e.is_lateral_movement:
                e.p_minus = max(0.0, min(1.0, e.p_minus * float(sf)))
                e.p_plus = max(0.0, min(1.0, e.p_plus * float(sf)))
        for j, k in enumerate(kappa_grid):
            res = compute_common_vs_independent(g, float(k), graph.source, t)
            z_rc[i, j] = res.r_common
            z_dr[i, j] = res.delta_r

    return kappa_grid, seg_factors, z_rc, z_dr


def heatmap_p_minus_vs_p_plus(
    graph: AttackGraph,
    kappa: float,
    pm_grid: np.ndarray,
    pp_grid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tum E_K kenarlari icin ortak (p^-, p^+) izgarasinda Delta R hesaplar."""
    validate_probability(kappa, "kappa")
    z = np.zeros((len(pp_grid), len(pm_grid)), dtype=float)
    ek_ids = [e.edge_id for e in graph.affected_edges()]
    for i, pp in enumerate(pp_grid):
        for j, pm in enumerate(pm_grid):
            g = graph.copy()
            for eid in ek_ids:
                g.edges[eid].p_minus = float(pm)
                g.edges[eid].p_plus = float(pp)
            res = compute_common_vs_independent(g, kappa)
            z[i, j] = res.delta_r
    return pm_grid, pp_grid, z
