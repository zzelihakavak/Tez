"""Vektorlestirilmis Monte Carlo simulasyonu ve istatistiksel dogrulama.

KRITIK MATEMATIKSEL KURAL:
  - ORTAK OLAYLI MODELDE K rassal degiskeni HER SIMULASYON TEKRARINDA
    YALNIZCA BIR KEZ orneklenir: K_i ~ Bernoulli(kappa).
    K_i = 0 ise o tekrardaki TUM kenarlar p_e^- ile,
    K_i = 1 ise o tekrardaki TUM kenarlar p_e^+ ile uretilir.
  - BAGIMSIZ MODELDE her kenar birbirinden bagimsiz Bernoulli(q_e) ile uretilir.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from core.common_event import compute_common_vs_independent
from core.models import AttackGraph, validate_probability
from core.reliability import prune_to_relevant_multidigraph


def _standard_error(p_hat: float, n: int) -> float:
    if n <= 0:
        return 0.0
    return math.sqrt(max(0.0, p_hat * (1.0 - p_hat)) / n)


def _ci_95(p_hat: float, n: int) -> Tuple[float, float]:
    se = _standard_error(p_hat, n)
    z = 1.959963984540054
    return (max(0.0, p_hat - z * se), min(1.0, p_hat + z * se))


def _prepare_reachability_arrays(
    graph: AttackGraph,
    source: str,
    target: str,
) -> Tuple[List[str], int, int, List[Tuple[int, int, float, float]], bool]:
    """Ilgili s-t alt grafi icin hizli vektorlestirilmis kenar listesi hazirlar."""
    if source == target:
        return [source], 0, 0, [], True
    if source not in graph.nodes or target not in graph.nodes:
        return [], -1, -1, [], False

    # Olasilik > 0 olabilecek tum kenarlarla ilgili alt grafi al
    max_probs = {eid: max(e.p_minus, e.p_plus) for eid, e in graph.edges.items()}
    dg_rel, kept_eids, _ = prune_to_relevant_multidigraph(graph, max_probs, source, target)
    if dg_rel.number_of_nodes() == 0:
        return [], -1, -1, [], False

    nodes = sorted(dg_rel.nodes())
    is_dag = nx.is_directed_acyclic_graph(dg_rel)
    if is_dag:
        # Topolojik sira ile tek geciste ulasilabilirlik
        nodes = list(nx.topological_sort(dg_rel))

    node_idx = {n: i for i, n in enumerate(nodes)}
    s_idx = node_idx[source]
    t_idx = node_idx[target]

    # Kenarlari (u_idx, v_idx, p_minus, p_plus) olarak duzenle
    # DAG ise u_idx sirasiyla siralayarak tek geciste tamamla
    edge_items = []
    for eid in kept_eids:
        e = graph.edges[eid]
        if e.source in node_idx and e.target in node_idx and e.source != e.target:
            edge_items.append((node_idx[e.source], node_idx[e.target], e.p_minus, e.p_plus))
    if is_dag:
        edge_items.sort(key=lambda item: (item[0], item[1]))

    return nodes, s_idx, t_idx, edge_items, is_dag


def _batched_reachability(
    edge_active: np.ndarray,
    edge_uv: List[Tuple[int, int]],
    n_nodes: int,
    s_idx: int,
    t_idx: int,
    is_dag: bool,
) -> np.ndarray:
    """(batch, n_edges) bool matrisi icin s->t erisilebilirlik bool vektoru dondurur."""
    batch_size = edge_active.shape[0]
    reached = np.zeros((batch_size, n_nodes), dtype=bool)
    reached[:, s_idx] = True

    if is_dag:
        for ei, (u, v) in enumerate(edge_uv):
            # reached[:, v] |= reached[:, u] & edge_active[:, ei]
            np.logical_or(
                reached[:, v],
                reached[:, u] & edge_active[:, ei],
                out=reached[:, v],
            )
    else:
        for _ in range(n_nodes - 1):
            prev = reached.copy()
            for ei, (u, v) in enumerate(edge_uv):
                np.logical_or(
                    reached[:, v],
                    reached[:, u] & edge_active[:, ei],
                    out=reached[:, v],
                )
            if np.array_equal(reached, prev):
                break

    return reached[:, t_idx]


def run_monte_carlo_comparison(
    graph: AttackGraph,
    kappa: float,
    n_trials: int = 100_000,
    seed: int = 42,
    source: Optional[str] = None,
    target: Optional[str] = None,
    batch_size: int = 50_000,
    convergence_points: int = 25,
) -> Dict[str, object]:
    """Ortak olayli ve bagimsiz modeller icin Monte Carlo simulasyonu calistirir."""
    validate_probability(kappa, "kappa")
    if n_trials < 100:
        raise ValueError("Monte Carlo tekrar sayısı en az 100 olmalıdır.")
    s = source or graph.source
    t = target or graph.target

    analytic = compute_common_vs_independent(graph, kappa, s, t)
    nodes, s_idx, t_idx, edge_items, is_dag = _prepare_reachability_arrays(graph, s, t)

    if s == t or not nodes or not edge_items:
        val = 1.0 if s == t else 0.0
        conv_n = np.unique(np.geomspace(50, n_trials, num=min(convergence_points, n_trials), dtype=int))
        conv_df = pd.DataFrame(
            {
                "N": conv_n,
                "MC_common": val,
                "MC_ind": val,
                "MC_Delta_R": 0.0,
                "Analytic_common": analytic.r_common,
                "Analytic_ind": analytic.r_ind,
                "Analytic_Delta_R": analytic.delta_r,
            }
        )
        return {
            "n_trials": n_trials,
            "seed": seed,
            "kappa": kappa,
            "analytic": analytic,
            "mc_r_common": val,
            "mc_r_ind": val,
            "mc_delta_r": 0.0,
            "se_common": 0.0,
            "se_ind": 0.0,
            "ci_common": (val, val),
            "ci_ind": (val, val),
            "mc_r_k0": val,
            "mc_r_k1": val,
            "k1_empirical_freq": kappa,
            "err_common": abs(val - analytic.r_common),
            "err_ind": abs(val - analytic.r_ind),
            "err_delta_r": abs(0.0 - analytic.delta_r),
            "convergence": conv_df,
        }

    rng = np.random.default_rng(seed)
    n_nodes = len(nodes)
    n_edges = len(edge_items)
    edge_uv = [(u, v) for u, v, _, _ in edge_items]
    p_minus = np.array([pm for _, _, pm, _ in edge_items], dtype=float)
    p_plus = np.array([pp for _, _, _, pp in edge_items], dtype=float)
    q_marg = (1.0 - kappa) * p_minus + kappa * p_plus

    # Yakinlama orneklem noktalari
    sample_points = sorted(
        set(
            int(x)
            for x in np.geomspace(min(100, n_trials), n_trials, num=convergence_points)
        )
        | {n_trials}
    )
    sp_idx = 0

    done = 0
    sum_common = 0
    sum_ind = 0
    sum_k1 = 0
    sum_k1_hit = 0
    sum_k0_hit = 0
    conv_rows: List[Dict[str, float]] = []

    while done < n_trials:
        cur_b = min(batch_size, n_trials - done)

        # ---- 1. ORTAK OLAYLI MODEL ----
        # Her simulasyon tekrarinda K YALNIZCA BIR KEZ orneklenir!
        k_vec = rng.random(cur_b) < kappa  # (cur_b,) bool
        probs_common = np.where(k_vec[:, None], p_plus[None, :], p_minus[None, :])
        active_common = rng.random((cur_b, n_edges)) < probs_common
        hit_common = _batched_reachability(active_common, edge_uv, n_nodes, s_idx, t_idx, is_dag)

        # ---- 2. BAGIMSIZ MODEL ----
        active_ind = rng.random((cur_b, n_edges)) < q_marg[None, :]
        hit_ind = _batched_reachability(active_ind, edge_uv, n_nodes, s_idx, t_idx, is_dag)

        # Yakinlama kaydi icin birikimli toplamlar
        cs_common = np.cumsum(hit_common, dtype=np.int64)
        cs_ind = np.cumsum(hit_ind, dtype=np.int64)

        while sp_idx < len(sample_points) and sample_points[sp_idx] <= done + cur_b:
            local_i = sample_points[sp_idx] - done - 1
            n_now = sample_points[sp_idx]
            rc_now = (sum_common + int(cs_common[local_i])) / n_now
            ri_now = (sum_ind + int(cs_ind[local_i])) / n_now
            conv_rows.append(
                {
                    "N": n_now,
                    "MC_common": rc_now,
                    "MC_ind": ri_now,
                    "MC_Delta_R": rc_now - ri_now,
                    "Analytic_common": analytic.r_common,
                    "Analytic_ind": analytic.r_ind,
                    "Analytic_Delta_R": analytic.delta_r,
                    "SE_common": _standard_error(rc_now, n_now),
                    "SE_ind": _standard_error(ri_now, n_now),
                }
            )
            sp_idx += 1

        sum_common += int(cs_common[-1])
        sum_ind += int(cs_ind[-1])
        k1_count = int(k_vec.sum())
        sum_k1 += k1_count
        sum_k1_hit += int((hit_common & k_vec).sum())
        sum_k0_hit += int((hit_common & ~k_vec).sum())
        done += cur_b

    mc_r_common = sum_common / n_trials
    mc_r_ind = sum_ind / n_trials
    mc_delta_r = mc_r_common - mc_r_ind
    mc_r_k1 = (sum_k1_hit / sum_k1) if sum_k1 > 0 else float("nan")
    sum_k0 = n_trials - sum_k1
    mc_r_k0 = (sum_k0_hit / sum_k0) if sum_k0 > 0 else float("nan")

    return {
        "n_trials": n_trials,
        "seed": seed,
        "kappa": kappa,
        "analytic": analytic,
        "mc_r_common": mc_r_common,
        "mc_r_ind": mc_r_ind,
        "mc_delta_r": mc_delta_r,
        "se_common": _standard_error(mc_r_common, n_trials),
        "se_ind": _standard_error(mc_r_ind, n_trials),
        "ci_common": _ci_95(mc_r_common, n_trials),
        "ci_ind": _ci_95(mc_r_ind, n_trials),
        "mc_r_k0": mc_r_k0,
        "mc_r_k1": mc_r_k1,
        "k1_empirical_freq": sum_k1 / n_trials,
        "err_common": abs(mc_r_common - analytic.r_common),
        "err_ind": abs(mc_r_ind - analytic.r_ind),
        "err_delta_r": abs(mc_delta_r - analytic.delta_r),
        "convergence": pd.DataFrame(conv_rows),
    }
