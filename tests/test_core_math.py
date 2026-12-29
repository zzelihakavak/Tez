"""Matematiksel cekirdek icin kapsamli birim ve capraz-dogrulama testleri."""

from __future__ import annotations

import math

import numpy as np
import pytest

from core.canonical_graphs import (
    build_mixed_series_parallel_structures,
    build_parallel_graph,
    build_series_graph,
    evaluate_mixed_structure,
    parallel_length_experiment,
    parallel_two_edge_closed_form,
    series_length_experiment,
    series_two_edge_closed_form,
    symmetric_two_edge_comparison,
)
from core.common_event import (
    compute_common_vs_independent,
    kappa_sweep,
    verify_marginal_equivalence,
)
from core.counterexamples import run_all_conjecture_checks
from core.covariance import (
    covariance_matrix,
    covariance_sign_examples,
    pair_covariance_metrics,
)
from core.cyber_extensions import (
    apply_key_isolation_single_k,
    apply_network_segmentation,
    build_default_defense_controls,
    evaluate_multi_key_domains,
)
from core.models import AttackGraph, EdgeSpec, NodeSpec
from core.monte_carlo import run_monte_carlo_comparison
from core.optimization import optimize_budgeted, optimize_penalized
from core.reliability import (
    exact_reliability,
    exact_reliability_bruteforce,
    is_series_parallel_reducible,
    verify_isolated_edge_invariance,
)
from core.reporting import (
    export_excel_workbook,
    export_parameters_json,
    export_results_csv,
    generate_pdf_report,
)
from core.scenario import build_default_corporate_graph
from core.topology import (
    apply_graph_expansion,
    compare_four_edge_topologies,
    critical_edges_analysis,
    minimal_st_cuts,
    path_overlap_matrices,
    simple_st_paths,
)


def _build_directed_bridge_graph() -> AttackGraph:
    """Seri-paralel indirgenemeyen yonlu Wheatstone kopru grafi."""
    g = AttackGraph(source="s", target="t", secondary_target=None, name="Directed Bridge")
    for nid in ("s", "a", "b", "t"):
        g.add_node(NodeSpec(nid, nid))
    g.add_edge(EdgeSpec("e1", "s", "a", "", 0.30, 0.70))
    g.add_edge(EdgeSpec("e2", "s", "b", "", 0.25, 0.65))
    g.add_edge(EdgeSpec("e3", "a", "b", "", 0.40, 0.80))
    g.add_edge(EdgeSpec("e4", "a", "t", "", 0.35, 0.75))
    g.add_edge(EdgeSpec("e5", "b", "t", "", 0.20, 0.60))
    return g


def _build_cyclic_graph() -> AttackGraph:
    """Dongu iceren yonlu graf."""
    g = AttackGraph(source="s", target="t", secondary_target=None, name="Cyclic")
    for nid in ("s", "a", "b", "t"):
        g.add_node(NodeSpec(nid, nid))
    g.add_edge(EdgeSpec("e1", "s", "a", "", 0.40, 0.70))
    g.add_edge(EdgeSpec("e2", "a", "b", "", 0.50, 0.80))
    g.add_edge(EdgeSpec("e3", "b", "a", "", 0.35, 0.60))  # cycle!
    g.add_edge(EdgeSpec("e4", "b", "t", "", 0.45, 0.85))
    g.add_edge(EdgeSpec("e5", "s", "b", "", 0.20, 0.55))
    g.add_edge(EdgeSpec("e6", "a", "t", "", 0.15, 0.45))
    return g


def test_reliability_matches_bruteforce_bridge():
    g = _build_directed_bridge_graph()
    assert not is_series_parallel_reducible(g)
    for probs in (g.p_minus_dict(), g.p_plus_dict(), g.q_marginal_dict(0.4)):
        r_fast = exact_reliability(g, probs)
        r_bf = exact_reliability_bruteforce(g, probs)
        assert math.isclose(r_fast, r_bf, abs_tol=1e-12)


def test_reliability_matches_bruteforce_cyclic():
    g = _build_cyclic_graph()
    for probs in (g.p_minus_dict(), g.p_plus_dict(), g.q_marginal_dict(0.35)):
        r_fast = exact_reliability(g, probs)
        r_bf = exact_reliability_bruteforce(g, probs)
        assert math.isclose(r_fast, r_bf, abs_tol=1e-12)


def test_reliability_matches_bruteforce_corporate_v9_and_v10():
    g = build_default_corporate_graph()
    # v9 icin brute-force siniri icinde (15-18 kenar) karsilastirma
    r_v9_fast = exact_reliability(g, g.q_marginal_dict(0.35), "v0", "v9")
    r_v9_bf = exact_reliability_bruteforce(g, g.q_marginal_dict(0.35), "v0", "v9", max_edges=18)
    assert math.isclose(r_v9_fast, r_v9_bf, abs_tol=1e-11)

    r_v10_fast = exact_reliability(g, g.q_marginal_dict(0.35), "v0", "v10")
    r_v10_bf = exact_reliability_bruteforce(g, g.q_marginal_dict(0.35), "v0", "v10", max_edges=18)
    assert math.isclose(r_v10_fast, r_v10_bf, abs_tol=1e-11)


def test_reliability_edge_cases_and_isolated_invariance():
    g = build_default_corporate_graph()
    inv = verify_isolated_edge_invariance(g, g.q_marginal_dict(0.3))
    assert inv["invariant_holds"]

    assert exact_reliability(g, g.p_minus_dict(), "v0", "v0") == 1.0
    assert exact_reliability(g, g.p_minus_dict(), "v9", "v0") == 0.0

    g_zero = g.copy()
    for e in g_zero.edges.values():
        e.p_minus = 0.0
        e.p_plus = 0.0
    assert exact_reliability(g_zero, g_zero.p_minus_dict()) == 0.0


def test_common_event_boundaries_and_marginals():
    g = build_default_corporate_graph()
    res0 = compute_common_vs_independent(g, kappa=0.0)
    assert math.isclose(res0.r_common, res0.r_k0, abs_tol=1e-12)
    assert math.isclose(res0.r_ind, res0.r_k0, abs_tol=1e-12)
    assert math.isclose(res0.delta_r, 0.0, abs_tol=1e-12)

    res1 = compute_common_vs_independent(g, kappa=1.0)
    assert math.isclose(res1.r_common, res1.r_k1, abs_tol=1e-12)
    assert math.isclose(res1.r_ind, res1.r_k1, abs_tol=1e-12)
    assert math.isclose(res1.delta_r, 0.0, abs_tol=1e-12)

    marg_df = verify_marginal_equivalence(g, kappa=0.37)
    assert marg_df["Eşit mi?"].all()


def test_covariance_identities():
    g = build_default_corporate_graph()
    kappa = 0.42
    e_ids = list(g.edges.keys())
    for i in range(min(6, len(e_ids))):
        for j in range(i + 1, min(6, len(e_ids))):
            m = pair_covariance_metrics(g.edges[e_ids[i]], g.edges[e_ids[j]], kappa)
            assert math.isclose(m["covariance"], m["cov_formula"], abs_tol=1e-12)
            assert math.isclose(m["joint_minus_prod"], m["cov_formula"], abs_tol=1e-12)

    cov_df = covariance_matrix(g, kappa)
    assert np.allclose(cov_df.values, cov_df.values.T, atol=1e-12)

    ex = covariance_sign_examples(kappa=0.3)
    assert ex[0]["Cov(X_e, X_f)"] > 0
    assert ex[1]["Cov(X_e, X_f)"] < 0
    assert math.isclose(ex[2]["Cov(X_e, X_f)"], 0.0, abs_tol=1e-12)


def test_series_parallel_and_symmetric_formulas():
    a, b, c, d, kappa = 0.25, 0.35, 0.70, 0.85, 0.40
    sf = series_two_edge_closed_form(a, b, c, d, kappa)
    pf = parallel_two_edge_closed_form(a, b, c, d, kappa)
    assert sf["abs_error"] < 1e-12
    assert pf["abs_error"] < 1e-12
    assert sf["delta_r_formula"] > 0
    assert pf["delta_r_formula"] < 0
    assert math.isclose(sf["delta_r_formula"], -pf["delta_r_formula"], abs_tol=1e-12)

    gs = build_series_graph([a, b], [c, d])
    gp = build_parallel_graph([a, b], [c, d])
    rs = compute_common_vs_independent(gs, kappa)
    rp = compute_common_vs_independent(gp, kappa)
    assert math.isclose(rs.delta_r, sf["delta_r_formula"], abs_tol=1e-12)
    assert math.isclose(rp.delta_r, pf["delta_r_formula"], abs_tol=1e-12)

    sym = symmetric_two_edge_comparison(0.2, 0.8, 0.3)
    assert math.isclose(sym["series_graph_delta_r"], sym["series_formula_delta_r"], abs_tol=1e-12)
    assert math.isclose(sym["parallel_graph_delta_r"], sym["parallel_formula_delta_r"], abs_tol=1e-12)

    s_len = series_length_experiment([2, 3, 4, 5, 10, 20])
    assert len(s_len) == 6
    assert (s_len["ΔR"] > 0).all()

    p_len = parallel_length_experiment([2, 3, 4, 5, 10, 20])
    assert len(p_len) == 6
    assert (p_len["ΔR"] < 0).all()


def test_mixed_series_parallel_structures():
    structs = build_mixed_series_parallel_structures(p_minus=0.3, p_plus=0.75)
    for key, s in structs.items():
        ev = evaluate_mixed_structure(s, kappa=0.4)
        assert ev["max_error"] < 1e-12, f"Structure {key} failed exact SP match"


def test_topology_paths_cuts_critical_and_expansions():
    g = build_default_corporate_graph()
    paths = simple_st_paths(g, "v0", "v9")
    assert len(paths) > 0
    inter, jacc, _ = path_overlap_matrices(g, "v0", "v9")
    assert inter.shape[0] == len(paths)
    assert np.allclose(np.diag(jacc.values), 1.0)

    cuts = minimal_st_cuts(g, "v0", "v9")
    assert len(cuts) > 0
    assert ["e15"] in cuts  # v8 -> v9 is a size-1 cut!

    crit = critical_edges_analysis(g, 0.35, "v0", "v9")
    crit_map = dict(zip(crit["Kenar"], crit["Topolojik Kritik mi?"]))
    assert crit_map["e15"] is True
    assert crit_map["e14"] is True
    assert crit_map["e1"] is False

    g_iso = apply_graph_expansion(g, "isolated_edge")
    assert math.isclose(
        compute_common_vs_independent(g, 0.35).r_common,
        compute_common_vs_independent(g_iso, 0.35).r_common,
        abs_tol=1e-12,
    )

    cmp_df = compare_four_edge_topologies()
    assert abs(cmp_df.iloc[0]["ΔR"] - cmp_df.iloc[1]["ΔR"]) > 1e-6


def test_cyber_extensions_and_optimization():
    g = build_default_corporate_graph()
    base = compute_common_vs_independent(g, 0.35)
    g_iso, k_iso, info = apply_key_isolation_single_k(g, 0.35, z=1, mode="both", kappa_isolated=0.1)
    assert info["ek_after"] == 0
    assert k_iso == 0.1
    assert compute_common_vs_independent(g_iso, k_iso).r_common < base.r_common

    # Coklu anahtar alani tek alanla eslesmelidir
    ek_map = {e.edge_id: "K1" for e in g.affected_edges()}
    mk = evaluate_multi_key_domains(g, ek_map, {"K1": 0.35})
    assert math.isclose(float(mk["r_multi_key"]), base.r_common, abs_tol=1e-12)

    g_seg = apply_network_segmentation(g, {"e15": 1}, default_factor=0.5)
    assert compute_common_vs_independent(g_seg, 0.35).r_common < base.r_common

    controls = build_default_defense_controls(g)
    opt_b = optimize_budgeted(g, 0.35, controls, budget=55.0)
    assert float(opt_b["best"]["cost"]) <= 55.0 + 1e-12
    assert float(opt_b["best"]["r_common"]) <= base.r_common + 1e-12

    opt_p = optimize_penalized(g, 0.35, controls, lam=0.002)
    assert opt_p["best"] is not None


def test_monte_carlo_100k_accuracy():
    g = build_default_corporate_graph()
    mc = run_monte_carlo_comparison(g, kappa=0.35, n_trials=100_000, seed=123)
    an = mc["analytic"]
    assert mc["err_common"] < 4.5 * mc["se_common"] + 1e-4
    assert mc["err_ind"] < 4.5 * mc["se_ind"] + 1e-4
    assert abs(mc["k1_empirical_freq"] - 0.35) < 0.01
    assert math.isclose(an.r_common - an.r_ind, an.delta_r, abs_tol=1e-12)


def test_counterexamples_and_reporting_exports():
    ce = run_all_conjecture_checks(seed=42)
    assert len(ce) == 7
    assert "YANLIŞ" in ce[0]["status"]
    assert "YANLIŞ" in ce[1]["status"]
    assert "YANLIŞ" in ce[4]["status"]
    assert "YANLIŞ" in ce[5]["status"]
    assert "YANLIŞ" in ce[6]["status"]

    g = build_default_corporate_graph()
    js = export_parameters_json(g, 0.35, seed=42, n_trials=10_000)
    assert b"kappa" in js
    csv_b = export_results_csv(kappa_sweep(g, [0.0, 0.5, 1.0]))
    assert b"Delta_R" in csv_b
    xlsx_b = export_excel_workbook(g, 0.35, seed=42, n_trials=5_000)
    assert len(xlsx_b) > 5_000
    pdf_b = generate_pdf_report(g, 0.35, seed=42, n_trials=5_000)
    assert pdf_b.startswith(b"%PDF")
