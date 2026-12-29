"""Gorsellestirme ve Streamlit arayuz modulleri icin duman (smoke) testleri."""

from __future__ import annotations

import numpy as np

from core.common_event import kappa_sweep
from core.covariance import covariance_matrix
from core.monte_carlo import run_monte_carlo_comparison
from core.scenario import build_default_corporate_graph
from core.topology import minimal_st_cuts
from viz.charts import (
    matplotlib_cov_png,
    matplotlib_kappa_png,
    matplotlib_mc_png,
    plotly_delta_r_curve,
    plotly_heatmap,
    plotly_kappa_risk_curves,
    plotly_mc_convergence,
)
from viz.graph_viz import build_attack_graph_figure


def test_viz_plotly_and_matplotlib_builders():
    g = build_default_corporate_graph()
    kappa = 0.35

    fig_g = build_attack_graph_figure(g, kappa=kappa, show_labels=True, show_marginal_in_label=True)
    assert len(fig_g.data) > 5

    cuts = minimal_st_cuts(g, max_cuts=5, max_size=4)
    fig_cut = build_attack_graph_figure(g, kappa=kappa, highlight_edges=set(cuts[0]))
    assert len(fig_cut.data) > 5

    sw = kappa_sweep(g, np.linspace(0, 1, 11).tolist())
    assert plotly_kappa_risk_curves(sw).data
    assert plotly_delta_r_curve(sw["kappa"], sw["Delta_R"], "κ", "Test").data
    assert matplotlib_kappa_png(sw).startswith(b"\x89PNG")

    cov_df = covariance_matrix(g, kappa)
    assert plotly_heatmap(cov_df, title="Cov").data
    assert matplotlib_cov_png(cov_df).startswith(b"\x89PNG")

    mc = run_monte_carlo_comparison(g, kappa, n_trials=2_000, seed=7)
    assert plotly_mc_convergence(mc["convergence"]).data
    assert matplotlib_mc_png(mc["convergence"]).startswith(b"\x89PNG")


def test_relevant_subgraph_filters_by_source_and_target():
    from core.common_event import compute_common_vs_independent

    g = build_default_corporate_graph()

    sub_v9 = g.relevant_subgraph("v0", "v9")
    assert "v10" not in sub_v9.nodes
    assert not any(e in sub_v9.edges for e in ("e16", "e17", "e18"))
    assert len(sub_v9.edges) == 15

    sub_v10 = g.relevant_subgraph("v0", "v10")
    assert "v8" not in sub_v10.nodes
    assert "v9" not in sub_v10.nodes
    assert not any(e in sub_v10.edges for e in ("e14", "e15"))
    assert all(e in sub_v10.edges for e in ("e16", "e17", "e18"))

    sub_mid = g.relevant_subgraph("v5", "v9")
    assert set(sub_mid.nodes.keys()) == {"v5", "v6", "v7", "v8", "v9"}
    assert set(sub_mid.edges.keys()) == {"e10", "e11", "e12", "e14", "e15"}

    sub_none = g.relevant_subgraph("v9", "v0")
    assert len(sub_none.edges) == 0
    assert set(sub_none.nodes.keys()) == {"v0", "v9"}

    sub_same = g.relevant_subgraph("v0", "v0")
    assert len(sub_same.edges) == 0
    assert set(sub_same.nodes.keys()) == {"v0"}

    # Risk hesabi alt grafta tam grafla ayni olmali
    for s, t in [("v0", "v9"), ("v0", "v10"), ("v5", "v9")]:
        r_full = compute_common_vs_independent(g, 0.35, s, t)
        r_sub = compute_common_vs_independent(g.relevant_subgraph(s, t), 0.35, s, t)
        assert abs(r_full.r_common - r_sub.r_common) < 1e-12
        assert abs(r_full.r_ind - r_sub.r_ind) < 1e-12

    fig_filtered = build_attack_graph_figure(g, kappa=0.35, only_relevant_st=True)
    # Orta nokta hover izindeki customdata yalnizca v9 icin ilgili 15 kenari icermeli
    edge_marker_trace = [tr for tr in fig_filtered.data if tr.name == "Kenar Bilgileri (p⁻/p⁺)"][0]
    assert len(edge_marker_trace.customdata) == 15
    assert "e16" not in edge_marker_trace.customdata


def test_all_ui_modules_import_cleanly():
    import app
    import ui.tabs.group_analysis
    import ui.tabs.group_canonical
    import ui.tabs.group_core
    import ui.tabs.group_cyber
    import ui.tabs.group_topology
    import ui.theme

    assert len(app.TABS) == 20
    assert ui.tabs.group_core.render_tab01_overview
    assert ui.tabs.group_canonical.render_tab07_series
    assert ui.tabs.group_topology.render_tab11_min_cuts
    assert ui.tabs.group_cyber.render_tab17_optimization
    assert ui.tabs.group_analysis.render_tab20_report
