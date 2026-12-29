"""Sekmeler 7-9: Seri Graf, Paralel Graf ve Karma Seri-Paralel Graflar."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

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
from core.common_event import compute_common_vs_independent
from ui.theme import render_formula_note
from viz.charts import plotly_delta_r_curve, plotly_heatmap
from viz.graph_viz import build_attack_graph_figure


def render_tab07_series(kappa: float) -> None:
    st.header("7. Seri Graf Analizi ve Simetrik Özel Durum")
    render_formula_note(
        "İki Kenarlı Seri Graf",
        r"""
        \begin{aligned}
        R_{\mathrm{common,series}} &= (1-\kappa)\,ab + \kappa\,cd \\
        R_{\mathrm{ind,series}} &= [(1-\kappa)a+\kappa c]\,[(1-\kappa)b+\kappa d] \\
        \Delta R_{\mathrm{series}} &= \kappa(1-\kappa)(a-c)(b-d)
        \end{aligned}
        """,
        "c ≥ a ve d ≥ b olduğunda (a−c)(b−d) ≥ 0 olduğundan ΔR_series ≥ 0 olur.",
    )

    c1, c2, c3, c4 = st.columns(4)
    a = c1.slider("a = p₁⁻ (K=0)", 0.0, 1.0, 0.25, 0.01, key="ser_a")
    b = c2.slider("b = p₂⁻ (K=0)", 0.0, 1.0, 0.35, 0.01, key="ser_b")
    c = c3.slider("c = p₁⁺ (K=1)", 0.0, 1.0, 0.75, 0.01, key="ser_c")
    d = c4.slider("d = p₂⁺ (K=1)", 0.0, 1.0, 0.85, 0.01, key="ser_d")

    cf = series_two_edge_closed_form(a, b, c, d, kappa)
    gs = build_series_graph([a, b], [c, d], "2-Kenarlı Seri Graf")
    sim = compute_common_vs_independent(gs, kappa)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R_common (Simülasyon)", f"{sim.r_common:.6f}")
    m2.metric("R_ind (Simülasyon)", f"{sim.r_ind:.6f}")
    m3.metric("ΔR (Formül)", f"{cf['delta_r_formula']:+.6f}")
    m4.metric("Cebirsel − Sim. Hatası", f"{abs(cf['delta_r_formula'] - sim.delta_r):.2e}")

    if c >= a and d >= b:
        st.success("c ≥ a ve d ≥ b koşulu sağlanıyor: ΔR_series ≥ 0 doğrulandı.")
    else:
        st.info("Ters veya karma yönlü değişim seçildi: işaret (a−c)(b−d) çarpımına göre belirlenir.")

    st.plotly_chart(build_attack_graph_figure(gs, kappa=kappa, height=260), use_container_width=True)

    st.subheader("Seri Kenar Sayısı Deneyi (n = 2, 3, 4, 5, 10, 20)")
    col_p1, col_p2 = st.columns(2)
    sp_m = col_p1.slider("Ortak kenar p⁻", 0.0, 1.0, 0.45, 0.01, key="ser_len_pm")
    sp_p = col_p2.slider("Ortak kenar p⁺", 0.0, 1.0, 0.80, 0.01, key="ser_len_pp")
    df_len = series_length_experiment([2, 3, 4, 5, 10, 20], p_minus=sp_m, p_plus=sp_p, kappa=kappa)
    st.dataframe(df_len, use_container_width=True, hide_index=True)
    st.plotly_chart(plotly_delta_r_curve(df_len["Kenar Sayısı (n)"], df_len["ΔR"], "Seri Kenar Sayısı (n)", "Seri Uzunluğa Göre ΔR Değişimi", color="#dc2626"), use_container_width=True)

    st.subheader("Simetrik Özel Durum: ΔR_series = κ(1−κ)(p₁−p₀)²")
    sc1, sc2 = st.columns(2)
    p0 = sc1.slider("p₀ (K=0)", 0.0, 1.0, 0.25, 0.01, key="sym_s_p0")
    p1 = sc2.slider("p₁ (K=1)", 0.0, 1.0, 0.80, 0.01, key="sym_s_p1")
    sym = symmetric_two_edge_comparison(p0, p1, kappa)
    st.write(
        f"**Formül:** `{sym['series_formula_delta_r']:+.6f}` | **Graf Hesabı:** `{sym['series_graph_delta_r']:+.6f}` | "
        f"**Paralel Karşılaştırma:** `{sym['parallel_graph_delta_r']:+.6f}`"
    )
    kg = np.linspace(0, 1, 21)
    dpg = np.linspace(-0.5, 0.7, 25)
    z = np.array([[k * (1 - k) * (dp ** 2) for k in kg] for dp in dpg])
    st.plotly_chart(plotly_heatmap(z, x=kg, y=dpg, title="Simetrik Seri ΔR Isı Haritası (κ × (p₁−p₀))", xlabel="κ", ylabel="p₁ − p₀", colorscale="Reds", zmid=None, height=340), use_container_width=True)


def render_tab08_parallel(kappa: float) -> None:
    st.header("8. Paralel Graf Analizi ve Seri ile Karşılaştırma")
    render_formula_note(
        "İki Kenarlı Paralel Graf",
        r"""
        \begin{aligned}
        R_{\mathrm{common,parallel}} &= (1-\kappa)\,[1-(1-a)(1-b)] + \kappa\,[1-(1-c)(1-d)] \\
        R_{\mathrm{ind,parallel}} &= 1-(1-q_1)(1-q_2) \\
        \Delta R_{\mathrm{parallel}} &= -\kappa(1-\kappa)(a-c)(b-d) = -\Delta R_{\mathrm{series}}
        \end{aligned}
        """,
        "Aynı (a, b, c, d, κ) parametreleri altında seri ve paralel 2-kenarlı grafların ΔR işaretleri tam zıttır.",
    )

    c1, c2, c3, c4 = st.columns(4)
    a = c1.slider("a = p₁⁻ (K=0)", 0.0, 1.0, 0.25, 0.01, key="par_a")
    b = c2.slider("b = p₂⁻ (K=0)", 0.0, 1.0, 0.35, 0.01, key="par_b")
    c = c3.slider("c = p₁⁺ (K=1)", 0.0, 1.0, 0.75, 0.01, key="par_c")
    d = c4.slider("d = p₂⁺ (K=1)", 0.0, 1.0, 0.85, 0.01, key="par_d")

    pf = parallel_two_edge_closed_form(a, b, c, d, kappa)
    sf = series_two_edge_closed_form(a, b, c, d, kappa)
    gp = build_parallel_graph([a, b], [c, d], "2-Kenarlı Paralel Graf")
    sim_p = compute_common_vs_independent(gp, kappa)

    cmp_df = pd.DataFrame(
        [
            {"Yapı": "2-Kenarlı Seri", "R_common": sf["r_common"], "R_ind": sf["r_ind"], "ΔR (Formül)": sf["delta_r_formula"], "ΔR (Fark)": sf["delta_r_diff"]},
            {"Yapı": "2-Kenarlı Paralel", "R_common": sim_p.r_common, "R_ind": sim_p.r_ind, "ΔR (Formül)": pf["delta_r_formula"], "ΔR (Fark)": sim_p.delta_r},
        ]
    )
    st.dataframe(cmp_df, use_container_width=True, hide_index=True)

    if c >= a and d >= b:
        st.success("c ≥ a ve d ≥ b koşulunda: Seri ΔR ≥ 0, Paralel ΔR ≤ 0 (zıt işaretli simetri doğrulandı).")

    col_g, col_c = st.columns([1.0, 1.0])
    with col_g:
        st.plotly_chart(build_attack_graph_figure(gp, kappa=kappa, height=320), use_container_width=True)
    with col_c:
        ks = np.linspace(0, 1, 41)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ks, y=[k * (1 - k) * (a - c) * (b - d) for k in ks], name="Seri ΔR", line=dict(color="#dc2626", width=2.5)))
        fig.add_trace(go.Scatter(x=ks, y=[-k * (1 - k) * (a - c) * (b - d) for k in ks], name="Paralel ΔR", line=dict(color="#2563eb", width=2.5)))
        fig.add_hline(y=0, line_dash="dash", line_color="#475569")
        fig.update_layout(title="Seri vs Paralel ΔR (Ters İşaret)", xaxis_title="κ", yaxis_title="ΔR", template="plotly_white", height=320)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Paralel Kenar Sayısı Deneyi (n = 2, 3, 4, 5, 10, 20)")
    df_plen = parallel_length_experiment([2, 3, 4, 5, 10, 20], p_minus=a, p_plus=c, kappa=kappa)
    st.dataframe(df_plen, use_container_width=True, hide_index=True)
    st.plotly_chart(plotly_delta_r_curve(df_plen["Kenar Sayısı (n)"], df_plen["ΔR"], "Paralel Kenar Sayısı (n)", "Paralel Kenar Sayısına Göre ΔR", color="#2563eb"), use_container_width=True)


def render_tab09_mixed_sp(kappa: float) -> None:
    st.header("9. Karma Seri-Paralel Graflar (A–E)")
    render_formula_note(
        "Özyinelemeli Seri-Paralel Güvenilirlik Hesabı",
        r"R_{\mathrm{series}} = R_1 \cdot R_2, \qquad R_{\mathrm{parallel}} = 1 - (1-R_1)(1-R_2)",
        "Bu işlemler K=0 ve K=1 için ayrı uygulanır. Seri-paralel indirgenemeyen genel graflarda tam frontier factoring kullanılır.",
    )

    c1, c2 = st.columns(2)
    pm = c1.slider("Etkilenen kenar p⁻", 0.0, 1.0, 0.30, 0.01, key="mix_pm")
    pp = c2.slider("Etkilenen kenar p⁺", 0.0, 1.0, 0.75, 0.01, key="mix_pp")
    structs = build_mixed_series_parallel_structures(p_minus=pm, p_plus=pp)

    summary_rows = []
    for k, s in structs.items():
        ev = evaluate_mixed_structure(s, kappa)
        summary_rows.append(
            {
                "Yapı": k,
                "Başlık": s["title"],
                "Bileşim": s["components"],
                "R_common (SP)": ev["r_common_sp"],
                "R_ind (SP)": ev["r_ind_sp"],
                "ΔR": ev["delta_r_sp"],
                "SP vs Exact Hata": ev["max_error"],
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    choice = st.selectbox("İncelenecek karma yapı", list(structs.keys()), format_func=lambda k: str(structs[k]["title"]))
    sel = structs[choice]
    g = sel["graph"]
    ev = evaluate_mixed_structure(sel, kappa)

    st.info(f"{sel['description']}\n\n**Bileşenler:** {sel['components']}")
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("R(K=0)", f"{ev['r_k0_sp']:.6f}")
    mc2.metric("R(K=1)", f"{ev['r_k1_sp']:.6f}")
    mc3.metric("R_common", f"{ev['r_common_sp']:.6f}")
    mc4.metric("ΔR", f"{ev['delta_r_sp']:+.6f}")

    st.plotly_chart(build_attack_graph_figure(g, kappa=kappa, height=400), use_container_width=True)

    if choice == "E" and g.secondary_target:
        ev2 = evaluate_mixed_structure(sel, kappa, target=g.secondary_target)
        st.write(
            f"**İkincil Hedef (`{g.secondary_target}`) için:** "
            f"R_common = `{ev2['r_common_sp']:.6f}`, R_ind = `{ev2['r_ind_sp']:.6f}`, ΔR = `{ev2['delta_r_sp']:+.6f}`"
        )
