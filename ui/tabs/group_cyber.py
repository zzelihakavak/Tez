"""Sekmeler 14-17: Siber Guvenlik Senaryolari, Anahtar Izolasyonu, Segmentasyon, Optimizasyon."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.common_event import compare_multiple_targets, compute_common_vs_independent
from core.cyber_extensions import (
    apply_defense_controls,
    apply_key_isolation_single_k,
    apply_network_segmentation,
    build_default_defense_controls,
    evaluate_multi_key_domains,
    lateral_movement_comparison,
)
from core.models import AttackGraph
from core.optimization import (
    optimize_budgeted,
    optimize_penalized,
    rank_individual_controls,
)
from core.scenario import CRYPTO_CONTEXT_NOTE, HYPOTHETICAL_DATA_WARNING
from ui.theme import render_formula_note
from viz.graph_viz import build_attack_graph_figure


def render_tab14_cyber_scenarios(graph: AttackGraph, kappa: float) -> None:
    st.header("14. Siber Güvenlik Senaryoları ve Kriptografik Bağlam")
    st.info(HYPOTHETICAL_DATA_WARNING)
    st.warning(CRYPTO_CONTEXT_NOTE)

    st.markdown(
        """
        Bu senaryoda kurumsal bir ağdaki **kimlik doğrulama**, **anahtar yönetimi (KMS/Vault)**,
        **ortak JWT imzalama anahtarı**, **yatay hareket (lateral movement)** ve iki kritik hedef
        (**veritabanı `v9`** ve **bulut depolama `v10`**) modellenmiştir.

        Önemli ilkeler:
        - Anahtar ele geçirilmesi tek başına tüm sistemlere erişim sağlamaz; ağ erişimi, yetkilendirme ve ayrı servis geçişleri ayrı kenarlar olarak modellenir.
        - Aşağıdaki savunma katmanları (izolasyon, segmentasyon ve optimizasyon), temel tek-$K$ tez modelinden ayrı genişletmeler olarak sunulur.
        """
    )

    st.subheader("Hedef Bazlı Risk Karşılaştırması (v9 ve v10)")
    st.dataframe(compare_multiple_targets(graph, kappa), use_container_width=True, hide_index=True)

    st.subheader("Yatay Hareket (Lateral Movement) Segmentasyon Etkisi")
    seg_f = st.slider("Yatay hareket segmentasyon olasılık çarpanı (1.0 = kontrol yok)", 0.05, 1.0, 0.35, 0.05)
    lm_df = lateral_movement_comparison(graph, kappa, seg_factor=seg_f)
    st.dataframe(lm_df, use_container_width=True, hide_index=True)

    show_rel_14 = st.checkbox("Yalnızca seçili s → t alt grafını göster", value=True, key="t14_rel")
    view_14 = graph.relevant_subgraph() if show_rel_14 else graph
    lm_ids = {e.edge_id for e in view_14.edges.values() if e.is_lateral_movement}
    st.plotly_chart(
        build_attack_graph_figure(
            view_14,
            kappa=kappa,
            highlight_edges=lm_ids,
            highlight_color="#0D9488",
            highlight_name="Yatay Hareket (Lateral Movement)",
            height=470,
        ),
        use_container_width=True,
    )


def render_tab15_key_isolation(graph: AttackGraph, kappa: float) -> None:
    st.header("15. Anahtar İzolasyonu (Cryptographic Key Isolation)")
    st.caption("Temel tek-K modeline zarar vermeyen ayrı bir siber güvenlik genişletmesi.")

    sub1, sub2 = st.tabs(["Tek-K Müdahale (z ∈ {0, 1})", "Çoklu Anahtar Alanı (K₁, K₂, ..., K_r)"])

    with sub1:
        render_formula_note(
            "Tek-K Anahtar İzolasyonu",
            r"z \in \{0, 1\}: \quad z=0 \text{ (ortak anahtar bağımlılığı)}, \quad z=1 \text{ (izolasyon uygulanıyor)}",
            "İzolasyonun κ'yı mı, etkilenen kenar kümesi E_K'yı mı, yoksa her ikisini mi değiştirdiği ayrı ayrı seçilir.",
        )
        mode = st.selectbox(
            "İzolasyon etki modu",
            ["shrink_ek", "reduce_kappa", "both"],
            format_func=lambda m: {
                "shrink_ek": "Yalnızca E_K kümesini küçült (p_e⁺ → p_e⁻)",
                "reduce_kappa": "Yalnızca κ değerini düşür",
                "both": "Hem E_K kümesini küçült hem κ değerini düşür",
            }[m],
        )
        rel_15 = graph.relevant_subgraph()
        ek_ids = [e.edge_id for e in rel_15.affected_edges()]
        c1, c2 = st.columns(2)
        sel_iso = c1.multiselect("İzole edilecek kenarlar", ek_ids, default=ek_ids[: min(4, len(ek_ids))])
        k_iso = c2.slider("İzolasyon sonrası κ değeri", 0.0, 1.0, min(kappa, 0.08), 0.01)

        base = compute_common_vs_independent(graph, kappa)
        g_after, k_after, info = apply_key_isolation_single_k(
            rel_15, kappa, z=1, isolated_edges=sel_iso, mode=mode, kappa_isolated=k_iso
        )
        after = compute_common_vs_independent(g_after, k_after)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("R_common (z=0)", f"{base.r_common:.6f}")
        m2.metric("R_common (z=1)", f"{after.r_common:.6f}", delta=f"{after.r_common - base.r_common:+.6f}", delta_color="inverse")
        m3.metric("|E_K| (Aktif: Önce → Sonra)", f"{info['ek_before']} → {info['ek_after']}")
        m4.metric("ΔR (z=1)", f"{after.delta_r:+.6f}")

        st.plotly_chart(
            build_attack_graph_figure(
                g_after,
                kappa=k_after,
                highlight_edges=set(sel_iso),
                highlight_color="#16A34A",
                highlight_name="İzole Edilen Kenar",
                height=440,
            ),
            use_container_width=True,
        )

    with sub2:
        st.warning(
            "Açık Varsayım: Bu deneyde farklı güvenlik alanlarına ait anahtar ele geçirilme olayları "
            "(K₁: API/Gateway, K₂: KMS/İç Servis, K₃: Bulut) birbirinden **bağımsız** varsayılmaktadır. "
            "Bu varsayım otomatik kabul edilmez; temel tek-K modelinden ayrı değerlendirilir."
        )
        c1, c2, c3 = st.columns(3)
        k1 = c1.slider("κ₁ (API / Gateway alanı)", 0.0, 1.0, kappa, 0.01)
        k2 = c2.slider("κ₂ (KMS / İç Servis alanı)", 0.0, 1.0, kappa, 0.01)
        k3 = c3.slider("κ₃ (Bulut alanı)", 0.0, 1.0, kappa, 0.01)

        dom_map = {}
        for e in graph.affected_edges():
            if e.edge_id in ("e2", "e4", "e9", "e10"):
                dom_map[e.edge_id] = "K1"
            elif e.edge_id in ("e16", "e17", "e18"):
                dom_map[e.edge_id] = "K3"
            else:
                dom_map[e.edge_id] = "K2"

        mk = evaluate_multi_key_domains(graph, dom_map, {"K1": k1, "K2": k2, "K3": k3})
        single = compute_common_vs_independent(graph, kappa)

        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Tek Ortak Anahtar (R_common)", f"{single.r_common:.6f}")
        mc2.metric("3 Ayrı Anahtar Alanı (R_multi)", f"{mk['r_multi_key']:.6f}", delta=f"{float(mk['r_multi_key']) - single.r_common:+.6f}", delta_color="inverse")
        mc3.metric("Aynı Marjinal Bağımsız (R_ind)", f"{mk['r_ind_same_marginals']:.6f}")
        st.dataframe(mk["state_table"], use_container_width=True, hide_index=True)


def render_tab16_segmentation(graph: AttackGraph, kappa: float) -> None:
    st.header("16. Network Segmentation (Ağ Segmentasyonu)")
    render_formula_note(
        "Segmentasyon Müdahale Değişkeni",
        r"y_e \in \{0, 1\}, \qquad p_e^k(y_e) \le p_e^k(0) \text{ (uygun savunma senaryolarında)}",
        "Segmentasyonun tüm saldırı kenarlarını otomatik azalttığı varsayılmaz; yalnızca seçilen geçişlerde etkilidir.",
    )

    rel_16 = graph.relevant_subgraph()
    eids = list(rel_16.edges.keys())
    default_lm = [e.edge_id for e in rel_16.edges.values() if e.is_lateral_movement]
    c1, c2 = st.columns([2, 1])
    sel_seg = c1.multiselect("Segmentasyon uygulanan kenarlar (y_e = 1)", eids, default=default_lm)
    factor = c2.slider("Olasılık azaltma çarpanı", 0.05, 1.0, 0.35, 0.05)

    flags = {eid: 1 for eid in sel_seg}
    g_seg = apply_network_segmentation(graph, flags, default_factor=factor)

    base_v9 = compute_common_vs_independent(graph, kappa, graph.source, graph.target)
    seg_v9 = compute_common_vs_independent(g_seg, kappa, graph.source, graph.target)

    m1, m2, m3 = st.columns(3)
    m1.metric("R_common (Önce)", f"{base_v9.r_common:.6f}")
    m2.metric("R_common (Segmentasyon Sonrası)", f"{seg_v9.r_common:.6f}", delta=f"{seg_v9.r_common - base_v9.r_common:+.6f}", delta_color="inverse")
    m3.metric("ΔR (Sonra)", f"{seg_v9.delta_r:+.6f}")

    st.plotly_chart(
        build_attack_graph_figure(
            g_seg.relevant_subgraph(),
            kappa=kappa,
            highlight_edges=set(sel_seg),
            highlight_color="#0284C7",
            highlight_name="Segmentasyon Kontrolü (y_e=1)",
            height=470,
        ),
        use_container_width=True,
    )

    if graph.secondary_target and graph.secondary_target in graph.nodes:
        st.subheader(f"Hedef Bazlı Etki ({graph.target} ve {graph.secondary_target})")
        b2 = compute_common_vs_independent(graph, kappa, graph.source, graph.secondary_target)
        s2 = compute_common_vs_independent(g_seg, kappa, graph.source, graph.secondary_target)
        st.dataframe(
            pd.DataFrame(
                [
                    {"Hedef": graph.target, "Önce": base_v9.r_common, "Sonra": seg_v9.r_common, "Risk Azalışı": base_v9.r_common - seg_v9.r_common},
                    {"Hedef": graph.secondary_target, "Önce": b2.r_common, "Sonra": s2.r_common, "Risk Azalışı": b2.r_common - s2.r_common},
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )


def render_tab17_optimization(graph: AttackGraph, kappa: float) -> None:
    st.header("17. Savunma Optimizasyonu")
    st.caption("Bu bölüm temel matematiksel tez modelinden ayrı bir karar destek genişletmesidir. Maliyet ve etkinlik katsayıları varsayımsaldır.")

    controls = build_default_defense_controls(graph)
    rank_df = rank_individual_controls(graph, kappa, controls)

    st.subheader("Tekil Savunma Kontrollerinin Maliyet ve Risk Etkisi")
    st.dataframe(rank_df, use_container_width=True, hide_index=True)

    opt_tab1, opt_tab2 = st.tabs(["Bütçe Kısıtlı (min R, Σc_i x_i ≤ B)", "Cezalandırılmış (min R + λ·Σc_i x_i)"])

    with opt_tab1:
        total_max = sum(c.cost for c in controls)
        budget = st.slider("Güvenlik Bütçesi (B)", 0.0, float(total_max), min(60.0, float(total_max)), 5.0)
        res_b = optimize_budgeted(graph, kappa, controls, budget=budget)
        best = res_b["best"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Başlangıç R_common", f"{res_b['baseline_r_common']:.6f}")
        c2.metric("Optimal R_common", f"{best['r_common']:.6f}", delta=f"{-res_b['risk_reduction']:+.6f}", delta_color="inverse")
        c3.metric("Toplam Maliyet", f"{best['cost']:.1f} / {budget:.1f}")
        c4.metric("Yöntem", res_b["method"])

        st.success("**Optimal Kontroller:** " + (", ".join(best["selected_names"]) if best["selected_names"] else "Seçilen kontrol yok"))

        opt_edges = set()
        for c in controls:
            if c.control_id in best["selected_ids"]:
                opt_edges.update(c.target_edges)
        g_opt, k_opt = apply_defense_controls(graph, kappa, controls, best["selected_ids"])
        st.plotly_chart(
            build_attack_graph_figure(
                g_opt.relevant_subgraph(),
                kappa=k_opt,
                highlight_edges=opt_edges,
                highlight_color="#16A34A",
                highlight_name="Optimal Müdahale Kenarları",
                height=440,
            ),
            use_container_width=True,
        )

        st.dataframe(res_b["feasible_table"].head(15), use_container_width=True, hide_index=True)

    with opt_tab2:
        lam = st.slider("Maliyet-Risk Denge Parametresi (λ)", 0.0, 0.02, 0.003, 0.0005, format="%.4f")
        res_p = optimize_penalized(graph, kappa, controls, lam=lam)
        bp = res_p["best"]
        st.success(
            f"**En İyi Çözüm (λ={lam:.4f}):** {', '.join(bp['selected_names']) or 'Yok'} | "
            f"R_common={bp['r_common']:.6f} | Maliyet={bp['cost']:.1f} | Amaç={bp['objective_penalized']:.6f}"
        )
        st.dataframe(res_p["table"].head(15), use_container_width=True, hide_index=True)

        fig = go.Figure()
        tbl = res_p["table"].head(40)
        fig.add_trace(
            go.Scatter(
                x=tbl["Maliyet"],
                y=tbl["R_common"],
                mode="markers",
                marker=dict(size=9, color=tbl["Amaç (R + λ·C)"], colorscale="Viridis", showscale=True),
                text=tbl["Seçilenler"],
                hovertemplate="Maliyet: %{x}<br>R_common: %{y:.5f}<br>%{text}<extra></extra>",
            )
        )
        fig.update_layout(title="Maliyet–Risk Denge Uzayı", xaxis_title="Toplam Maliyet", yaxis_title="R_common", template="plotly_white", height=360)
        st.plotly_chart(fig, use_container_width=True)
