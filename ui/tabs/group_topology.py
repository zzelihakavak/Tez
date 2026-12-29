"""Sekmeler 10-13: Yol Ortusmesi, Minimal Kesitler, Kritik Dugum/Kenar, Graf Buyuklugu."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.common_event import compute_common_vs_independent
from core.models import AttackGraph
from core.scenario import build_ek_placement_scenarios
from core.topology import (
    apply_graph_expansion,
    compare_four_edge_topologies,
    critical_edges_analysis,
    critical_nodes_analysis,
    minimal_cuts_table,
    minimal_st_cuts,
    path_overlap_matrices,
    path_summary_table,
)
from ui.theme import render_formula_note
from viz.charts import plotly_heatmap
from viz.graph_viz import build_attack_graph_figure


def render_tab10_path_overlap(graph: AttackGraph, kappa: float) -> None:
    st.header("10. Yol Örtüşmesi Analizi")
    render_formula_note(
        "Jaccard Yol Örtüşme Ölçüsü (Görselleştirme Amaçlı)",
        r"J(P_i, P_j) = \frac{|P_i \cap P_j|}{|P_i \cup P_j|}",
        "Yol örtüşme ölçüsünün ΔR'yi tek başına belirlediği varsayılmaz; yapısal bağımlılığı araştırmak için kullanılır.",
    )

    p_df = path_summary_table(graph)
    if p_df.empty:
        st.warning("Seçili s-t çifti arasında basit yönlü yol bulunamadı.")
        return

    st.subheader(f"Basit Yönlü s–t Yolları ({len(p_df)} yol)")
    st.dataframe(p_df, use_container_width=True, hide_index=True)

    inter_df, jacc_df, _ = path_overlap_matrices(graph)
    if len(inter_df) <= 35:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plotly_heatmap(inter_df, title="Ortak Kenar Sayısı |P_i ∩ P_j|", colorscale="Blues", zmid=None, text_auto=".0f", height=440), use_container_width=True)
        with c2:
            st.plotly_chart(plotly_heatmap(jacc_df, title="Jaccard Örtüşme J(P_i, P_j)", colorscale="Viridis", zmid=None, text_auto=".2f", height=440), use_container_width=True)
    else:
        st.info(f"{len(inter_df)} yol bulunduğu için ısı haritası ilk 25 yol için gösteriliyor.")
        st.plotly_chart(plotly_heatmap(jacc_df.iloc[:25, :25], title="Jaccard (İlk 25 Yol)", colorscale="Viridis", zmid=None, text_auto=".2f", height=480), use_container_width=True)

    st.subheader("E_K Kümesinin Konumuna Göre Karşılaştırma")
    scenarios = build_ek_placement_scenarios()
    rows = []
    for name, sg in scenarios.items():
        res = compute_common_vs_independent(sg, kappa)
        rows.append(
            {
                "Senaryo": name,
                "|E_K|": res.e_k_count,
                "R(K=0)": res.r_k0,
                "R(K=1)": res.r_k1,
                "R_common": res.r_common,
                "R_ind": res.r_ind,
                "ΔR": res.delta_r,
                "|ΔR|": res.abs_delta_r,
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_tab11_min_cuts(graph: AttackGraph, kappa: float) -> None:
    st.header("11. Minimal s–t Kesit Kümeleri")
    st.markdown(
        "Bir kesit kümesi $C \\subseteq E$ kaldırıldığında $s$–$t$ arasında hiçbir yönlü yol kalmaz. "
        "**Minimal kesit**, hiçbir öz alt kümesi kesit olmayan kümedir. "
        "Kesit yapısından matematiksel olarak kanıtlanmamış bir genel sınır teorem gibi sunulmaz."
    )

    max_sz = st.slider("Maksimum kesit büyüklüğü", 1, 6, 5)
    cuts_df = minimal_cuts_table(graph, max_cuts=60, max_size=max_sz)
    cuts = minimal_st_cuts(graph, max_cuts=60, max_size=max_sz)

    if cuts_df.empty:
        st.warning("Bu sınır içinde minimal kesit bulunamadı.")
        return

    res = compute_common_vs_independent(graph, kappa)
    c1, c2, c3 = st.columns(3)
    c1.metric("Bulunan Minimal Kesit Sayısı", f"{len(cuts_df)}")
    c2.metric("En Küçük Kesit Boyutu", f"{int(cuts_df['|C|'].min())}")
    c3.metric("Graf ΔR", f"{res.delta_r:+.6f}")

    st.dataframe(cuts_df, use_container_width=True, hide_index=True)

    sel_idx = st.selectbox("Graf üzerinde vurgulanacak kesit", list(range(len(cuts))), format_func=lambda i: f"C{i+1}: {{{', '.join(cuts[i])}}}")
    fig = build_attack_graph_figure(
        graph.relevant_subgraph(),
        kappa=kappa,
        highlight_edges=set(cuts[sel_idx]),
        highlight_color="#E11D48",
        highlight_name=f"Minimal Kesit C{sel_idx+1}",
        height=490,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_tab12_critical(graph: AttackGraph, kappa: float) -> None:
    st.header("12. Kritik Düğüm ve Kenarlar")
    st.info(
        "Önemli Ayrım: Bir kenarın **topolojik olarak kritik** olması (kaldırıldığında s–t erişiminin sıfırlanması) "
        "ile **olasılıksal risk üzerindeki etkisi** (kaldırıldığında risk düşüşü ve Birnbaum önemi) aynı kavram değildir."
    )

    rel = graph.relevant_subgraph()
    ce_df = critical_edges_analysis(rel, kappa)
    crit_ids = set(ce_df.loc[ce_df["Topolojik Kritik mi?"], "Kenar"].tolist()) if not ce_df.empty else set()

    fig = build_attack_graph_figure(
        rel,
        kappa=kappa,
        critical_edges=crit_ids,
        height=490,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Kenar Kritikliği ve Risk Katkısı")
    st.dataframe(ce_df, use_container_width=True, hide_index=True)

    st.subheader("Kritik / Ayırıcı Düğümler")
    cn_df = critical_nodes_analysis(rel, kappa)
    st.dataframe(cn_df, use_container_width=True, hide_index=True)


def render_tab13_graph_size(graph: AttackGraph, kappa: float) -> None:
    st.header("13. Graf Büyüklüğü ve Topoloji Etkisi")
    st.markdown(
        "Mevcut yolları koruyarak alternatif yol eklemek ile mevcut yolun üzerine zorunlu seri adım eklemek "
        "risk üzerinde zıt etkiler doğurabilir. Graf büyüklüğünün (`|V|`, `|E|`) tek başına ΔR'yi belirlediği varsayılmaz."
    )

    if "exp_graph" not in st.session_state:
        st.session_state["exp_graph"] = graph.copy()
        st.session_state["exp_history"] = []

    col_ops = st.columns(6)
    ops = [
        ("series_extend", "Seri Genişlet"),
        ("parallel_extend", "Paralel Genişlet"),
        ("isolated_node", "İzole Düğüm"),
        ("isolated_edge", "İzole Kenar"),
        ("mixed_sp_extend", "Karma S-P"),
    ]
    for i, (op_key, label) in enumerate(ops):
        if col_ops[i].button(label, use_container_width=True):
            st.session_state["exp_graph"] = apply_graph_expansion(st.session_state["exp_graph"], op_key, 0.35, 0.75)
            eg = st.session_state["exp_graph"]
            er = compute_common_vs_independent(eg, kappa)
            st.session_state["exp_history"].append(
                {
                    "İşlem": label,
                    "|V|": er.total_nodes,
                    "|E|": er.total_edges,
                    "|E_K|": er.e_k_count,
                    "R_common": er.r_common,
                    "R_ind": er.r_ind,
                    "ΔR": er.delta_r,
                }
            )
    if col_ops[5].button("Sıfırla", use_container_width=True):
        st.session_state["exp_graph"] = graph.copy()
        st.session_state["exp_history"] = []

    eg = st.session_state["exp_graph"]
    er = compute_common_vs_independent(eg, kappa)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("|V| / |E|", f"{er.total_nodes} / {er.total_edges}")
    c2.metric("R_common", f"{er.r_common:.6f}")
    c3.metric("R_ind", f"{er.r_ind:.6f}")
    c4.metric("ΔR", f"{er.delta_r:+.6f}")

    st.plotly_chart(build_attack_graph_figure(eg, kappa=kappa, height=400), use_container_width=True)
    if st.session_state["exp_history"]:
        st.subheader("Genişletme Geçmişi")
        st.dataframe(pd.DataFrame(st.session_state["exp_history"]), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Aynı Kenar Sayısına (|E|=4) Sahip İki Farklı Topolojinin Karşılaştırması")
    c_p1, c_p2 = st.columns(2)
    pm = c_p1.slider("p⁻", 0.0, 1.0, 0.30, 0.01, key="topo4_pm")
    pp = c_p2.slider("p⁺", 0.0, 1.0, 0.75, 0.01, key="topo4_pp")
    st.dataframe(compare_four_edge_topologies(pm, pp, kappa), use_container_width=True, hide_index=True)
