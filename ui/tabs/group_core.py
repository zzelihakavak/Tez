"""Sekmeler 1-6: Genel Bakis, Saldiri Grafi, Ortak Anahtar, Bagimsiz Model, Delta R, Kovaryans."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core.common_event import (
    compare_multiple_targets,
    compute_common_vs_independent,
    kappa_sweep,
    verify_marginal_equivalence,
)
from core.covariance import (
    correlation_matrix,
    covariance_matrix,
    covariance_sign_examples,
    pair_covariance_metrics,
    top_covariance_pairs,
)
from core.models import AttackGraph, EdgeSpec, NODE_ROLES, NodeSpec
from core.reliability import is_series_parallel_reducible, verify_isolated_edge_invariance
from core.sensitivity import sweep_delta_p, sweep_ek_count
from ui.theme import delta_r_color, kpi_card, render_formula_note, show_assumption_banner
from viz.charts import plotly_delta_r_curve, plotly_heatmap, plotly_kappa_risk_curves
from viz.graph_viz import build_attack_graph_figure


def render_tab01_overview(graph: AttackGraph, kappa: float) -> None:
    st.header("1. Genel Bakış")
    st.markdown(
        "**Gebze Teknik Üniversitesi — Matematik Tezli Yüksek Lisans** kapsamında geliştirilen bu simülatör, "
        "ortak bir kriptografik anahtar ele geçirme olayının ($K \\sim \\text{Bernoulli}(\\kappa)$) yönlü "
        "olasılıksal saldırı grafında hedefe erişim riski üzerindeki etkisini **tam analitik** yöntemler ve "
        "**Monte Carlo** simülasyonu ile inceler."
    )
    show_assumption_banner(compact=False)

    res = compute_common_vs_independent(graph, kappa)
    rel = graph.relevant_subgraph()
    rel_ek = len(rel.affected_edges())
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("R_common (Ortak Olaylı)", f"{res.r_common:.6f}", f"K=0: {res.r_k0:.4f} | K=1: {res.r_k1:.4f}", "#dc2626")
    with c2:
        kpi_card("R_ind (Bağımsız Model)", f"{res.r_ind:.6f}", "Aynı marjinal q_e değerleriyle", "#2563eb")
    with c3:
        kpi_card("ΔR = R_common − R_ind", f"{res.delta_r:+.6f}", f"|ΔR| = {res.abs_delta_r:.6f}", delta_r_color(res.delta_r))
    with c4:
        sub_note = f"|E_K| = {rel_ek} aktif"
        if len(rel.edges) < len(graph.edges):
            sub_note += f" (tüm graf: {res.total_nodes}V/{res.total_edges}E)"
        kpi_card("Aktif Alt Graf", f"|V|={len(rel.nodes)}, |E|={len(rel.edges)}", sub_note, "#0f172a")

    st.success(res.interpretation)

    col_l, col_r = st.columns([1.35, 1.0])
    with col_l:
        fig = build_attack_graph_figure(rel, kappa=kappa, show_labels=True, height=470)
        st.plotly_chart(fig, use_container_width=True)
        if len(rel.edges) < len(graph.edges):
            st.caption(
                f"Graf yalnızca `{graph.source}` → `{graph.target}` erişiminde rol oynayan "
                f"{len(rel.nodes)} düğüm ve {len(rel.edges)} kenarı göstermektedir."
            )
    with col_r:
        render_formula_note(
            "Temel Matematiksel Model",
            r"""
            \begin{aligned}
            R_{\mathrm{common}} &= (1-\kappa)\,R(G, p^-) + \kappa\,R(G, p^+) \\
            q_e &= (1-\kappa)\,p_e^- + \kappa\,p_e^+ \\
            R_{\mathrm{ind}} &= R(G, q) \\
            \Delta R &= R_{\mathrm{common}} - R_{\mathrm{ind}}
            \end{aligned}
            """,
            "K verildiğinde kenar başarı değişkenleri X_e koşullu bağımsızdır. κ yalnızca P(K=1) olasılığıdır.",
        )
        sp_ok = is_series_parallel_reducible(graph)
        st.write(f"**Başlangıç / Birincil Hedef:** `{graph.source}` → `{graph.target}`")
        if graph.secondary_target:
            st.write(f"**İkincil Hedef (Bulut):** `{graph.secondary_target}`")
        st.write(f"**Seri-Paralel İndirgenebilir mi?:** {'Evet' if sp_ok else 'Hayır (Tam frontier factoring kullanılır)'}")
        st.write(f"**Hesaplama Yöntemi:** `{res.method_used}`")

        multi_df = compare_multiple_targets(graph, kappa)
        st.dataframe(multi_df, use_container_width=True, hide_index=True)


def render_tab02_attack_graph(graph: AttackGraph, kappa: float) -> None:
    st.header("2. Saldırı Grafı Oluşturma ve Düzenleme")
    show_assumption_banner(compact=True)

    c_opt1, c_opt2, c_opt3, c_opt4 = st.columns(4)
    with c_opt1:
        only_rel = st.checkbox("Yalnızca s → t alt grafını göster", value=True)
    with c_opt2:
        show_lbl = st.checkbox("Kenar etiketlerini göster (p_e⁻ / p_e⁺)", value=True)
    with c_opt3:
        show_q = st.checkbox("Etiketlerde marjinal q_e göster", value=False)
    view_graph = graph.relevant_subgraph() if only_rel else graph
    edge_list = list(graph.edges.keys())
    view_edge_list = list(view_graph.edges.keys())
    with c_opt4:
        sel_eid = st.selectbox("Kenar ayrıntısı seç", ["(Yok)"] + view_edge_list)

    selected_id = None if sel_eid == "(Yok)" else sel_eid
    fig = build_attack_graph_figure(
        view_graph,
        kappa=kappa,
        show_labels=show_lbl,
        show_marginal_in_label=show_q,
        selected_edge_id=selected_id,
        height=560,
    )
    st.plotly_chart(fig, use_container_width=True)
    if only_rel and len(view_graph.edges) < len(graph.edges):
        st.caption(
            f"Aktif görünüm: `{graph.source}` → `{graph.target}` ({len(view_graph.nodes)}/{len(graph.nodes)} düğüm, "
            f"{len(view_graph.edges)}/{len(graph.edges)} kenar). Tüm düğüm ve kenarları görmek için üstteki kutuyu kaldırın."
        )

    if selected_id and selected_id in graph.edges:
        e = graph.edges[selected_id]
        st.markdown(f"#### Seçili Kenar: `{e.edge_id}` ({e.source} → {e.target})")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("p_e⁻ (K=0)", f"{e.p_minus:.4f}")
        d2.metric("p_e⁺ (K=1)", f"{e.p_plus:.4f}")
        d3.metric("q_e (Marjinal)", f"{e.marginal_prob(kappa):.4f}")
        d4.metric("E_K İçinde mi?", "Evet" if e.affected_by_k else "Hayır")
        st.write(f"**Açıklama:** {e.description} | **Kategori:** {e.attack_category}")

    st.divider()
    st.subheader("Grafı Düzenle (Düğüm ve Kenar CRUD)")
    e_tab1, e_tab2, e_tab3, e_tab4 = st.tabs(
        ["Kenar Düzenle", "Yeni Kenar Ekle", "Düğüm Ekle / Sil", "Başlangıç & Hedef"]
    )

    with e_tab1:
        if edge_list:
            edit_eid = st.selectbox("Düzenlenecek kenar", edge_list, key="edit_eid_sel")
            ed = graph.edges[edit_eid]
            with st.form("form_edit_edge"):
                cc1, cc2, cc3 = st.columns(3)
                new_pm = cc1.number_input("p_e⁻ (K=0)", 0.0, 1.0, float(ed.p_minus), 0.01)
                new_pp = cc2.number_input("p_e⁺ (K=1)", 0.0, 1.0, float(ed.p_plus), 0.01)
                new_lat = cc3.checkbox("Yatay hareket mi?", value=ed.is_lateral_movement)
                new_desc = st.text_input("Saldırı açıklaması", value=ed.description)
                b1, b2 = st.columns(2)
                if b1.form_submit_button("Kenarı Güncelle"):
                    ed.p_minus = new_pm
                    ed.p_plus = new_pp
                    ed.description = new_desc
                    ed.is_lateral_movement = new_lat
                    st.success(f"`{edit_eid}` güncellendi.")
                    st.rerun()
                if b2.form_submit_button("Kenarı Sil"):
                    graph.remove_edge(edit_eid)
                    st.warning(f"`{edit_eid}` silindi.")
                    st.rerun()

    with e_tab2:
        nodes = list(graph.nodes.keys())
        with st.form("form_add_edge"):
            new_id = st.text_input("Benzersiz Kenar ID", value=f"e{len(graph.edges)+1}")
            c1, c2 = st.columns(2)
            src = c1.selectbox("Kaynak düğüm", nodes)
            dst = c2.selectbox("Hedef düğüm", nodes, index=min(1, len(nodes) - 1))
            c3, c4 = st.columns(2)
            pm = c3.number_input("p_e⁻", 0.0, 1.0, 0.30, 0.01)
            pp = c4.number_input("p_e⁺", 0.0, 1.0, 0.70, 0.01)
            desc = st.text_input("Saldırı adımı açıklaması", value="Yeni saldırı geçişi")
            if st.form_submit_button("Kenar Ekle"):
                if new_id in graph.edges:
                    st.error("Bu kenar kimliği zaten mevcut.")
                else:
                    graph.add_edge(EdgeSpec(new_id, src, dst, desc, pm, pp))
                    st.success(f"`{new_id}` eklendi.")
                    st.rerun()

    with e_tab3:
        c_add, c_del = st.columns(2)
        with c_add:
            with st.form("form_add_node"):
                nid = st.text_input("Yeni Düğüm ID", value=f"v{len(graph.nodes)}")
                lbl = st.text_input("Etiket", value="Yeni Sistem Bileşeni")
                role = st.selectbox("Rol", list(NODE_ROLES.keys()), format_func=lambda r: NODE_ROLES[r])
                dom = st.text_input("Güvenlik Alanı", value="İç Ağ")
                if st.form_submit_button("Düğüm Ekle"):
                    if nid in graph.nodes:
                        st.error("Bu düğüm kimliği zaten mevcut.")
                    else:
                        graph.add_node(NodeSpec(nid, f"{nid}: {lbl}", role=role, security_domain=dom))
                        st.success(f"`{nid}` eklendi.")
                        st.rerun()
        with c_del:
            del_candidates = [n for n in graph.nodes if n not in (graph.source, graph.target)]
            if del_candidates:
                dn = st.selectbox("Silinecek düğüm", del_candidates)
                if st.button("Seçili Düğümü ve Bağlı Kenarları Sil"):
                    graph.remove_node(dn)
                    st.warning(f"`{dn}` silindi.")
                    st.rerun()

    with e_tab4:
        nids = list(graph.nodes.keys())
        c1, c2 = st.columns(2)
        new_s = c1.selectbox("Başlangıç düğümü (s)", nids, index=nids.index(graph.source))
        new_t = c2.selectbox("Hedef düğümü (t)", nids, index=nids.index(graph.target))
        if st.button("Başlangıç ve Hedef Düğümü Kaydet"):
            graph.source = new_s
            graph.target = new_t
            st.success(f"Güncellendi: `{new_s}` → `{new_t}`")
            st.rerun()

    st.subheader("Kenar Tablosu")
    st.dataframe(pd.DataFrame([e.to_dict(kappa) for e in view_graph.edges.values()]), use_container_width=True, hide_index=True)


def render_tab03_common_model(graph: AttackGraph, kappa: float) -> None:
    st.header("3. Ortak Anahtar Olayı ve Ortak Olaylı Risk Modeli")
    show_assumption_banner(compact=False)
    render_formula_note(
        "Toplam Olasılık Yasası ile Ortak Olaylı Risk",
        r"R_{\mathrm{common}} = (1-\kappa)\,R(G, p^-) + \kappa\,R(G, p^+), \qquad E_K = \{e \in E : p_e^+ \neq p_e^-\}",
        "K = 0 durumunda tüm kenarlar p_e⁻, K = 1 durumunda tüm kenarlar p_e⁺ olasılığıyla koşullu bağımsızdır.",
    )

    res = compute_common_vs_independent(graph, kappa)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("κ = P(K=1)", f"{kappa:.4f}")
    c2.metric("R(G, p⁻) [K=0]", f"{res.r_k0:.6f}")
    c3.metric("R(G, p⁺) [K=1]", f"{res.r_k1:.6f}")
    c4.metric("R_common", f"{res.r_common:.6f}")

    st.write(
        f"**Hesaplama Adımı:** $(1 - {kappa:.4f}) \\times {res.r_k0:.6f} + {kappa:.4f} \\times {res.r_k1:.6f} = {res.r_common:.6f}$"
    )

    rel = graph.relevant_subgraph()
    ek_edges = rel.affected_edges()
    st.subheader(
        f"Aktif Alt Grafta Ortak Olaydan Etkilenen Kenarlar ({graph.source} → {graph.target}): "
        f"|E_K| = {len(ek_edges)} / {len(rel.edges)}"
    )
    fig = build_attack_graph_figure(
        rel,
        kappa=kappa,
        highlight_edges={e.edge_id for e in ek_edges},
        highlight_color="#EA580C",
        highlight_name="E_K (Ortak Anahtardan Etkilenen)",
        height=470,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Kenar Olasılıklarını Doğrudan Düzenle (E_K Güncellemesi)")
    df_e = pd.DataFrame(
        [
            {
                "edge_id": eid,
                "Geçiş": f"{e.source} → {e.target}",
                "p_minus": e.p_minus,
                "p_plus": e.p_plus,
                "q_e": e.marginal_prob(kappa),
                "E_K?": e.affected_by_k,
            }
            for eid, e in rel.edges.items()
        ]
    )
    edited = st.data_editor(
        df_e,
        disabled=["edge_id", "Geçiş", "q_e", "E_K?"],
        column_config={
            "p_minus": st.column_config.NumberColumn("p_e⁻ (K=0)", min_value=0.0, max_value=1.0, step=0.01),
            "p_plus": st.column_config.NumberColumn("p_e⁺ (K=1)", min_value=0.0, max_value=1.0, step=0.01),
        },
        use_container_width=True,
        hide_index=True,
    )
    if st.button("Tablo Değişikliklerini Grafa Uygula"):
        for _, row in edited.iterrows():
            eid = row["edge_id"]
            graph.edges[eid].p_minus = float(row["p_minus"])
            graph.edges[eid].p_plus = float(row["p_plus"])
        st.success("Kenar olasılıkları güncellendi.")
        st.rerun()

    inv = verify_isolated_edge_invariance(graph, graph.q_marginal_dict(kappa))
    st.caption(
        f"İzole kenar değişmezlik kontrolü: Önce={inv['r_before']:.8f}, Sonra={inv['r_after']:.8f}, "
        f"|Fark|={inv['abs_diff']:.2e} → {'Doğrulandı' if inv['invariant_holds'] else 'HATA'}"
    )


def render_tab04_independent_model(graph: AttackGraph, kappa: float) -> None:
    st.header("4. Bağımsız Karşılaştırma Modeli")
    show_assumption_banner(compact=True)
    render_formula_note(
        "Aynı Marjinal Olasılıklara Sahip Bağımsız Model",
        r"q_e = (1-\kappa)\,p_e^- + \kappa\,p_e^+, \qquad R_{\mathrm{ind}} = R(G, q)",
        "Bu modelde kenarlar koşulsuz bağımsızdır; ortak K olayından kaynaklanan kenarlar arası bağımlılık kaldırılmıştır.",
    )

    res = compute_common_vs_independent(graph, kappa)
    c1, c2, c3 = st.columns(3)
    c1.metric("R_ind = R(G, q)", f"{res.r_ind:.6f}")
    c2.metric("R_common", f"{res.r_common:.6f}")
    c3.metric("Fark (ΔR)", f"{res.delta_r:+.6f}")

    rel = graph.relevant_subgraph()
    st.subheader(f"Marjinal Olasılık Eşitliği Doğrulama Kontrol Ekranı ({graph.source} → {graph.target})")
    marg_df = verify_marginal_equivalence(rel, kappa)
    all_ok = bool(marg_df["Eşit mi?"].all())
    if all_ok:
        st.success("Tüm kenarlarda ortak olaylı model marjinal olasılığı P_common(X_e=1) ile bağımsız model q_e birebir eşittir.")
    else:
        st.error("Marjinal eşitlik hatası tespit edildi!")
    st.dataframe(marg_df, use_container_width=True, hide_index=True)

    sweep_df = kappa_sweep(graph, np.linspace(0, 1, 21).tolist())
    st.plotly_chart(plotly_kappa_risk_curves(sweep_df), use_container_width=True)


def render_tab05_delta_r(graph: AttackGraph, kappa: float) -> None:
    st.header("5. ΔR (Risk Farkı) Analizi")
    show_assumption_banner(compact=True)
    render_formula_note(
        "İşaretli Risk Farkı",
        r"\Delta R = R_{\mathrm{common}} - R_{\mathrm{ind}} \in [-1, 1]",
        "ΔR bir olasılık değil, iki olasılık arasındaki işaretli farktır. Genel graflarda ΔR'nin daima pozitif veya negatif olması beklenmez.",
    )

    res = compute_common_vs_independent(graph, kappa)
    c1, c2, c3 = st.columns(3)
    with c1:
        kpi_card("ΔR = R_common − R_ind", f"{res.delta_r:+.6f}", res.interpretation, delta_r_color(res.delta_r))
    with c2:
        kpi_card("|ΔR| (Fark Büyüklüğü)", f"{res.abs_delta_r:.6f}", "Model hatasının mutlak büyüklüğü", "#7c3aed")
    with c3:
        kpi_card("Etkin Oran (|ΔR| / R_common)", f"{(res.abs_delta_r / res.r_common * 100) if res.r_common > 0 else 0:.2f}%", "Göreceli sapma", "#0f172a")

    rel = graph.relevant_subgraph()
    c_a, c_b = st.columns(2)
    with c_a:
        sw_k = kappa_sweep(rel, np.linspace(0, 1, 41).tolist())
        st.plotly_chart(plotly_delta_r_curve(sw_k["kappa"], sw_k["Delta_R"], "κ = P(K=1)", "κ Değerine Göre ΔR Değişimi"), use_container_width=True)
    with c_b:
        sw_ek = sweep_ek_count(rel, kappa)
        st.plotly_chart(plotly_delta_r_curve(sw_ek["|E_K|"], sw_ek["Delta_R"], "|E_K| (Aktif Etkilenen Kenar Sayısı)", "|E_K| Sayısına Göre ΔR Değişimi", color="#ea580c"), use_container_width=True)

    c_c, c_d = st.columns(2)
    with c_c:
        sw_dp = sweep_delta_p(rel, kappa, np.linspace(-0.4, 0.7, 23).tolist())
        st.plotly_chart(plotly_delta_r_curve(sw_dp["delta_p"], sw_dp["Delta_R"], "Δp = p_e⁺ − p_e⁻", "p_e⁺ − p_e⁻ Farkına Göre ΔR Değişimi", color="#0d9488"), use_container_width=True)
    with c_d:
        from core.canonical_graphs import build_parallel_graph, build_series_graph

        k_grid = np.linspace(0, 1, 41).tolist()
        sw_ser = kappa_sweep(build_series_graph([0.3, 0.3], [0.8, 0.8]), k_grid)
        sw_par = kappa_sweep(build_parallel_graph([0.3, 0.3], [0.8, 0.8]), k_grid)
        import plotly.graph_objects as go

        fig_sp = go.Figure()
        fig_sp.add_trace(go.Scatter(x=sw_ser["kappa"], y=sw_ser["Delta_R"], name="2-Kenarlı Seri (ΔR > 0)", line=dict(color="#dc2626", width=2.4)))
        fig_sp.add_trace(go.Scatter(x=sw_par["kappa"], y=sw_par["Delta_R"], name="2-Kenarlı Paralel (ΔR < 0)", line=dict(color="#2563eb", width=2.4)))
        fig_sp.add_hline(y=0, line_dash="dash", line_color="#475569")
        fig_sp.update_layout(title="Seri-Paralel Yapısına Göre ΔR (p⁻=0.3, p⁺=0.8)", xaxis_title="κ", yaxis_title="ΔR", template="plotly_white", height=360)
        st.plotly_chart(fig_sp, use_container_width=True)


def render_tab06_covariance(graph: AttackGraph, kappa: float) -> None:
    st.header("6. Kovaryans ve Bağımlılık Analizi")
    show_assumption_banner(compact=True)
    render_formula_note(
        "Kenarlar Arası Kovaryans ve Ortak Başarı Olasılığı",
        r"""
        \begin{aligned}
        \mathrm{Cov}(X_e, X_f) &= \kappa(1-\kappa)(p_e^+ - p_e^-)(p_f^+ - p_f^-) \\
        P(X_e=1, X_f=1) &= (1-\kappa)\,p_e^- p_f^- + \kappa\,p_e^+ p_f^+ \\
        P(X_e=1)P(X_f=1) &= q_e q_f
        \end{aligned}
        """,
        "e ≠ f için Cov(X_e, X_f) = P(X_e=1, X_f=1) − q_e q_f. Köşegende (e = f) gerçek varyans Var(X_e) = q_e(1−q_e) bulunur.",
    )

    rel = graph.relevant_subgraph()
    eids = list(rel.edges.keys())
    if not eids:
        st.warning("Seçili s–t çifti arasında aktif kenar bulunamadı.")
        return
    c1, c2 = st.columns(2)
    e_sel = c1.selectbox("Kenar e", eids, index=min(1, len(eids) - 1))
    f_sel = c2.selectbox("Kenar f", eids, index=min(len(eids) - 1, 9))
    m = pair_covariance_metrics(rel.edges[e_sel], rel.edges[f_sel], kappa)

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("P(X_e=1, X_f=1)", f"{m['joint_prob']:.6f}")
    mc2.metric("q_e · q_f", f"{m['marginal_product']:.6f}")
    mc3.metric("Cov(X_e, X_f)", f"{m['covariance']:+.6f}")
    mc4.metric("Korelasyon (r)", f"{m['correlation']:+.4f}")
    st.caption(f"Formül farkı |Ortak−Çarpım − Kapalı Formül|: `{m['cov_diff']:.2e}`")

    mode = st.radio("Matris türü", ["Kovaryans (ortak olay terimi)", "Kovaryans (köşegende Var(X_e))", "Pearson Korelasyon"], horizontal=True)
    if mode == "Pearson Korelasyon":
        mat_df = correlation_matrix(rel, kappa)
        st.plotly_chart(plotly_heatmap(mat_df, title="Kenar Korelasyon Matrisi", text_auto=".2f", height=520), use_container_width=True)
    else:
        inc_var = "Var(X_e)" in mode
        mat_df = covariance_matrix(rel, kappa, include_diagonal_variance=inc_var)
        st.plotly_chart(plotly_heatmap(mat_df, title="Kenarlar Arası Kovaryans Matrisi", text_auto=".3f", height=520), use_container_width=True)

    st.subheader("En Yüksek Bağımlılığa Sahip Kenar Çiftleri")
    st.dataframe(top_covariance_pairs(rel, kappa, top_k=12), use_container_width=True, hide_index=True)

    st.subheader("Pozitif, Negatif ve Sıfır Kovaryans Örnekleri")
    st.dataframe(pd.DataFrame(covariance_sign_examples(kappa)), use_container_width=True, hide_index=True)
