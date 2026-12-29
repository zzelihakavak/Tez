"""Sekmeler 18-20: Monte Carlo, Duyarlilik Analizi ve Matematiksel Sonuclar / Rapor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core.common_event import compute_common_vs_independent, kappa_sweep
from core.counterexamples import run_all_conjecture_checks
from core.covariance import covariance_matrix
from core.models import AttackGraph
from core.monte_carlo import run_monte_carlo_comparison
from core.reporting import (
    export_excel_workbook,
    export_parameters_json,
    export_results_csv,
    generate_pdf_report,
)
from core.sensitivity import (
    heatmap_kappa_vs_delta_p,
    heatmap_kappa_vs_seg_factor,
    heatmap_p_minus_vs_p_plus,
    sweep_delta_p,
    sweep_ek_count,
)
from ui.theme import render_formula_note
from viz.charts import (
    matplotlib_cov_png,
    matplotlib_kappa_png,
    matplotlib_mc_png,
    plotly_delta_r_curve,
    plotly_heatmap,
    plotly_mc_convergence,
)


def render_tab18_monte_carlo(graph: AttackGraph, kappa: float, seed: int) -> None:
    st.header("18. Monte Carlo Simülasyonu ve Analitik Doğrulama")
    render_formula_note(
        "Standart Hata ve %95 Güven Aralığı",
        r"\mathrm{SE}(\hat{R}) = \sqrt{\frac{\hat{R}(1-\hat{R})}{N}}, \qquad \text{GA}_{\%95} = \hat{R} \pm 1.96\,\mathrm{SE}(\hat{R})",
        "Ortak olaylı modelde K değişkeni her simülasyon tekrarında YALNIZCA BİR KEZ örneklenir; tüm kenarlar aynı K durumuna koşulludur.",
    )

    c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
    n_trials = c1.number_input("Tekrar Sayısı (N ≥ 100.000 önerilir)", min_value=10_000, max_value=1_000_000, value=100_000, step=50_000)
    mc_seed = c2.number_input("Random Seed", min_value=0, max_value=999_999, value=int(seed), step=1)
    run_btn = c3.button("Simülasyonu Çalıştır", type="primary", use_container_width=True)

    cache_key = (graph.name, len(graph.edges), kappa, int(n_trials), int(mc_seed), graph.source, graph.target)
    if run_btn or "mc_last" not in st.session_state or st.session_state.get("mc_key") != cache_key:
        with st.spinner(f"{int(n_trials):,} tekrar çalıştırılıyor..."):
            mc = run_monte_carlo_comparison(graph, kappa, n_trials=int(n_trials), seed=int(mc_seed))
            st.session_state["mc_last"] = mc
            st.session_state["mc_key"] = cache_key

    mc = st.session_state["mc_last"]
    an = mc["analytic"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MC R_common", f"{mc['mc_r_common']:.6f}", f"Analitik fark: {mc['err_common']:.6f}")
    m2.metric("MC R_ind", f"{mc['mc_r_ind']:.6f}", f"Analitik fark: {mc['err_ind']:.6f}")
    m3.metric("MC ΔR", f"{mc['mc_delta_r']:+.6f}", f"Analitik ΔR: {an.delta_r:+.6f}")
    m4.metric("Gözlenen K=1 Oranı", f"{mc['k1_empirical_freq']:.4f}", f"Hedef κ = {kappa:.4f}")

    comp_df = pd.DataFrame(
        [
            {
                "Model": "Ortak Olaylı (R_common)",
                "Analitik": an.r_common,
                "Monte Carlo": mc["mc_r_common"],
                "SE": mc["se_common"],
                "%95 GA Alt": mc["ci_common"][0],
                "%95 GA Üst": mc["ci_common"][1],
                "|Analitik − MC|": mc["err_common"],
            },
            {
                "Model": "Bağımsız (R_ind)",
                "Analitik": an.r_ind,
                "Monte Carlo": mc["mc_r_ind"],
                "SE": mc["se_ind"],
                "%95 GA Alt": mc["ci_ind"][0],
                "%95 GA Üst": mc["ci_ind"][1],
                "|Analitik − MC|": mc["err_ind"],
            },
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.plotly_chart(plotly_mc_convergence(mc["convergence"]), use_container_width=True)


def render_tab19_sensitivity(graph: AttackGraph, kappa: float) -> None:
    st.header("19. Parametre Duyarlılık Analizi")
    st.markdown("Tek değişkenli taramalar ve iki parametreli **ΔR / R_common** ısı haritaları.")

    s_tab1, s_tab2, s_tab3 = st.tabs(
        ["Tek Değişkenli Analiz", "2D: κ × (p₁ − p₀) (Seri / Paralel)", "2D: (p⁻, p⁺) ve Segmentasyon"]
    )

    rel = graph.relevant_subgraph()
    with s_tab1:
        c1, c2 = st.columns(2)
        with c1:
            sw_k = kappa_sweep(rel, np.linspace(0, 1, 31).tolist())
            st.plotly_chart(plotly_delta_r_curve(sw_k["kappa"], sw_k["Delta_R"], "κ", "κ Duyarlılığı (ΔR)"), use_container_width=True)
        with c2:
            sw_ek = sweep_ek_count(rel, kappa)
            st.plotly_chart(plotly_delta_r_curve(sw_ek["|E_K|"], sw_ek["Delta_R"], "|E_K|", "|E_K| Duyarlılığı (ΔR)", color="#ea580c"), use_container_width=True)
        sw_dp = sweep_delta_p(rel, kappa, np.linspace(-0.4, 0.7, 23).tolist())
        st.plotly_chart(plotly_delta_r_curve(sw_dp["delta_p"], sw_dp["Delta_R"], "p_e⁺ − p_e⁻", "Olasılık Farkı (Δp) Duyarlılığı", color="#0d9488"), use_container_width=True)

    with s_tab2:
        c1, c2, c3 = st.columns(3)
        topo = c1.selectbox("Topoloji", ["series", "parallel"], format_func=lambda x: "Seri Graf" if x == "series" else "Paralel Graf")
        p0 = c2.slider("Baz olasılık p₀", 0.05, 0.90, 0.30, 0.05)
        n_ed = c3.slider("Kenar sayısı (n)", 2, 6, 2, 1)
        kg = np.linspace(0.0, 1.0, 21)
        dpg = np.linspace(-0.25, 0.65, 19)
        _, _, z = heatmap_kappa_vs_delta_p(topo, p0, kg, dpg, n_edges=n_ed)
        st.plotly_chart(
            plotly_heatmap(z, x=kg, y=dpg, title=f"ΔR Isı Haritası ({topo}, n={n_ed}, p₀={p0:.2f})", xlabel="κ", ylabel="p₁ − p₀", height=440),
            use_container_width=True,
        )

    with s_tab3:
        c1, c2 = st.columns(2)
        with c1:
            pm_g = np.linspace(0.05, 0.85, 13)
            pp_g = np.linspace(0.05, 0.95, 13)
            _, _, z_pmpp = heatmap_p_minus_vs_p_plus(rel, kappa, pm_g, pp_g)
            st.plotly_chart(
                plotly_heatmap(z_pmpp, x=pm_g, y=pp_g, title="Aktif Alt Graf: Ortak (p⁻, p⁺) → ΔR", xlabel="p⁻", ylabel="p⁺", height=420),
                use_container_width=True,
            )
        with c2:
            kg2 = np.linspace(0.0, 1.0, 13)
            sf_g = np.linspace(0.1, 1.0, 10)
            _, _, z_rc, z_dr = heatmap_kappa_vs_seg_factor(rel, kg2, sf_g)
            st.plotly_chart(
                plotly_heatmap(z_rc, x=kg2, y=sf_g, title="κ × Segmentasyon Çarpanı → R_common", xlabel="κ", ylabel="Segmentasyon Çarpanı", colorscale="YlOrRd", zmid=None, height=420),
                use_container_width=True,
            )


def render_tab20_report(graph: AttackGraph, kappa: float, seed: int) -> None:
    st.header("20. Matematiksel Sonuçlar, Karşı Örnek Araştırması ve Akademik Rapor")
    st.info(
        "Uyarı: Aşağıdaki deneysel gözlemler matematiksel teorem ispatı değildir. "
        "Bir iddianın yanlış olduğu tek bir karşı örnekle gösterilir; aksi hâlde açık araştırma sorusu olarak raporlanır."
    )

    st.subheader("Bölüm 23: 7 Matematiksel İddia ve Karşı Örnek Araştırması")
    ce_list = run_all_conjecture_checks(seed=seed)
    for item in ce_list:
        with st.expander(f"İddia {item['id']}: {item['claim']}  —  [{item['status']}]", expanded=(item["id"] in (1, 5, 7))):
            st.write(f"**Özet:** {item['summary']}")
            st.write(f"**Karşı Örnek / Değerlendirme:** {item['counterexample']}")
            st.caption(f"Parametreler: {item['graph_params']} | Not: {item['note']}")

    st.divider()
    st.subheader("Akademik Rapor ve Veri Dışa Aktarma")
    r_trials = st.number_input("Rapor Monte Carlo Tekrar Sayısı", 10_000, 300_000, 100_000, 10_000, key="rep_n_trials")

    rel_rep = graph.relevant_subgraph()
    sweep_df = kappa_sweep(rel_rep, np.linspace(0, 1, 21).tolist())
    cov_df = covariance_matrix(rel_rep, kappa)

    c1, c2, c3, c4 = st.columns(4)
    c1.download_button(
        "CSV İndir (κ Tarama)",
        data=export_results_csv(sweep_df),
        file_name="kappa_risk_sonuclari.csv",
        mime="text/csv",
        use_container_width=True,
    )
    c2.download_button(
        "JSON İndir (Parametreler & Seed)",
        data=export_parameters_json(graph, kappa, seed, int(r_trials)),
        file_name="simulasyon_parametreleri.json",
        mime="application/json",
        use_container_width=True,
    )
    c3.download_button(
        "PNG İndir (κ–ΔR Grafiği)",
        data=matplotlib_kappa_png(sweep_df),
        file_name="kappa_delta_r.png",
        mime="image/png",
        use_container_width=True,
    )
    c4.download_button(
        "PNG İndir (Kovaryans Isı Haritası)",
        data=matplotlib_cov_png(cov_df),
        file_name="kovaryans_matrisi.png",
        mime="image/png",
        use_container_width=True,
    )

    col_xl, col_pdf = st.columns(2)
    with col_xl:
        if st.button("Excel Raporu (.xlsx) Oluştur", use_container_width=True):
            with st.spinner("Çok sekmeli Excel tablosu hazırlanıyor..."):
                xl_bytes = export_excel_workbook(graph, kappa, seed=seed, n_trials=int(r_trials))
                st.session_state["dl_xlsx"] = xl_bytes
        if "dl_xlsx" in st.session_state:
            st.download_button(
                "📥 Excel Dosyasını İndir",
                data=st.session_state["dl_xlsx"],
                file_name="tez_simulasyon_raporu.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

    with col_pdf:
        if st.button("Akademik PDF Raporu Oluştur", type="primary", use_container_width=True):
            with st.spinner("PDF ve akademik grafikler hazırlanıyor..."):
                mc = run_monte_carlo_comparison(graph, kappa, n_trials=int(r_trials), seed=seed)
                pngs = [
                    ("Şekil 1: κ değerine göre ortak olaylı risk, bağımsız risk ve ΔR değişimi.", matplotlib_kappa_png(sweep_df)),
                    ("Şekil 2: Kenarlar arası kovaryans matrisi ısı haritası.", matplotlib_cov_png(cov_df)),
                    ("Şekil 3: Monte Carlo yakınsaması ve analitik doğrulama.", matplotlib_mc_png(mc["convergence"])),
                ]
                pdf_bytes = generate_pdf_report(graph, kappa, seed=seed, n_trials=int(r_trials), png_figures=pngs)
                st.session_state["dl_pdf"] = pdf_bytes
        if "dl_pdf" in st.session_state:
            st.download_button(
                "📥 PDF Raporunu İndir",
                data=st.session_state["dl_pdf"],
                file_name="tez_simulasyon_raporu.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

    st.divider()
    st.subheader("Modelde Açık Bırakılan / Belirsizlik İçerebilecek Noktalar ve Öneriler")
    st.markdown(
        """
        1. **Anahtar izolasyonu ($z=1$) etkisi**: Ortak anahtar izolasyonunun yalnızca $\\kappa$'yı mı, yalnızca $E_K$ kümesini mi, yoksa her ikisini mi değiştirdiği tek biçimde sabitlenmediğinden **3 ayrı mod** olarak parametrik tanımlandı.
        2. **Çoklu anahtar alanları ($K_1, \\dots, K_r$) bağımlılığı**: Çoklu anahtar genişletmesinde olaylar arası ortak neden bağımlılığı belirtilmediğinden **bağımsızlık varsayımı açıkça belirtildi** ve temel tek-$K$ modelinden ayrıldı.
        3. **Monotonluk ($p_e^+ \\ge p_e^-$)**: Gerçek sistemlerde alarm/karantina nedeniyle bazı kenarlarda $p_e^+ < p_e^-$ olabileceğinden monotonluk genel zorunluluk olarak dayatılmadı; karşı örnek testinde (İddia 7) bu durum açıkça gösterildi.
        4. **Yol örtüşmesi ve döngüler**: Yönlü döngülü graflarda sonsuz yürüyüş oluşabileceğinden $J(P_i, P_j)$ ölçüsü **basit yönlü $s$–$t$ yolları** üzerinden tanımlandı.
        5. **Kritik kenar tanımı**: Topolojik kritiklik ($s$–$t$ kesen tekil kenar) ile olasılıksal önem (kaldırma risk düşüşü ve Birnbaum türevi) iki ayrı sütun olarak sunuldu.
        6. **Savunma optimizasyonu maliyetleri**: Gerçek kurumsal bütçe verisi olmadığından kontrol maliyetleri ($c_i$) ve azaltım katsayıları **varsayımsal birim parametreler** olarak tanımlandı.
        """
    )
