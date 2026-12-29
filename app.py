"""Gebze Teknik Universitesi — Matematik Yuksek Lisans Arastirma Simulatoru.

Ortak Kriptografik Anahtar Ele Gecirme Olaylarinin Olasiliksal Saldiri
Graflarinda Risk Uzerindeki Etkisinin Simulasyonu.

Calistirmak icin:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from core.common_event import compute_common_vs_independent
from core.scenario import build_default_corporate_graph
from ui.tabs.group_analysis import (
    render_tab18_monte_carlo,
    render_tab19_sensitivity,
    render_tab20_report,
)
from ui.tabs.group_canonical import (
    render_tab07_series,
    render_tab08_parallel,
    render_tab09_mixed_sp,
)
from ui.tabs.group_core import (
    render_tab01_overview,
    render_tab02_attack_graph,
    render_tab03_common_model,
    render_tab04_independent_model,
    render_tab05_delta_r,
    render_tab06_covariance,
)
from ui.tabs.group_cyber import (
    render_tab14_cyber_scenarios,
    render_tab15_key_isolation,
    render_tab16_segmentation,
    render_tab17_optimization,
)
from ui.tabs.group_topology import (
    render_tab10_path_overlap,
    render_tab11_min_cuts,
    render_tab12_critical,
    render_tab13_graph_size,
)
from ui.theme import inject_theme


TABS = [
    "1. Genel Bakış",
    "2. Saldırı Grafı",
    "3. Ortak Anahtar Modeli",
    "4. Bağımsız Model",
    "5. Delta R Analizi",
    "6. Kovaryans ve Bağımlılık",
    "7. Seri Graf",
    "8. Paralel Graf",
    "9. Karma Seri-Paralel Graflar",
    "10. Yol Örtüşmesi",
    "11. Minimal Kesit Kümeleri",
    "12. Kritik Düğüm ve Kenarlar",
    "13. Graf Büyüklüğü",
    "14. Siber Güvenlik Senaryoları",
    "15. Anahtar İzolasyonu",
    "16. Network Segmentation",
    "17. Savunma Optimizasyonu",
    "18. Monte Carlo",
    "19. Duyarlılık Analizi",
    "20. Matematiksel Sonuçlar ve Rapor",
]


def _init_state() -> None:
    if "graph" not in st.session_state:
        st.session_state["graph"] = build_default_corporate_graph()


def main() -> None:
    st.set_page_config(
        page_title="Ortak Anahtar Risk Simülatörü | GTÜ Matematik",
        page_icon="🔐",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()
    _init_state()

    graph = st.session_state["graph"]

    with st.sidebar:
        st.markdown("### 🔐 Ortak Anahtar Risk Simülatörü")
        st.caption("GTÜ Matematik Yüksek Lisans Araştırma Paneli")
        st.divider()

        kappa = st.slider(
            "κ = P(K = 1) (Ortak Anahtar Olayı)",
            min_value=0.0,
            max_value=1.0,
            value=0.35,
            step=0.01,
            help="K=1 ortak kriptografik anahtar ele geçirilme olayının olasılığı. Kenar olasılıklarından bağımsız bir parametredir.",
        )

        node_ids = list(graph.nodes.keys())
        if graph.source in node_ids:
            s_idx = node_ids.index(graph.source)
        else:
            s_idx = 0
        if graph.target in node_ids:
            t_idx = node_ids.index(graph.target)
        else:
            t_idx = max(0, len(node_ids) - 1)

        c_s, c_t = st.columns(2)
        sel_s = c_s.selectbox("Başlangıç (s)", node_ids, index=s_idx)
        sel_t = c_t.selectbox("Hedef (t)", node_ids, index=t_idx)
        graph.source = sel_s
        graph.target = sel_t

        seed = st.number_input("Random Seed", min_value=0, max_value=999_999, value=42, step=1)

        if st.button("Varsayılan Kurumsal Grafı Sıfırla", use_container_width=True):
            st.session_state["graph"] = build_default_corporate_graph()
            st.session_state.pop("exp_graph", None)
            st.session_state.pop("exp_history", None)
            st.session_state.pop("mc_last", None)
            st.rerun()

        st.divider()
        live_res = compute_common_vs_independent(graph, kappa)
        rel_live = graph.relevant_subgraph()
        st.markdown("**Anlık Risk Özeti**")
        st.metric("R_common", f"{live_res.r_common:.5f}")
        st.metric("R_ind", f"{live_res.r_ind:.5f}")
        st.metric("ΔR", f"{live_res.delta_r:+.5f}")
        st.caption(
            f"Aktif ({graph.source}→{graph.target}): "
            f"|V|={len(rel_live.nodes)} · |E|={len(rel_live.edges)} · |E_K|={len(rel_live.affected_edges())}"
        )

        st.divider()
        selected_tab = st.radio("Simülasyon Sekmeleri", TABS, index=0, label_visibility="visible")

    dispatch = {
        TABS[0]: lambda: render_tab01_overview(graph, kappa),
        TABS[1]: lambda: render_tab02_attack_graph(graph, kappa),
        TABS[2]: lambda: render_tab03_common_model(graph, kappa),
        TABS[3]: lambda: render_tab04_independent_model(graph, kappa),
        TABS[4]: lambda: render_tab05_delta_r(graph, kappa),
        TABS[5]: lambda: render_tab06_covariance(graph, kappa),
        TABS[6]: lambda: render_tab07_series(kappa),
        TABS[7]: lambda: render_tab08_parallel(kappa),
        TABS[8]: lambda: render_tab09_mixed_sp(kappa),
        TABS[9]: lambda: render_tab10_path_overlap(graph, kappa),
        TABS[10]: lambda: render_tab11_min_cuts(graph, kappa),
        TABS[11]: lambda: render_tab12_critical(graph, kappa),
        TABS[12]: lambda: render_tab13_graph_size(graph, kappa),
        TABS[13]: lambda: render_tab14_cyber_scenarios(graph, kappa),
        TABS[14]: lambda: render_tab15_key_isolation(graph, kappa),
        TABS[15]: lambda: render_tab16_segmentation(graph, kappa),
        TABS[16]: lambda: render_tab17_optimization(graph, kappa),
        TABS[17]: lambda: render_tab18_monte_carlo(graph, kappa, int(seed)),
        TABS[18]: lambda: render_tab19_sensitivity(graph, kappa),
        TABS[19]: lambda: render_tab20_report(graph, kappa, int(seed)),
    }

    dispatch[selected_tab]()


if __name__ == "__main__":
    main()
