"""Arayuz tema yardimcilari, akademik bilgi kutulari ve bicimlendirme."""

from __future__ import annotations

import streamlit as st

from core.scenario import CRYPTO_CONTEXT_NOTE, HYPOTHETICAL_DATA_WARNING


CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        max-width: 1400px;
    }
    .kpi-card {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
    }
    .kpi-label {
        font-size: 0.76rem;
        color: #475569;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .kpi-value {
        font-size: 1.38rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.15rem;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 0.1rem;
    }
    .formula-box {
        background: #f8fafc;
        border-left: 4px solid #1d4ed8;
        padding: 0.65rem 1rem;
        border-radius: 4px;
        margin: 0.5rem 0 0.85rem 0;
    }
</style>
"""


def inject_theme() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def kpi_card(label: str, value: str, subtitle: str = "", accent: str = "#0f172a") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color:{accent};">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_assumption_banner(compact: bool = True) -> None:
    if compact:
        st.caption(f"ℹ️ {HYPOTHETICAL_DATA_WARNING}")
    else:
        st.info(HYPOTHETICAL_DATA_WARNING)
        st.warning(CRYPTO_CONTEXT_NOTE)


def delta_r_color(delta_r: float) -> str:
    if delta_r > 1e-12:
        return "#dc2626"  # kirmizi: bagimsiz model dusuk tahmin ediyor
    if delta_r < -1e-12:
        return "#2563eb"  # mavi: bagimsiz model yuksek tahmin ediyor
    return "#334155"


def render_formula_note(title: str, latex_expr: str, assumption: str) -> None:
    st.markdown(f"**{title}**")
    st.latex(latex_expr)
    st.caption(f"Varsayım: {assumption}")
