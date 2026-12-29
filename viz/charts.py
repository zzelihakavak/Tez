"""Plotly (etkilesimli) ve Matplotlib (akademik PDF/PNG) grafik ureticileri."""

from __future__ import annotations

import io
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plotly_kappa_risk_curves(df: pd.DataFrame, title: str = "κ Değerine Göre Risk Karşılaştırması") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["kappa"], y=df["R_common"], mode="lines+markers", name="R_common (Ortak Olaylı)", line=dict(color="#DC2626", width=2.6)))
    fig.add_trace(go.Scatter(x=df["kappa"], y=df["R_ind"], mode="lines+markers", name="R_ind (Bağımsız)", line=dict(color="#2563EB", width=2.4, dash="dash")))
    fig.update_layout(
        title=title,
        xaxis_title="κ = P(K = 1)",
        yaxis_title="Hedefe Erişim Riski",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.2),
        height=380,
    )
    return fig


def plotly_delta_r_curve(
    x: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
    xlabel: str,
    title: str,
    ylabel: str = "ΔR = R_common − R_ind",
    color: str = "#7C3AED",
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines+markers",
            name="ΔR",
            line=dict(color=color, width=2.6),
            fill="tozeroy",
            fillcolor="rgba(124, 58, 237, 0.12)",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#475569", line_width=1.2)
    fig.update_layout(
        title=title,
        xaxis_title=xlabel,
        yaxis_title=ylabel,
        template="plotly_white",
        hovermode="x unified",
        height=360,
    )
    return fig


def plotly_heatmap(
    df_or_z,
    x=None,
    y=None,
    title: str = "Isı Haritası",
    xlabel: str = "",
    ylabel: str = "",
    colorscale: str = "RdBu_r",
    zmid: Optional[float] = 0.0,
    text_auto: str = ".4f",
    height: int = 460,
) -> go.Figure:
    if isinstance(df_or_z, pd.DataFrame):
        fig = px.imshow(
            df_or_z,
            color_continuous_scale=colorscale,
            color_continuous_midpoint=zmid,
            aspect="auto",
            text_auto=text_auto if len(df_or_z) <= 14 else False,
            title=title,
        )
    else:
        fig = px.imshow(
            df_or_z,
            x=np.round(x, 3) if x is not None else None,
            y=np.round(y, 3) if y is not None else None,
            origin="lower",
            color_continuous_scale=colorscale,
            color_continuous_midpoint=zmid,
            aspect="auto",
            title=title,
            labels={"x": xlabel, "y": ylabel, "color": "Değer"},
        )
    fig.update_layout(
        xaxis_title=xlabel or None,
        yaxis_title=ylabel or None,
        template="plotly_white",
        height=height,
    )
    return fig


def plotly_mc_convergence(conv_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=conv_df["N"], y=conv_df["MC_common"], mode="lines+markers", name="MC R_common", line=dict(color="#DC2626", width=2.2)))
    fig.add_trace(go.Scatter(x=conv_df["N"], y=conv_df["Analytic_common"], mode="lines", name="Analitik R_common", line=dict(color="#991B1B", width=1.6, dash="dash")))
    fig.add_trace(go.Scatter(x=conv_df["N"], y=conv_df["MC_ind"], mode="lines+markers", name="MC R_ind", line=dict(color="#2563EB", width=2.2)))
    fig.add_trace(go.Scatter(x=conv_df["N"], y=conv_df["Analytic_ind"], mode="lines", name="Analitik R_ind", line=dict(color="#1E3A8A", width=1.6, dash="dash")))
    fig.update_layout(
        title="Monte Carlo Yakınsaması (Logaritmik N Ekseni)",
        xaxis_title="Tekrar Sayısı (N)",
        yaxis_title="Tahmin Edilen Risk",
        xaxis_type="log",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.22),
        height=400,
    )
    return fig


def matplotlib_kappa_png(sweep_df: pd.DataFrame) -> bytes:
    """Akademik rapor icin R_common, R_ind ve Delta R PNG goruntusu uretir."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    ax1.plot(sweep_df["kappa"], sweep_df["R_common"], "r-o", markersize=3.5, linewidth=1.9, label=r"$R_{\mathrm{common}}$")
    ax1.plot(sweep_df["kappa"], sweep_df["R_ind"], "b--s", markersize=3.2, linewidth=1.7, label=r"$R_{\mathrm{ind}}$")
    ax1.set_xlabel(r"$\kappa = P(K = 1)$")
    ax1.set_ylabel("Hedefe Erişim Riski")
    ax1.set_title("Ortak Olaylı ve Bağımsız Model Riski")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(sweep_df["kappa"], sweep_df["Delta_R"], color="#7C3AED", marker="o", markersize=3.5, linewidth=1.9, label=r"$\Delta R$")
    ax2.axhline(0.0, color="#334155", linestyle="--", linewidth=1.1)
    ax2.fill_between(sweep_df["kappa"], sweep_df["Delta_R"], 0.0, alpha=0.14, color="#7C3AED")
    ax2.set_xlabel(r"$\kappa = P(K = 1)$")
    ax2.set_ylabel(r"$\Delta R = R_{\mathrm{common}} - R_{\mathrm{ind}}$")
    ax2.set_title(r"$\kappa$ Değerine Göre $\Delta R$ Değişimi")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    return buf.getvalue()


def matplotlib_cov_png(cov_df: pd.DataFrame) -> bytes:
    """Akademik rapor icin kovaryans isi haritasi PNG goruntusu uretir."""
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=160)
    vmax = max(abs(float(cov_df.values.min())), abs(float(cov_df.values.max())), 1e-6)
    im = ax.imshow(cov_df.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cov_df.columns)))
    ax.set_xticklabels(cov_df.columns, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(cov_df.index)))
    ax.set_yticklabels(cov_df.index, fontsize=7)
    ax.set_title(r"Kenarlar Arası Kovaryans Matrisi $\mathrm{Cov}(X_e, X_f)$")
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    return buf.getvalue()


def matplotlib_mc_png(conv_df: pd.DataFrame) -> bytes:
    """Akademik rapor icin Monte Carlo yakinsama PNG goruntusu uretir."""
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=160)
    ax.semilogx(conv_df["N"], conv_df["MC_common"], "r-o", markersize=3, linewidth=1.7, label=r"MC $\hat{R}_{\mathrm{common}}$")
    ax.semilogx(conv_df["N"], conv_df["Analytic_common"], "r--", linewidth=1.2, alpha=0.8, label=r"Analitik $R_{\mathrm{common}}$")
    ax.semilogx(conv_df["N"], conv_df["MC_ind"], "b-s", markersize=3, linewidth=1.7, label=r"MC $\hat{R}_{\mathrm{ind}}$")
    ax.semilogx(conv_df["N"], conv_df["Analytic_ind"], "b--", linewidth=1.2, alpha=0.8, label=r"Analitik $R_{\mathrm{ind}}$")
    ax.set_xlabel("Monte Carlo Tekrar Sayısı (N)")
    ax.set_ylabel("Hedefe Erişim Riski")
    ax.set_title("Monte Carlo Yakınsaması ve Analitik Doğrulama")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    return buf.getvalue()
