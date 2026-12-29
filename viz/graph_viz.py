"""Etkilesimli Plotly yonlu saldiri grafi gorsellestirmesi.

Ozellikler:
  - Dugum rollerine gore belirgin renk kodlamasi (Saldirgan: kirmizi, Hedef: mor/altin,
    Kimlik Dogrulama: mavi, Anahtar Yonetimi: turuncu, Servis: arduvaz, Bulut Hedef: camgobegi)
  - E_K (ortak anahtardan etkilenen) kenarlar vurgulu renkte, etkilenmeyenler notr
  - Kritik kenarlar, minimal kesit kumeleri ve secili kenarlar icin ozel vurgular
  - Paralel kenarlari ayirmak icin egrisel (quadratic Bezier) kenar cizimi
  - Yonlu ok baslari ve tiklanabilir kenar orta-nokta isaretleri
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
import plotly.graph_objects as go

from core.models import AttackGraph, NODE_ROLES


ROLE_COLORS: Dict[str, str] = {
    "attacker": "#DC2626",         # kirmizi
    "entry": "#0EA5E9",            # acik mavi
    "service": "#475569",          # arduvaz
    "auth": "#2563EB",             # mavi (kimlik dogrulama)
    "key_mgmt": "#D97706",         # turuncu/kehribar (anahtar yonetimi)
    "target": "#7C3AED",           # mor (birincil hedef)
    "target_secondary": "#0D9488", # camgobegi (bulut/ikincil hedef)
    "neutral": "#94A3B8",          # notr gri
}

ROLE_SYMBOLS: Dict[str, str] = {
    "attacker": "diamond",
    "entry": "circle",
    "service": "square",
    "auth": "hexagon",
    "key_mgmt": "pentagon",
    "target": "star",
    "target_secondary": "star-triangle-up",
    "neutral": "circle",
}


def compute_node_positions(graph: AttackGraph) -> Dict[str, Tuple[float, float]]:
    """Dugum koordinatlari mevcutsa kullanir, yoksa NetworkX duzen algoritmasi uretir."""
    all_have_pos = all(n.pos is not None for n in graph.nodes.values())
    if all_have_pos and graph.nodes:
        return {nid: n.pos for nid, n in graph.nodes.items() if n.pos is not None}

    mg = graph.to_simple_digraph()
    if mg.number_of_nodes() == 0:
        return {}
    try:
        raw = nx.spring_layout(mg, seed=42, k=1.8)
    except Exception:
        raw = {nid: (float(i), 0.0) for i, nid in enumerate(graph.nodes)}

    # Mevcut pos olanlari koru
    out: Dict[str, Tuple[float, float]] = {}
    for nid, n in graph.nodes.items():
        if n.pos is not None:
            out[nid] = n.pos
        else:
            p = raw.get(nid, (0.0, 0.0))
            out[nid] = (float(p[0]) * 4.0, float(p[1]) * 2.5)
    return out


def _quad_bezier(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    n_pts: int = 21,
) -> Tuple[List[float], List[float]]:
    t = np.linspace(0.0, 1.0, n_pts)
    xs = ((1 - t) ** 2) * p0[0] + 2 * (1 - t) * t * p1[0] + (t ** 2) * p2[0]
    ys = ((1 - t) ** 2) * p0[1] + 2 * (1 - t) * t * p1[1] + (t ** 2) * p2[1]
    return xs.tolist(), ys.tolist()


def build_attack_graph_figure(
    graph: AttackGraph,
    kappa: Optional[float] = None,
    show_labels: bool = True,
    show_marginal_in_label: bool = False,
    highlight_edges: Optional[Set[str]] = None,
    highlight_color: str = "#E11D48",
    highlight_name: str = "Vurgulanan Kenar",
    critical_edges: Optional[Set[str]] = None,
    selected_edge_id: Optional[str] = None,
    title: Optional[str] = None,
    height: int = 580,
    only_relevant_st: bool = False,
) -> go.Figure:
    """AttackGraph icin etkilesimli Plotly Figure uretir."""
    if only_relevant_st:
        graph = graph.relevant_subgraph()
    pos = compute_node_positions(graph)
    fig = go.Figure()

    # Paralel veya karsilikli kenarlari egrisel cizmek icin grupla
    pair_groups: Dict[Tuple[str, str], List[str]] = {}
    for eid, e in graph.edges.items():
        pair_groups.setdefault((e.source, e.target), []).append(eid)

    annotations = []
    mid_x, mid_y, mid_hover, mid_text, mid_custom = [], [], [], [], []
    legend_flags = {"ek": False, "non_ek": False, "crit": False, "hl": False}

    for (u, v), eids in pair_groups.items():
        if u not in pos or v not in pos:
            continue
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            # Oz-dongu
            nx_vec, ny_vec = 0.0, 1.0
        else:
            nx_vec, ny_vec = -dy / dist, dx / dist

        has_reverse = (v, u) in pair_groups and u != v
        count = len(eids)

        for idx, eid in enumerate(eids):
            e = graph.edges[eid]
            # Egrilik miktari
            if u == v:
                offset = 0.7 + 0.3 * idx
                cx, cy = x0 + offset, y0 + offset
                xs, ys = _quad_bezier((x0, y0), (cx, cy + 0.5), (x0 + 0.01, y0 + 0.01))
            else:
                if count == 1 and not has_reverse:
                    curve = 0.0
                else:
                    spread = (idx - (count - 1) / 2.0) * 0.55
                    if has_reverse and count == 1:
                        spread = 0.32
                    elif has_reverse:
                        spread += 0.25
                    curve = spread
                cx = (x0 + x1) / 2.0 + nx_vec * curve
                cy = (y0 + y1) / 2.0 + ny_vec * curve
                xs, ys = _quad_bezier((x0, y0), (cx, cy), (x1, y1), n_pts=25)

            # Renk ve kalinlik oncelik sirasi
            is_selected = selected_edge_id == eid
            is_hl = highlight_edges is not None and eid in highlight_edges
            is_crit = critical_edges is not None and eid in critical_edges
            is_ek = e.affected_by_k

            if is_selected:
                color, width, dash, lg = "#111827", 4.5, "solid", None
            elif is_hl:
                color, width, dash, lg = highlight_color, 4.0, "solid", "hl"
            elif is_crit:
                color, width, dash, lg = "#9333EA", 3.6, "dash", "crit"
            elif is_ek:
                color, width, dash, lg = "#EA580C", 2.8, "solid", "ek"
            else:
                color, width, dash, lg = "#64748B", 1.8, "solid", "non_ek"

            show_leg = False
            leg_name = ""
            if lg == "ek" and not legend_flags["ek"]:
                legend_flags["ek"] = True
                show_leg, leg_name = True, "E_K (Ortak Anahtardan Etkilenen)"
            elif lg == "non_ek" and not legend_flags["non_ek"]:
                legend_flags["non_ek"] = True
                show_leg, leg_name = True, "E \\ E_K (Etkilenmeyen)"
            elif lg == "crit" and not legend_flags["crit"]:
                legend_flags["crit"] = True
                show_leg, leg_name = True, "Topolojik Kritik Kenar"
            elif lg == "hl" and not legend_flags["hl"]:
                legend_flags["hl"] = True
                show_leg, leg_name = True, highlight_name

            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line=dict(color=color, width=width, dash=dash),
                    hoverinfo="skip",
                    name=leg_name if show_leg else eid,
                    legendgroup=lg or eid,
                    showlegend=show_leg,
                )
            )

            # Yonlu ok basi (hedef dugumden biraz geride)
            ax_i = -4
            if len(xs) >= 5:
                annotations.append(
                    dict(
                        x=xs[-3],
                        y=ys[-3],
                        ax=xs[ax_i],
                        ay=ys[ax_i],
                        xref="x",
                        yref="y",
                        axref="x",
                        ayref="y",
                        showarrow=True,
                        arrowhead=3,
                        arrowsize=1.15,
                        arrowwidth=max(1.5, width * 0.7),
                        arrowcolor=color,
                        text="",
                    )
                )

            # Orta nokta tiklama/hover isareti ve etiket
            mx, my = xs[len(xs) // 2], ys[len(ys) // 2]
            lbl = f"{e.p_minus:.2f}/{e.p_plus:.2f}"
            if show_marginal_in_label and kappa is not None:
                lbl += f" (q={e.marginal_prob(kappa):.2f})"

            hover_lines = [
                f"<b>{eid}: {e.source} → {e.target}</b>",
                f"Açıklama: {e.description}",
                f"Kategori: {e.attack_category}",
                f"p_e⁻ (K=0): {e.p_minus:.4f}",
                f"p_e⁺ (K=1): {e.p_plus:.4f}",
                f"Δp = p⁺ − p⁻: {e.delta_p:+.4f}",
            ]
            if kappa is not None:
                hover_lines.append(f"q_e (marjinal, κ={kappa:.2f}): {e.marginal_prob(kappa):.4f}")
            hover_lines.append(f"E_K içinde mi?: {'Evet' if is_ek else 'Hayır'}")
            hover_lines.append("<i>Not: Varsayımsal araştırma parametresi</i>")

            mid_x.append(mx)
            mid_y.append(my)
            mid_hover.append("<br>".join(hover_lines))
            mid_text.append(lbl if show_labels else "")
            mid_custom.append(eid)

    # Kenar orta noktalari (tiklanabilir / hover)
    if mid_x:
        fig.add_trace(
            go.Scatter(
                x=mid_x,
                y=mid_y,
                mode="markers+text" if show_labels else "markers",
                text=mid_text,
                textposition="top center",
                textfont=dict(size=9.5, color="#1E293B"),
                marker=dict(size=10, color="rgba(255,255,255,0.65)", line=dict(width=0.5, color="rgba(100,116,139,0.4)")),
                hovertext=mid_hover,
                hoverinfo="text",
                customdata=mid_custom,
                name="Kenar Bilgileri (p⁻/p⁺)",
                showlegend=False,
            )
        )

    # Dugumleri rollere gore gruplayarak ciz (lejant temiz olsun)
    role_groups: Dict[str, List[str]] = {}
    for nid, n in graph.nodes.items():
        if nid in pos:
            role_groups.setdefault(n.role, []).append(nid)

    for role, nids in role_groups.items():
        nx_list = [pos[nid][0] for nid in nids]
        ny_list = [pos[nid][1] for nid in nids]
        n_labels = [nid for nid in nids]
        n_hovers = []
        n_sizes = []
        n_border_colors = []
        n_border_widths = []
        for nid in nids:
            n = graph.nodes[nid]
            tag = ""
            if nid == graph.source:
                tag = " [BAŞLANGIÇ s]"
                n_border_colors.append("#7F1D1D")
                n_border_widths.append(3.2)
                n_sizes.append(36)
            elif nid == graph.target:
                tag = " [BİRİNCİL HEDEF t]"
                n_border_colors.append("#F59E0B")
                n_border_widths.append(3.5)
                n_sizes.append(38)
            elif graph.secondary_target and nid == graph.secondary_target:
                tag = " [İKİNCİL HEDEF t2]"
                n_border_colors.append("#115E59")
                n_border_widths.append(3.0)
                n_sizes.append(34)
            else:
                n_border_colors.append("#FFFFFF")
                n_border_widths.append(2.0)
                n_sizes.append(28)
            clean_lbl = n.label.replace("\n", " ")
            n_hovers.append(
                f"<b>{clean_lbl}{tag}</b><br>"
                f"Rol: {ROLE_ROLES_TR(role)}<br>"
                f"Güvenlik Alanı: {n.security_domain}<br>"
                f"{n.description}"
            )

        fig.add_trace(
            go.Scatter(
                x=nx_list,
                y=ny_list,
                mode="markers+text",
                text=n_labels,
                textposition="middle center",
                textfont=dict(color="white", size=10.5, family="Arial Black"),
                hovertext=n_hovers,
                hoverinfo="text",
                marker=dict(
                    symbol=ROLE_SYMBOLS.get(role, "circle"),
                    size=n_sizes,
                    color=ROLE_COLORS.get(role, "#64748B"),
                    line=dict(color=n_border_colors, width=n_border_widths),
                ),
                name=ROLE_ROLES_TR(role),
            )
        )

    fig.update_layout(
        title=dict(text=title or graph.name, font=dict(size=14, color="#0F172A")),
        annotations=annotations,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(size=10),
        ),
        hovermode="closest",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=20, r=20, t=48, b=70),
        height=height,
    )
    return fig


def ROLE_ROLES_TR(role: str) -> str:
    return NODE_ROLES.get(role, role)
