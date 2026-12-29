"""Akademik raporlama modulu: PDF (Turkce Unicode), CSV, Excel ve PNG ciktilari.

PDF raporu ReportLab + sistem Unicode fontu (Arial Unicode / Arial) kullanir;
boylece Turkce karakterler (ç, ğ, ı, İ, ö, ş, ü) ve temel matematik simgeleri
duzgun goruntulenir.
"""

from __future__ import annotations

import io
import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from core.common_event import compute_common_vs_independent, kappa_sweep, verify_marginal_equivalence
from core.counterexamples import run_all_conjecture_checks
from core.covariance import covariance_matrix
from core.models import AttackGraph
from core.monte_carlo import run_monte_carlo_comparison
from core.scenario import CRYPTO_CONTEXT_NOTE, HYPOTHETICAL_DATA_WARNING
from core.topology import minimal_cuts_table, path_summary_table


def _register_turkish_font() -> Tuple[str, str]:
    """Sistemde bulunan Turkce destekli TTF fontu kaydeder."""
    candidates = [
        ("/Library/Fonts/Arial Unicode.ttf", "/Library/Fonts/Arial Unicode.ttf"),
        ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for reg_path, bold_path in candidates:
        if os.path.exists(reg_path):
            try:
                pdfmetrics.registerFont(TTFont("TRFont", reg_path))
                if os.path.exists(bold_path):
                    pdfmetrics.registerFont(TTFont("TRFontBold", bold_path))
                    return "TRFont", "TRFontBold"
                return "TRFont", "TRFont"
            except Exception:
                continue
    return "Helvetica", "Helvetica-Bold"


def export_parameters_json(
    graph: AttackGraph,
    kappa: float,
    seed: int,
    n_trials: int,
) -> bytes:
    """Tum deney parametrelerini tekrarlanabilir JSON formatinda dondurur."""
    payload = {
        "generated_at": datetime.now().isoformat(),
        "graph_name": graph.name,
        "source": graph.source,
        "target": graph.target,
        "secondary_target": graph.secondary_target,
        "kappa": kappa,
        "random_seed": seed,
        "monte_carlo_trials": n_trials,
        "hypothetical_warning": HYPOTHETICAL_DATA_WARNING,
        "crypto_note": CRYPTO_CONTEXT_NOTE,
        "nodes": [n.to_dict() for n in graph.nodes.values()],
        "edges": [e.to_dict(kappa) for e in graph.edges.values()],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


def export_results_csv(df: pd.DataFrame) -> bytes:
    """DataFrame'i UTF-8 BOM'lu CSV olarak disari aktarir (Excel'de Turkce uyumlu)."""
    return df.to_csv(index=False).encode("utf-8-sig")


def export_excel_workbook(
    graph: AttackGraph,
    kappa: float,
    seed: int = 42,
    n_trials: int = 100_000,
) -> bytes:
    """Tum deney sonuclarini cok sekmeli Excel (.xlsx) dosyasina aktarir."""
    res = compute_common_vs_independent(graph, kappa)
    marg_df = verify_marginal_equivalence(graph, kappa)
    sweep_df = kappa_sweep(graph, [i / 20.0 for i in range(21)])
    cov_df = covariance_matrix(graph, kappa)
    paths_df = path_summary_table(graph)
    cuts_df = minimal_cuts_table(graph)
    mc = run_monte_carlo_comparison(graph, kappa, n_trials=n_trials, seed=seed)
    ce_df = pd.DataFrame(run_all_conjecture_checks(seed=seed))

    nodes_df = pd.DataFrame([n.to_dict() for n in graph.nodes.values()])
    edges_df = pd.DataFrame([e.to_dict(kappa) for e in graph.edges.values()])
    summary_df = pd.DataFrame(
        [
            {"Parametre / Sonuç": "Graf Adı", "Değer": graph.name},
            {"Parametre / Sonuç": "Başlangıç (s)", "Değer": graph.source},
            {"Parametre / Sonuç": "Hedef (t)", "Değer": graph.target},
            {"Parametre / Sonuç": "κ = P(K=1)", "Değer": kappa},
            {"Parametre / Sonuç": "Random Seed", "Değer": seed},
            {"Parametre / Sonuç": "Monte Carlo N", "Değer": n_trials},
            {"Parametre / Sonuç": "R(G, p⁻) [K=0]", "Değer": res.r_k0},
            {"Parametre / Sonuç": "R(G, p⁺) [K=1]", "Değer": res.r_k1},
            {"Parametre / Sonuç": "R_common", "Değer": res.r_common},
            {"Parametre / Sonuç": "R_ind", "Değer": res.r_ind},
            {"Parametre / Sonuç": "ΔR = R_common - R_ind", "Değer": res.delta_r},
            {"Parametre / Sonuç": "|ΔR|", "Değer": res.abs_delta_r},
            {"Parametre / Sonuç": "MC R_common", "Değer": mc["mc_r_common"]},
            {"Parametre / Sonuç": "MC SE(R_common)", "Değer": mc["se_common"]},
            {"Parametre / Sonuç": "MC R_ind", "Değer": mc["mc_r_ind"]},
            {"Parametre / Sonuç": "MC SE(R_ind)", "Değer": mc["se_ind"]},
            {"Parametre / Sonuç": "Not", "Değer": HYPOTHETICAL_DATA_WARNING},
        ]
    )

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Ozet", index=False)
        nodes_df.to_excel(writer, sheet_name="Dugumler", index=False)
        edges_df.to_excel(writer, sheet_name="Kenarlar", index=False)
        marg_df.to_excel(writer, sheet_name="Marjinal_Dogrulama", index=False)
        sweep_df.to_excel(writer, sheet_name="Kappa_Tarama", index=False)
        cov_df.to_excel(writer, sheet_name="Kovaryans_Matrisi")
        paths_df.to_excel(writer, sheet_name="Basit_Yollar", index=False)
        cuts_df.to_excel(writer, sheet_name="Minimal_Kesitler", index=False)
        mc["convergence"].to_excel(writer, sheet_name="MC_Yakinsama", index=False)
        ce_df.to_excel(writer, sheet_name="Iddia_ve_Karsi_Ornek", index=False)

    return buf.getvalue()


def generate_pdf_report(
    graph: AttackGraph,
    kappa: float,
    seed: int = 42,
    n_trials: int = 100_000,
    png_figures: Optional[List[Tuple[str, bytes]]] = None,
) -> bytes:
    """Turkce akademik PDF raporu uretir."""
    reg_font, bold_font = _register_turkish_font()
    res = compute_common_vs_independent(graph, kappa)
    mc = run_monte_carlo_comparison(graph, kappa, n_trials=n_trials, seed=seed)
    ce_list = run_all_conjecture_checks(seed=seed)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="Ortak Kriptografik Anahtar Ele Geçirme Risk Simülasyon Raporu",
    )

    styles = getSampleStyleSheet()
    st_title = ParagraphStyle("TRTitle", parent=styles["Title"], fontName=bold_font, fontSize=15, leading=20, spaceAfter=8)
    st_h2 = ParagraphStyle("TRH2", parent=styles["Heading2"], fontName=bold_font, fontSize=11.5, leading=15, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#1B365D"))
    st_body = ParagraphStyle("TRBody", parent=styles["BodyText"], fontName=reg_font, fontSize=8.8, leading=12.5, spaceAfter=5)
    st_small = ParagraphStyle("TRSmall", parent=styles["BodyText"], fontName=reg_font, fontSize=7.5, leading=10, textColor=colors.HexColor("#444444"))

    story = []
    story.append(Paragraph("ORTAK KRİPTOGRAFİK ANAHTAR ELE GEÇİRME OLAYLARININ OLASILIKSAL SALDIRI GRAFLARINDA RİSK ÜZERİNDEKİ ETKİSİ", st_title))
    story.append(Paragraph(f"Gebze Teknik Üniversitesi — Matematik Yüksek Lisans Araştırma Simülasyon Raporu | Tarih: {datetime.now().strftime('%Y-%m-%d %H:%M')} | Random Seed: {seed}", st_small))
    story.append(Spacer(1, 8))

    story.append(Paragraph("1. Parametre Uyarısı ve Kriptografik Bağlam", st_h2))
    story.append(Paragraph(HYPOTHETICAL_DATA_WARNING, st_body))
    story.append(Paragraph(CRYPTO_CONTEXT_NOTE, st_body))

    story.append(Paragraph("2. Kullanılan Formüller ve Hesaplama Adımları", st_h2))
    formulas = [
        "• Ortak olaylı model (koşullu bağımsızlık): R_common = (1 - κ)·R(G, p⁻) + κ·R(G, p⁺)",
        "• Marjinal kenar olasılığı: q_e = (1 - κ)·p_e⁻ + κ·p_e⁺",
        "• Bağımsız model: R_ind = R(G, q)",
        "• İşaretli risk farkı: ΔR = R_common - R_ind   (|ΔR| fark büyüklüğü)",
        "• Kovaryans: Cov(X_e, X_f) = κ(1 - κ)(p_e⁺ - p_e⁻)(p_f⁺ - p_f⁻)",
        "• Monte Carlo standart hatası: SE(R̂) = √(R̂(1 - R̂) / N)",
    ]
    for f in formulas:
        story.append(Paragraph(f, st_body))

    story.append(Paragraph("3. Temel Model ve Monte Carlo Sonuçları", st_h2))
    summary_data = [
        ["Metrik", "Değer"],
        ["Graf Adı", graph.name],
        ["|V| / |E| / |E_K|", f"{res.total_nodes} / {res.total_edges} / {res.e_k_count}"],
        ["Başlangıç (s) → Hedef (t)", f"{res.source} → {res.target}"],
        ["κ = P(K = 1)", f"{kappa:.4f}"],
        ["R(G, p⁻)  [K = 0]", f"{res.r_k0:.6f}"],
        ["R(G, p⁺)  [K = 1]", f"{res.r_k1:.6f}"],
        ["R_common (Analitik)", f"{res.r_common:.6f}"],
        ["R_ind (Analitik)", f"{res.r_ind:.6f}"],
        ["ΔR = R_common - R_ind", f"{res.delta_r:+.6f}"],
        ["|ΔR|", f"{res.abs_delta_r:.6f}"],
        [f"MC R_common (N={n_trials:,})", f"{mc['mc_r_common']:.6f} ± {1.96*mc['se_common']:.6f} (SE={mc['se_common']:.6f})"],
        [f"MC R_ind (N={n_trials:,})", f"{mc['mc_r_ind']:.6f} ± {1.96*mc['se_ind']:.6f} (SE={mc['se_ind']:.6f})"],
        ["MC ΔR", f"{mc['mc_delta_r']:+.6f} (Analitik fark: {mc['err_delta_r']:.6f})"],
        ["Yorum", res.interpretation],
    ]
    tbl = Table(summary_data, colWidths=[6.2 * cm, 11.0 * cm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), bold_font),
                ("FONTNAME", (0, 1), (-1, -1), reg_font),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 8))

    story.append(Paragraph("4. Kenar Listesi ve Olasılık Parametreleri", st_h2))
    edge_rows = [["ID", "Geçiş", "p⁻", "p⁺", "q_e", "E_K?"]]
    for eid, e in graph.edges.items():
        edge_rows.append(
            [
                eid,
                f"{e.source}→{e.target}",
                f"{e.p_minus:.3f}",
                f"{e.p_plus:.3f}",
                f"{e.marginal_prob(kappa):.3f}",
                "Evet" if e.affected_by_k else "Hayır",
            ]
        )
    etbl = Table(edge_rows, colWidths=[1.8 * cm, 3.0 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 1.8 * cm])
    etbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), bold_font),
                ("FONTNAME", (0, 1), (-1, -1), reg_font),
                ("FONTSIZE", (0, 0), (-1, -1), 7.6),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("ALIGN", (2, 1), (-1, -1), "CENTER"),
            ]
        )
    )
    story.append(etbl)
    story.append(Spacer(1, 8))

    if png_figures:
        story.append(Paragraph("5. Akademik Grafikler", st_h2))
        for caption, img_bytes in png_figures:
            story.append(Paragraph(caption, st_small))
            img_buf = io.BytesIO(img_bytes)
            rl_img = RLImage(img_buf, width=16.5 * cm, height=8.2 * cm)
            story.append(rl_img)
            story.append(Spacer(1, 6))

    story.append(Paragraph("6. Matematiksel İddia ve Karşı Örnek Araştırması Özeti", st_h2))
    ce_rows = [["#", "İddia", "Sonuç"]]
    for item in ce_list:
        ce_rows.append([str(item["id"]), Paragraph(str(item["claim"]), st_small), Paragraph(str(item["status"]), st_small)])
    ctbl = Table(ce_rows, colWidths=[0.8 * cm, 11.2 * cm, 5.2 * cm])
    ctbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), bold_font),
                ("FONTNAME", (0, 1), (-1, -1), reg_font),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(ctbl)

    doc.build(story)
    return buf.getvalue()
