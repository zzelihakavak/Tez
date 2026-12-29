"""Karsi ornek arama ve matematiksel iddia arastirmasi (Bolum 23).

UYARI: Bu moduldeki sayisal deneyler matematiksel teorem ispati DEGILDIR.
Bir iddianin yanlis oldugu tek bir karsi ornekle gosterilebilir; ancak
karsi ornek bulunamamasi iddiayi genel olarak ispatlamaz.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from core.canonical_graphs import (
    build_mixed_series_parallel_structures,
    build_parallel_graph,
    build_series_graph,
)
from core.common_event import compute_common_vs_independent
from core.cyber_extensions import apply_key_isolation_single_k
from core.models import AttackGraph, EdgeSpec, NodeSpec
from core.topology import minimal_st_cuts


def run_all_conjecture_checks(seed: int = 42, n_random_trials: int = 120) -> List[Dict[str, object]]:
    """Bolum 23'teki 7 iddianin tumunu deneysel olarak inceler."""
    rng = np.random.default_rng(seed)
    results: List[Dict[str, object]] = []

    # ---- IDDIA 1: p_e^+ >= p_e^- tum kenarlar icin saglanirsa Delta R >= 0 midir? ----
    # Karsi ornek: 2 kenarli paralel graf!
    g1 = build_parallel_graph([0.25, 0.25], [0.80, 0.80], "Karşı Örnek: Paralel Graf")
    r1 = compute_common_vs_independent(g1, kappa=0.40)
    results.append(
        {
            "id": 1,
            "claim": "p_e⁺ ≥ p_e⁻ bütün kenarlar için sağlanırsa ΔR her zaman pozitif midir?",
            "status": "YANLIŞ (Karşı Örnek Bulundu)",
            "summary": (
                f"2 kenarlı paralel grafta p⁻=[0.25, 0.25], p⁺=[0.80, 0.80], κ=0.40 iken "
                f"R_common={r1.r_common:.6f}, R_ind={r1.r_ind:.6f} ve ΔR={r1.delta_r:.6f} < 0."
            ),
            "counterexample": "2-kenarlı paralel graf (ΔR = -κ(1-κ)(p⁺-p⁻)² < 0).",
            "delta_r": r1.delta_r,
            "graph_params": "p⁻=0.25, p⁺=0.80, κ=0.40",
            "note": "Bu bir karşı örnektir; dolayısıyla genel iddia reddedilir.",
        }
    )

    # ---- IDDIA 2: |E_K| arttikca |Delta R| her zaman artar mi? ----
    # Karsi ornek: Seri-paralel karisik etkide bir seri kenari + bir paralel kenari E_K'ye eklemek
    # zıt işaretli katkı üretip |ΔR|'yi azaltabilir!
    g2_step1 = AttackGraph(source="s", target="t", secondary_target=None, name="Iddia 2 Adım 1")
    for nid, role, pos in [("s", "attacker", (0, 0)), ("m", "service", (2, 0)), ("t", "target", (4, 0))]:
        g2_step1.add_node(NodeSpec(nid, nid, role=role, pos=pos))
    g2_step1.add_edge(EdgeSpec("e1", "s", "m", "Adım 1a", 0.20, 0.80))
    g2_step1.add_edge(EdgeSpec("e2", "s", "m", "Adım 1b", 0.20, 0.80))
    g2_step1.add_edge(EdgeSpec("e3", "m", "t", "Adım 2", 0.50, 0.50))  # henuz E_K disi
    res2_before = compute_common_vs_independent(g2_step1, 0.5)

    g2_step2 = g2_step1.copy()
    g2_step2.edges["e3"].p_minus = 0.20
    g2_step2.edges["e3"].p_plus = 0.80  # simdi E_K icinde (|E_K| 2'den 3'e cikti)
    res2_after = compute_common_vs_independent(g2_step2, 0.5)

    # Daha temiz garanti bir karsi ornek: ayni grafta seri eklenince |Delta R|'nin dusmesi
    if res2_after.abs_delta_r >= res2_before.abs_delta_r:
        # e1,e2 paralel (negatif ΔR), e3 seri eklendiğinde ΔR 0'a yaklasabilir veya isaret degistirebilir
        found_2 = False
        best_pair = (res2_before, res2_after, "|E_K|=2 → |E_K|=3")
        for _ in range(n_random_trials * 4):
            a = float(rng.uniform(0.05, 0.45))
            b = float(rng.uniform(0.55, 0.95))
            k = float(rng.uniform(0.2, 0.8))
            gt1 = AttackGraph(source="s", target="t", secondary_target=None)
            for nid in ("s", "m", "t"):
                gt1.add_node(NodeSpec(nid, nid))
            gt1.add_edge(EdgeSpec("e1", "s", "m", "", a, b))
            gt1.add_edge(EdgeSpec("e2", "s", "m", "", a, b))
            gt1.add_edge(EdgeSpec("e3", "m", "t", "", 0.85, 0.85))
            rb = compute_common_vs_independent(gt1, k)
            gt2 = gt1.copy()
            gt2.edges["e3"].p_minus = a
            gt2.edges["e3"].p_plus = b
            ra = compute_common_vs_independent(gt2, k)
            if ra.abs_delta_r < rb.abs_delta_r - 1e-4:
                res2_before, res2_after = rb, ra
                best_pair = (rb, ra, f"a={a:.2f}, b={b:.2f}, κ={k:.2f}")
                found_2 = True
                break
        param2 = best_pair[2]
        status2 = "YANLIŞ (Karşı Örnek Bulundu)" if found_2 else "Belirsiz"
    else:
        param2 = "e1,e2: (0.20,0.80), e3: (0.50,0.50)→(0.20,0.80), κ=0.50"
        status2 = "YANLIŞ (Karşı Örnek Bulundu)"

    results.append(
        {
            "id": 2,
            "claim": "Ortak olaydan etkilenen kenar sayısı |E_K| arttıkça |ΔR| her zaman artar mı?",
            "status": status2,
            "summary": (
                f"2 paralel + 1 seri kenarlı grafta |E_K|=2 iken ΔR={res2_before.delta_r:.6f} "
                f"(|ΔR|={res2_before.abs_delta_r:.6f}); 3. kenar (seri) E_K'ye eklendiğinde "
                f"|E_K|=3 iken ΔR={res2_after.delta_r:.6f} (|ΔR|={res2_after.abs_delta_r:.6f})."
            ),
            "counterexample": "Paralel gruptan kaynaklanan negatif ΔR ile seri kenardan kaynaklanan pozitif ΔR birbirini kısmen sönümler.",
            "delta_r": res2_after.delta_r,
            "graph_params": param2,
            "note": "Bu bir karşı örnektir; ayrıca p⁺=0.80 gibi yüksek bir seri kenar eklenmesinde ters yönde de değişebilir.",
        }
    )

    # ---- IDDIA 3: Ayni kenar sayisina sahip graflarda topoloji Delta R'yi degistirir mi? ----
    structs = build_mixed_series_parallel_structures(p_minus=0.30, p_plus=0.75)
    ra3 = compute_common_vs_independent(structs["A"]["graph"], 0.40)  # type: ignore[arg-type]
    rb3 = compute_common_vs_independent(structs["B"]["graph"], 0.40)  # type: ignore[arg-type]
    results.append(
        {
            "id": 3,
            "claim": "Aynı kenar sayısına sahip graflarda topoloji ΔR'yi değiştirir mi?",
            "status": "EVET (Deneysel Doğrulama — Farklı Değerler Gözlemlendi)",
            "summary": (
                f"|E|=4 ve aynı kenar parametreleriyle (p⁻=0.30, p⁺=0.75, κ=0.40): "
                f"Yapı A (iki seri yolun paralel bağlanması) ΔR={ra3.delta_r:.6f}; "
                f"Yapı B (iki paralel grubun seri bağlanması) ΔR={rb3.delta_r:.6f}. "
                f"Fark: {abs(ra3.delta_r - rb3.delta_r):.6f}."
            ),
            "counterexample": "Sadece |E| sayısını bilmek ΔR'yi belirlemek için yetersizdir.",
            "delta_r": ra3.delta_r - rb3.delta_r,
            "graph_params": "A vs B, |E|=4, p⁻=0.30, p⁺=0.75, κ=0.40",
            "note": "İki farklı topolojide kesin farklı analitik değerler elde edilmiştir.",
        }
    )

    # ---- IDDIA 4: E_K her s-t yolu uzerinde bulunursa daha guclu bir sinir elde edilebilir mi? ----
    # Ornek: Tum yollarda E_K olsa bile isaret seri/paralel yapiya gore degisebilir
    s_ex = build_series_graph([0.2, 0.2], [0.8, 0.8])
    p_ex = build_parallel_graph([0.2, 0.2], [0.8, 0.8])
    rs4 = compute_common_vs_independent(s_ex, 0.5)
    rp4 = compute_common_vs_independent(p_ex, 0.5)
    max_abs_4 = max(abs(rs4.delta_r), abs(rp4.delta_r))
    results.append(
        {
            "id": 4,
            "claim": "E_K her s-t yolu üzerinde bulunursa risk farkı için daha güçlü bir sınır elde edilebilir mi?",
            "status": "AÇIK ARAŞTIRMA SORUSU (Genel İspat Yok)",
            "summary": (
                f"Her s-t yolu üzerinde E_K bulunsa bile ΔR'nin işareti değişmektedir: "
                f"Seri grafta ΔR={rs4.delta_r:.6f}, paralel grafta ΔR={rp4.delta_r:.6f}. "
                f"Gözlemlenen max |ΔR|={max_abs_4:.6f}. Her yolda E_K bulunması tek başına "
                "ΔR'nin işaretini sabitlemez; ancak üst sınırın kesit/kovaryans tabanlı incelenmesi açıktır."
            ),
            "counterexample": "Sırf 'her yolda E_K var' koşulu ΔR ≥ 0 veya ΔR ≤ 0 garantisi vermez.",
            "delta_r": rs4.delta_r,
            "graph_params": "Seri ve paralel 2-kenarlı graflar, p⁻=0.20, p⁺=0.80, κ=0.50",
            "note": "İspatlı bir genel teorem sunulmamıştır; deneysel gözlemdir.",
        }
    )

    # ---- IDDIA 5: Seri-paralel ayristirma yapisi Delta R'nin isaretini belirlemek icin yeterli midir? ----
    # Karsi ornek: Ayni seri-paralel topoloji (A: P(S(e1,e2), S(e3,e4))), farkli parametrelerle
    # hem pozitif hem negatif Delta R uretebilir!
    g5_pos = AttackGraph(source="s", target="t", secondary_target=None)
    g5_neg = AttackGraph(source="s", target="t", secondary_target=None)
    for g5 in (g5_pos, g5_neg):
        for nid in ("s", "u1", "u2", "t"):
            g5.add_node(NodeSpec(nid, nid))
    # Pozitif: ust seri yol baskin, alt yol zayif -> seri etki agir basar
    g5_pos.add_edge(EdgeSpec("e1", "s", "u1", "", 0.25, 0.90))
    g5_pos.add_edge(EdgeSpec("e2", "u1", "t", "", 0.25, 0.90))
    g5_pos.add_edge(EdgeSpec("e3", "s", "u2", "", 0.05, 0.08))
    g5_pos.add_edge(EdgeSpec("e4", "u2", "t", "", 0.05, 0.08))
    # Negatif: her iki seri yol yuksek/dengeli -> paralel etki agir basar
    g5_neg.add_edge(EdgeSpec("e1", "s", "u1", "", 0.30, 0.90))
    g5_neg.add_edge(EdgeSpec("e2", "u1", "t", "", 0.95, 0.95))
    g5_neg.add_edge(EdgeSpec("e3", "s", "u2", "", 0.30, 0.90))
    g5_neg.add_edge(EdgeSpec("e4", "u2", "t", "", 0.95, 0.95))
    r5_pos = compute_common_vs_independent(g5_pos, 0.50)
    r5_neg = compute_common_vs_independent(g5_neg, 0.50)
    results.append(
        {
            "id": 5,
            "claim": "Seri-paralel ayrıştırma yapısı ΔR'nin işaretini belirlemek için tek başına yeterli midir?",
            "status": (
                "YANLIŞ (Karşı Örnek Bulundu)"
                if (r5_pos.delta_r > 0 and r5_neg.delta_r < 0)
                else "Kısmi (Parametreye Bağlı)"
            ),
            "summary": (
                f"Aynı A topolojisi P(S(e1,e2), S(e3,e4)) üzerinde κ=0.50 iken: "
                f"1. parametre setinde ΔR={r5_pos.delta_r:.6f} (>0), "
                f"2. parametre setinde ΔR={r5_neg.delta_r:.6f} (<0)."
            ),
            "counterexample": "Aynı seri-paralel ağaç, kenar olasılıklarının büyüklüğüne göre hem pozitif hem negatif ΔR üretebilir.",
            "delta_r": r5_neg.delta_r,
            "graph_params": "Yapı A, κ=0.50, iki farklı (p⁻, p⁺) ataması",
            "note": "Sadece topolojik ayrıştırma işareti belirlemez; kenar olasılık farklarının işaret ve büyüklükleri de belirleyicidir.",
        }
    )

    # ---- IDDIA 6: Minimal kesit kumelerinin E_K ile kesisimi risk farkini aciklayabilir mi? ----
    # Iki ayni kesit E_K kesisim yapisina sahip graf ama farkli Delta R
    g6_a = build_parallel_graph([0.2, 0.2], [0.8, 0.8])  # tek minimal kesit {e1, e2}, tamami E_K
    g6_b = build_parallel_graph([0.2, 0.8], [0.8, 0.2])  # tek minimal kesit {e1, e2}, tamami E_K ama ters yonlu
    cuts_a = minimal_st_cuts(g6_a)
    cuts_b = minimal_st_cuts(g6_b)
    r6_a = compute_common_vs_independent(g6_a, 0.5)
    r6_b = compute_common_vs_independent(g6_b, 0.5)
    results.append(
        {
            "id": 6,
            "claim": "Minimal kesit kümelerinin E_K ile kesişimi tek başına risk farkını açıklayabilir mi?",
            "status": "YANLIŞ (Karşı Örnek Bulundu)",
            "summary": (
                f"İki paralel grafta da tek minimal kesit {cuts_a[0]} ve |E_K ∩ C| = 2'dir. "
                f"Buna rağmen aynı yönlü durumda ΔR={r6_a.delta_r:.6f} (<0), "
                f"ters yönlü durumda ΔR={r6_b.delta_r:.6f} (>0)."
            ),
            "counterexample": "Sadece kesit∩E_K kümesi, (p⁺-p⁻) işaretlerini ve büyüklüklerini taşımadığı için ΔR'nin işaretini dahi belirleyemez.",
            "delta_r": r6_b.delta_r,
            "graph_params": "Paralel {e1, e2}: aynı yönlü vs zıt yönlü (p⁻, p⁺)",
            "note": "Kesit yapısı risk bağımlılığını analiz etmek için yararlıdır, fakat tek başına yeterli değildir.",
        }
    )

    # ---- IDDIA 7: Anahtar izolasyonu her kosulda riski azaltir mi? ----
    # Karsi ornek: K=1 iken bir kenar savunma/alarm nedeniyle ZORLASIYORSA (p_e^+ < p_e^-),
    # o kenari izole etmek (p_e^+ -> p_e^-) riski ARTIRABILIR!
    g7 = AttackGraph(source="s", target="t", secondary_target=None)
    g7.add_node(NodeSpec("s", "s"))
    g7.add_node(NodeSpec("t", "t"))
    g7.add_edge(EdgeSpec("e1", "s", "t", "K=1 alarm altında zorlaşan kenar", p_minus=0.70, p_plus=0.20))
    r7_before = compute_common_vs_independent(g7, 0.50)
    g7_iso, k7_iso, _ = apply_key_isolation_single_k(
        g7, 0.50, z=1, isolated_edges=["e1"], mode="shrink_ek", isolated_p_plus_mode="collapse_to_p_minus"
    )
    r7_after = compute_common_vs_independent(g7_iso, k7_iso)
    results.append(
        {
            "id": 7,
            "claim": "Anahtar izolasyonu her koşulda hedefe erişim riskini azaltır mı?",
            "status": (
                "YANLIŞ (Monotonluk Olmazsa Risk Artabilir)"
                if r7_after.r_common > r7_before.r_common
                else "Bu Parametrelerde Doğrulandı"
            ),
            "summary": (
                f"p_e⁺ < p_e⁻ (p⁻=0.70, p⁺=0.20, κ=0.50) iken izolasyon p⁺'yı p⁻'ye çekerse "
                f"R_common={r7_before.r_common:.6f} değerinden {r7_after.r_common:.6f} değerine yükselir "
                f"(değişim: +{r7_after.r_common - r7_before.r_common:.6f})."
            ),
            "counterexample": "İzolasyon yalnızca p_e⁺ ≥ p_e⁻ veya müdahale sonrası olasılıkların düşürüldüğü durumlarda riski garanti azaltır.",
            "delta_r": r7_after.r_common - r7_before.r_common,
            "graph_params": "Tek kenar, p⁻=0.70, p⁺=0.20, κ=0.50, collapse_p_plus_to_p_minus",
            "note": "Modelde p_e⁺ ≥ p_e⁻ monotonluk varsayımı belirtilmeden izolasyonun her koşulda riski düşürdüğü iddia edilemez.",
        }
    )

    return results
