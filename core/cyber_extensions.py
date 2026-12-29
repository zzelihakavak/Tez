"""Siber guvenlik genisletmeleri: Anahtar izolasyonu, ag segmentasyonu ve yatay hareket.

ONEMLI: Bu modul temel tek-K tez modeline zarar vermeden ayri bir genisletme
katmani olarak calisir.
  - Bolum 19.1: Anahtar izolasyonu (z in {0, 1}) ve coklu anahtar alani (K_1..K_r)
  - Bolum 19.2: Ag segmentasyonu (y_e in {0, 1})
  - Bolum 19.3: Yatay hareket (lateral movement) kisitlamasi
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Tuple

import pandas as pd

from core.common_event import compute_common_vs_independent
from core.models import AttackGraph, DefenseControl, validate_probability
from core.reliability import exact_reliability


def apply_key_isolation_single_k(
    graph: AttackGraph,
    kappa: float,
    z: int,
    isolated_edges: Optional[List[str]] = None,
    mode: str = "shrink_ek",
    kappa_isolated: float = 0.05,
    isolated_p_plus_mode: str = "collapse_to_p_minus",
    custom_p_plus_factor: float = 1.0,
) -> Tuple[AttackGraph, float, Dict[str, object]]:
    """Tek-K modelinde anahtar izolasyonu mudahalesini z in {0, 1} uygular.

    mode:
      - "shrink_ek": Secilen kenarlar ortak anahtardan ayrilir (E_K kuculur).
      - "reduce_kappa": kappa degeri kappa_isolated degerine duser.
      - "both": Hem E_K kuculur hem kappa duser.
    """
    validate_probability(kappa, "kappa")
    validate_probability(kappa_isolated, "kappa_isolated")
    g = graph.copy()
    if z == 0:
        return g, kappa, {"z": 0, "mode": mode, "modified_edges": []}

    target_edges = isolated_edges if isolated_edges is not None else [e.edge_id for e in g.affected_edges()]
    new_kappa = kappa
    modified: List[str] = []

    if mode in ("reduce_kappa", "both"):
        new_kappa = kappa_isolated

    if mode in ("shrink_ek", "both"):
        for eid in target_edges:
            if eid not in g.edges:
                continue
            e = g.edges[eid]
            if isolated_p_plus_mode == "collapse_to_p_minus":
                e.p_plus = e.p_minus
            elif isolated_p_plus_mode == "scale_delta":
                e.p_plus = max(0.0, min(1.0, e.p_minus + (e.p_plus - e.p_minus) * custom_p_plus_factor))
            else:
                e.p_plus = max(0.0, min(1.0, e.p_plus * custom_p_plus_factor))
            modified.append(eid)

    return g, new_kappa, {
        "z": 1,
        "mode": mode,
        "kappa_before": kappa,
        "kappa_after": new_kappa,
        "modified_edges": modified,
        "ek_before": len(graph.affected_edges()),
        "ek_after": len(g.affected_edges()),
    }


def evaluate_multi_key_domains(
    graph: AttackGraph,
    edge_domain_map: Dict[str, str],
    domain_kappas: Dict[str, float],
    source: Optional[str] = None,
    target: Optional[str] = None,
) -> Dict[str, object]:
    """Birden fazla anahtar guvenlik alani K_1, ..., K_r icin tam olasilik hesabi.

    ACIK VARSAYIM: Bu fonksiyonda anahtar olaylari K_1, ..., K_r'nin
    birbirinden BAGIMSIZ oldugu varsayilir:
      P(K_1 = k_1, ..., K_r = k_r) = prod_j kappa_j^{k_j} (1 - kappa_j)^{1 - k_j}
    Bu varsayim temel tek-K modelinden ayri bir genisletmedir.
    """
    s = source or graph.source
    t = target or graph.target
    domains = sorted(domain_kappas.keys())
    for d in domains:
        validate_probability(domain_kappas[d], f"kappa[{d}]")

    if len(domains) > 10:
        raise ValueError("Çoklu anahtar alanı tam sayımı en fazla 10 alan destekler.")

    r_multi = 0.0
    state_rows = []
    # Her kenarin marjinal olasiligi (coklu-K altinda)
    q_marg: Dict[str, float] = {}
    for eid, e in graph.edges.items():
        dom = edge_domain_map.get(eid)
        if dom and dom in domain_kappas:
            kd = domain_kappas[dom]
            q_marg[eid] = (1.0 - kd) * e.p_minus + kd * e.p_plus
        else:
            q_marg[eid] = e.p_minus

    for bits in itertools.product((0, 1), repeat=len(domains)):
        state = dict(zip(domains, bits))
        state_prob = 1.0
        for d, b in state.items():
            kd = domain_kappas[d]
            state_prob *= kd if b == 1 else (1.0 - kd)
        if state_prob <= 0.0:
            continue

        probs: Dict[str, float] = {}
        for eid, e in graph.edges.items():
            dom = edge_domain_map.get(eid)
            if dom and dom in state:
                probs[eid] = e.p_plus if state[dom] == 1 else e.p_minus
            else:
                probs[eid] = e.p_minus
        r_state = exact_reliability(graph, probs, s, t)
        r_multi += state_prob * r_state
        state_rows.append(
            {
                "Durum": ", ".join(f"{d}={b}" for d, b in state.items()),
                "Durum Olasılığı": state_prob,
                "R(G | durum)": r_state,
                "Katkı": state_prob * r_state,
            }
        )

    r_ind = exact_reliability(graph, q_marg, s, t)
    return {
        "domains": domains,
        "domain_kappas": domain_kappas,
        "r_multi_key": r_multi,
        "r_ind_same_marginals": r_ind,
        "delta_r_multi": r_multi - r_ind,
        "state_table": pd.DataFrame(state_rows),
        "assumption_note": (
            "Varsayım: Bu deneyde ayrı güvenlik alanlarındaki K_1, ..., K_r olaylarının "
            "birbirinden bağımsız olduğu açıkça varsayılmıştır."
        ),
    }


def apply_network_segmentation(
    graph: AttackGraph,
    segmentation_flags: Dict[str, int],
    reduction_factors_minus: Optional[Dict[str, float]] = None,
    reduction_factors_plus: Optional[Dict[str, float]] = None,
    default_factor: float = 0.35,
) -> AttackGraph:
    """Ag segmentasyonu y_e in {0, 1} uygular.

    y_e = 0: segmentasyon kontrolu yok.
    y_e = 1: p_e^k(1) = factor_e^k * p_e^k(0).
    """
    validate_probability(default_factor, "default_factor")
    g = graph.copy()
    for eid, y_e in segmentation_flags.items():
        if eid not in g.edges or int(y_e) != 1:
            continue
        f_minus = reduction_factors_minus.get(eid, default_factor) if reduction_factors_minus else default_factor
        f_plus = reduction_factors_plus.get(eid, default_factor) if reduction_factors_plus else default_factor
        g.edges[eid].p_minus = max(0.0, min(1.0, g.edges[eid].p_minus * f_minus))
        g.edges[eid].p_plus = max(0.0, min(1.0, g.edges[eid].p_plus * f_plus))
    return g


def build_default_defense_controls(graph: AttackGraph) -> List[DefenseControl]:
    """Varsayilan kurumsal ag icin ornek savunma mudahalelerini olusturur.

    Not: Maliyet degerleri (birim) ve etki katsayilari arastirma amacli varsayimsaldir.
    """
    controls: List[DefenseControl] = []
    candidates = [
        DefenseControl(
            control_id="ctrl_iso_api",
            name="API Gateway Anahtar İzolasyonu",
            control_type="key_isolation",
            cost=25.0,
            target_edges=[eid for eid in ("e2", "e9", "e10") if eid in graph.edges],
            description="API Gateway'in ortak JWT anahtarı yerine ayrı anahtar/mTLS ile doğrulanması.",
            isolation_mode="shrink_ek",
            collapse_p_plus_to_p_minus=True,
        ),
        DefenseControl(
            control_id="ctrl_iso_internal",
            name="İç Servis Anahtar İzolasyonu",
            control_type="key_isolation",
            cost=30.0,
            target_edges=[eid for eid in ("e11", "e12", "e14") if eid in graph.edges],
            description="İç ağ servislerinin ayrı imzalama anahtarlarına geçirilmesi.",
            isolation_mode="shrink_ek",
            collapse_p_plus_to_p_minus=True,
        ),
        DefenseControl(
            control_id="ctrl_iso_cloud",
            name="Bulut Servis Anahtar İzolasyonu",
            control_type="key_isolation",
            cost=20.0,
            target_edges=[eid for eid in ("e16", "e17", "e18") if eid in graph.edges],
            description="Bulut depolama erişiminin ortak JWT anahtarından ayrılması.",
            isolation_mode="shrink_ek",
            collapse_p_plus_to_p_minus=True,
        ),
        DefenseControl(
            control_id="ctrl_iso_kms",
            name="Sır Deposu (KMS) Rotasyon / HSM Koruması",
            control_type="key_isolation",
            cost=40.0,
            target_edges=[eid for eid in ("e5", "e7", "e8") if eid in graph.edges],
            description="KMS sertleştirmesi ile ortak anahtar ele geçirilme olasılığının (κ) azaltılması.",
            isolation_mode="both",
            kappa_multiplier=0.35,
            p_plus_multiplier=0.60,
        ),
        DefenseControl(
            control_id="ctrl_seg_dmz",
            name="DMZ → Uygulama / IAM Segmentasyonu",
            control_type="network_segmentation",
            cost=22.0,
            target_edges=[eid for eid in ("e3", "e4", "e6") if eid in graph.edges],
            description="DMZ katmanı ile uygulama ve IAM katmanları arasında sıkı güvenlik duvarı kuralları.",
            p_minus_multiplier=0.40,
            p_plus_multiplier=0.45,
        ),
        DefenseControl(
            control_id="ctrl_seg_lateral",
            name="İç Ağ Yatay Hareket Segmentasyonu",
            control_type="network_segmentation",
            cost=28.0,
            target_edges=[eid for eid in ("e11", "e12", "e13") if eid in graph.edges],
            description="İç mikroservisler arasında sıfır güven (Zero Trust) ağ segmentasyonu.",
            p_minus_multiplier=0.35,
            p_plus_multiplier=0.40,
        ),
        DefenseControl(
            control_id="ctrl_seg_db",
            name="Veritabanı Katmanı Segmentasyonu",
            control_type="network_segmentation",
            cost=18.0,
            target_edges=[eid for eid in ("e14", "e15") if eid in graph.edges],
            description="Veritabanına yalnızca onaylı servis kimlikleriyle erişim kısıtlaması.",
            p_minus_multiplier=0.45,
            p_plus_multiplier=0.45,
        ),
        DefenseControl(
            control_id="ctrl_seg_api",
            name="API Gateway Erişim Kısıtlama / WAF",
            control_type="network_segmentation",
            cost=15.0,
            target_edges=[eid for eid in ("e1", "e2") if eid in graph.edges],
            description="Dış ağdan gelen doğrudan API ve web isteklerinin hız/imza kısıtlaması.",
            p_minus_multiplier=0.55,
            p_plus_multiplier=0.60,
        ),
    ]
    for c in candidates:
        if c.target_edges:
            controls.append(c)
    return controls


def apply_defense_controls(
    graph: AttackGraph,
    kappa: float,
    controls: List[DefenseControl],
    selected_ids: List[str],
) -> Tuple[AttackGraph, float]:
    """Secilen savunma mudahalelerini grafa ve kappa parametresine uygular."""
    g = graph.copy()
    new_kappa = kappa
    selected_set = set(selected_ids)
    for ctrl in controls:
        if ctrl.control_id not in selected_set:
            continue
        if ctrl.control_type == "key_isolation":
            if ctrl.isolation_mode in ("reduce_kappa", "both"):
                new_kappa = max(0.0, min(1.0, new_kappa * ctrl.kappa_multiplier))
            for eid in ctrl.target_edges:
                if eid not in g.edges:
                    continue
                e = g.edges[eid]
                if ctrl.collapse_p_plus_to_p_minus:
                    e.p_plus = e.p_minus
                else:
                    e.p_minus = max(0.0, min(1.0, e.p_minus * ctrl.p_minus_multiplier))
                    e.p_plus = max(0.0, min(1.0, e.p_plus * ctrl.p_plus_multiplier))
        elif ctrl.control_type == "network_segmentation":
            for eid in ctrl.target_edges:
                if eid not in g.edges:
                    continue
                e = g.edges[eid]
                e.p_minus = max(0.0, min(1.0, e.p_minus * ctrl.p_minus_multiplier))
                e.p_plus = max(0.0, min(1.0, e.p_plus * ctrl.p_plus_multiplier))
    return g, new_kappa


def lateral_movement_comparison(
    graph: AttackGraph,
    kappa: float,
    seg_factor: float = 0.35,
) -> pd.DataFrame:
    """Yatay hareket kenarlari uzerinde segmentasyon oncesi/sonrasi hedef risklerini karsilastirir."""
    lm_edges = [e.edge_id for e in graph.edges.values() if e.is_lateral_movement]
    flags = {eid: 1 for eid in lm_edges}
    g_seg = apply_network_segmentation(graph, flags, default_factor=seg_factor)

    targets = [graph.target]
    if graph.secondary_target and graph.secondary_target in graph.nodes:
        targets.append(graph.secondary_target)

    rows = []
    for t in targets:
        r_before = compute_common_vs_independent(graph, kappa, graph.source, t)
        r_after = compute_common_vs_independent(g_seg, kappa, graph.source, t)
        rows.append(
            {
                "Hedef": t,
                "R_common (Önce)": r_before.r_common,
                "R_common (Sonra)": r_after.r_common,
                "Risk Azalışı": r_before.r_common - r_after.r_common,
                "R_ind (Önce)": r_before.r_ind,
                "R_ind (Sonra)": r_after.r_ind,
                "ΔR (Önce)": r_before.delta_r,
                "ΔR (Sonra)": r_after.delta_r,
                "Segmentlenen Kenar Sayısı": len(lm_edges),
            }
        )
    return pd.DataFrame(rows)
