"""Veri modelleri ve temel matematiksel yapilar.

Bu modul yonelimli saldiri grafi G = (V, E), ortak kriptografik anahtar
ele gecirme olayi K ~ Bernoulli(kappa) ve hesaplama sonuclari icin
acik, tiplendirilmis veri siniflarini tanimlar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx


NODE_ROLES = {
    "attacker": "Saldırgan",
    "entry": "Giriş Noktası / Web Uygulaması",
    "service": "Uygulama / İç Servis",
    "auth": "Kimlik Doğrulama Bileşeni",
    "key_mgmt": "Anahtar Yönetimi / Sır Deposu",
    "target": "Korunan Hedef (Birincil)",
    "target_secondary": "Korunan Hedef (İkincil / Bulut)",
    "neutral": "Genel Düğüm",
}


@dataclass
class NodeSpec:
    """Saldiri grafindaki tek bir dugumun (sistem erisim durumu) ozellikleri."""

    node_id: str
    label: str
    role: str = "neutral"
    description: str = ""
    security_domain: str = "Kurumsal Ağ"
    pos: Optional[Tuple[float, float]] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "id": self.node_id,
            "label": self.label,
            "role": self.role,
            "role_tr": NODE_ROLES.get(self.role, self.role),
            "description": self.description,
            "security_domain": self.security_domain,
            "pos": self.pos,
        }


@dataclass
class EdgeSpec:
    """Saldiri grafindaki tek bir yonlu kenarin (saldiri adimi) ozellikleri.

    p_minus = P(X_e = 1 | K = 0)
    p_plus  = P(X_e = 1 | K = 1)
    """

    edge_id: str
    source: str
    target: str
    description: str
    p_minus: float
    p_plus: float
    attack_category: str = "Erişim Geçişi"
    key_domain: Optional[str] = None
    is_lateral_movement: bool = False
    is_hypothetical: bool = True

    def __post_init__(self) -> None:
        validate_probability(self.p_minus, f"{self.edge_id}.p_minus")
        validate_probability(self.p_plus, f"{self.edge_id}.p_plus")

    @property
    def affected_by_k(self) -> bool:
        """Kenar E_K kumesinde mi? (p_e^+ != p_e^-)"""
        return abs(self.p_plus - self.p_minus) > 1e-12

    @property
    def delta_p(self) -> float:
        """p_e^+ - p_e^- farki."""
        return self.p_plus - self.p_minus

    def marginal_prob(self, kappa: float) -> float:
        """q_e = (1 - kappa) * p_e^- + kappa * p_e^+"""
        validate_probability(kappa, "kappa")
        return (1.0 - kappa) * self.p_minus + kappa * self.p_plus

    def to_dict(self, kappa: Optional[float] = None) -> Dict[str, object]:
        data: Dict[str, object] = {
            "edge_id": self.edge_id,
            "source": self.source,
            "target": self.target,
            "description": self.description,
            "p_minus": self.p_minus,
            "p_plus": self.p_plus,
            "delta_p": self.delta_p,
            "affected_by_k": self.affected_by_k,
            "attack_category": self.attack_category,
            "key_domain": self.key_domain or "",
            "is_lateral_movement": self.is_lateral_movement,
            "is_hypothetical": self.is_hypothetical,
        }
        if kappa is not None:
            data["q_marginal"] = self.marginal_prob(kappa)
        return data


def validate_probability(value: float, name: str = "olasılık") -> float:
    """Bir olasılık degerinin [0, 1] araliginda oldugunu dogrular."""
    if value is None or not (0.0 <= float(value) <= 1.0):
        raise ValueError(f"{name} [0, 1] aralığında olmalıdır; verilen: {value}")
    return float(value)


@dataclass
class AttackGraph:
    """Yonlu saldiri grafi G = (V, E) ve ortak olay parametreleri.

    Not: Paralel kenarlari da desteklemek icin ic temsilde edge_id
    uzerinden sozluk kullanilir ve networkx.MultiDiGraph olusturulabilir.
    """

    nodes: Dict[str, NodeSpec] = field(default_factory=dict)
    edges: Dict[str, EdgeSpec] = field(default_factory=dict)
    source: str = "v0"
    target: str = "v9"
    secondary_target: Optional[str] = "v10"
    name: str = "Kurumsal Ağ Saldırı Grafı"
    description: str = (
        "Araştırma amaçlı varsayımsal parametrelerle tanımlanmış yönlü saldırı grafı."
    )

    def add_node(self, node: NodeSpec) -> None:
        self.nodes[node.node_id] = node

    def remove_node(self, node_id: str) -> None:
        if node_id in self.nodes:
            del self.nodes[node_id]
        to_remove = [
            eid for eid, e in self.edges.items() if e.source == node_id or e.target == node_id
        ]
        for eid in to_remove:
            del self.edges[eid]

    def add_edge(self, edge: EdgeSpec) -> None:
        if edge.source not in self.nodes:
            raise ValueError(f"Kaynak düğüm bulunamadı: {edge.source}")
        if edge.target not in self.nodes:
            raise ValueError(f"Hedef düğüm bulunamadı: {edge.target}")
        self.edges[edge.edge_id] = edge

    def remove_edge(self, edge_id: str) -> None:
        if edge_id in self.edges:
            del self.edges[edge_id]

    def copy(self) -> "AttackGraph":
        return AttackGraph(
            nodes={
                nid: NodeSpec(
                    node_id=n.node_id,
                    label=n.label,
                    role=n.role,
                    description=n.description,
                    security_domain=n.security_domain,
                    pos=n.pos,
                )
                for nid, n in self.nodes.items()
            },
            edges={
                eid: EdgeSpec(
                    edge_id=e.edge_id,
                    source=e.source,
                    target=e.target,
                    description=e.description,
                    p_minus=e.p_minus,
                    p_plus=e.p_plus,
                    attack_category=e.attack_category,
                    key_domain=e.key_domain,
                    is_lateral_movement=e.is_lateral_movement,
                    is_hypothetical=e.is_hypothetical,
                )
                for eid, e in self.edges.items()
            },
            source=self.source,
            target=self.target,
            secondary_target=self.secondary_target,
            name=self.name,
            description=self.description,
        )

    def affected_edges(self) -> List[EdgeSpec]:
        """E_K = {e in E : p_e^+ != p_e^-} kumesini dondurur."""
        return [e for e in self.edges.values() if e.affected_by_k]

    def unaffected_edges(self) -> List[EdgeSpec]:
        """E \\ E_K kumesini dondurur."""
        return [e for e in self.edges.values() if not e.affected_by_k]

    def p_minus_dict(self) -> Dict[str, float]:
        return {eid: e.p_minus for eid, e in self.edges.items()}

    def p_plus_dict(self) -> Dict[str, float]:
        return {eid: e.p_plus for eid, e in self.edges.items()}

    def q_marginal_dict(self, kappa: float) -> Dict[str, float]:
        validate_probability(kappa, "kappa")
        return {eid: e.marginal_prob(kappa) for eid, e in self.edges.items()}

    def to_networkx(self) -> nx.MultiDiGraph:
        """Paralel kenarlari koruyan NetworkX MultiDiGraph nesnesi uretir."""
        mg = nx.MultiDiGraph()
        for nid, n in self.nodes.items():
            mg.add_node(nid, **n.to_dict())
        for eid, e in self.edges.items():
            mg.add_edge(e.source, e.target, key=eid, **e.to_dict())
        return mg

    def to_simple_digraph(self) -> nx.DiGraph:
        """Yol/kesit gorsellestirmesi icin basit DiGraph (paralel kenarlar edge_ids listesinde)."""
        dg = nx.DiGraph()
        for nid, n in self.nodes.items():
            dg.add_node(nid, **n.to_dict())
        for eid, e in self.edges.items():
            if dg.has_edge(e.source, e.target):
                dg[e.source][e.target]["edge_ids"].append(eid)
            else:
                dg.add_edge(e.source, e.target, edge_ids=[eid])
        return dg

    def relevant_subgraph(
        self,
        source: Optional[str] = None,
        target: Optional[str] = None,
    ) -> "AttackGraph":
        """Secili s -> t ciftine ulasmada rol oynayabilecek alt grafi dondurur.

        s'den (t'den disari cikmadan) ileri BFS ile ulasilabilen ve
        t'ye (s'den geriye gitmeden) geri BFS ile ulasabilen dugumler ve
        aralarindaki gecerli kenarlar korunur.
        """
        from collections import deque

        s = source or self.source
        t = target or self.target

        if s not in self.nodes or t not in self.nodes:
            return AttackGraph(
                nodes={},
                edges={},
                source=s,
                target=t,
                secondary_target=None,
                name=f"{self.name} ({s} → {t})",
                description=self.description,
            )

        if s == t:
            return AttackGraph(
                nodes={
                    s: NodeSpec(
                        node_id=self.nodes[s].node_id,
                        label=self.nodes[s].label,
                        role=self.nodes[s].role,
                        description=self.nodes[s].description,
                        security_domain=self.nodes[s].security_domain,
                        pos=self.nodes[s].pos,
                    )
                },
                edges={},
                source=s,
                target=t,
                secondary_target=None,
                name=f"{self.name} ({s} → {t})",
                description=self.description,
            )

        fwd_adj: Dict[str, List[str]] = {}
        bwd_adj: Dict[str, List[str]] = {}
        for e in self.edges.values():
            if e.source == e.target or e.target == s or e.source == t:
                continue
            fwd_adj.setdefault(e.source, []).append(e.target)
            bwd_adj.setdefault(e.target, []).append(e.source)

        fwd = {s}
        q = deque([s])
        while q:
            u = q.popleft()
            if u == t:
                continue
            for v in fwd_adj.get(u, ()):
                if v not in fwd:
                    fwd.add(v)
                    q.append(v)

        bwd = {t}
        q = deque([t])
        while q:
            v = q.popleft()
            if v == s:
                continue
            for u in bwd_adj.get(v, ()):
                if u not in bwd:
                    bwd.add(u)
                    q.append(u)

        rel_nodes = fwd & bwd
        if s not in rel_nodes or t not in rel_nodes:
            # Yol yoksa kullanicinin durumu gorebilmesi icin sadece s ve t dugumlerini goster
            keep_ids = {s, t}
            sub_nodes = {
                nid: NodeSpec(
                    node_id=self.nodes[nid].node_id,
                    label=self.nodes[nid].label,
                    role=self.nodes[nid].role,
                    description=self.nodes[nid].description,
                    security_domain=self.nodes[nid].security_domain,
                    pos=self.nodes[nid].pos,
                )
                for nid in keep_ids
            }
            return AttackGraph(
                nodes=sub_nodes,
                edges={},
                source=s,
                target=t,
                secondary_target=None,
                name=f"{self.name} ({s} → {t})",
                description=self.description,
            )

        sub_nodes = {
            nid: NodeSpec(
                node_id=n.node_id,
                label=n.label,
                role=n.role,
                description=n.description,
                security_domain=n.security_domain,
                pos=n.pos,
            )
            for nid, n in self.nodes.items()
            if nid in rel_nodes
        }
        sub_edges = {
            eid: EdgeSpec(
                edge_id=e.edge_id,
                source=e.source,
                target=e.target,
                description=e.description,
                p_minus=e.p_minus,
                p_plus=e.p_plus,
                attack_category=e.attack_category,
                key_domain=e.key_domain,
                is_lateral_movement=e.is_lateral_movement,
                is_hypothetical=e.is_hypothetical,
            )
            for eid, e in self.edges.items()
            if (
                e.source in rel_nodes
                and e.target in rel_nodes
                and e.source != e.target
                and e.target != s
                and e.source != t
            )
        }
        sec_t = self.secondary_target if (self.secondary_target in rel_nodes and self.secondary_target != t) else None
        return AttackGraph(
            nodes=sub_nodes,
            edges=sub_edges,
            source=s,
            target=t,
            secondary_target=sec_t,
            name=f"{self.name} ({s} → {t})",
            description=self.description,
        )


@dataclass
class CommonEventResult:
    """Ortak olayli ve bagimsiz model karsilastirma sonucu."""

    source: str
    target: str
    kappa: float
    r_k0: float
    r_k1: float
    r_common: float
    r_ind: float
    delta_r: float
    abs_delta_r: float
    q_marginal: Dict[str, float]
    e_k_count: int
    total_edges: int
    total_nodes: int
    method_used: str = "exact"

    @property
    def interpretation(self) -> str:
        if self.delta_r > 1e-12:
            return (
                "ΔR > 0: Bağımsız model gerçek ortak olaylı riski düşük tahmin etmektedir "
                "(underestimation)."
            )
        if self.delta_r < -1e-12:
            return (
                "ΔR < 0: Bağımsız model gerçek ortak olaylı riski yüksek tahmin etmektedir "
                "(overestimation)."
            )
        return "ΔR = 0: İki model aynı hedefe erişim riskini hesaplamaktadır."

    def to_dict(self) -> Dict[str, object]:
        return {
            "source": self.source,
            "target": self.target,
            "kappa": self.kappa,
            "R(G, p-) [K=0]": self.r_k0,
            "R(G, p+) [K=1]": self.r_k1,
            "R_common": self.r_common,
            "R_ind": self.r_ind,
            "Delta_R": self.delta_r,
            "|Delta_R|": self.abs_delta_r,
            "|E_K|": self.e_k_count,
            "|E|": self.total_edges,
            "|V|": self.total_nodes,
            "method": self.method_used,
            "interpretation": self.interpretation,
        }


@dataclass
class DefenseControl:
    """Guvenlik mudahalesi (anahtar izolasyonu veya ag segmentasyonu)."""

    control_id: str
    name: str
    control_type: str  # "key_isolation" | "network_segmentation"
    cost: float
    target_edges: List[str] = field(default_factory=list)
    description: str = ""
    # Anahtar izolasyonu icin etki modu: "shrink_ek", "reduce_kappa", "both"
    isolation_mode: str = "shrink_ek"
    kappa_multiplier: float = 1.0
    # Etkilenen kenarlarin olasilik carpani (p^- ve p^+ icin ayri)
    p_minus_multiplier: float = 1.0
    p_plus_multiplier: float = 1.0
    # True ise izole edilen kenarlarda p_e^+ degeri p_e^- (veya verilen carpana) cekilir
    collapse_p_plus_to_p_minus: bool = False
