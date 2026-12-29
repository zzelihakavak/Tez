"""Varsayilan kurumsal ag saldiri grafi (v0..v10) ve yardimci senaryo ureticileri.

ONEMLI: Bu dosyadaki tum kenar olasiliklari (p_e^-, p_e^+) ve kappa degerleri
arastirma amacli VARSAYIMSAL parametrelerdir; gercek dunya saldiri istatistigi
degildir.

Kriptografik ayrim:
- Tezdeki K olayi soyut ortak kriptografik guvenlik materyalinin (ornegin
  birden fazla servisin guvendigi ortak uzun omurlu JWT imzalama anahtari)
  ele gecirilmesini temsil eder.
- ML-KEM-768 bir anahtar kapsulleme mekanizmasidir (KEM); AES-256-GCM ise
  simetrik dogrulanmis sifreleme (AEAD) algoritmasidir. K olayinin kappa
  olasiligi algoritma isimlerinden turetmez.
"""

from __future__ import annotations

from typing import Dict

from core.models import AttackGraph, EdgeSpec, NodeSpec


CRYPTO_CONTEXT_NOTE = (
    "Kriptografik Ayrım Notu: ML-KEM-768 bir anahtar kapsülleme mekanizmasıdır (KEM); "
    "ortak uzun ömürlü JWT imzalama anahtarıyla aynı kavram değildir. "
    "AES-256-GCM ise simetrik doğrulanmış şifreleme algoritmasıdır. "
    "Bu modeldeki K değişkeni, birden fazla servisin güvendiği soyut ortak kriptografik "
    "güvenlik materyalinin ele geçirilmesi olayını temsil eder. "
    "κ = P(K = 1) parametresi algoritma isimlerinden türetilmez."
)

HYPOTHETICAL_DATA_WARNING = (
    "Varsayımsal Parametre Uyarısı: Başlangıç senaryosunda kullanılan tüm p_e⁻, p_e⁺ "
    "ve κ değerleri gerçek dünya saldırı istatistikleri değildir; akademik araştırma ve "
    "simülasyon amaçlı varsayımsal parametrelerdir. Kullanıcı tarafından değiştirilebilir."
)


def build_default_corporate_graph() -> AttackGraph:
    """v0..v10 dugumlerini iceren varsayilan kurumsal ag saldiri grafini olusturur."""
    g = AttackGraph(
        source="v0",
        target="v9",
        secondary_target="v10",
        name="Kurumsal Ağ — Ortak JWT İmzalama Anahtarı Senaryosu",
        description=(
            "Dış ağdaki saldırganın (v0) internet açık web uygulaması, API Gateway, "
            "uygulama sunucusu ve anahtar yönetim servisi üzerinden birincil hedef olan "
            "korunan veritabanına (v9) ve ikincil hedef olan bulut varlıklarına (v10) "
            "erişim yollarını modelleyen yönlü saldırı grafı. Tüm olasılıklar varsayımsaldır."
        ),
    )

    nodes = [
        NodeSpec(
            "v0",
            "v0: Dış Ağdaki Saldırgan\n(Attacker)",
            role="attacker",
            description="İnternet üzerinden kurumsal varlıkları hedefleyen yetkisiz aktör.",
            security_domain="Dış Ağ (İnternet)",
            pos=(0.0, 0.0),
        ),
        NodeSpec(
            "v1",
            "v1: İnternete Açık\nWeb Uygulaması",
            role="entry",
            description="DMZ üzerinde çalışan ve kullanıcı isteklerini kabul eden web arayüzü.",
            security_domain="DMZ",
            pos=(1.6, 0.6),
        ),
        NodeSpec(
            "v2",
            "v2: Uygulama Sunucusu\nErişimi",
            role="service",
            description="Web katmanı arkasındaki uygulama sunucusunda yetkisiz erişim durumu.",
            security_domain="Uygulama Katmanı",
            pos=(3.3, 1.3),
        ),
        NodeSpec(
            "v3",
            "v3: Kimlik Bilgisi /\nErişim Belirteci",
            role="auth",
            description="Oturum belirteci, servis hesabı veya kimlik bilgilerinin ele geçirilmesi.",
            security_domain="Kimlik ve Erişim (IAM)",
            pos=(3.3, -0.4),
        ),
        NodeSpec(
            "v4",
            "v4: Merkezi Anahtar Yönetimi /\nSır Deposu",
            role="key_mgmt",
            description="KMS / Vault benzeri merkezi kriptografik anahtar ve sır yönetim servisi.",
            security_domain="Anahtar Yönetimi",
            pos=(5.0, 1.6),
        ),
        NodeSpec(
            "v5",
            "v5: Ortak JWT İmzalama\nAnahtarı Durumu",
            role="key_mgmt",
            description=(
                "Birden fazla servisin güvendiği ortak JWT imzalama anahtarının "
                "ele geçirilmesiyle ilişkili güvenlik durumu."
            ),
            security_domain="Anahtar Yönetimi",
            pos=(5.2, 0.1),
        ),
        NodeSpec(
            "v6",
            "v6: API Gateway\nKimlik Aşımı",
            role="auth",
            description="API geçidindeki kimlik doğrulama ve belirteç doğrulama kontrolünün aşılması.",
            security_domain="Kimlik ve Erişim (IAM)",
            pos=(5.2, -1.4),
        ),
        NodeSpec(
            "v7",
            "v7: İç Ağ Uygulama\nServisi Erişimi",
            role="service",
            description="İç ağdaki mikroservis / uygulama bileşenine yatay hareketle erişim.",
            security_domain="İç Ağ",
            pos=(7.0, 0.2),
        ),
        NodeSpec(
            "v8",
            "v8: Veritabanı\nYetkilendirmesi",
            role="auth",
            description="Veritabanına sorgu çalıştırabilecek ayrıcalık ve yetkilendirmenin elde edilmesi.",
            security_domain="Veri Katmanı",
            pos=(8.5, 0.8),
        ),
        NodeSpec(
            "v9",
            "v9: Korunan Veritabanı\n(Birincil Hedef)",
            role="target",
            description="Hassas kurumsal kayıtların barındırıldığı birincil korunan hedef.",
            security_domain="Veri Katmanı",
            pos=(10.1, 0.8),
        ),
        NodeSpec(
            "v10",
            "v10: Bulut Depolama ve\nKritik Bulut Varlıkları",
            role="target_secondary",
            description="Bulut nesne depolama ve kritik bulut kaynakları (ikincil hedef).",
            security_domain="Bulut Ortamı",
            pos=(9.2, -1.2),
        ),
    ]
    for n in nodes:
        g.add_node(n)

    edges = [
        EdgeSpec(
            "e1", "v0", "v1",
            "İnternet üzerinden web uygulamasına ilk erişim girişimi.",
            p_minus=0.55, p_plus=0.55,
            attack_category="İlk Erişim",
        ),
        EdgeSpec(
            "e2", "v0", "v6",
            "Doğrudan API Gateway uç noktasına sahte/çalınmış belirteçle erişim.",
            p_minus=0.12, p_plus=0.68,
            attack_category="Kimlik Doğrulama Aşımı",
            key_domain="K_JWT",
        ),
        EdgeSpec(
            "e3", "v1", "v2",
            "Web katmanından uygulama sunucusuna yetkisiz geçiş.",
            p_minus=0.40, p_plus=0.40,
            attack_category="Uygulama Erişimi",
        ),
        EdgeSpec(
            "e4", "v1", "v3",
            "Web uygulaması oturumu üzerinden kimlik bilgisi / token elde edilmesi.",
            p_minus=0.30, p_plus=0.62,
            attack_category="Belirteç Ele Geçirme",
            key_domain="K_JWT",
        ),
        EdgeSpec(
            "e5", "v2", "v4",
            "Uygulama sunucusundan merkezi sır deposuna (Vault/KMS) yetkisiz erişim.",
            p_minus=0.22, p_plus=0.38,
            attack_category="Anahtar Yönetimi Erişimi",
            key_domain="K_JWT",
            is_lateral_movement=True,
        ),
        EdgeSpec(
            "e6", "v2", "v3",
            "Uygulama sunucusu belleğinden veya yapılandırmasından kimlik bilgisi elde edilmesi.",
            p_minus=0.35, p_plus=0.35,
            attack_category="Kimlik Bilgisi Toplama",
        ),
        EdgeSpec(
            "e7", "v4", "v5",
            "Sır deposundan ortak JWT imzalama anahtarının çıkarılması / kullanılması.",
            p_minus=0.25, p_plus=0.80,
            attack_category="Anahtar Ele Geçirme",
            key_domain="K_JWT",
        ),
        EdgeSpec(
            "e8", "v3", "v5",
            "Ele geçirilen belirteç/servis hesabı ile ortak imzalama anahtarına erişim durumu.",
            p_minus=0.15, p_plus=0.58,
            attack_category="Anahtar Ele Geçirme",
            key_domain="K_JWT",
        ),
        EdgeSpec(
            "e9", "v3", "v6",
            "Elde edilen belirteç ile API Gateway kimlik doğrulamasının aşılması.",
            p_minus=0.28, p_plus=0.72,
            attack_category="Kimlik Doğrulama Aşımı",
            key_domain="K_JWT",
        ),
        EdgeSpec(
            "e10", "v5", "v6",
            "Ortak imzalama anahtarı ile üretilen geçerli token aracılığıyla API Gateway aşımı.",
            p_minus=0.18, p_plus=0.85,
            attack_category="Sahte Token Kullanımı",
            key_domain="K_JWT",
        ),
        EdgeSpec(
            "e11", "v5", "v7",
            "Ortak anahtara güvenen iç ağ uygulama servisine doğrudan erişim.",
            p_minus=0.20, p_plus=0.78,
            attack_category="Yatay Hareket",
            key_domain="K_JWT",
            is_lateral_movement=True,
        ),
        EdgeSpec(
            "e12", "v6", "v7",
            "API Gateway arkasındaki iç ağ servislerine yetkili görünümlü geçiş.",
            p_minus=0.35, p_plus=0.65,
            attack_category="Yatay Hareket",
            key_domain="K_JWT",
            is_lateral_movement=True,
        ),
        EdgeSpec(
            "e13", "v2", "v7",
            "Uygulama sunucusundan iç ağ uygulama servisine yatay hareket.",
            p_minus=0.28, p_plus=0.28,
            attack_category="Yatay Hareket",
            is_lateral_movement=True,
        ),
        EdgeSpec(
            "e14", "v7", "v8",
            "İç servis yetkileriyle veritabanı yetkilendirmesinin elde edilmesi.",
            p_minus=0.38, p_plus=0.52,
            attack_category="Yetki Yükseltme",
            key_domain="K_JWT",
            is_lateral_movement=True,
        ),
        EdgeSpec(
            "e15", "v8", "v9",
            "Elde edilen veritabanı yetkisiyle hassas verilere erişim.",
            p_minus=0.72, p_plus=0.72,
            attack_category="Veri Erişimi",
        ),
        EdgeSpec(
            "e16", "v6", "v10",
            "API Gateway üzerinden bulut depolama API'sine erişim.",
            p_minus=0.16, p_plus=0.60,
            attack_category="Bulut Erişimi",
            key_domain="K_JWT",
            is_lateral_movement=True,
        ),
        EdgeSpec(
            "e17", "v7", "v10",
            "İç ağ servisinin bulut kimliği üzerinden bulut depolamaya yatay hareket.",
            p_minus=0.25, p_plus=0.45,
            attack_category="Bulut Erişimi",
            key_domain="K_JWT",
            is_lateral_movement=True,
        ),
        EdgeSpec(
            "e18", "v5", "v10",
            "Aynı ortak imzalama anahtarına güvenen bulut servislerine doğrudan erişim.",
            p_minus=0.10, p_plus=0.55,
            attack_category="Bulut Erişimi",
            key_domain="K_JWT",
            is_lateral_movement=True,
        ),
    ]
    for e in edges:
        g.add_edge(e)

    return g


def build_ek_placement_scenarios() -> Dict[str, AttackGraph]:
    """Bolum 15 icin E_K kumesinin farkli konumlandirma senaryolarini uretir."""
    scenarios: Dict[str, AttackGraph] = {}

    def _make_diamond_with_stem(name: str, ek_edges: set[str]) -> AttackGraph:
        g = AttackGraph(source="s", target="t", secondary_target=None, name=name)
        for nid, lbl, role, pos in [
            ("s", "s: Başlangıç", "attacker", (0, 0)),
            ("a", "a: Giriş Kapısı", "entry", (1.5, 0)),
            ("b", "b: Yol 1", "service", (3.0, 1.0)),
            ("c", "c: Yol 2", "auth", (3.0, -1.0)),
            ("d", "d: Birleşme", "service", (4.5, 0)),
            ("t", "t: Hedef", "target", (6.0, 0)),
        ]:
            g.add_node(NodeSpec(nid, lbl, role=role, pos=pos))
        edge_defs = [
            ("e_stem", "s", "a", "Ortak başlangıç adımı"),
            ("e_u1", "a", "b", "Üst yol 1. adım"),
            ("e_u2", "b", "d", "Üst yol 2. adım"),
            ("e_l1", "a", "c", "Alt yol 1. adım"),
            ("e_l2", "c", "d", "Alt yol 2. adım"),
            ("e_end", "d", "t", "Ortak son aşama"),
        ]
        for eid, u, v, desc in edge_defs:
            if eid in ek_edges:
                g.add_edge(EdgeSpec(eid, u, v, desc, p_minus=0.25, p_plus=0.80))
            else:
                g.add_edge(EdgeSpec(eid, u, v, desc, p_minus=0.50, p_plus=0.50))
        return g

    scenarios["1. Tüm Yollar (Tam Etki)"] = _make_diamond_with_stem(
        "E_K Tüm Yollarda", {"e_stem", "e_u1", "e_u2", "e_l1", "e_l2", "e_end"}
    )
    scenarios["2. Yalnızca Bazı Alternatif Yollar (Üst Yol)"] = _make_diamond_with_stem(
        "E_K Üst Yolda", {"e_u1", "e_u2"}
    )
    scenarios["3. Ortak Başlangıç Kenarı"] = _make_diamond_with_stem(
        "E_K Başlangıçta", {"e_stem"}
    )
    scenarios["4. Yolun Son Aşaması"] = _make_diamond_with_stem(
        "E_K Son Aşamada", {"e_end"}
    )
    scenarios["5. Her İki Alternatif Yolun Paralel Kenarları"] = _make_diamond_with_stem(
        "E_K Paralel Dallarda", {"e_u1", "e_l1"}
    )
    return scenarios
