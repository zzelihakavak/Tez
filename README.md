# Ortak Kriptografik Anahtar Ele Geçirme Olaylarının Olasılıksal Saldırı Graflarında Risk Üzerindeki Etkisinin Simülasyonu

Gebze Teknik Üniversitesi Matematik Tezli Yüksek Lisans kapsamında yürütülen araştırma için geliştirilmiş, olasılık teorisi ve graf teorisi temelli, etkileşimli ve akademik doğruluk odaklı Python/Streamlit simülasyon sistemidir.

## Temel Matematiksel Model

- Yönlü saldırı grafı: $G = (V, E)$, başlangıç düğümü $s$, hedef düğüm $t$.
- Ortak kriptografik anahtar ele geçirme olayı: $K \sim \text{Bernoulli}(\kappa)$, $0 \le \kappa \le 1$.
- Kenar koşullu başarı olasılıkları: $p_e^- = P(X_e=1 \mid K=0)$ ve $p_e^+ = P(X_e=1 \mid K=1)$.
- Etkilenen kenar kümesi: $E_K = \{e \in E : p_e^+ \neq p_e^-\}$.
- $K$ verildiğinde kenar başarı değişkenleri koşullu bağımsızdır.
- Ortak olaylı risk:
  $$R_{\mathrm{common}} = (1-\kappa)\,R(G, p^-) + \kappa\,R(G, p^+)$$
- Marjinal kenar olasılıkları ve bağımsız model:
  $$q_e = (1-\kappa)\,p_e^- + \kappa\,p_e^+, \qquad R_{\mathrm{ind}} = R(G, q)$$
- İşaretli risk farkı:
  $$\Delta R = R_{\mathrm{common}} - R_{\mathrm{ind}}$$
- Kenarlar arası kovaryans ($e \neq f$):
  $$\mathrm{Cov}(X_e, X_f) = \kappa(1-\kappa)(p_e^+ - p_e^-)(p_f^+ - p_f^-)$$

> **Önemli Not (Varsayımsal Parametreler):** Varsayılan senaryoda kullanılan $p_e^-$, $p_e^+$ ve $\kappa$ değerleri gerçek dünya saldırı istatistikleri değildir; araştırma amaçlı varsayımsal parametrelerdir.
>
> **Kriptografik Ayrım:** `ML-KEM-768` bir anahtar kapsülleme mekanizması (KEM), `AES-256-GCM` ise simetrik doğrulanmış şifreleme algoritmasıdır. Bu modeldeki $K$ değişkeni soyut ortak kriptografik güvenlik materyalinin ele geçirilmesi olayını temsil eder; $\kappa$ değeri algoritma isimlerinden türetilmez.

## Proje Yapısı

- `core/` — Tam yönlü güvenilirlik (`frontier factoring` + güvenli seri-paralel indirgeme), ortak olay ve bağımsız model, kovaryans, seri/paralel/karma SP graflar, yol örtüşmesi, minimal kesit kümeleri, kritik kenar/düğüm analizi, siber güvenlik genişletmeleri, savunma optimizasyonu, vektörleştirilmiş Monte Carlo, duyarlılık analizi, karşı örnek araştırması ve PDF/Excel/CSV/JSON raporlama.
- `viz/` — Etkileşimli Plotly graf/grafik görselleştirmeleri ve akademik Matplotlib PNG çıktıları.
- `ui/` — 20 sekmeli Streamlit arayüzü.
- `tests/` — Matematiksel çekirdeği brute-force sayım ve cebirsel özdeşliklerle doğrulayan `pytest` test paketi.

## Kurulum ve Çalıştırma

```bash
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Testleri Çalıştırma

```bash
.venv/bin/python -m pytest -v tests/
```
