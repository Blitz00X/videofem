# Balçova Saha Verisi Ölçekleme Benchmark Sonuçları

Bu rapor, `scale/evaluate_balcova.py` tarafından `site/data/{konteyner,trafo,wc}/model.ply` nokta bulutları (int16 mm → metre) üzerinde ölçülen sonuçları içerir.

## Deney Kurulumu

- **Gerçek Ölçekler (`k`, m/birim):** `konteyner = 0.780`, `trafo = 1.085`, `wc = 1.241`
- **Yöntem A (OSM Footprint):** Gerçek OBB kısa/uzun kenarlarına deterministik ±%3 gürültü (`seed=42`) eklenip ölçeklenmemiş (`1/k`) nokta bulutunun OBB'si üzerinde `scale_from_footprint` çalıştırıldı.
- **Yöntem B (WebXR VIO):** Bina çevresinde 60 pozlu yürüyüş döngüsü üretildi; %3 doğrusal sürüklenme, 3 cm Gauss gürültüsü ve 3 aykırı kare (1.2 m sıçrama) eklendi; SfM pozları `1/k` ile ölçeklenip `align_webxr_to_sfm` çalıştırıldı.
- **Yöntem C (Füzyon WebXR + OSM):** Yöntem A (`uncertainty_pct`) ve Yöntem B (`max(1.5%, uncertainty_pct)`) tahminlerinin Birge-oranı düzeltmeli ters-varyans ağırlıklı birleşimi.

## Karşılaştırma Özeti (Türkçe Özet Tablo)

| Bina | Gerçek Ölçek (k) | A: OSM Ölçek Hatası (%) | A: W/L/H Hatası (%) | B: WebXR Ölçek Hatası (%) | B: RMSE (m) | B: İç-Kare Oranı | C: Füzyon Ölçek | C: Füzyon Hatası (%) | FEM Hazır |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| Konteyner (`konteyner`) | 0.780 | 0.10% | 0.10 / 0.10 / 0.10 | 1.61% | 0.0526 | 0.950 | 0.7918 | 1.51% | Evet |
| Trafo Köşkü (`trafo`) | 1.085 | 1.44% | 1.44 / 1.44 / 1.44 | 1.56% | 0.0555 | 0.950 | 1.1019 | 1.56% | Evet |
| WC Binası (`wc`) | 1.241 | 2.08% | 2.08 / 2.08 / 2.08 | 1.50% | 0.0624 | 0.950 | 1.2598 | 1.52% | Evet |

## Bina Bazında Gerçek OBB Boyutları (Metre)

| Bina | Nokta Sayısı | Kısa Kenar W (m) | Uzun Kenar L (m) | Yükseklik H (m) | En-Boy Oranı |
|---|---:|---:|---:|---:|---:|
| Konteyner (`konteyner`) | 70,000 | 3.137 | 8.074 | 6.271 | 2.574 |
| Trafo Köşkü (`trafo`) | 63,633 | 2.702 | 4.450 | 2.766 | 1.647 |
| WC Binası (`wc`) | 36,724 | 4.235 | 10.263 | 2.109 | 2.423 |

## Yöntem A Detayı (OSM Footprint)

| Bina | Gürültülü OSM W×L (m) | Tahmin Ölçek | Ölçek Hatası (%) | W Hatası (%) | L Hatası (%) | H Hatası (%) | Belirsizlik (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| Konteyner (`konteyner`) | 3.189 × 8.044 | 0.7792 | 0.10% | 0.10% | 0.10% | 0.10% | 6.33% |
| Trafo Köşkü (`trafo`) | 2.760 × 4.503 | 1.1007 | 1.44% | 1.44% | 1.44% | 1.44% | 6.08% |
| WC Binası (`wc`) | 4.132 × 10.556 | 1.2669 | 2.08% | 2.08% | 2.08% | 2.08% | 7.90% |

## Yöntem B ve C Detayı (WebXR VIO + Ters-Varyans Füzyon)

| Bina | B: Tahmin Ölçek | B: Hata (%) | B: RMSE (m) | B: İç-Kare Oranı | C: Ağırlık (OSM / WebXR) | C: Füzyon Ölçek | C: Hata (%) | C: Belirsizlik (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Konteyner (`konteyner`) | 0.7925 | 1.61% | 0.0526 | 0.950 | 5.5% / 94.5% | 0.7918 | 1.51% | 1.46% |
| Trafo Köşkü (`trafo`) | 1.1019 | 1.56% | 0.0555 | 0.950 | 5.8% / 94.2% | 1.1019 | 1.56% | 1.46% |
| WC Binası (`wc`) | 1.2596 | 1.50% | 0.0624 | 0.950 | 3.4% / 96.6% | 1.2598 | 1.52% | 1.47% |

## Ortalama Performans

- **Yöntem A (OSM Footprint) ortalama ölçek hatası:** %1.21
- **Yöntem B (WebXR VIO) ortalama ölçek hatası:** %1.56 (ortalama RMSE: 0.0568 m, ortalama iç-kare oranı: 0.950)
- **Yöntem C (Füzyon WebXR + OSM) ortalama ölçek hatası:** %1.53
