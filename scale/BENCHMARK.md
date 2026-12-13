# Balçova ölçek benchmarkı

**Tarih:** 2026-12-07 12:18 · **Komut:** `python3 scale/evaluate_balcova.py`  
**Ortam:** Python 3.12.3 · NumPy 1.26.4

## Amaç

Üç gerçek Balçova binasının (konteyner, trafo köşkü, WC) nokta bulutları metreye çevrilip bilinmeyen bir SfM ölçeği `k` ile bölünerek ölçeksiz monoküler SfM taklit edilir. Üç ölçek geri kazanım yöntemi aynı veri üzerinde yarıştırılır; `k` yöntemlere verilmez, yalnızca skorlamada kullanılır.

## Kurulum

| Bina | Nokta | PLY birimi | k | Gerçek k (m/birim) | Gerçek W × L × H (m) |
|---|---|---|---|---|---|
| konteyner | 70000 | int16 mm → m | 1/0.78 | 1.28205 | 2.890 × 6.830 × 6.320 |
| trafo | 63633 | int16 mm → m | 1/1.085 | 0.92166 | 2.440 × 4.220 × 2.760 |
| wc | 36724 | int16 mm → m | 1/1.241 | 0.80580 | 5.400 × 9.680 × 2.200 |

`k` değerleri: konteyner `1/0.78`, trafo `1/1.085`, wc `1/1.241`. Gerçek boyutlar `site/data/index.json` sınıf 3 kutularıdır (konteyner ±%4, trafo ±%6 belirsizlik).

## Nokta bulutu → gerçek kutu tanılaması

`extract_topdown_obb` çıktısı ile `index.json` kutusu arasındaki sapma, A ve C yöntemlerinin boyut hatasının sistematik kaynağıdır.

| Bina | OBB W | GT W | ΔW % | OBB L | GT L | ΔL % | OBB H | GT H | ΔH % |
|---|---|---|---|---|---|---|---|---|---|
| konteyner | 2.907 | 2.890 | +0.6 | 7.825 | 6.830 | +14.6 | 6.216 | 6.320 | -1.6 |
| trafo | 2.527 | 2.440 | +3.6 | 4.303 | 4.220 | +2.0 | 2.655 | 2.760 | -3.8 |
| wc | 3.926 | 5.400 | -27.3 | 9.865 | 9.680 | +1.9 | 1.966 | 2.200 | -10.6 |

Bu sapmanın nedeni bulut kapsamıdır: OBB yalnızca bulutta gerçekten görünen yüzeyleri ölçer. `olcum.json` alanları bunu doğrular.

| Bina | Ölçülen uzun | OBB uzun | AR kısa | Bulutta görülen kısa | OBB kısa | Kapsam |
|---|---|---|---|---|---|---|
| konteyner | — | 7.82 | — | — | 2.91 | tam |
| trafo | 4.22 | 4.30 | 2.44 | — | 2.53 | tam |
| wc | 9.68 | 9.87 | 5.40 | 4.08 | 3.93 | kısmi cephe |

Kısa cephe ölçümü olmayan / kısmi görülen binalar: **wc** (4.08 m). WC binasının deniz tarafı kısa cephesi çekimde yok; `index.json` 5,40 m'yi AR ölçümünden alıyor, bulut ise yalnızca 4,08 m'lik görünen kısmı içeriyor. Bu yüzden WC'de A ve C'nin W hatası ölçek hatası değil, kapsam hatasıdır.

## Ölçek geri kazanımı

`hata` = ortalama mutlak hata (MAE); `yanlılık` = işaretli medyan hata. A: N=500 OSM gürültü koşusu · B: N=40 VIO koşusu · C: A+B ters varyans füzyonu (N=2000 bağımsız çekim).

| Bina | A ölçek | A MAE % | A yanlılık % | B ölçek | B MAE % | B yanlılık % | C ölçek | C MAE % | C yanlılık % |
|---|---|---|---|---|---|---|---|---|---|
| konteyner | 1.13637 | 11.27 | -11.36 | 1.28206 | 1.55 | +0.00 | 1.28925 | 1.46 | +0.56 |
| trafo | 0.90011 | 2.34 | -2.34 | 0.92127 | 1.52 | -0.04 | 0.90902 | 1.43 | -1.37 |
| wc | 0.83396 | 3.54 | +3.49 | 0.80579 | 1.53 | -0.00 | 0.81711 | 1.53 | +1.40 |

### A — OSM ayak izi, boyut geri kazanımı

| Bina | Eksen | Gerçek m | A m | MAE % | Yanlılık % | P5–P95 % |
|---|---|---|---|---|---|---|
| konteyner | W | 2.890 | 2.577 | 10.74 | -10.84 | [-12.75, -8.56] |
| konteyner | L | 6.830 | 6.936 | 1.85 | +1.55 | [-0.63, +4.15] |
| konteyner | H | 6.320 | 5.510 | 12.73 | -12.82 | [-14.69, -10.59] |
| trafo | W | 2.440 | 2.468 | 1.47 | +1.14 | [-1.07, +3.30] |
| trafo | L | 4.220 | 4.202 | 1.19 | -0.42 | [-2.60, +1.71] |
| trafo | H | 2.760 | 2.593 | 6.04 | -6.05 | [-8.11, -4.05] |
| wc | W | 5.400 | 4.063 | 24.72 | -24.76 | [-26.36, -22.99] |
| wc | L | 9.680 | 10.210 | 5.52 | +5.47 | [+3.22, +7.95] |
| wc | H | 2.200 | 2.035 | 7.45 | -7.50 | [-9.47, -5.32] |

### B — WebXR/VIO sağlamlığı

60 SfM pozu (1 Hz, tek tur), 20 Hz WebXR yürüyüşü, kümülatif ±%3 VIO ölçek kayması, 3 cm Gauss gürültüsü, SfM zamanlarına denk gelen 3 aykırı kare (1.5–4 m sıçrama). RANSAC eşiği 0.15 m, 400 hipotez, sabit tohum, N=40 koşu. Kayma işareti ardışık koşularda değişir, böylece ±%3 dengeli örneklenir.

| Bina | Ölçek MAE % | Yanlılık % | RMSE m | Inlier | Eşleşme | Yol oranı | Belirsizlik % |
|---|---|---|---|---|---|---|---|
| konteyner | 1.55 | +0.00 | 0.0585 | 0.950 | 60 | 1.288 | 0.09 |
| trafo | 1.52 | -0.04 | 0.0557 | 0.950 | 60 | 0.928 | 0.10 |
| wc | 1.53 | -0.00 | 0.0629 | 0.950 | 60 | 0.808 | 0.07 |

`Yol oranı`, WebXR yolunun SfM zamanlarına yeniden örneklenmiş ve her aykırı karenin iki komşu adımı atılmış uzunluğunun SfM yoluna oranıdır; ölçekten bağımsız bir tutarlılık kontrolüdür ve `k` değerine yakın olmalıdır. Kütüphanenin ham `path_length_ratio` değeri aykırı adımları da topladığı için burada kullanılmadı.

## C — Ters varyans füzyonu

`σ_A = s_A · max(u_A, 6)/100`, `σ_B = s_B · max(u_B, 1.5)/100`, `w = 1/σ²`. Taban belirsizlikleri `scale/api_scale.py` ile aynıdır. A ve B bağımsız Monte-Carlo kümeleri olduğu için her füzyon örneği ikisinden de bağımsız çekilir (N=2000).

| Bina | A ağırlık % | B ağırlık % | C ölçek | MAE % | Yanlılık % | Belirsizlik % |
|---|---|---|---|---|---|---|
| konteyner | 4.5 | 95.5 | 1.28925 | 1.46 | +0.56 | 1.473 |
| trafo | 6.1 | 93.9 | 0.90902 | 1.43 | -1.37 | 1.455 |
| wc | 0.7 | 99.3 | 0.81711 | 1.53 | +1.40 | 1.495 |

### C — boyut geri kazanımı

| Bina | Eksen | Gerçek m | C m | MAE % | Yanlılık % |
|---|---|---|---|---|---|
| konteyner | W | 2.890 | 2.923 | 1.47 | +1.15 |
| konteyner | L | 6.830 | 7.869 | 13.99 | +15.21 |
| konteyner | H | 6.320 | 6.251 | 2.14 | -1.09 |
| trafo | W | 2.440 | 2.492 | 3.36 | +2.15 |
| trafo | L | 4.220 | 4.244 | 1.77 | +0.57 |
| trafo | H | 2.760 | 2.619 | 3.99 | -5.12 |
| wc | W | 5.400 | 3.981 | 27.27 | -26.28 |
| wc | L | 9.680 | 10.003 | 1.94 | +3.34 |
| wc | H | 2.200 | 1.994 | 10.59 | -9.37 |

## Bulgular

- Ortalama mutlak ölçek hatası: **A = %5.72**, **B = %1.54**, **C = %1.47**. Füzyon (C) en düşük hatayı verdi.
- A'nın ölçek yanlılığı en çok **konteyner** binasında (-11.36%): ayak izi uydurması, bulutun gerçek kutudan sistematik sapmasını ölçek üzerinden telafi ediyor.
- OBB ile gerçek kutu arasındaki en büyük sapma **wc / W** ekseninde **-27.3%**. Bu sapma hem A hem C boyut hatasına doğrudan yansır; A'nın boyut MAE'si en çok **wc / W** ekseninde **%24.72**.
- Ölçek hatası ile boyut hatası ayrıştırılmalı: **wc** binasında bulut gerçek kısa cephenin tamamını içermiyor (bkz. `olcum.json`, “bulutta görülen kısa”), bu yüzden W hatası ölçek geri kazanımının değil bulut kapsamının sonucudur. Tam kapsamlı binalar: **konteyner**, **trafo**.
- B, 3 aykırı kareye rağmen medyan inlier oranı **≥ 0.95** ve medyan RMSE **≤ 0.063 m** verdi (en yüksek RMSE: wc). RANSAC aykırıları başarıyla dışladı.
- Füzyonda B'nin ağırlığı **%93.9 (trafo) – %99.3 (wc)** arasında; A'nın belirsizliği (özellikle en-boy uyuşmazlığı büyük binada) yüksek olduğu için füzyon pratikte B'ye yakınsıyor.
- Ölçek doğru bulunsa bile W/L/H boyutları OBB'nin kutuya göre sapması kadar yanlış kalır: bu benchmark ölçek ile boyutun ayrı hatalar olduğunu gösterir.

## Yöntem notları ve sınırlar

- **Veri:** `model.ply` zaten metrik; int16 mm → m dönüşümü yapıldıktan sonra bilinmeyen `k` ile bölünerek ölçeksiz SfM birimleri elde edildi. Dosyalar değiştirilmedi. `k` yöntemlere verilmez; yalnızca skorlamada kullanılır.
- **A:** OBB, `extract_topdown_obb` varsayılanlarıyla (z %10–90 duvar bandı, %2 XY ayıklama, döndüren kıskaç minimum alan) çıkarıldı. Ölçek, `scale_from_footprint` ile iki kenarın en küçük kareler ortalamasından çözüldü. OSM gürültüsü her kenar için bağımsız U(−3, +3) %'dir; gerçek OSM hata modeli daha karmaşıktır (N=500).
- **B:** Yürüyüş güzergâhı bina dikdörtgeninin 2 m dışından, 1.62 m göz yüksekliğinde ve hafif salınımlıdır. VIO kayması yürüyüş boyunca doğrusal büyür; işareti ardışık koşularda değiştirilerek +%3 ve −%3 dengeli örneklenir, böylece tek yönlü bir yanlılık kodlanmaz. Aykırı kareler bilinçli olarak SfM poz zamanlarına yerleştirildi; böylece RANSAC'ın gerçekten dışlaması test edilir.
- **C:** Düz ters varyans ağırlığı kullanıldı; `api_scale.py`'deki Birge oranı şişirmesi nokta tahminini değiştirmediği için uygulanmadı. A ve B bağımsız kümeler olduğundan her örnekte ikisinden de bağımsız (yerine koyarak) çekim yapıldı; indeks eşlemesi kullanılmadı.
- **Sınırlar:** Gerçek `kutu` ölçüleri ±%4–6 belirsizlik taşır; bu nedenle büyük A boyut hataları kısmen referansın kendi hatasıdır. Ayrıca nokta bulutları gerçek binanın tamamını kapsamayabilir (saçak, merdiven, gabion, komşu nesneler); OBB bu nedenle kutu ölçüsünden sistematik sapabilir. Sonuçlar tek bir çekime aittir, kamera iç parametreleri ve bağlam değiştiğinde tekrar ölçülmelidir.

## Yeniden üretim

```bash
cd /home/kutay/repos/videofem
python3 scale/evaluate_balcova.py
```

Çıktı deterministiktir (sabit tohumlar). Konsol özeti aynı sayıları basar; bu dosya her çalıştırmada yeniden yazılır.
