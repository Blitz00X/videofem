# recon · Ölçülmüş sonuçlar (2026-12-12)

Veri: Balçova WhatsApp çekimleri (1024×576 video + fotoğraf). `~/Downloads/videofem-yeni/b/` = **trafo**,
`a/` = **WC**. (Plan ilk yazıldığında bu ikisi ters etiketlenmişti; aşağıdaki sayılar düzeltilmiş eşleşmeyle.)
Makine: yerel CPU (12 çekirdek), GPU kullanılmadı. Çıktılar: `~/Downloads/videofem-recon/{trafo,wc}/`.

## Komut

```bash
.venv/bin/python -m recon.run --work ~/Downloads/videofem-recon/trafo \
  --input b/video1.mp4 --input b/video2.mp4 --input b/video3.mp4 --input b/ \
  --facade-ref kisa=2.30 --facade-check uzun=4.49
```

## Kayıt (kamera pozları)

| Bina | Kare (seçilen) | En büyük modelde | Model sayısı | Ort. izdüşüm hatası | Süre (frames / masks / sfm) |
|---|---|---|---|---|---|
| trafo | 65 | **65 (%100)** | 1 | 0,55 px | 7 / 44 / 57 sn |
| WC | 142 | 70 (%49) | 5 (70, 41, 18, 16, 8) | 0,51 px | 15 / 83 / 268 sn |
| WC, maskesiz | 142 | 62 (%44) | 5 | 0,50 px | — / — / 414 sn |

WC'de maske kaydı bozmuyor (maskesiz daha kötü). Parçalanmanın nedeni çekimin kendisi: klipler
birbirini az görüyor.

## İsabet (ölçek bir cepheden, kontrol diğer cepheden)

Referanslar sahada telefonun AR ölçüm ekranından alınmış: trafo uzun 4,49 m / kısa 2,30 m,
WC uzun 9,68 m / kısa 5,40 m. AR ölçümünün kendi hatası **ölçülmedi**. Aynı trafo için önceki
geometrik ikiz 4,22 × 2,44 m veriyor; yani iki kaynak kendi aralarında ~%6 ayrışıyor.

| Bina | Ölçeği veren | Kontrol | Tahmin | Referans | Hata |
|---|---|---|---|---|---|
| trafo | kısa = 2,30 m (karşılıklı iki uzun cephe arası) | uzun | 3,56 m | 4,49 m (AR) | **−93 cm / −%20,7** |
| trafo | uzun = 4,49 m | kısa | 2,90 m | 2,30 m (AR) | +60 cm / +%26,0 |
| trafo | kısa = 2,30 m | yükseklik | 2,48 m | 2,76 m (geometrik ikiz, saha ölçüsü değil) | −%10 |
| WC | uzun = 9,68 m | kısa | 3,74 m | 5,40 m (AR) | −%30,8, **geçersiz kontrol**: WC'nin deniz tarafı kısa cephesi çekimde yok |

### Bu sayıların yorumu

- **Bu tablo yöntemin isabetini değil, bu verinin sınırını ölçüyor.** Trafoda kısa kenar sağlam
  yoldan ölçülüyor (iki karşılıklı cephe düzleminin arası). Uzun kenar ise cephenin görünen
  uzanımından ölçülüyor. "TR kapılı" uzun cephe yakından ve eğik çekildiği için uzak ucu seyrek
  bulutta zayıf; uzanım kısa kalıyor. Kısmi görüş bir kenarı yalnız kısaltır, bu yüzden hata tek yönlü.
- Bulut **seyrek** (13 389 nokta). Yoğun bulut (Colab T4, PatchMatch) bu makinede **ölçülmedi**:
  yerel COLMAP CUDA'sız.
- Zemin düzlemi tam oturmadı: trafo merdivenli bir kaidede, noktalar z = −1 m'ye kadar iniyor.
- Gerçek isabet ancak şeritmetre veya lazerle ölçülmüş, iki köşesi de kadrajda olan iki kenarla
  ölçülebilir. O ölçüm henüz yok: **ölçülmedi**.
- `scale/BENCHMARK.md` dosyasındaki "OSM %1,21 / WebXR %1,56" sayıları gerçek çekim değil,
  gürültü eklenmiş **benzetim**dir; gerçek veride OSM ve WebXR ölçeği **ölçülmedi** (bu
  çekimlerde GPS ve WebXR verisi yok).

Görsel: `~/Downloads/videofem-recon/trafo/trafo_metrik.png` (üstten görünüm, metre cinsinden
bina noktaları, Poisson mesh) ve `facades.png` (cephe çizgileri).

## Site: tarayıcıda kare çıkarma ve yükleme

Yerel sunucuda (`?mod=recon`) gerçek bir WC klibiyle uçtan uca denendi: 21 sn, 576×1024, 3,9 MB
video → 42 aday → 21 kare → 3,4 MB yüklendi, sunucuda 21 geçerli JPEG + `meta.json`.
Bu WhatsApp videosu zaten sıkıştırılmış (~1,5 Mbit/s), bu yüzden kazanç yalnız 1,1×. A5'in
ölçümünde aynı türden 3 klipte kareler videodan 1,73× büyük çıktı. 4K ham telefon videosunda
beklenen ~5× kazanç **ölçülmedi**. Gerçek ağ üzerinden yükleme süresi **ölçülmedi**.

## Bu oturumda bulunan ve düzeltilen hatalar

1. `recon/sfm.py` bütün kareleri tek kameraya zorluyordu (`CameraMode.SINGLE`). Farklı
   çözünürlükteki fotoğrafların hiçbiri kaydolmuyordu. `AUTO`'ya alındı (WC: 64 → 70).
2. `site/recon/frame-extractor.js` her seek'ten sonra `requestVideoFrameCallback` bekliyordu. Sayfa
   çizilmezse (arka plan sekmesi, kilitli ekran) hiç gelmiyor, çıkarma sonsuza dek takılıyordu.
   150 ms zaman aşımıyla yarıştırıldı.
3. `recon/facades.py` karşılıklı cephe uzaklığında en dıştaki küçük paralel parçaları (çit, saçak)
   kullanıyordu. En kalabalık cephe çifti seçilecek şekilde düzeltildi; sentetik testle korunuyor.
4. Test verisi etiketleri (a/b) ters yazılmıştı. A4 ajanının raporundaki "kısa kenar −%11,57"
   kontrolü trafo ölçüsünü WC modeline uyguladığı için **geçersiz**.

## Sıradaki adım

1. Yeni çekim (README'deki çekim talimatıyla), en az iki kenar şeritmetre veya lazerle ölçülmüş,
   köşeleri fotoğraflanmış.
2. Colab T4'te yoğun bulut. Defter depoyu GitHub'dan klonladığı için önce push gerekiyor (Kutay onayı).
3. Android Chrome ile sitede çekim: WebXR yolu ile ölçek, cephe ölçeğiyle karşılaştırılır.
