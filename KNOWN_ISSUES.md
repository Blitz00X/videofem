# Bilinen durum ve sınırlar

Bu repo, VideoFEM MVP'sinin **sitede çalışan** kopyasıdır. Aşağıdakiler bilerek yazıldı;
sorun gizlenmiyor.

## Test durumu: 15/16

Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1 ile 16 Kasım 2026'da çalıştırıldı:

| Dosya | Sonuç |
|---|---|
| `tests/test_fem.py` | 8/8 OK |
| `tests/test_api.py` | **5/6** — `test_cross_origin_request_rejected` başarısız |
| `tests/test_web.py` | 1/1 OK |
| `tests/test_ui_integration.py` | 1/1 OK |

**Neden:** `app.py` içindeki `allowed()` bu kopyada `return True` yapılmıştır (public demo
sürümü). Bu yüzden farklı kaynaktan gelen `POST /api/solve` isteği 403 ile değil, gövde
doğrulamasından sonra 422 ile reddedilir. Test 403 beklediği için kırılır. Paket sürümünde
`allowed()` Host/Origin kontrolü yapar ve test geçer.

Sunucu yalnızca `127.0.0.1` adresine bağlanır; sitede bir ters vekil (Caddy) arkasında
çalışır. Origin kontrolünün kapalı olması, tarayıcıdan gelen çapraz kaynak POST'ları
engellemez — public demo tercihidir, gizli veri yoktur.

## Doğrulanmamış alanlar

- **Tarayıcı/görsel testler:** `tests/test_media.cjs` bu ortamda çalıştırılmadı; gerçek
  codec/render hataları kalabilir. UI testleri DOM yerine gerçek HTTP + tarayıcı dışı
  doğrulama kullanır.
- **Fotogrametri yok:** Köşeler kullanıcı tarafından fotoğraf üzerinde işaretlenir; videodan
  otomatik metrik 3B çıkarım (COLMAP/SfM) bu sürümde yoktur. Model ölçüleri elle girilir.
- **FEM:** 4 düğümlü lineer tetra, küçük şekil değiştirme, lineer elastik, izotropik.
  Eğilme doğruluğu için mesh çalışması gerekir; sonuçlar gerilme yığılması gösterir, bir
  göçme/kapasite ölçütü değildir.
- **Malzeme:** Kullanıcı girer; doğrulanmış malzeme kütüphanesi yoktur.

## Lisans

Bu repoda lisans dosyası yoktur; varsayılan olarak tüm haklar saklıdır. Açık kaynak olarak
paylaşmak istenirse MIT veya Apache-2.0 eklenmelidir.
