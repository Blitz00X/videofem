# recon · Faz 2: dağınık video → tahmini hata oranıyla 3B bina (sitede uçtan uca)

Yazıldı: 2026-12-13 (Claude). Hedef: Pazartesi 14 Aralık. Kutay'ın istediği akış:
**telefonda çek → siteye yükle → sunucu işler → sitede 3B bina + tahmini hata oranı (±%) çıkar.**

Faz 1'de olanlar (çalışıyor, değiştirmeden kullan): `recon/frames.py`, `masks.py`, `sfm.py`, `dense.py`,
`facades.py`, `metric.py`, `evaluate.py`, `run.py`, `upload_store.py`, `site/recon/*`. Sonuçlar: `recon/SONUC.md`.
Gerçek test verisi (yalnız oku, KOPYALAYIP kendi `recon/_scratch/<ajan>/` klasöründe çalış):
`~/Downloads/videofem-recon/trafo/` (65/65 kayıtlı, AR ölçüleri uzun 4,49 m / kısa 2,30 m) ve
`~/Downloads/videofem-recon/wc/` (70/142 kayıtlı, AR uzun 9,68 m; kısa cephe çekimde yok).
Her ikisinde `frames/ masks/ building_masks/ sparse/0 sfm_report.json frames.json meta.json dense/mesh.ply` var.

## Hata tahmini tasarımı (GPT 6.3 Astra danışması, 2026-12-13)

- Ölçek σ (bağıl, 1σ) — mühendislik önselleri, doğrulanmış istatistik DEĞİL:
  kullanıcı kenar ölçüsü %3 · WebXR+Umeyama %3,5 · OSM ayak izi (eşleşme doğrulanmışsa) %10 ·
  kamera yüksekliği önseli 1,45 ± 0,25 m → %17,2. Zemin düzlemi bulunamazsa kamera önseli kullanılmaz.
- Birleştirme log uzayında: x_i = ln s_i, w_i = 1/σ_i², ŝ = exp(Σw_i x_i / Σw_i), σ_s = (Σw_i)^-1/2.
  Tutarsızlık: Q = Σ w_i (x_i − ln ŝ)² > χ²_{k−1, 0.95} ise kaynaklar uyuşmuyor → uyarı, en güvenilir
  tek kaynağa (en küçük σ) düş.
- Geometrik σ_g: COLMAP'i yeniden çalıştırmadan, karelerin blok bootstrap'ı (ardışık kare blokları
  yeniden örneklenir, yalnız o karelerde gözlenen 3B noktalarla cepheler yeniden uydurulur, ≥50 tekrar):
  σ_g = 1,4826 · MAD(L_b) / median(L_b), her boyut için ayrı.
- Kısmi cephe: bir kenarın iki ucunda da köşe desteği yoksa (dik bir büyük cephe çizgisiyle kesişim,
  eşik içinde) o boyut **alt sınır** olarak işaretlenir; bootstrap bu sistematik eksikliği ölçemez.
- Gösterilen sayı: X95 = 1,96 · √(σ_s² + σ_g²) · 100 (%). `calibrated: false` — gerçek ölçülü
  binalarla kalibre edilmedi; arayüz bunu yazar. Alt sınır olan boyutta ± yerine "en az" gösterilir.

## Sözleşmeler

### meta.json (tarayıcıdan, isteğe bağlı alanlar)
`"gps": {"lat": .., "lon": .., "accuracy_m": ..}` · `"known": {"name": "uzun"|"kisa"|"yukseklik", "m": 4.49}` ·
`"webxr": true` (+ `webxr.json`).

### İş klasörü durumu: `progress.json` (worker yazar)
`{"state": "queued|running|done|failed", "stage": "masks|sfm|dense|facades|estimate|export",
  "stage_index": 2, "stage_total": 6, "message": "Kamera pozları çıkarılıyor", "started": iso, "updated": iso,
  "error": null|"..."}`

### `estimate.json` (C1 yazar) ve `result.json` (C2 yazar, estimate.json + dosyalar + istatistik)
```json
{
  "ok": true,
  "registered": 65, "total": 65, "reproj_px": 0.55,
  "scale": {"m_per_unit": 0.96, "sigma_pct": 17.2, "consistent": true, "Q": 0.4,
            "sources": [{"name": "camera_height", "m_per_unit": 0.97, "sigma_pct": 17.2, "used": true, "note": "..."}]},
  "dims": {
    "uzun": {"m": 3.56, "x95_pct": 35.0, "lower_bound": true, "method": "extent", "sigma_g_pct": 3.1},
    "kisa": {"m": 2.30, "x95_pct": 34.2, "lower_bound": false, "method": "separation", "sigma_g_pct": 1.2},
    "yukseklik": {"m": 2.48, "x95_pct": 36.0, "lower_bound": false, "method": "zemin→P98", "sigma_g_pct": 4.0}
  },
  "error_x95_pct": 35.0,
  "calibrated": false,
  "warnings": ["Uzun cephenin bir ucu görünmüyor: ölçü alt sınır.", "..."],
  "files": {"building_ply": "building.ply", "preview_top": "preview_top.png", "preview_3d": "preview_3d.png"}
}
```

### HTTP (Claude yazar, app.py)
- `GET /api/recon/jobs/<id>` → upload durumu + `progress` + (bittiyse) `result`.
- `GET /api/recon/jobs/<id>/files/<ad>` → yalnız `building.ply`, `preview_top.png`, `preview_3d.png`, `result.json`.

## Ortak kurallar (her ajan)

- Depo `~/repos/videofem`, dal `site-dijital-ikiz`. **git commit/push/reset/stash/checkout/clean YOK.** ssh/vps/deploy YOK.
- YALNIZ kendi paketinin dosyalarını oluştur/değiştir. `app.py`, `site/index.html`, `site/capture/*`,
  `site/scale-graph/*`, `scale/*`, Faz 1 `recon/*.py` dosyalarını DEĞİŞTİRME (import edebilirsin).
  Faz 1 modülünde hata bulursan değiştirme; raporuna yaz.
- `~/AgentOS` altındaki hiçbir dosyaya (DURUM.md, KARARLAR.md dahil) YAZMA. `~/Documents`'a yazma.
- Python: `~/repos/videofem/.venv/bin/python`. Testlerini çalıştır, sonucu gizleme.
- Uydurma sayı yok; ölçmediğine "ölçülmedi" de. Bitince `recon/ajan-raporlari/<ajan>.md` (Türkçe, kısa).

### C1 · Ölçek + tahmini hata — `recon/estimate.py`, `tests/test_recon_estimate.py`
- `python -m recon.estimate --work W` → `W/estimate.json` (şema yukarıda).
- Kaynaklar: meta.known (cephe ölçüsü `recon.facades.analyse` ile eşlenir), meta.gps → OSM
  (`recon.metric.scale_from_osm` / `scale/osm_footprint.py`; ağ yoksa sessizce atla + uyarı),
  webxr.json (`recon.metric.scale_from_webxr`), kamera yüksekliği önseli (zemin: `recon.metric.estimate_gravity`
  plane_point; kamera merkezlerinin zemine dik uzaklığının medyanı = h_birim; s = 1,45 / h_birim).
- Blok bootstrap ile σ_g, kısmi cephe/alt sınır tespiti, birleştirme ve Q testi tasarımdaki gibi.
- Hiç ölçek kaynağı yoksa `ok: true`, `scale.m_per_unit: null`, boyutlar yalnız oran olarak, açık uyarı.
- Gerçek veride doğrula (kopyada): trafo ve wc için yalnız kamera önseliyle ölçek → AR ölçülerine göre
  gözlenen hata ve hesaplanan X95; ayrıca `known` ile (trafo: kisa=2.30 → uzun?). Sayıları raporla.

### C2 · Sunucu işçisi + dışa aktarım — `recon/worker.py`, `recon/export.py`, `tests/test_recon_worker.py`
- `recon/export.py`: `python -m recon.export --work W` → `W/out/building.ply` (metre, z yukarı, zemin z=0,
  renkli, ikili PLY, ≤ 60 000 nokta; kaynak: `metric/building_facades.ply` yoksa estimate ölçeğiyle
  `sparse/0` bina noktaları), `W/out/preview_top.png` (üstten, ölçü çizgileri + ± etiketleri),
  `W/out/preview_3d.png`, `W/out/result.json` (estimate.json + files + registered/total/reproj).
- `recon/worker.py`: `JobWorker(root, ...)` tek iş parçacıklı kuyruk. `finalize` edilmiş ve `progress.json`
  olmayan işleri sırayla işler: `recon.run --from masks --to facades` (+ meta.known varsa `--facade-ref`),
  sonra `recon.estimate`, sonra `recon.export`. Her aşamada `progress.json` günceller. Alt süreçlere
  `OMP_NUM_THREADS`/`--num-threads` sınırı (varsayılan 2). Hata → `state: failed` + kısa hata mesajı.
  Sunucu yeniden başlarsa `running` kalmış işi `failed` (yeniden başlatıldı) işaretler veya baştan alır.
  `python -m recon.worker --root R --once` (tek tur) ve `--loop` (bekle-işle) CLI'ı.
  API'ye bağlama Claude'da: `start_worker_thread(root)` fonksiyonu ver.
- Gerçek veride uçtan uca dene: trafo karelerinden bir iş klasörü kur (kopya), worker ile işle, çıktıları raporla.

### C3 · Sitede sonuç — `site/recon/recon-result-ui.js`, `site/recon/recon-result-ui.css`, `site/recon/recon-upload-ui.js` (yalnız bu dosyalar + `tests/test_recon_result.cjs`)
- Yükleme bileşenine: isteğe bağlı "Konumu ekle" (navigator.geolocation, izinle) → `meta.gps`;
  isteğe bağlı "Bildiğin bir ölçü" (uzun/kısa/yükseklik + metre) → `meta.known`. Bunlar finalize'dan önce
  `POST /api/recon/jobs/<id>/meta` ile gider.
- Finalize sonrası `GET /api/recon/jobs/<id>` her 3 sn: aşama çubuğu (6 aşama, Türkçe mesaj).
- Bitince: three.js görüntüleyici (index.html'deki import yolunu kullan: `./vendor/...`; `site/index.html`
  içindeki importmap/three importunu oku), `files/building.ply` noktaları, OrbitControls; yanında boyut
  tablosu: "Uzun kenar 3,56 m ± %35 (en az)" vb., genel "Tahmini hata ±%X (95%)", "kalibre edilmedi"
  notu, uyarılar listesi, önizleme PNG'leri ve PLY indirme bağlantısı. Mobil öncelikli (375 px).
- Hata/başarısız durumda anlaşılır Türkçe mesaj. Sayfa yenilenirse iş kimliği (localStorage) ile sonuca dön.
- Node testleri DOM'suz saf fonksiyonlar için (biçimlendirme, durum makinesi).
