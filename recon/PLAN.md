# videoFEM · Videodan metrik 3B bina (recon) — sağlam plan

Yazıldı: 2026-12-12 (Claude Code, feng497 oturumu). Son tarih: Pazartesi 14 Aralık 2026.

## 1. Amaç (tek cümle)

Telefonla çekilmiş **dağınık** bir videodan (binanın göründüğü ve görünmediği kareler karışık),
**binanın** olabilecek en isabetli, **metre cinsinden ölçekli** 3B modelini üretmek ve isabeti
bağımsız bir gerçek ölçüye karşı sayıyla raporlamak. Çatlak yerleştirme bu işin **sonraki** adımıdır
(model ve kamera pozları hazır olunca 2B çatlak → ışın → mesh). Yapısal/hasar kararı verilmez.

## 2. Temel kararlar ve gerekçeleri

| Karar | Neden |
|---|---|
| **Poz: COLMAP (pycolmap) SIFT, tam çözünürlüğe yakın** | Piksel altı izdüşüm hatası; VGGT/MASt3R girdiyi ~512 px'e indirir, ayrıntı kaybolur. VGGT/MASt3R yalnız COLMAP'in karelerin çoğunu bağlayamadığı durumda yedek. |
| **Bina dışı sabit kareler ATILMAZ** | Kaldırım, zemin, komşu duvar kareleri birbirine bağlar (zincir kopmaz) ve pozu sağlamlaştırır; zemin düzlemi "aşağı" yönünü verir. |
| **Maskelenen: gökyüzü + hareketli/kararsız nesneler** (insan, araç, bisiklet, hayvan, bitki örtüsü, su/cam yansıması) | Sabit nokta taşımazlar; kendi hareketleri kamera pozunu kaydırır. |
| **Atılan kareler: çok bulanık, neredeyse aynı (kamera durmuş)** | Bilgi taşımaz, süre harcar. Yerinde dönme kareleri tutulur (zinciri bozmaz). |
| **Çıktıda yalnız bina kesilir** (OSM ayak izi + bina maskesi) | Hesap bütün sabit sahnede, çıktı yalnız bina. |
| **Ölçek önceliği: (1) yerinde ölçülmüş bir kenar → (2) WebXR VIO yolu (Umeyama) → (3) OSM ayak izi → (4) standart nesneler (denklem ağı)** | (1) ±%0,03–0,3; (2) Balçova'da %1,56; (3) Balçova'da %1,21; (4) tek başına güvenilmez (6 Aralık denemesi: %−17 / %+27). |
| **Ölçüm yolu GPU istemez** | Kare seçimi, maske (CPU, yavaş ama olur), COLMAP pozları, ölçek: işlemci. GPU yalnız yoğun MVS (PatchMatch) için: Colab T4. Yerel COLMAP 3.9.1 CUDA'sız. |
| **Doğrulama zorunlu ve bağımsız** | Ölçeği veren ölçü hata hesabında kullanılamaz. İkinci bir gerçek ölçü (kapı genişliği, diğer cephe) veya OSM köşe sapması raporlanır. Ölçülmediyse "ölçülmedi" yazılır; uydurma sayı yok. |

## 3. Dosya boyutu sorunu ve çözümü

Sorun: 4K telefon videosu ~40–50 Mbit/s → 3 dk ≈ 1,1 GB; mobilde 10 Mbit/s yüklemeyle ≈ 15 dk.
`app.py` bugün videoyu 100 MB ile sınırlıyor.

Çözüm (üçü birlikte):
1. **Tarayıcıda kare çıkarma:** video telefonda açılır, saniyede 2 kare tam çözünürlükte canvas'a
   çizilir, keskinlik (Laplace varyansı, küçültülmüş gri görüntüde) telefonda ölçülür, en bulanıklar
   ve neredeyse aynı kareler atılır, kalanlar JPEG (q≈0,92) olarak gönderilir.
   3 dk → 360 aday → ~200 kare × ~1 MB ≈ 200 MB (1,1 GB yerine; ~5,5 kat az). Kare başı EXIF yok;
   video meta (genişlik, yükseklik, süre, zaman damgası) JSON ile gider.
2. **Parçalı, kaldığı yerden devam eden yükleme:** her kare ayrı parça; sunucu hangi kareleri aldığını
   söyler, bağlantı koparsa yalnız eksikler gönderilir.
3. **Kayıt sırasında akış (Mod 1, Android):** canlı çekimde kareler çekilirken gönderilir; çekim bitince
   yükleme de neredeyse bitmiştir. WebXR poz verisi her kareye eşlik eder.

## 4. Çalışma klasörü sözleşmesi (bütün modüller buna uyar)

```
<work>/
  input/            # yüklenen video(lar) veya tarayıcıdan gelen kareler
  frames/           # seçilmiş kareler: 000001.jpg ...
  frames.json       # [{"name","t","src","sharpness","kept","reason","width","height"}]
  meta.json         # {"fps","duration","source":"video|frames","webxr":bool,"gps":[lat,lon]|null}
  webxr.json        # (varsa) [{"t","position":[x,y,z] m,"quaternion":[x,y,z,w]}]
  masks/            # COLMAP maske kuralı: frames/000001.jpg → masks/000001.jpg.png ; 0 = yok say, 255 = kullan
  building_masks/   # aynı adlandırma; 255 = bina
  sparse/0/         # COLMAP modeli (cameras/images/points3D .bin)
  sfm_report.json   # {"registered","total","points","mean_reproj_px","models":{id:n_img},"elapsed_s"}
  dense/fused.ply   # (GPU varsa) yoğun nokta bulutu, model birimi
  dense/mesh.ply    # Poisson mesh, model birimi
  scale.json        # {"m_per_unit","sigma_pct","method","sources":[...],"gravity":[x,y,z]}
  metric/points.ply, metric/mesh.ply, metric/building.ply   # metre cinsinden, z yukarı
  report.json, REPORT.md   # isabet raporu
```

## 5. İş paketleri (5 ajan, dosyaları çakışmaz)

Ortak kurallar (her ajan):
- Depo: `~/repos/videofem`, dal `site-dijital-ikiz`. **git commit / push / reset / stash / checkout yok.**
  VPS'e, `vps` komutuna, ssh'a, deploy'a dokunma. Dış servise mesaj yok.
- **Yalnız kendi paketinin dosyalarını** oluştur/değiştir. `app.py`, `site/index.html`,
  `site/capture/*`, `site/scale-graph/*`, `scale/*` dosyalarını DEĞİŞTİRME (yalnız okuyabilir/import edebilirsin).
- Python: `~/repos/videofem/.venv/bin/python` (numpy, scipy, opencv-python-headless, pycolmap, open3d,
  torch CPU, torchvision, ultralytics, transformers, pytest kurulu). Yeni paket kurman gerekirse
  `uv pip install --python .venv/bin/python <paket>` ve raporunda yaz.
- `~/Documents` altına yazma. Geçici dosyalar `recon/_scratch/<paket>/` altına (silmeye gerek yok).
- Her modül: CLI (`python -m recon.<modul> --help`), saf fonksiyonlar, `tests/test_recon_<paket>.py`
  (pytest, sentetik veriyle, ağ ve büyük model indirmeden çalışabilen hızlı testler; model gerektiren
  test `@pytest.mark.slow`). Testleri çalıştır ve çıktısını raporuna koy.
- Gerçek veri ile duman testi: `~/Downloads/videofem-yeni/a/` (Balçova **WC** — düzeltme 2026-12-12: önce yanlışlıkla "trafo" yazılmıştı; trafo `b/`; WhatsApp 1024×576
  videolar + fotoğraflar) ve `.../b/` (trafo). Bu klasörlere YAZMA; çıktıyı `recon/_scratch/<paket>/` altına yaz.
- Uydurma sayı yok. Ölçmediğin şey için "ölçülmedi" yaz.
- Bitince `recon/ajan-raporlari/<paket>.md` yaz: ne yaptın, dosyalar, test çıktısı, gerçek veri
  sonucu (sayılarla), bilinen sorunlar.

### A1 · Kare seçimi — `recon/frames.py`
- Girdi: bir veya birden çok video ve/veya görüntü klasörü. `ffmpeg`/OpenCV ile hedef örnekleme
  (varsayılan 2 kare/sn), her pencerede en keskin kare (Laplace varyansı, 640 px gri).
- Ele: bulanık (pencere medyanının altında belirgin, ayarlanabilir eşik), neredeyse aynı (ORB/optik
  akış ile ortalama yer değiştirme < eşik ise; kamera durmuş). Yerinde dönmeyi işaretle (`reason`)
  ama atma.
- Çıktı: `frames/`, `frames.json`, `meta.json` (sözleşmeye uygun). Yeniden boyutlandırma seçeneği
  `--max-side` (varsayılan: orijinal).
- CLI: `python -m recon.frames --input <video|klasör>... --work <work> [--fps 2] [--max-side N]`.

### A2 · Maskeler — `recon/masks.py`
- Her kare için COLMAP maskesi: gökyüzü + hareketli/kararsız sınıflar = 0, kalan = 255.
  Öneri: ultralytics YOLO segmentasyon (`yolov8n-seg` veya `yolo11n-seg`; person, bicycle, car,
  motorcycle, bus, truck, dog, cat ...) + gökyüzü/bitki için SegFormer (ADE20K, `transformers`;
  sky, tree, plant, grass değil — çim sabittir, ağaç yaprağı kararsız) — CPU'da çalışmalı.
  Maskeyi birkaç piksel genişlet (dilate).
- Bina maskesi: ADE20K `building`, `house`, `wall`, `skyscraper` sınıfları = 255 → `building_masks/`.
- Model indirilemezse açık hata ver; sahte maske üretme.
- CLI: `python -m recon.masks --work <work> [--device cpu|cuda]`.

### A3 · Pozlar + yoğun 3B — `recon/sfm.py`, `recon/dense.py`, `colab/videofem_recon.ipynb`
- `sfm.py`: pycolmap ile özellik çıkarma (maske klasörü varsa kullan; tek kamera, OPENCV veya
  SIMPLE_RADIAL), eşleştirme (video sıralı: sequential + loop detection yoksa sequential + overlap
  + seçilmiş exhaustive; ≤ 150 karede exhaustive), incremental mapping; birden çok model çıkarsa en
  büyüğü `sparse/0`. `sfm_report.json` yaz (registered/total, mean_reproj_px, süre).
- `dense.py`: CUDA varsa pycolmap `undistort_images` + `patch_match_stereo` + `stereo_fusion` →
  `dense/fused.ply`; yoksa açık mesajla atla. Mesh: open3d Poisson (yoğun bulut varsa ondan,
  yoksa seyrek bulut) + düşük yoğunluklu üçgenleri kırp → `dense/mesh.ply`.
- `colab/videofem_recon.ipynb`: T4'te repo'yu klonla (dal site-dijital-ikiz), CUDA'lı pycolmap/COLMAP
  kur, bir work klasörünü (zip) yükle veya Drive'dan al, `recon.sfm` + `recon.dense` çalıştır, sonucu
  zip olarak indir. Mevcut `colab/videofem_gpu_worker.ipynb` dosyasını DEĞİŞTİRME.
- CLI: `python -m recon.sfm --work <work>`, `python -m recon.dense --work <work>`.

### A4 · Metrik ölçek + bina kesimi + isabet raporu — `recon/metric.py`, `recon/evaluate.py`
- `metric.py`: ölçek kaynakları (öncelik sırası §2):
  1. `--known "<img>:<x1>,<y1>:<x2>,<y2>=<metre>"` — iki karede/aynı karede işaretlenmiş iki nokta,
     3B'ye üçgenleme (en az iki karede görünmeli) veya seyrek noktalara en yakın ışın kesişimi;
     alternatif: `--known-3d i,j=<metre>` (3D nokta id'leri).
  2. `webxr.json` varsa: kare zaman damgalarıyla eşleştir, kamera merkezleri ↔ WebXR konumları
     Umeyama (benzerlik dönüşümü, RANSAC'lı) — `scale/umeyama_webxr.py` içindeki fonksiyonları
     yeniden kullan.
  3. OSM: `meta.json` GPS'i + `scale/osm_footprint.py` ile ayak izi; zemin düzlemine (RANSAC) dik
     yerçekimi, bina noktalarının (bina maskesine düşen seyrek noktalar) üstten izdüşümü → ayak izine
     2B benzerlik oturtması (ölçek + dönme + öteleme). Ağsız ortamda önbellek/bayrakla test edilebilir olsun.
  - Gravity: zemin düzlemi normali (RANSAC) → z yukarı.
  - Çıktı: `scale.json`, `metric/*.ply` (ölçekli, z yukarı), `metric/building.ply` (OSM izi
    poligonu + tampon ile veya bina maskesi oylamasıyla kesilmiş).
- `evaluate.py`: bağımsız kontrol ölçüleri (`--check "<ad>:<img>:<x1>,<y1>:<x2>,<y2>=<metre>"`
  veya 3B nokta çiftleri) → mutlak (cm) ve göreli (%) hata; OSM köşe sapması (varsa); izdüşüm hatası;
  ölçek belirsizliği. `report.json` + `REPORT.md` (Türkçe). Ölçeği veren ölçü kontrol olarak
  kullanılamaz — kod bunu reddetmeli.
- CLI: `python -m recon.metric --work <work> [--known ...] [--osm] [--webxr]`,
  `python -m recon.evaluate --work <work> --check ...`.

### A5 · Tarayıcıda kare çıkarma + parçalı yükleme — `site/recon/*`, `recon/upload_store.py`
- `site/recon/frame-extractor.js` (ES modülü, bağımlılıksız): `File` → `<video>` ile seek, saniyede
  N kare tam çözünürlükte canvas, küçültülmüş gri kopyada Laplace varyansı, pencere içinde en keskin,
  neredeyse aynı kare eleme, `Blob` JPEG listesi + `meta`. İlerleme geri çağrısı. Bellek: kareleri
  üretildikçe yükleyiciye ver, hepsini RAM'de tutma.
- `site/recon/chunk-upload.js`: iş başlat (`POST /api/recon/jobs` → `{job_id}`), her kare
  `PUT /api/recon/jobs/<id>/frames/<name>`, durum `GET /api/recon/jobs/<id>` → alınan kareler listesi;
  kopmada yalnız eksikleri yeniden gönder; eşzamanlılık 3; yeniden deneme üstel bekleme.
- `site/recon/recon-upload-ui.js` + `.css`: kendi kendine yeten bir bileşen
  (`mountReconUpload(container, {apiBase})`): "Video Yükle" dosya seçici (accept=video/*), seçilen
  videonun boyutu, çıkarılan kare sayısı, tahmini yüklenecek MB, ilerleme çubuğu. `index.html`'e
  BAĞLAMA (entegrasyonu Claude yapacak).
- `recon/upload_store.py`: saf Python iş deposu (`create_job`, `put_frame`, `job_status`,
  `finalize`), ad doğrulama (yol kaçışı yok, yalnız `^[0-9]{6}\.jpg$`), boyut sınırı, `meta.json`
  kabulü; HTTP katmanı yok (app.py'ye Claude bağlayacak). Testler: `tests/test_recon_upload.py`,
  JS için `tests/test_recon_frontend.cjs` (node, DOM'suz saf fonksiyonlar).

### Entegrasyon (Claude, ajanlardan sonra)
- `recon/run.py`: tek komut `python -m recon.run <video...> --work <w> [--known ...] [--check ...]`
  → frames → masks → sfm → (dense) → metric → evaluate.
- `app.py` uç noktaları (`/api/recon/...`), `site/index.html`'de "Video Yükle" akışı.
- `recon/README.md`, gerçek video üzerinde ölçülmüş hata raporu.

## 6. Kabul ölçütleri

- Tek komutla video → `metric/building.ply` + `REPORT.md`.
- Gerçek bir videoda: kayıtlı kare oranı, ortalama izdüşüm hatası (< 1 px hedef), ölçek kaynağı ve
  belirsizliği, en az bir bağımsız kontrol ölçüsüne karşı cm ve % hata.
- Test videosu: Balçova trafo/WC (WhatsApp, 1024×576; kontrol ölçüleri zayıf, AR kaynaklı ±%6).
  Sağlam isabet için Kutay'ın yeni çekimi + şeritmetre/lazer ölçüsü gerekir.

## 7. Çekim talimatı (Kutay için, yeni video)

- 4K (yoksa 1080p) 30 fps; video boyunca odak/pozlama mümkünse kilitli; yavaş yürü.
- Binanın etrafında **yürüyerek** dolaş (yerinde dönme yerine), her cepheyi 2 farklı uzaklıktan geç.
- Bina dışı sabit sahne (zemin, kaldırım) kadrajda kalabilir — zararı yok, faydası var.
- Yerinde iki ölçü: (a) bir cephe kenarı veya kapı genişliği (ölçek için), (b) başka bir kenar
  (bağımsız kontrol için). Lazer metre varsa onunla. Ölçülen noktaları fotoğrafla göster.
- Android Chrome ile sitede çekilirse WebXR yolu da kaydedilir (ek ölçek kaynağı).
