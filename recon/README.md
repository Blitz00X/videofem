# recon: telefon videosundan metrik 3B bina

Dağınık bir telefon videosundan (binanın göründüğü ve görünmediği kareler karışık) binanın
metre cinsinden 3B modelini çıkarır ve isabetini bağımsız bir ölçüye karşı raporlar.
Plan ve gerekçeler: [PLAN.md](PLAN.md). Ölçülmüş sonuçlar: [SONUC.md](SONUC.md).

## Kurulum (bir kez)

```bash
cd ~/repos/videofem
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy scipy opencv-python-headless pycolmap open3d trimesh pytest pillow requests matplotlib
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install --python .venv/bin/python ultralytics transformers
```

İlk maske çalıştırmasında YOLO ve SegFormer ağırlıkları indirilir (internet gerekir).

## Tek komut

```bash
.venv/bin/python -m recon.run --work ~/Downloads/videofem-recon/bina \
  --input video1.mp4 --input video2.mp4 --input fotograflar/
```

Aşamalar sırayla, her biri ayrı süreçte çalışır; süreler ve hatalar `run_report.json` ve `logs/` altına yazılır:

| Aşama | Modül | Ne yapar | GPU |
|---|---|---|---|
| frames | `recon.frames` | Saniyede 2 pencere, pencerede en keskin kare; bulanık ve neredeyse aynı kareleri atar | yok |
| masks | `recon.masks` | Gökyüzü ve hareketli/kararsız nesneleri (insan, araç, bitki) maskeler; bina maskesi | yok (CPU, ~0,5 sn/kare) |
| sfm | `recon.sfm` | COLMAP (pycolmap) SIFT + eşleştirme + artımlı haritalama → kamera pozları | yok |
| dense | `recon.dense` | CUDA varsa PatchMatch yoğun bulut; Poisson mesh | yoğun bulut için var |
| metric | `recon.metric` | Ölçek (bilinen kenar / WebXR / OSM), yerçekimi, bina kesimi → `metric/*.ply` | yok |
| evaluate | `recon.evaluate` | Bağımsız kontrol ölçülerine karşı cm / % hata → `REPORT.md` | yok |

`--from` ve `--to` ile aradan başlanır, örneğin yalnız ölçek ve rapor için:

```bash
.venv/bin/python -m recon.run --work W --from metric --known-3d 12,345=4.49 --check-3d 7,89=2.30
```

## Cephe ölçüleri ile ölçek ve kontrol

`recon.facades` bina noktalarını üstten görünüme izdüşürür, cephe çizgilerini bulur ve
uzun kenar, kısa kenar ve yükseklik ölçülerini model biriminde verir. Bir kenar ölçek
için kullanılır, diğeri bağımsız kontrol olur. Aynı ölçü ikisinde birden kullanılamaz.

```bash
.venv/bin/python -m recon.facades --work W --ref uzun=4.49 --check kisa=2.30
```

Çıktılar: `facades.json`, `facades.png` (üstten görünüm ve cephe çizgileri).

## Yoğun bulut: Colab T4

Yerel COLMAP CUDA'sız. Yoğun bulut için [`colab/videofem_recon.ipynb`](../colab/videofem_recon.ipynb)
açılır, çalışma klasörü zip olarak yüklenir; `recon.sfm` ve `recon.dense --run-mvs` T4'te
çalışır, sonuç zip olarak indirilir.

## Site: Video Yükle

Başlıktaki **Video Yükle** düğmesi `?mod=recon` sekmesini açar
(`site/recon/recon-upload-ui.js`). Video telefonda karelere ayrılır, yalnız seçilen
kareler `/api/recon/jobs` uç noktalarına parça parça yüklenir. Bağlantı koparsa yalnız
eksik kareler yeniden gönderilir. Sunucu `VIDEOFEM_RECON_AUTORUN=1` ile başlatılırsa
`finalize` sonrası hat arka planda kendiliğinden çalışır. İş klasörü
`VIDEOFEM_RECON_DIR` ile seçilir (varsayılan: sistem geçici klasörü).

| Uç nokta | İş |
|---|---|
| `POST /api/recon/jobs` | iş aç → `{job_id}` |
| `PUT /api/recon/jobs/<id>/frames/000001.jpg` | ham JPEG kare |
| `GET /api/recon/jobs/<id>` | alınan kareler + varsa hat durumu, SfM, ölçek, rapor |
| `POST /api/recon/jobs/<id>/meta` | video bilgisi |
| `POST /api/recon/jobs/<id>/finalize` | `frames.json` + `meta.json` yaz, (autorun) hattı başlat |

## Çekim talimatı

- 4K (yoksa 1080p), yavaş yürüyerek binanın çevresinde dolaşın. Yerinde dönmek derinlik vermez.
- Zemin ve kaldırım kadrajda kalabilir; kareleri birbirine bağlar.
- Yerinde iki ölçü alın: biri ölçek için (bir cephe kenarı), biri kontrol için (diğer cephe ya da kapı).
- Android Chrome'da sitede çekim yapılırsa WebXR yolu da kaydedilir (ek ölçek kaynağı).

## Testler

```bash
.venv/bin/python -m pytest tests -q
node tests/test_recon_frontend.cjs
```
