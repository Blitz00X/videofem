# VideoFEM sitesi · dijital ikiz sınıfları

`videofem.launchbench.studio` kök adresinde yayınlanan statik site.

- `index.html` — bina seçici + 7 dijital ikiz sınıfı. Veri olmayan sınıflar kapalı görünür.
- `data/index.json` — bina listesi; her bina için hangi sınıfların mevcut olduğu ve ölçüler.
- `data/<bina>/model.ply` — metrik nokta bulutu (int16 mm, uchar renk, Z yukarı, orijin = bina köşesi).
- `vendor/` — three.js r160, OrbitControls, PLYLoader (sunucuya bağımlılık yok).

## Sınıflar

1. Görsel temsil · 2. Yaklaşık temsil · 3. Geometrik ikiz · 4. Anlamsal ikiz ·
5. Analitik ikiz · 6. İzleme ikizi · 7. Canlı ikiz

Yeni bina eklemek: `data/<id>/model.ply` koy, `data/index.json` içine girdi ekle. Kod değişmez.

## Yayın (quilt-vps)

```bash
cd ~/apps/videofem/repo && git pull --ff-only
rsync -a --delete site/ ~/apps/videofem/twin/site/
```

Caddy kök adresi `videofem-twin` konteynerindeki `/site` klasörüne yönlenir; `/twin/*` eski sayfalar olduğu gibi kalır.
