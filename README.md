# VideoFEM · Çalışan MVP

**Video/fotoğraf → kare seçimi → ölçülü dikdörtgen duvar → gerçek 3B FEM → renkli sonuç ve rapor.**

Bu paket çalışan kaynak kod içerir. FENG 497 için yerel demo amacıyla geliştirilmiştir.
Python 3.11+ ve güncel Chrome/Chromium/Firefox önerilir. GPU, API anahtarı veya ücretli
servis gerekmez. Kurulum paketleri için ilk kurulumda internet gerekir; uygulama
sonrasında çevrimdışı çalışabilir. NumPy 2.3.5 / SciPy 1.17.0 / Python 3.12 ile sınandı.

## Ubuntu / Linux: başlatma

ZIP'i açın, klasörde terminal açın:

```bash
bash setup.sh
bash run.sh
```

Tarayıcıda **http://127.0.0.1:8000** adresini açın. Kapatmak için terminalde Ctrl+C.
Python ortamınızda NumPy/SciPy zaten varsa doğrudan `bash run.sh` kullanılabilir.
`venv` eksikse Ubuntu'nun `python3-venv` paketini kurmanız gerekebilir.
Port doluysa `bash run.sh --port 8001` ve http://127.0.0.1:8001 kullanın.

## Windows

Python 3.11 veya üstünü kurun. Paket klasöründe terminal açın:

```bat
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
run.bat
```

Windows başlatıcı sağlanmıştır; bu oturumdaki gerçek çalışma kontrolleri Linux'ta yapılmıştır.

## Yarınki toplantı: 3 dakikalık demo

1. **Örnek duvarı yükle** düğmesine basın. Temsili çizim, gerçek bina fotoğrafı değildir.
2. İsterseniz çizimde dört köşeyi çevre boyunca tıklayın. Ölçüler 3 × 3 × 0.2 m.
3. Örnek beton elastik değerlerini ve üst yüzey Fx=10 kN yükünü gösterin.
4. **Analizi çalıştır** düğmesine basın. Alt yüzey üç yönde sabitlenir.
5. 3B görünümü sürükleyin; yer değiştirme/von Mises alanları arasında geçin.
6. Deformasyon büyütmesinin fiziksel deplasmandan farklı olduğunu açıklayın.
7. Kuvvet dengesi/mesnet tepkisini gösterin. HTML rapor, JSON, CSV veya PNG indirin.
8. Bir yükü değiştirin: eski sonuç kaldırılır. Yeniden hesaplayıp farkı gösterin.

Kendi videonuz varsa video seçin → **12 kare çıkar** → bir kare seçin → dört köşeyi
işaretleyin → **gerçekte ölçülmüş en, boy, kalınlığı** girin → analizi çalıştırın.
Videoyu durdurup **Bu kareyi al** seçeneğiyle istediğiniz anı da kullanabilirsiniz.
MP4 (H.264) veya WebM; en fazla 120 saniye / 500 MB. Kareler tarayıcıda işlenir.
Video orijinali sunucuya gönderilmez ve dışa aktarılan projeye dahil edilmez.

## Gerçekte yapılan hesap

- Üç boyutlu, homojen izotropik, küçük şekil değiştirmeli doğrusal statik elastisite.
- Düzenli katı hacim hücresi başına 6 adet 4 düğümlü doğrusal tetrahedral eleman.
- Mühendislik kayma şekil değiştirmesi ile 6×6 Hooke matrisi; hacim integralli BᵀDB.
- Alt yüzey ux=uy=uz=0. Üst yüzeye toplam kuvvet/alan biçiminde sabit çekme vektörü.
- Üst yüzey üçgenlerine alan/3 dağıtımı; öz ağırlık için tetra düğümlerine hacim/4.
- SciPy seyrek matris çözümü; reaksiyonlar, kuvvet/moment dengesi, serbest DOF artığı.
- Eleman gerilmesi sabit; görsel düğüm von Mises alanı hacim ağırlıklı ortalamadır.
- Arayüz MPa/kN/mm gösterir; hesap ve JSON fiziksel verileri SI (Pa/N/m) kullanır.

**Ölçüleri elle girilen parametrik modeldir.** Dört fotoğraf köşesi görsel kayıt içindir;
perspektiften fiziksel en/boy çıkarılmaz. Kareden otomatik fotogrametri, nokta bulutu,
gizli kolon/donatı çıkarımı veya çatlak analizi uygulanmaz. Bu sınırlama arayüzde görünür.

## Sınırlar

- Tek dolu dikdörtgen duvar; açıklık, kat, kolon-kiriş ve çoklu malzeme yok.
- Alt mesnet sabit ve yük yüzeyi üsttür; diğer sınır koşulları bu sürümde seçilemez.
- Doğrusal tetra elemanlar, özellikle ince duvarın düzlem dışı eğilmesinde sert sonuç
  verebilir. Ağ yakınsaması yapılmadan eğilme sonuçları güvenilir kabul edilmemeli.
- Beton örneği yalnız elastik parametrelerdir. Donatı, çekme çatlağı, basınç ezilmesi,
  deprem, göçme veya yapı güvenliği hesabı değildir. von Mises bir beton hasar kriteri değildir.
- Fiziksel ölçümle doğrulama ve bağımsız çözücü karşılaştırması henüz yapılmadı.
- Ağ sınırı: 2≤Nx≤24, 2≤Ny≤32, 2≤Nz≤8; Nx·Ny·Nz≤1200 (7200 tetra).
- Bu prototipte koşu iptali/iş kuyruğu yok; aynı anda tek analiz çalışır.
- Kaynak görüntü ve sonuçları korumak için JSON indirin; sayfa yenilenince oturum sıfırlanır.
  JSON yeniden içe aktarma bu sürümde yoktur. Ham video ayrıca saklanmalıdır.
- Tarayıcının görüntü/video kod çözme desteği ve hedef laptop performansı ayrıca sınanmalıdır.

## Dosyalar ve doğrulama

- `fem.py`: ağ ve FEM çözümü.
- `app.py`: 127.0.0.1 HTTP/API sunucusu, sınırlı istek boyutu ve tek çözüm kilidi.
- `web/`: bağımlılıksız arayüz ve Canvas 3B görünümü.
- `tests/`: sayısal ve gerçek HTTP testleri.
- `docs/MVP.md`: kapsam ve uygulama kararları.
- `VERIFICATION.md`: bu oturumda gerçekleştirilen kontroller.
- `examples/`: gerçek çalıştırılmış örnek girdisi ve sayısal sonuç dosyası.

```bash
OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s tests -v
```

Node.js varsa arayüz fonksiyonları/gerçek HTTP bağlantısı testi de çalışır; yoksa yalnız
bu isteğe bağlı test atlanır. Node uygulamayı çalıştırmak için gerekli değildir.
Bu oturumda Node dahil 16 test geçti. Gerçek tarayıcı/video etkileşimi henüz doğrulanmadı.

Analitik kontrol: L=1 m, A=.01 m², E=200 GPa, ν=0, Fy=1000 N için
u=FL/(EA)=5e−7 m ve σ=F/A=.1 MPa. ν=0 seçimi, tüm alt yüzeyin enine kısıtlanmasıyla
analitik çözümü uyumlu tutar; ν≠0 için uç bölgesi etkisi beklenir.

## Kaynaklar

- [FEniCSx lineer elastisite denklemleri](https://jsdokken.com/dolfinx-tutorial/chapter2/linearelasticity.html)
- [FEniCSx 3B örnek ve von Mises](https://jsdokken.com/dolfinx-tutorial/chapter2/linearelasticity_code.html)
- [SciPy sparse spsolve](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.spsolve.html)

FEniCS kurulumu veya kodu bu uygulamaya dahil değildir; referans matematiksel çerçevedir.
Python/NumPy/SciPy kendi lisansları altında ayrı kurulur. Projeye dış kaynak model veya
gerçek bina görüntüsü eklenmemiştir.
