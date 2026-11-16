# Gerçekleştirilen kontroller — 1 Kasım 2026

## Sonuç

Python 3.12 / NumPy 2.3.5 / SciPy 1.17.0 / Node 24.22.1 ortamında:

`OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -v`

**16 test geçti.** JavaScript `node --check web/app.js`, shell başlatıcıları
`bash -n setup.sh run.sh` sözdizimi kontrolleri geçti.

- Ağ hacmi ve iç yüzeylerin dış yüzey olarak çıkmaması.
- Eleman simetrisi ve rijit öteleme/dönmenin sıfır şekil değiştirmesi.
- Eksenel analitik örnek: u=5e−7 m, σ=.1 MPa; deplasman mutlak toleransı 1e−17 m.
- Alt mesnet reaksiyonu ve kuvvet/moment dengesi.
- Kuvvet ikiye katlandığında deplasmanın ikiye; E ikiye katlandığında yarıya değişmesi.
- Öz ağırlık reaksiyonunun toplam kütle×9.81 olması.
- Sıfır yükte sıfır sonuçlar.
- Geçersiz/aşırı girdilerin sayısal/JSON çöküşü yerine reddedilmesi.
- Gerçek HTTP sunucusuna çözüm isteği; geçersiz JSON/girdi/Origin/yol kontrolleri.
- HTML varsayılanlarının min/max/step kısıtlarını karşılaması.
- Gerçek arayüz fonksiyonlarının gerçek HTTP/FEM ile çalışması; JSON/CSV/HTML
  dışa aktarımı; eski sonucun geçersizleşmesi; yeni yükle tekrar hesap.
- Asenkron iki görüntü seçiminde geç gelen eski görüntünün son seçimi bozmaması.
- PNG dışa aktarımında kaynak görüntünün oranının korunması ve öz ağırlık kaydı.

**Arayüz fonksiyon testi DOM/Canvas taklitleri kullanır. Gerçek tarayıcı, render,
video codec, kare arama, dosya seçici ve indirme davranışını doğrulamaz.**

## Çözülen örnek

`examples/demo-inputs.json` ile 3×3×.2 m duvar, E=30 GPa, ν=.2, üst Fx=10 kN,
öz ağırlık kapalı, Nx=8/Ny=12/Nz=2:

- 351 düğüm, 1152 tetra eleman.
- Maksimum yer değiştirme yaklaşık .0126237452 mm.
- Bir ilk koşunun çözüm süresi yaklaşık .24 s; cihaz ve koşuya bağlıdır.
- Hesaplanan bütün alanlar ve o koşunun süresi `examples/demo-result.json` içindedir.
- Bu değer bir fiziksel doğrulama veya bağımsız çözücü karşılaştırması değildir.

## Eğilme duyarlılığı — önemli sayısal sınır

L=1 m, kesit .1×.1 m, E=200 GPa, ν=.3, enine 1000 N için basit
Euler–Bernoulli referans u≈.2 mm. Alt yüzeyi tam sabit 3B tetra modelinde:

| Nx/Ny/Nz | Hesaplanan maksimum u (mm) |
|---|---:|
| 2/8/2 | .05853 |
| 4/16/2 | .12374 |
| 6/24/2 | .15594 |

Bu tablo yakınsamış doğru bir eğilme sonucunu kanıtlamaz: düşük dereceli tetra
elemanların kaba ağda belirgin sertlik etkisini gösterir. Demo modelindeki renkler
tek başına fiziksel hasar/performans olarak yorumlanmamalıdır. Daha yüksek dereceli
eleman/bağımsız çözücü entegrasyonu ve yakınsama çalışması sonraki adımdır.

## Bağımsız kod incelemesi ve düzeltmeler

Ayrı bir inceleyen sayısal kurulum, yüzey yükü integrali, mesnet, UI ve API koduna baktı.
Bulunan ve önce hata üreten testlerle doğrulanıp düzeltilen sorunlar:

1. HTML min/step uyumsuzluğu varsayılan ölçüleri reddediyordu → sürekli fiziksel
   girdiler `step=any`; tam sayı ağ kısıtları korundu.
2. Aşırı küçük E ve dev tamsayılar sonlu olmayan sonuç/hata üretebiliyordu → güvenli
   sayısal dönüştürme, E≥1000 Pa, sonlu alan kontrolü.
3. Eski görüntünün geç onload olayı yeni kareyi ezebiliyordu → seçim sıra numarası.
4. PNG çıktısı 3B görünümü esnetiyordu ve öz ağırlığı yazmıyordu → oranı koruyan
   çizim ve öz ağırlık etiketi.

Ertelenen küçük arayüz sorunu: yeni girdi geldiğinde eski analizin özel uyarı metni,
yeniden hesap bitene kadar uyarı alanında kalabilir. Sayısal sonuç ve dışa aktarım
düğmeleri hemen geçersizleştirilir.

## Gerçekleştirilemeyenler

- Gerçek tarayıcı uçtan uca kontrolü: yerel browser binary yoktu; Playwright Chromium
  indirmesi geçerli ZIP yerine 195 bayt HTML döndürdü, kurulum tamamlanamadı.
- Kullanıcının kendi Ubuntu laptopunda kurulum, bağımlılık indirme ve video kontrolü.
- Windows başlatıcı çalıştırma kontrolü.
- Gerçek bina videosu, fiziksel deplasman ölçümü, otomatik rekonstrüksiyon veya çatlak analizi.

Dolayısıyla **bütün video→sonuç akışının gerçek tarayıcıda doğrulandığı iddia edilmez.**
Sunucu, gerçek FEM hesabı ve kaynak kod paketi mevcuttur; yukarıdaki ayrım teslimin parçasıdır.
