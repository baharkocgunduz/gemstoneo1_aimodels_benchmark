# 03c · YOLOX-lite: kartta çalışan YOLO

**Tarih:** 14 Aralık 2026
**Kısaca:** Resmi YOLOv8 ve YOLOX modelleri bu kartta takıldığı için ([03a](03a_silu_takilma_hatasi.md)) TI'ın ReLU'lu YOLOX-lite modellerini ölçtük. Önce YOLOX-s-lite'ı, sonra aynı ailenin nano, tiny ve m boylarını. Dördü de kartta sorunsuz çalıştı. Boylara göre hız ve doğruluk tablosu [bölüm 6](#6-yolox-lite-boyları-hız-ve-doğruluk)'da.

## 1. Model

- **Ne:** TI'ın edgeai-modelzoo'daki `yolox_s_lite_640x640_20220221` modeli (kimlik od-8220). TI'ın referans doğruluğu 38,3 mAP (COCO val2017, 5000 görüntü).
- **Resmi YOLOX-s'ten farkı:** TI, SiLU yerine ReLU kullanıyor ve modeli bu değişiklikle kendisi yeniden eğitmiş. Bizi takılmaya götüren aktivasyon bu modelde yok.
- **Ek eğitim:** Yok, TI'ın yayınladığı ağırlıklar olduğu gibi kullanıldı.
- **İndirme:** `scripts/export/get_ti_yolox_lite.sh s`. Bu script hem model dosyasını hem TIDL'in tespit katmanı tanımını (`.prototxt`) indiriyor.

## 2. Derleme

- Ayarlar TI'ın kendi ayar dosyasından alındı. Kalibrasyon diğer modellerle aynı: 50 görüntü × 2 tur.
- Modelin 326 katmanının hepsi tek parça hâlinde hızlandırıcıda (C7x) çalışıyor. İşlemciye kalan katman yok.
- Kutu çözümleme ve NMS kartta TIDL'in kendi tespit katmanında yapılıyor (SSD'deki gibi). Bu yüzden son işleme sadece 2,6 ms.
- Derleme süresi yaklaşık 21 dakika.

### Karşılaştığımız sorun: tespit eşiği

İlk derlemede verdiğimiz düşük güven eşiği (0,01) etkisiz kaldı. TIDL eşikleri derleme ayarlarından değil, TI'ın `.prototxt` dosyasından okudu. O dosyada güven eşiği 0,3 ve NMS eşiği 0,45 yazıyor. Bu ayarla görüntü başına ortalama 6 tespit kaldı.

COCO mAP düşük güvenli tespitleri de kullandığı için bu eşik sonucu yapay olarak düşürüyor. Aynı 50 görüntüde float model 0,3 eşikle 37,0, eşiksiz 43,7 mAP verdi.

**Düzeltme:** TI'ın dosyasına dokunmadık. Eşikleri değiştirilmiş bir kopya (`..._eval.prototxt`) kullanıyoruz:
- güven eşiği 0,01
- NMS 0,65 (YOLOX'un resmi değeri)
- top_k 500, keep_top_k 300

Kopyayı indirme scripti otomatik üretiyor.

### PC'de ön kontrol (50 görüntü)

Kartı açmadan önce PC'deki taklitte (emülasyon) 8 bitin doğruluğu bozup bozmadığına baktık. INT8 41,5 mAP, float 43,7 mAP verdi. SSD'deki gibi bir çöküş yoktu.

## 3. Sonuçlar (kart, 1000 görüntü, resmi COCO değerlendirmesi)

| Çalıştırma | mAP@0.5:0.95 | mAP@0.5 | küçük | orta | büyük | Gecikme ort. (ms) | p50 / p95 (ms) | FPS |
|---|---|---|---|---|---|---|---|---|
| **Kart, INT8** | **37,3** | **56,6** | 22,4 | 40,9 | 53,7 | **42,6** | 41,7 / 47,3 | **23,5** |
| PC float (referans) | 38,7 | 56,6 | 22,6 | 43,0 | 55,0 | — | — | — |

- **8 bit kaybı:** 1,4 mAP.
- **Ön ve son işleme:** Ön işleme 12,2 ms, son işleme 2,6 ms sürdü. İkisi de gecikmeye dahil değil.
- **Bellek:** Modeli yüklemek sistem RAM'inden 171 MB aldı, çalışma sırasında en fazla 220 MB kullanıldı. Sürecin tepe kullanımı 354 MB. Model 1,5 saniyede yüklendi.

**PC float referansı hakkında not:** ONNX dosyasının içindeki NMS, aynı nesne için birden fazla kopya kutu bırakıyor. Örnek bir görüntüde aynı nesne 6 kez çıktı ve mAP 20,4 göründü. Bu kısım kartta çalışmıyor, orada TIDL'in tespit katmanı devreye giriyor. Bu yüzden referans ölçümünde modeli tespit başlıklarından kestik ve kutuları bizim YOLOX son işlememizle (`scripts/common/postprocess.py`, `yolox`) çözdük. Bu yolla ölçülen 38,7, TI'ın 38,3'üyle uyumlu.

## 4. SSD ile karşılaştırma

| Model | mAP@0.5:0.95 | küçük nesne | Gecikme (ms) | FPS | Yükleme RAM (MB) |
|---|---|---|---|---|---|
| SSD-MobileNetV2 (300) | 28,3 | 3,8 | 18,8 | 53,2 | 25 |
| YOLOX-s-lite (640) | 37,3 | 22,4 | 42,6 | 23,5 | 171 |

YOLOX-s-lite 9 puan daha doğru ve küçük nesnelerde çok daha iyi. Karşılığında yaklaşık 2,3 kat yavaş. Bunun bir kısmı giriş boyutundan geliyor: SSD 300×300 görüntüyle çalışıyor, YOLOX-s-lite 640×640 ile.

## 5. Eğitim yapacaklar için

Bu kartta (SDK 11.0) sorunsuz çalışan yol TI'ın ReLU'lu "lite" modelleri. TI'ın eğitim depoları (edgeai-tensorlab: edgeai-mmdet, edgeai-yolox) bu modelleri kendi verinle eğitmeye hazır. Derleme tarifi bu sayfadaki ayarlar.

YOLOv8'in lite sürümünü TI lisans nedeniyle hazır olarak paylaşmıyor. Kullanıcıların TI'ın yamasıyla kendisinin eğitmesini öneriyor ([TI forumu](https://e2e.ti.com/support/processors-group/processors/f/processors-forum/1443278/sk-am62a-lp-how-to-run-yolov8-v11-in-this-board)).

## 6. YOLOX-lite boyları: hız ve doğruluk

Aynı yolla (TI ayarları, 50 görüntü × 2 tur kalibrasyon, `_eval.prototxt` eşikleri) nano, tiny ve m boyları da ölçüldü. Dört model de kartta takılmadan bitti; üç yeni modelin toplam kart süresi 4 dakika. Model başına derleme 15–55 dakika.

Kart INT8, C7x, 1000 görüntü, resmi COCO değerlendirmesi. Gecikme sadece model; ön işleme 8–12 ms, son işleme 2–3 ms ayrıca.

| Model | Giriş | mAP@0.5:0.95 | PC float | mAP@0.5 | küçük nesne | Gecikme (ms) | FPS | Tepe RAM (MB) | TI referansı |
|---|---|---|---|---|---|---|---|---|---|
| yolox_nano_lite | 416 | 23,0 | 25,9 | 39,5 | 9,9 | 13,5 | 74 | 126 | 24,8 |
| yolox_tiny_lite | 416 | 29,0 | 31,1 | 46,4 | 13,6 | 16,6 | 60 | 128 | 30,5 |
| yolox_s_lite | 640 | 37,3 | 38,7 | 56,6 | 22,4 | 42,6 | 23,5 | 220 | 38,3 |
| yolox_m_lite | 640 | 42,9 | 45,4 | 61,9 | 25,4 | 86,6 | 11,6 | 454 | 44,4 |
| SSD-MobileNetV2 (karşılaştırma) | 300 | 28,3 | 29,0 | 45,1 | 3,8 | 18,8 | 53,2 | 29 | — |

- **8 bit kaybı:** 1,4 ile 2,9 puan arası. Float sonuçlarımız TI'ın yayınladığı değerlerle uyumlu.
- **Tiny ve SSD:** tiny, SSD ile hemen hemen aynı hızda (16,6 ms'ye karşı 18,8 ms). Ortalama doğrulukta biraz önde (29,0'a karşı 28,3), küçük nesnelerde çok daha iyi (13,6'ya karşı 3,8).
- **s:** 20 FPS üstünün yettiği yerlerde en dengeli seçim.
- **m:** s'ye göre 5,6 puan daha doğru ama 2 kat yavaş (11,6 FPS).

**Eğitim için:** Gerçek zamanlı (30 FPS ve üstü) gerekiyorsa tiny, doğruluk öncelikliyse s iyi bir başlangıç. Kendi verinde 416 çözünürlük yetiyorsa, fiyat/performansta en iyisi tiny.

Not: "Tepe RAM", model yüklendikten sonra sistemde görülen en yüksek ek kullanım. Ham zamanlama dosyaları ve kart logları şimdilik PC'de (`results/board_yolox_lite_sizes/`).
