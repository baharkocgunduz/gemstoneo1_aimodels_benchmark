# 03c · YOLOX-s-lite: kartta çalışan YOLO

**Tarih:** 14 Aralık 2026
**Kısaca:** Resmi YOLOv8 ve YOLOX modelleri bu kartta takıldığı için ([03a](03a_silu_takilma_hatasi.md)) TI'ın YOLOX-s-lite modelini ölçtük. Model kartta sorunsuz çalıştı: 1000 görüntüde **37,3 mAP**, **42,6 ms**, **23,5 FPS**.

## 1. Model

- **Ne:** TI'ın edgeai-modelzoo'daki `yolox_s_lite_640x640_20220221` modeli (kimlik od-8220). TI'ın referans doğruluğu 38,3 mAP (COCO val2017, 5000 görüntü).
- **Resmi YOLOX-s'ten farkı:** TI, SiLU yerine ReLU kullanıyor ve modeli bu değişiklikle kendisi yeniden eğitmiş. Bizi takılmaya götüren aktivasyon bu modelde yok.
- **Ek eğitim:** Yok, TI'ın yayınladığı ağırlıklar olduğu gibi kullanıldı.
- **İndirme:** `scripts/export/get_ti_yolox_s_lite.sh`. Bu script hem model dosyasını hem TIDL'in tespit katmanı tanımını (`.prototxt`) indiriyor.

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
