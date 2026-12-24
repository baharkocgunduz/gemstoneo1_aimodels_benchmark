**Türkçe** | [English](README.en.md)

# T3 Gemstone O1 · Nesne Tespit Modelleri Benchmark'ı

Nesne tespit modellerinin **T3 Gemstone O1** (TI AM67A) kartının C7x/MMA hızlandırıcısındaki doğruluk ve hız karşılaştırması. Bütün modeller TIDL ile INT8 olarak derlendi, ek eğitim yapılmadı ve hepsi aynı 1000 COCO val2017 görüntüsünde ölçüldü.

**Özet**

- Beş model kartta 1000 görüntünün tamamını sorunsuz işledi: SSD-MobileNetV2 ve TI'ın ReLU'lu YOLOX-lite ailesi (nano, tiny, s, m).
- Gerçek zamanlı işler için en iyi aday **YOLOX-tiny-lite** (29,0 mAP, 60 FPS). Doğruluk öncelikliyse **YOLOX-s-lite** (37,3 mAP, 23,5 FPS).
- Başta hedeflenen resmi YOLOv8n, YOLOv8s ve YOLOX-s için kart sonucu **yok**: YOLOv8n hızlandırıcıda hata vermeden takılıyor. Bilinenler ve açık kalanlar [aşağıda](#yolov8-ve-yolox-s-neden-ölçülemedi).

## Sonuçlar

Kart, INT8, 1000 görüntü, pycocotools ile resmi COCO değerlendirmesi:

| Model | Giriş | mAP@0.5:0.95 | mAP@0.5 | mAP (küçük nesne) | PC float mAP | INT8 kaybı | Gecikme (ms) | FPS | Tepe ek RAM (MB) |
|---|---|---|---|---|---|---|---|---|---|
| YOLOX-nano-lite | 416 | 23,0 | 39,5 | 9,9 | 25,9 | 2,9 | 13,5 | 74 | 126 |
| **YOLOX-tiny-lite** | 416 | **29,0** | 46,4 | 13,6 | 31,1 | 2,1 | **16,6** | **60** | 128 |
| SSD-MobileNetV2 | 300 | 28,3 | 45,1 | 3,8 | 29,0 | 0,7 | 18,8 | 53 | 29 |
| **YOLOX-s-lite** | 640 | **37,3** | 56,6 | 22,4 | 38,7 | 1,4 | **42,6** | **23,5** | 220 |
| YOLOX-m-lite | 640 | 42,9 | 61,9 | 25,4 | 45,4 | 2,5 | 86,6 | 11,6 | 454 |
| YOLOv8n, YOLOv8s, YOLOX-s (resmi) | 640 | ölçülemedi | | | 36,1 / 45,5 / 41,2 | | | | |

**Tabloyu okurken:**

- **Gecikme ve FPS yalnızca modelin çalışma süresidir.** Ön ve son işleme eklenince SSD yaklaşık 33 ms (30 FPS), YOLOX-s-lite yaklaşık 57 ms (17 FPS) sürer. Kamera okuma ve çizim buna da dahil değildir.
- **Tiny ile SSD:** Hız ve ortalama doğruluk yakın, ama tiny küçük nesnelerde çok daha iyi (13,6'ya karşı 3,8).
- **Float doğruluk TI ile uyumlu:** TI, YOLOX-lite ailesi için 24,8 / 30,5 / 38,3 / 44,4 mAP yayımlıyor (5000 görüntü). Bizim 1000 görüntülük float sonuçlarımız bunlardan 0,4–1,1 puan yüksek.
- **RAM:** Model yüklenmeden önceki duruma göre en yüksek ek sistem belleği. Hızlandırıcıya ayrılan bellek Linux'tan görünmediği için dahil değil.
- **SSD'nin ilk INT8 sonucu 1,9 mAP'ti.** 28,3'e asimetrik nicemleme, uint8 giriş ve doğru tespit sınırıyla çıktı: [docs/ssd_dogruluk.md](docs/ssd_dogruluk.md).

Tüm sayılar: [`results/ssd/summary.csv`](results/ssd/summary.csv), [`results/yolox_lite/summary.csv`](results/yolox_lite/summary.csv). SSD'nin ham zaman ölçümleri repoda. YOLOX-lite için yalnızca yuvarlanmış özet var, ham ölçüm dosyaları repoda değil.

## YOLOv8 ve YOLOX-s neden ölçülemedi?

Model PC'de hatasız derleniyor ve taklitte (emülasyon) doğru sonuç veriyor. Kartta ise ilk görüntüde hata vermeden sonsuza kadar bekliyor ve hızlandırıcıyı kilitliyor. Kilit yalnızca yeniden başlatmayla açılıyor.

| | Bulgu |
|---|---|
| **Kanıtlandı** | YOLOv8n temiz açılmış kartta tek başına takılıyor. |
| **Kanıtlandı** | SiLU tek başına takılmaya yetebiliyor: aynı yapı ve ağırlıktaki küçük test ağı ReLU ve HardSwish ile çalışıyor, SiLU ile takılıyor. |
| **Kanıtlandı** | SiLU tek açıklama değil: SiLU'ları HardSwish'e çevrilmiş tam YOLOv8n de takılıyor. |
| **Elendi** | NMS, bozuk model dosyası, kart kurulumu ve sürüm uyuşmazlığı. |
| **Bilinmiyor** | Tam modeldeki diğer tetikleyici ve takılmanın olduğu kesin katman. |
| **Beklenen** | YOLOv8s ve YOLOX-s de aynı SiLU yapısını taşıdığı için aynı şekilde takılmaları beklenir. |

Deneyler, kanıtlar ve önerilen sonraki adımlar: [docs/yolo_takilma.md](docs/yolo_takilma.md).

## Bu karta model koyacaklar için

1. ReLU'lu modelleri seçin. TI'ın "lite" modelleri bu kartta çalışıyor. PC'deki derleme ve taklit, karttaki takılmayı **göstermiyor**; modeli eğitmeye başlamadan önce mimariyi kartta deneyin.
2. PC'deki derleyici sürümü kartın SDK'sıyla eşleşmeli: SDK 11.00 için `edgeai-tidl-tools` `11_00_06_00`.
3. Depthwise katmanlı modellerde (MobileNet) asimetrik nicemleme kullanın: `advanced_options:quantization_scale_type = 4`.
4. TI'ın YOLOX-lite modellerinde tespit eşikleri derleme ayarından değil `.prototxt` dosyasından okunuyor. TI'ın 0,3 eşiği canlı kullanım için uygun, mAP ölçümü için çok yüksek.
5. Kart açıldıktan sonra en az 2 dakika bekleyin. Erken başlatılan bir ölçüm, hızlandırıcıyla iletişim kurulamadığı için takıldı.

## Ölçüm yöntemi

| | |
|---|---|
| Kart | T3 Gemstone O1, Ubuntu 22.04, Edge AI SDK 11.00 ([tam ortam çıktısı](results/board_env.txt)) |
| Veri | COCO val2017'den sabit seed (42) ile 1000 görüntü, 7433 etiket. Kalibrasyon için bunlarla kesişmeyen ayrı 100 görüntülük liste |
| Derleme | INT8, kalibrasyon listesinin ilk 50 görüntüsü × 2 tur. YOLOX-lite'ta TI'ın tarifindeki birkaç çıkış katmanı 16 bit |
| Gecikme | Her görüntüde yalnızca `sess.run()` / `invoke()`, 20 ısınma turundan sonra ortalama. FPS = 1000 / ortalama gecikme |
| Doğruluk | Kart tespitleri COCO JSON olarak yazar, mAP PC'de pycocotools ile hesaplanır |

Model kaynakları: SSD-MobileNetV2 (MLPerf, TFLite) ve YOLOX-lite modelleri TI model zoo'dan, YOLOv8 Ultralytics'ten, YOLOX-s Megvii'den. Kutu çözme ve NMS, SSD ile YOLOX-lite'ta modelin içinde (gecikmeye dahil), resmi YOLO'larda dışarıdadır.

## Tekrar çalıştırma

Kurulum, derleme ve ölçüm komutları: [docs/kurulum_ve_calistirma.md](docs/kurulum_ve_calistirma.md).

```
docs/           kurulum, YOLO takılma raporu, SSD doğruluk raporu
data/splits/    benchmark (1000) ve kalibrasyon (100) görüntü listeleri
scripts/        data · export · compile · board · eval · debug (ortak model tanımları: common)
results/        ölçümler, kart ortamı ve teşhis kayıtları
```

COCO görüntüleri, model ağırlıkları ve derlenmiş modeller repoda yok; scriptlerle yeniden üretilir.

## Lisans

Bu repodaki kod ve belgeler [Apache License 2.0](LICENSE) ile paylaşılıyor. Scriptlerin indirdiği modeller, TI araçları ve COCO verisi kendi lisanslarına tabidir; örneğin Ultralytics YOLOv8 [AGPL-3.0 ya da ticari lisansla](https://www.ultralytics.com/license) sunuluyor.
