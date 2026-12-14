# Gemstone O1 · Nesne Tespit Modelleri Benchmark

**YOLOX-s**, **YOLOv8n**, **YOLOv8s** ve **SSD-MobileNetV2** modellerinin T3 Gemstone O1 kartı (TI AM67A) üzerinde karşılaştırması. Modeller INT8'e çevrilip TIDL ile derlendi. Değerlendirme COCO val2017'den seçilen sabit 1000 görüntüyle yapıldı.

> 🚧 Çalışma devam ediyor. Süreç adım adım [`journal/`](journal/) klasöründe anlatılıyor.

> ⚠️ **Bilinen sorun:** Bu kartta (SDK 11.0) YOLOv8 ve YOLOX modelleri C7x hızlandırıcıda hatasız takılıyor. SiLU aktivasyonunun tek başına takılmaya yol açtığı kanıtlandı, ama SiLU'yu HardSwish ile değiştirmek tam modelde yetmedi. Ayrıntılar: [journal/03a](journal/03a_silu_takilma_hatasi.md)

## Ölçülen metrikler

- Doğruluk: mAP@0.5:0.95, mAP@0.5
- Gecikme (sadece model): ortalama, p50, p95
- FPS
- Tepe bellek kullanımı

## Sonuçlar

### SSD-MobileNetV2 (tamamlandı)

Kart: T3 Gemstone O1, INT8, TIDL (C7x). 1000 görüntü, resmi COCO değerlendirmesi.

| Çalıştırma | mAP@0.5:0.95 | mAP@0.5 | Gecikme ort. (ms) | p50 / p95 (ms) | FPS | Model yükleme RAM (MB) |
|---|---|---|---|---|---|---|
| **Kart, INT8** | **28,3** | **45,1** | **18,8** | 18,2 / 25,5 | **53,2** | 25 |
| PC işlemci, float (referans) | 29,0 | 45,7 | 79,7 | 79,4 / 87,2 | 12,6 | 43 |

Gecikme sadece modelin çalışma süresi (ön ve son işleme hariç). Doğruluğun 1,9'dan 28,3'e nasıl çıktığı: [journal/03b](journal/03b_ssd_dogruluk.md). Ham veriler: [`results/ssd_eval/`](results/ssd_eval/).

### YOLOv8n, YOLOv8s, YOLOX-s

_Kartta takılma sorunu çözülünce eklenecek (bkz. [journal/03a](journal/03a_silu_takilma_hatasi.md))._

## Journal

| # | Adım | Durum |
|---|---|---|
| 00 | [Plan](journal/00_plan.md) | ✅ |
| 01 | [Ortam ve veri seti](journal/01_ortam_ve_veri.md) | ✅ |
| 02 | [Export ve TIDL INT8 derleme](journal/02_export_ve_derleme.md) | ✅ |
| 03 | [Kartta benchmark](journal/03_kartta_benchmark.md) | ⏳ SSD bitti, YOLO'lar kartta takılıyor |
| 03a | [Kartta takılma hatası: SiLU](journal/03a_silu_takilma_hatasi.md) | ⏳ kısmen teşhis edildi |
| 03b | [SSD doğruluğunu düzeltmek](journal/03b_ssd_dogruluk.md) | ✅ |
| 04 | Sonuçlar ve karşılaştırma | ⏳ |
| Ek | [TI kurulumundan farklar (ham notlar)](journal/ek_tidl_kurulum_farklari.md) | — |

## Repo yapısı

```
journal/      süreç notları
scripts/      veri, derleme ve benchmark kodları
configs/      model ve derleme ayarları
data/splits/  benchmark (1000) ve kalibrasyon (100) görüntü listeleri
results/      ham sonuçlar ve grafikler
```
