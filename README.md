# Gemstone O1 · Nesne Tespit Modelleri Benchmark

**YOLOX-s**, **YOLOv8n**, **YOLOv8s** ve **SSD-MobileNetV2** modellerinin T3 Gemstone O1 kartı (TI AM67A) üzerinde karşılaştırması. Modeller INT8'e çevrilip TIDL ile derlendi. Değerlendirme COCO val2017'den seçilen sabit 1000 görüntüyle yapıldı.

> 🚧 Çalışma devam ediyor. Süreç adım adım [`journal/`](journal/) klasöründe anlatılıyor.

> ⚠️ **Bilinen sorun:** Bu kartta (SDK 11.0) SiLU aktivasyonlu modeller (YOLOv8, YOLOX) C7x hızlandırıcıda hatasız takılıyor. Bu yüzden YOLO modellerinde SiLU, yeniden eğitim olmadan HardSwish ile değiştirildi. Bu değişiklik doğruluğu 4–6 mAP puanı düşürüyor, hız karşılaştırması etkilenmiyor. Ayrıntılar: [journal/03a](journal/03a_silu_takilma_hatasi.md)

## Ölçülen metrikler

- Doğruluk: mAP@0.5:0.95, mAP@0.5
- Gecikme (sadece model): ortalama, p50, p95
- FPS
- Tepe bellek kullanımı

## Sonuçlar

_Benchmark tamamlanınca tablo ve grafikler buraya eklenecek._

## Journal

| # | Adım | Durum |
|---|---|---|
| 00 | [Plan](journal/00_plan.md) | ✅ |
| 01 | [Ortam ve veri seti](journal/01_ortam_ve_veri.md) | ✅ |
| 02 | [Export ve TIDL INT8 derleme](journal/02_export_ve_derleme.md) | ✅ |
| 03 | [Kartta benchmark](journal/03_kartta_benchmark.md) | ⏳ SSD ölçüldü, YOLO'lar HardSwish ile yeniden derleniyor |
| 03a | [Kartta takılma hatası: SiLU](journal/03a_silu_takilma_hatasi.md) | ✅ teşhis edildi |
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
