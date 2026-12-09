# 00 · Proje planı

**Tarih:** 2026-12-09

## Amaç

Dört nesne tespit modelini **T3 Gemstone O1** kartı üzerinde aynı koşullarda karşılaştırmak:

| Model | Kaynak |
|---|---|
| YOLOX-s | Megvii resmi ağırlıkları |
| YOLOv8n | Ultralytics hazır ağırlıkları |
| YOLOv8s | Ultralytics hazır ağırlıkları |
| SSD-MobileNetV2 | Hazır COCO ağırlıkları |

Modeller ek eğitim (fine-tuning) yapılmadan, olduğu gibi alınacak. **INT8**'e çevrilip (sayılar 8 bitlik tam sayılarla temsil edilir, model küçülür ve hızlanır) TI'ın **TIDL** derleyicisiyle kartın yapay zeka hızlandırıcısı için derlenecek.

### Kart hakkında kısa bilgi

Gemstone O1 kartında TI'ın **AM67A** işlemcisi var. Bu çipte 4 adet ARM Cortex-A53 çekirdek ve toplam 4 TOPS gücünde iki yapay zeka hızlandırıcısı bulunuyor. Kartın belleği 4 GB, depolaması 32 GB eMMC.

## Ölçülecekler

| Metrik | Nasıl |
|---|---|
| Doğruluk | COCO mAP@0.5:0.95 ve mAP@0.5 (pycocotools) |
| Gecikme | Sadece modelin çalışma süresi (ön ve son işleme hariç). Isınma turlarından sonra ortalama, p50 ve p95 değerleri alınacak |
| FPS | 1000 / ortalama gecikme (ms) |
| Bellek | Çalışma sırasındaki tepe RAM/DDR kullanımı |

## Veri seti

- **Benchmark:** COCO val2017'den sabit seed (42) ile seçilmiş **1000 görüntü**. Her modele aynı görüntüler, aynı sırayla verilecek.
- **Kalibrasyon:** Benchmark'ta yer almayan **100 görüntü**. Bu görüntüler INT8'e çevirme sırasında modelin sayı aralıklarını öğrenmesi için kullanılıyor. Benchmark görüntüleriyle çakışırlarsa sonuçlar yapay olarak iyi çıkar, o yüzden ayrı tutuyoruz.

## Adımlar

1. **Repo, ortam ve veri seti** → `journal/01_ortam_ve_veri.md`
2. **Modelleri ONNX'e çevirme ve TIDL INT8 derleme** → `journal/02_...`
   - Öneri: Aynı 1000 görüntüde PC'de FP32 (sıkıştırılmamış) mAP de ölçülecek. Böylece INT8'e geçişin doğruluktan ne kadar götürdüğü görülebilecek.
3. **Kartta benchmark** → `journal/03_...`
4. **README'de tablo ve grafiklerle karşılaştırma** → `journal/04_...`

Her adımda yapılanlar, çalıştırılan komutlar, alınan hatalar ve çözümleri journal'a yazılacak.
