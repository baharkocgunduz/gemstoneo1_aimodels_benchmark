# 02 · Modelleri ONNX'e çevirme ve TIDL INT8 derleme

**Tarih:** 2026-12-09
**Durum:** devam ediyor (export scriptleri hazır, derleme aracı kurulacak)

Bu adımda hazır modelleri kartın anlayacağı biçime getiriyoruz. Süreç iki aşamalı:

1. **Export:** Her modelin kendi formatındaki dosyası (PyTorch `.pt` / `.pth`) ortak bir formata, **ONNX**'e çevriliyor. ONNX'i, farklı yapay zeka kütüphanelerinin ortak dili gibi düşünebilirsiniz.
2. **Derleme:** TI'ın TIDL aracı ONNX modelini alıyor, 100 kalibrasyon görüntüsünü modelden geçirip her katmandaki sayıların hangi aralıkta değiştiğini öğreniyor. Sonra modeli 8 bitlik tam sayılara (INT8) çevirip kartın hızlandırıcısına özel bir dosya hazırlıyor.

---

## 2.1 Hangi model nereden geliyor?

| Model | Kaynak | Giriş boyutu | Format |
|---|---|---|---|
| YOLOv8n | Ultralytics resmi ağırlık `yolov8n.pt` | 640×640 | ONNX |
| YOLOv8s | Ultralytics resmi ağırlık `yolov8s.pt` | 640×640 | ONNX |
| YOLOX-s | Megvii resmi ağırlık `yolox_s.pth` (release 0.1.1rc0) | 640×640 | ONNX |
| SSD-MobileNetV2 | TensorFlow Object Detection API'nin COCO modeli (TI model zoo'daki `ssd_mobilenet_v2_300_float.tflite`, MLPerf sürümü) | 300×300 | TFLite |

Hiçbir modele ek eğitim yapılmıyor.

**SSD-MobileNetV2 neden TFLite?** Bu modelin orijinali TensorFlow ile eğitilmiş. Resmi ağırlıklarla ve ek eğitim yapmadan kullanılabilen, TIDL'in de hazır desteklediği sürümü TFLite formatında. ONNX'e zorla çevirmek ek hata riski getiriyor. Kartta TFLite çalıştırıcısı (`tflite_runtime 2.12` + TIDL delegate) zaten kurulu. İki format da aynı TIDL derleyicisini ve aynı hızlandırıcıyı kullandığı için "sadece model" gecikme ölçümü karşılaştırılabilir kalıyor.

## 2.2 Export kararları

- **NMS ve kutu çözümleme modelin dışında.** NMS, aynı nesne için üretilen üst üste binen kutulardan en iyisini seçme işi. YOLO modellerinde bu adım modelin dışında bırakılıyor, CPU'da ayrıca yapılacak. Böylece her modelde "sadece model" süresi aynı tanımla ölçülüyor. SSD'nin TFLite sürümünde son işlem katmanı modelin içinde geliyor. Bu fark sonuçlarda not edilecek.
- **opset 11.** ONNX'in sürüm numarası. TIDL'in sorunsuz desteklediği sürümlerden biri.
- **Sabit giriş boyutu.** TIDL değişken boyutlu girişle çalışmıyor.

Scriptler:
- `scripts/export/export_yolov8.py`: YOLOv8n ve YOLOv8s
- `scripts/export/export_yolox_s.sh`: YOLOX-s

## 2.3 Derleme aracı kurulumu (PC)

Kart SDK 11.00 kullandığı için `edgeai-tidl-tools` aracının **`11_00_06_00`** tag'i kurulacak (ayrıntı: journal/01, bölüm 1.3).

_Kurulum adımları, bilgisayarın işletim sistemi netleşince eklenecek._

## Karşılaşılan sorunlar

| Sorun | Neden | Çözüm |
|---|---|---|
| | | |
