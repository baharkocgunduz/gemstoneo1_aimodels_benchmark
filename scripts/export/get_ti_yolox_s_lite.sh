#!/usr/bin/env bash
# TI'ın YOLOX-s-lite modelini (COCO, 640x640) TI model zoo'dan indirir. Ek eğitim yok.
#
# Neden: Resmi YOLOv8/YOLOX modelleri bu kartta (SDK 11.0) C7x'te takılıyor (journal/03a).
# TI'ın "lite" sürümünde SiLU yerine ReLU var ve TI modeli bu değişiklikle kendisi eğitmiş.
# Kartta hazır gelen modeller arasında da var ve çalışıyor.
#   Model kimliği: od-8220, TI referans doğruluğu 38,3 mAP (COCO val2017, 5000 görüntü)
#   Kaynak ayarlar: edgeai-tensorlab/edgeai-modelzoo/models/vision/detection/coco/edgeai-mmdet/
#                   yolox_s_lite_640x640_20220221_model_config.yaml
#
# İki dosya iniyor:
#   .onnx     : model (kutu çözümleme ve NMS dahil)
#   .prototxt : TIDL'e modelin son kısmının bir "tespit katmanı" olduğunu anlatan tarif.
#               TIDL bu kısmı kendi hızlı tespit katmanıyla değiştiriyor (SSD'deki gibi).
#
# Kullanım: bash scripts/export/get_ti_yolox_s_lite.sh [çıktı_klasörü]
set -euo pipefail
OUT="${1:-models/onnx}"
BASE=http://software-dl.ti.com/jacinto7/esd/modelzoo/11_02_00/models/vision/detection/coco/edgeai-mmdet
NAME=yolox_s_lite_640x640_20220221_model
mkdir -p "$OUT"
for ext in onnx prototxt; do
  wget -nc -P "$OUT" "$BASE/$NAME.$ext"
done
ls -lh "$OUT/$NAME".*
sha256sum "$OUT/$NAME".*
