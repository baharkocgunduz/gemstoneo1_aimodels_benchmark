#!/usr/bin/env bash
# SSD-MobileNetV2 (COCO, 300x300, float) TFLite modelini TI model zoo'dan indirir.
# Bu dosya edgeai-tidl-tools 11_00_06_00'daki "od-tfl-ssd_mobilenet_v2_300_float"
# örneğinin kullandığı modelin aynısı (MLPerf sürümü, ek eğitim yok).
# Kullanım: bash scripts/export/get_ssd_mobilenetv2.sh [çıktı_klasörü]
set -euo pipefail
OUT="${1:-models/tflite}"
mkdir -p "$OUT"
wget -nc -P "$OUT" http://software-dl.ti.com/jacinto7/esd/modelzoo/latest/models/vision/detection/coco/mlperf/ssd_mobilenet_v2_300_float.tflite
ls -lh "$OUT/ssd_mobilenet_v2_300_float.tflite"
