#!/usr/bin/env bash
# YOLOX-s resmi (Megvii) COCO ağırlıklarını ONNX'e çevirir (PC'de çalıştırılır).
# Ek eğitim yok. Resmi export scripti kullanılıyor; kutu çözümleme (decode) ve NMS
# modelin dışında, CPU'da yapılacak (benchmark'ta "sadece model" süresi için).
#
# Kullanım: bash scripts/export/export_yolox_s.sh [çıktı_klasörü]
set -euo pipefail

OUT="$(realpath -m "${1:-models/onnx}")"
WORK="${WORK:-third_party}"
mkdir -p "$OUT" "$WORK"

if [ ! -d "$WORK/YOLOX" ]; then
  git clone --depth 1 https://github.com/Megvii-BaseDetection/YOLOX.git "$WORK/YOLOX"
fi
cd "$WORK/YOLOX"
pip install -q -r requirements.txt && pip install -q -v -e . --no-build-isolation

[ -f yolox_s.pth ] || wget -q https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth

# Giriş boyutu 640x640, opset 11
python3 tools/export_onnx.py -n yolox-s -c yolox_s.pth \
  --output-name "$OUT/yolox_s_640.onnx" --opset 11

echo "YOLOX-s -> $OUT/yolox_s_640.onnx"
