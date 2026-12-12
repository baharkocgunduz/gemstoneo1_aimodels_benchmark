#!/usr/bin/env bash
# YOLOX-s resmi (Megvii) COCO ağırlıklarını ONNX'e çevirir (PC'de, geçici bir container'da).
# Ek eğitim yok. Kutu çözümleme (decode) ve NMS modelin dışında, CPU'da yapılacak.
#
# Kullanım: WORK=third_party bash scripts/export/export_yolox_s.sh [çıktı_klasörü]
#
# Yeni sürümlerle uyum için yapılan düzeltmeler (2026-12-11, journal/02):
#  1) `pip install -e .` yerine PYTHONPATH kullanılıyor. Yeni setuptools kurulumu izole bir
#     ortamda yapıyor, orada torch görünmediği için "torch is required" hatası çıkıyordu.
#  2) torch 2.14'te kaldırılan torch.onnx._export, YOLOX koduna dokunmadan
#     torch.onnx.export(..., dynamo=False) ile değiştiriliyor (klasik exporter).
#  3) onnxsim adımı için onnxruntime kuruluyor. YOLOX scripti hatayı yutabildiği için
#     ONNX dosyasının gerçekten oluştuğu ayrıca kontrol ediliyor.
set -euo pipefail

OUT="$(realpath -m "${1:-models/onnx}")"
WORK="$(realpath -m "${WORK:-third_party}")"
mkdir -p "$OUT" "$WORK"

if [ ! -d "$WORK/YOLOX" ]; then
  git clone --depth 1 https://github.com/Megvii-BaseDetection/YOLOX.git "$WORK/YOLOX"
fi
cd "$WORK/YOLOX"
pip install -q -r requirements.txt onnxruntime

[ -f yolox_s.pth ] || wget -q https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth

ONNX_OUT="$OUT/yolox_s_640.onnx"
rm -f "$ONNX_OUT"

# Giriş boyutu 640x640, opset 11
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python3 - "$ONNX_OUT" <<'PY'
import runpy, sys
import torch
import torch.onnx

if not hasattr(torch.onnx, "_export"):
    def _export(*args, **kwargs):
        kwargs.setdefault("dynamo", False)
        return torch.onnx.export(*args, **kwargs)
    torch.onnx._export = _export

out = sys.argv[1]
sys.argv = ["tools/export_onnx.py", "-n", "yolox-s", "-c", "yolox_s.pth",
            "--output-name", out, "--opset", "11"]
runpy.run_path("tools/export_onnx.py", run_name="__main__")
PY

[ -s "$ONNX_OUT" ] || { echo "HATA: $ONNX_OUT oluşmadı" >&2; exit 1; }
echo "YOLOX-s -> $ONNX_OUT"
