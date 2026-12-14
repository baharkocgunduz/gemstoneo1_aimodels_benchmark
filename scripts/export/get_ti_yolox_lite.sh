#!/usr/bin/env bash
# TI'ın YOLOX-lite modellerini (COCO) TI model zoo'dan indirir. Ek eğitim yok.
#   nano 416 (od-8200), tiny 416 (od-8210), s 640 (od-8220), m 640 (od-8230)
#
# Neden: Resmi YOLOv8/YOLOX modelleri bu kartta (SDK 11.0) C7x'te takılıyor (journal/03a).
# TI'ın "lite" sürümünde SiLU yerine ReLU var ve TI modeli bu değişiklikle kendisi eğitmiş.
# Kartta hazır gelen modeller arasında da var ve çalışıyor.
#   Kaynak ayarlar: edgeai-tensorlab/edgeai-benchmark/configs/detection.py
#
# İki dosya iniyor:
#   .onnx     : model (kutu çözümleme ve NMS dahil)
#   .prototxt : TIDL'e modelin son kısmının bir "tespit katmanı" olduğunu anlatan tarif.
#               TIDL bu kısmı kendi hızlı tespit katmanıyla değiştiriyor (SSD'deki gibi).
#
# Kullanım: bash scripts/export/get_ti_yolox_lite.sh [çıktı_klasörü] [model ...]
#   model: nano tiny s m (varsayılan: hepsi)
set -euo pipefail
OUT="${1:-models/onnx}"; shift || true
SIZES=("${@:-nano tiny s m}"); SIZES=(${SIZES[@]})
BASE=http://software-dl.ti.com/jacinto7/esd/modelzoo/11_02_00/models/vision/detection/coco/edgeai-mmdet
declare -A STEM=(
  [nano]=yolox_nano_lite_416x416_20220214 [tiny]=yolox_tiny_lite_416x416_20220217
  [s]=yolox_s_lite_640x640_20220221       [m]=yolox_m_lite_640x640_20220228
)
mkdir -p "$OUT"
for sz in "${SIZES[@]}"; do
NAME="${STEM[$sz]:?bilinmeyen boy: $sz (nano tiny s m)}_model"
for ext in onnx prototxt; do
  wget -nc -P "$OUT" "$BASE/$NAME.$ext"
done
# Değerlendirme kopyası: TIDL, tespit eşiklerini derleme ayarlarından değil bu dosyadan okuyor
# (2026-12-14'te görüldü: object_detection:* ayarları etkisiz kaldı, TI'ın 0,3 eşiği kullanıldı,
# görüntü başına ~6 tespit). COCO mAP düşük eşik ister. TI'ın dosyasına dokunmadan eşikleri
# değiştirilmiş bir kopya yazıyoruz: güven 0,01, NMS 0,65 (YOLOX resmi), top_k 500, keep_top_k 300.
python3 - "$OUT/$NAME.prototxt" "$OUT/${NAME}_eval.prototxt" <<'PY'
import re, sys
s = open(sys.argv[1]).read()
for key, val in [("confidence_threshold", "0.01"), ("nms_threshold", "0.65"),
                 ("keep_top_k", "300"), (r"(?<!keep_)top_k", "500")]:
    s, n = re.subn(rf"({key}\s*:\s*)[0-9.eE+-]+", rf"\g<1>{val}", s)
    assert n >= 1, f"{key} prototxt içinde bulunamadı"
open(sys.argv[2], "w").write(s)
PY
ls -lh "$OUT/$NAME"*
sha256sum "$OUT/$NAME"*
done
