"""SSD: tek görüntüde TIDL katman izlerini (debug_level=4) çıkarır.

TI docs/tidl_osr_debug.md yöntemi: aynı görüntüyü 32-bit (TIDL float) ve 8-bit artifacts ile
çalıştırıp her katmanın _float.bin izini karşılaştırmak. İzler /tmp'ye yazılır, buradan out'a taşınır.
Kullanım (container içinde): python3 scripts/debug/trace_ssd_layers.py <artifacts_dir> <out_dir> [görüntü]
"""
import glob
import os
import shutil
import sys
from pathlib import Path

import cv2
import tflite_runtime.interpreter as tflite

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.models import MODELS  # noqa: E402
from common.preprocess import PREPROCESS  # noqa: E402

art, out = sys.argv[1], Path(sys.argv[2])
img = sys.argv[3] if len(sys.argv) > 3 else "datasets/coco/val2017/000000000139.jpg"
cfg = MODELS["ssd_mobilenetv2"]
for f in glob.glob("/tmp/tidl_trace*"):
    os.remove(f)
d = tflite.load_delegate("libtidl_tfl_delegate.so", {"artifacts_folder": art, "debug_level": 4})
it = tflite.Interpreter(model_path=cfg["file"], experimental_delegates=[d])
it.allocate_tensors()
x, _ = PREPROCESS[cfg["preprocess"]](cv2.imread(img), cfg["input_size"])
it.set_tensor(it.get_input_details()[0]["index"], x)
it.invoke()
out.mkdir(parents=True, exist_ok=True)
files = glob.glob("/tmp/tidl_trace*")
for f in files:
    shutil.move(f, out / Path(f).name)
print(f"{len(files)} iz -> {out}")
