#!/usr/bin/env python3
"""relu_net ve silu_net'i TIDL ile derler (5 görüntü x 1 tur) -> models/artifacts_debug/<ad>."""
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compile.compile_models import calib_images, compile_onnx, tidl_options  # noqa: E402

names = sys.argv[1:] or ["relu_net", "silu_net", "hswish_net"]
for name in names:
    out = Path("models/artifacts_debug") / name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    imgs = list(calib_images(Path("data/splits/calib_100.txt"), Path("datasets/coco/val2017"), 5))
    t0 = time.time()
    compile_onnx({"file": f"models/onnx_debug/{name}.onnx", "preprocess": "yolov8", "input_size": 640},
                 tidl_options(out, 5, 1), imgs)
    ok = any(f.suffix == ".bin" for f in out.iterdir())
    print(f"[act] {name}: {time.time() - t0:.0f} s, bin={ok}", flush=True)
