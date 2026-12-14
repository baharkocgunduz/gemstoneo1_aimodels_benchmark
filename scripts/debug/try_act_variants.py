#!/usr/bin/env python3
"""relu_net/silu_net varyantlarını (residual Add var/yok) ayrı ayrı derler; PC'de takılanı bulmak için."""
import shutil, sys, time
from pathlib import Path
import onnx
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compile.compile_models import calib_images, compile_onnx, tidl_options  # noqa: E402
from debug.make_act_nets import build  # noqa: E402

act, add = sys.argv[1], sys.argv[2] == "add"
m = build(act)
if not add:  # residual Add'i çıkar, çıkış = son aktivasyon
    g = m.graph
    g.node.remove(g.node[-1]); g.output[0].name = g.node[-1].output[0]
name = f"{act}_{'add' if add else 'chain'}"
f = Path(f"models/onnx_debug/{name}.onnx"); onnx.save(m, str(f))
out = Path("models/artifacts_debug") / name; shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
t0 = time.time()
compile_onnx({"file": str(f), "preprocess": "yolov8", "input_size": 640}, tidl_options(out, 5, 1),
             list(calib_images(Path("data/splits/calib_100.txt"), Path("datasets/coco/val2017"), 5)))
print(f"[var] {name}: {time.time()-t0:.0f} s OK", flush=True)
