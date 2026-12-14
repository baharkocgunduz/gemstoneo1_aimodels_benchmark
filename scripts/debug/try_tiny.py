#!/usr/bin/env python3
"""Tek/az katmanlı minik ağlarla PC'de TIDL derlemesinin hangi yapıda takıldığını arar."""
import shutil, sys, time
from pathlib import Path
import numpy as np, onnx
from onnx import TensorProto, helper, numpy_helper
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compile.compile_models import calib_images, compile_onnx, tidl_options  # noqa: E402

spec = sys.argv[1]  # örn "c16r" = conv 3->16 s2 + relu ; "c16" = conv yalnız ; "c16s" = conv+sigmoid
rng = np.random.default_rng(0)
nodes, inits, x, cin = [], [], "images", 3
for i, tok in enumerate(spec.split("-")):
    cout = int("".join(ch for ch in tok[1:] if ch.isdigit())); act = tok[-1] if tok[-1].isalpha() else ""
    inits += [numpy_helper.from_array((rng.standard_normal((cout, cin, 3, 3)) * 0.2).astype(np.float32), f"w{i}"),
              numpy_helper.from_array((np.full(cout, 0.5)).astype(np.float32), f"b{i}")]
    nodes.append(helper.make_node("Conv", [x, f"w{i}", f"b{i}"], [f"c{i}"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]))
    x = f"c{i}"
    if act == "r": nodes.append(helper.make_node("Relu", [x], [f"a{i}"])); x = f"a{i}"
    if act == "s": nodes.append(helper.make_node("Sigmoid", [x], [f"a{i}"])); x = f"a{i}"
    if act == "m": nodes += [helper.make_node("Sigmoid", [x], [f"s{i}"]), helper.make_node("Mul", [x, f"s{i}"], [f"a{i}"])]; x = f"a{i}"
    cin = cout
g = helper.make_graph(nodes, spec, [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])],
                      [helper.make_tensor_value_info(x, TensorProto.FLOAT, None)], inits)
m = onnx.shape_inference.infer_shapes(helper.make_model(g, opset_imports=[helper.make_opsetid("", 11)], ir_version=7))
f = Path(f"models/onnx_debug/tiny_{spec}.onnx"); onnx.save(m, str(f))
out = Path("models/artifacts_debug") / f"tiny_{spec}"; shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
t0 = time.time()
compile_onnx({"file": str(f), "preprocess": "yolov8", "input_size": 640}, tidl_options(out, 2, 1),
             list(calib_images(Path("data/splits/calib_100.txt"), Path("datasets/coco/val2017"), 2)))
print(f"[tiny] {spec}: {time.time()-t0:.0f} s OK", flush=True)
