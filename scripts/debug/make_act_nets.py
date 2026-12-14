#!/usr/bin/env python3
"""SiLU ile ReLU'yu ayırt etmek için iki küçük ONNX ağı üretir (aynı yapı, sadece aktivasyon farklı).

Yapı: Conv3x3 s2 3->16, Conv3x3 s2 16->32, Conv3x3 s2 32->64, Conv3x3 64->64, Conv3x3 64->64,
her Conv'dan sonra aktivasyon, residual Add (3. blok + 5. blok, C2f benzeri), sonda aktivasyonsuz Conv.
silu_net: aktivasyon = Sigmoid + Mul (YOLOv8/YOLOX'taki SiLU'nun ONNX hali)
relu_net: aktivasyon = Relu (TI'ın "lite" modellerindeki gibi)
hswish_net: aktivasyon = HardSwish (SiLU yerine önerilen, opset 14)
Ağırlıklar rastgele ama sabit seed'li; iki ağda birebir aynı.
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

BIAS_SHIFT = 0.5  # pozitif bias: ReLU sonrası tüm kanalları sıfır kalmasın (rastgele ağırlıkta TIDL kalibrasyonu takılıyordu)
CHANNELS = [(3, 16, 2), (16, 32, 2), (32, 64, 2), (64, 64, 1), (64, 64, 1)]


def build(act: str, seed: int = 0) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    nodes, inits, x = [], [], "images"
    feats = []
    for i, (cin, cout, s) in enumerate(CHANNELS):
        w = (rng.standard_normal((cout, cin, 3, 3)) * np.sqrt(2.0 / (cin * 9))).astype(np.float32)
        b = (rng.standard_normal(cout) * 0.1 + BIAS_SHIFT).astype(np.float32)
        inits += [numpy_helper.from_array(w, f"w{i}"), numpy_helper.from_array(b, f"b{i}")]
        c = f"conv{i}"
        nodes.append(helper.make_node("Conv", [x, f"w{i}", f"b{i}"], [c], kernel_shape=[3, 3],
                                      strides=[s, s], pads=[1, 1, 1, 1]))
        if act == "silu":
            nodes.append(helper.make_node("Sigmoid", [c], [f"sig{i}"]))
            nodes.append(helper.make_node("Mul", [c, f"sig{i}"], [f"act{i}"]))
        elif act == "hswish":
            nodes.append(helper.make_node("HardSwish", [c], [f"act{i}"]))
        else:
            nodes.append(helper.make_node("Relu", [c], [f"act{i}"]))
        x = f"act{i}"
        feats.append(x)
    nodes.append(helper.make_node("Add", [feats[2], feats[4]], ["res"]))
    # Çıkışta aktivasyonsuz bir Conv: PC'deki TIDL derlemesi, ağın son katmanı aktivasyonlu Conv
    # (Conv+Relu ya da Conv+Sigmoid birleşimi) olunca takılıyor (2026-12-13 denemeleri, scripts/debug/try_tiny.py)
    wo = (rng.standard_normal((64, 64, 3, 3)) * np.sqrt(2.0 / (64 * 9))).astype(np.float32)
    inits += [numpy_helper.from_array(wo, "wout"), numpy_helper.from_array(np.zeros(64, np.float32), "bout")]
    nodes.append(helper.make_node("Conv", ["res", "wout", "bout"], ["output"], kernel_shape=[3, 3],
                                  strides=[1, 1], pads=[1, 1, 1, 1]))
    g = helper.make_graph(nodes, f"{act}_net",
                          [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])],
                          [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 64, 80, 80])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14 if act == "hswish" else 11)])
    m.ir_version = 7
    onnx.checker.check_model(m)
    return onnx.shape_inference.infer_shapes(m)


if __name__ == "__main__":
    out = Path("models/onnx_debug")
    out.mkdir(parents=True, exist_ok=True)
    for act in ("relu", "silu", "hswish"):
        onnx.save(build(act), str(out / f"{act}_net.onnx"))
        print("yazıldı", out / f"{act}_net.onnx")
