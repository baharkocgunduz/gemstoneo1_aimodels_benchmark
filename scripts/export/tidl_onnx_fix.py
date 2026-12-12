#!/usr/bin/env python3
"""Export edilmiş ONNX modellerini TIDL'in tamamını hızlandırıcıda çalıştırabileceği hale getirir.

Modelin matematiği DEĞİŞMEZ; aynı sonucu veren, TIDL'in desteklediği işlemlere çevrilir:

  1. onnxsim ile sadeleştirme: giriş boyutu sabit (1x3x640x640) olduğu için "Shape" gibi
     boyut hesaplayan düğümler sabit sayılara dönüşür. TIDL "Shape" düğümünü desteklemiyor.
  2. Büyük MaxPool'ları bölme: TIDL, adımı (stride) 1 olan MaxPool'da sadece 3x3 çekirdeği
     destekliyor. YOLOv8'in SPPF bloğu 5x5, YOLOX'un SPP bloğu 5x5/9x9/13x13 kullanıyor.
     Adımı 1 olan kxk MaxPool, art arda (k-1)/2 tane 3x3 MaxPool ile birebir aynıdır
     (5x5 = 2 tane 3x3, 9x9 = 4 tane, 13x13 = 6 tane). TI de bunu öneriyor.
  3. Boyut bilgisini dosyaya yazma (shape inference): TIDL her katmanın boyutunu görmek ister.

Kullanım:
  python3 scripts/export/tidl_onnx_fix.py models/onnx/yolov8n_640.onnx [diğer.onnx ...]
Dosyanın üzerine yazar. Gerekli paketler: onnx, onnxsim (TIDL container'ında kurulu).
"""
import argparse
import sys

import onnx
from onnx import helper


def simplify(model: onnx.ModelProto) -> onnx.ModelProto:
    from onnxsim import simplify as onnxsim_simplify
    simplified, ok = onnxsim_simplify(model)
    if not ok:
        raise RuntimeError("onnxsim sadeleştirilmiş modelin doğruluğunu kontrol edemedi")
    return simplified


def _attr(node, name, default=None):
    for a in node.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return default


def split_maxpools(model: onnx.ModelProto) -> int:
    """Adımı 1, kare, tek sayı çekirdekli (k>3) MaxPool'ları 3x3 zincirine çevirir. Kaç tane çevrildiğini döner."""
    graph = model.graph
    new_nodes, n_split = [], 0
    for node in graph.node:
        k = _attr(node, "kernel_shape")
        if (node.op_type != "MaxPool" or not k or len(k) != 2 or k[0] != k[1] or k[0] <= 3
                or k[0] % 2 == 0 or list(_attr(node, "strides", [1, 1])) != [1, 1]
                or list(_attr(node, "dilations", [1, 1])) != [1, 1]
                or list(_attr(node, "pads", [0, 0, 0, 0])) != [k[0] // 2] * 4
                or len(node.output) != 1):
            new_nodes.append(node)
            continue
        steps = (k[0] - 1) // 2
        src = node.input[0]
        for i in range(steps):
            dst = node.output[0] if i == steps - 1 else f"{node.output[0]}_3x3_{i}"
            new_nodes.append(helper.make_node(
                "MaxPool", [src], [dst], name=f"{node.name}_3x3_{i}",
                kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], ceil_mode=0))
            src = dst
        n_split += 1
    del graph.node[:]
    graph.node.extend(new_nodes)
    return n_split


def fix(path: str) -> None:
    model = onnx.load(path)
    model = simplify(model)
    n = split_maxpools(model)
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    left = sorted({nd.op_type for nd in model.graph.node if nd.op_type in ("Shape", "Gather")})
    print(f"{path}: {n} MaxPool 3x3 zincirine çevrildi, düğüm sayısı {len(model.graph.node)}"
          f"{', kalan: ' + ', '.join(left) if left else ''}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    for path in p.parse_args().models:
        fix(path)


if __name__ == "__main__":
    sys.exit(main())
