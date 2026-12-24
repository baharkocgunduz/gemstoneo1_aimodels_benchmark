#!/usr/bin/env python3
"""ONNX modelindeki SiLU'ları (Sigmoid(x) -> Mul(x, Sigmoid(x))) tek bir HardSwish(x) düğümüne çevirir.

Neden: Gemstone O1'de (TIDL 11.0) SiLU'lu küçük test ağı takıldı, ReLU ve HardSwish'li eşleri çalıştı.
DİKKAT: Bu dönüşüm tam YOLOv8n'deki takılmayı çözmedi (docs/yolo_takilma.md). HardSwish, TIDL'in tek katman olarak desteklediği
(TIDL_HardSwishLayer) ve SiLU'ya en yakın aktivasyon: x * clip(x + 3, 0, 6) / 6.
Ağırlıklar değişmez; aktivasyon değiştiği için doğruluk (mAP) biraz düşer, bu yüzden ayrı ölçülür.

HardSwish ONNX'te opset 14 ile geldi; model önce opset 14'e yükseltilir.

Kullanım:
  python3 scripts/export/silu_to_hardswish.py models/onnx/yolov8n_640.onnx models/onnx/yolov8n_640_hswish.onnx
"""
import sys

import onnx
from onnx import helper, version_converter

HARDSWISH_OPSET = 14


def silu_to_hardswish(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    if model.opset_import[0].version < HARDSWISH_OPSET:
        model = version_converter.convert_version(model, HARDSWISH_OPSET)
    g = model.graph
    consumers = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    graph_outputs = {o.name for o in g.output}
    drop, replace = set(), {}
    for sig in g.node:
        if sig.op_type != "Sigmoid":
            continue
        x, s = sig.input[0], sig.output[0]
        users = consumers.get(s, [])
        if len(users) != 1 or s in graph_outputs:
            continue
        mul = users[0]
        if mul.op_type != "Mul" or sorted(mul.input) != sorted([x, s]):
            continue
        drop.add(id(sig))
        replace[id(mul)] = helper.make_node("HardSwish", [x], list(mul.output), name=mul.name + "_hswish")
    new_nodes = [replace.get(id(n), n) for n in g.node if id(n) not in drop]
    del g.node[:]
    g.node.extend(new_nodes)
    onnx.checker.check_model(model)
    return model, len(replace)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    model, n = silu_to_hardswish(onnx.load(sys.argv[1]))
    model = onnx.shape_inference.infer_shapes(model)
    onnx.save(model, sys.argv[2])
    print(f"{sys.argv[1]} -> {sys.argv[2]}: {n} SiLU -> HardSwish, opset {model.opset_import[0].version}")


if __name__ == "__main__":
    main()
