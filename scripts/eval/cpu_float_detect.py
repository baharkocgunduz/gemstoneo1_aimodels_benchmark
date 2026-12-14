#!/usr/bin/env python3
"""Bir ONNX modelini PC'de float (CPU, TIDL yok) olarak 1000 benchmark görüntüsünde çalıştırır ve
COCO formatında tespit dosyası yazar. Amaç: model değişikliklerinin (ör. SiLU -> HardSwish) doğruluk
maliyetini hızlandırıcıdan bağımsız ölçmek.

Kullanım (container içinde, /home/root/bench):
  python3 scripts/eval/cpu_float_detect.py --model yolov8n --onnx models/onnx/yolov8n_640_hswish.onnx \
      --out results/float/yolov8n_hswish_detections.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.models import MODELS  # noqa: E402
from common.postprocess import POSTPROCESS  # noqa: E402
from common.preprocess import PREPROCESS  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="models.py'deki ad (ön/son işlem buradan alınır)")
    p.add_argument("--onnx", help="varsayılan: models.py'deki dosya")
    p.add_argument("--out", required=True)
    p.add_argument("--ann", default="data/splits/instances_val2017_bench1000.json")
    p.add_argument("--list", default="data/splits/benchmark_1000.txt")
    p.add_argument("--img-dir", default="datasets/coco/val2017")
    a = p.parse_args()
    cfg = MODELS[a.model]
    sess = ort.InferenceSession(a.onnx or cfg["file"], providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    pre, post = PREPROCESS[cfg["preprocess"]], POSTPROCESS[cfg["postprocess"]]
    id_of = {im["file_name"]: im["id"] for im in json.loads(Path(a.ann).read_text())["images"]}
    names = [l.strip() for l in Path(a.list).read_text().splitlines() if l.strip()]
    dets = []
    for i, n in enumerate(names):
        x, meta = pre(cv2.imread(str(Path(a.img_dir) / n)), cfg["input_size"])
        outs = sess.run(None, {inp: x})
        kw = {"size": cfg["input_size"]} if cfg["postprocess"] == "yolox" else {}
        dets.extend(post(outs, meta, id_of[n], **kw))
        if i % 200 == 0:
            print(f"  {a.model} {i}/{len(names)}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dets))
    print(f"[tamam] {a.out}: {len(dets)} tespit")


if __name__ == "__main__":
    main()
