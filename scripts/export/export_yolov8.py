#!/usr/bin/env python3
"""YOLOv8n ve YOLOv8s hazır COCO ağırlıklarını ONNX'e çevirir (PC'de çalıştırılır).

Ultralytics kütüphanesi ağırlıkları (yolov8n.pt, yolov8s.pt) ilk çalıştırmada kendisi indirir.
Ek eğitim yok; resmi ağırlıklar olduğu gibi kullanılıyor.

Ayarların nedenleri:
  * imgsz=640  : modellerin eğitildiği çözünürlük.
  * opset=11   : TIDL'in en sorunsuz desteklediği ONNX sürümlerinden biri.
  * simplify   : gereksiz ara işlemleri sadeleştirir, TIDL'in modeli daha kolay parçalara ayırmasını sağlar.
  * nms=False  : NMS (çakışan kutuları eleme) modelin içine gömülmez. Benchmark'ta
                 "sadece model" süresini ölçeceğimiz için NMS ayrı, CPU'da yapılacak.

Kullanım:
  pip install "ultralytics>=8.3,<9" onnx onnxsim
  python3 scripts/export/export_yolov8.py --out models/onnx
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="models/onnx")
    p.add_argument("--models", nargs="+", default=["yolov8n", "yolov8s"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--opset", type=int, default=11)
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.models:
        model = YOLO(f"{name}.pt")
        path = model.export(format="onnx", imgsz=a.imgsz, opset=a.opset,
                            simplify=True, dynamic=False, nms=False)
        dst = out / f"{name}_{a.imgsz}.onnx"
        shutil.move(path, dst)
        print(f"{name} -> {dst}")


if __name__ == "__main__":
    main()
