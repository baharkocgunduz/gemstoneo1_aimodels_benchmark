#!/usr/bin/env python3
"""pycocotools olmadan COCO tespit dosyaları için yaklaşık mAP (ultralytics'in metrik fonksiyonlarıyla).

Resmi COCO değerlendirmesinden küçük farkları var (crowd kutuları ve alan aralıkları yok sayılır),
bu yüzden mutlak sayı için eval_map.py (pycocotools) kullanılmalı. Aynı yöntemle ölçülen iki modeli
KARŞILAŞTIRMAK için (ör. SiLU vs HardSwish) yeterli.

Kullanım: python3 scripts/eval/approx_map.py results/float/yolov8n_silu_detections.json [...]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from ultralytics.utils.metrics import ap_per_class, box_iou

IOU_THRESHOLDS = torch.linspace(0.5, 0.95, 10)


def xywh2xyxy(b):
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    return np.concatenate([b[:, :2], b[:, :2] + b[:, 2:]], 1)


def match(pred_cls, gt_cls, iou):
    """ultralytics DetectionValidator.match_predictions ile aynı mantık."""
    correct = np.zeros((len(pred_cls), len(IOU_THRESHOLDS)), dtype=bool)
    iou = iou * (gt_cls[:, None] == pred_cls[None, :])
    iou = iou.cpu().numpy()
    for i, thr in enumerate(IOU_THRESHOLDS.tolist()):
        m = np.array(np.nonzero(iou >= thr)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct


AREA_RANGES = {"all": (0, 1e10), "small": (0, 32 ** 2), "medium": (32 ** 2, 96 ** 2), "large": (96 ** 2, 1e10)}


def evaluate(ann_file, det_file, area="all"):
    """area: COCO alan aralığı. GT'ler 'area' alanına göre seçilir; eşleşmeyen tespitler kutu alanı
    aralık dışındaysa sayılmaz (COCO'nun yaklaşımına benzer, birebir değil)."""
    lo, hi = AREA_RANGES[area]
    ann = json.loads(Path(ann_file).read_text())
    gt = defaultdict(list)
    for a in ann["annotations"]:
        if not a.get("iscrowd", 0) and lo <= a["area"] < hi:
            gt[a["image_id"]].append((a["category_id"], a["bbox"]))
    dets = defaultdict(list)
    for d in json.loads(Path(det_file).read_text()):
        dets[d["image_id"]].append((d["category_id"], d["bbox"], d["score"]))
    tp, conf, pcls, tcls = [], [], [], []
    for im in ann["images"]:
        g, p = gt.get(im["id"], []), dets.get(im["id"], [])
        gc = torch.tensor([c for c, _ in g], dtype=torch.float32)
        tcls.append(gc.numpy())
        if not p:
            continue
        pc = torch.tensor([c for c, _, _ in p], dtype=torch.float32)
        conf.append(np.array([s for _, _, s in p], dtype=np.float32))
        pcls.append(pc.numpy())
        boxes = np.asarray([b for _, b, _ in p], dtype=np.float32)
        in_rng = (boxes[:, 2] * boxes[:, 3] >= lo) & (boxes[:, 2] * boxes[:, 3] < hi)
        if not g:
            t = np.zeros((len(p), 10), dtype=bool)
        else:
            iou = box_iou(torch.from_numpy(xywh2xyxy([b for _, b in g])), torch.from_numpy(xywh2xyxy(boxes)))
            t = match(pc, gc, iou)
        keep = t[:, 0] | in_rng  # eşleşen ya da aralıktaki tespitler
        tp.append(t[keep]); conf[-1] = conf[-1][keep]; pcls[-1] = pcls[-1][keep]
    r = ap_per_class(np.concatenate(tp), np.concatenate(conf), np.concatenate(pcls), np.concatenate(tcls))
    ap = r[5]  # (n_cls, 10)
    return float(ap.mean()), float(ap[:, 0].mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dets", nargs="+")
    p.add_argument("--ann", default="data/splits/instances_val2017_bench1000.json")
    p.add_argument("--areas", action="store_true", help="küçük/orta/büyük nesne AP'lerini de hesapla")
    a = p.parse_args()
    for f in a.dets:
        m, m50 = evaluate(a.ann, f)
        line = f"{Path(f).name:45s} mAP50-95={m*100:.2f}  mAP50={m50*100:.2f}"
        if a.areas:
            line += "  " + "  ".join(f"AP_{r}={evaluate(a.ann, f, r)[0]*100:.2f}" for r in ("small", "medium", "large"))
        print(line)


if __name__ == "__main__":
    main()
