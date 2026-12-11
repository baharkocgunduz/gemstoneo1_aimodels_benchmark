#!/usr/bin/env python3
"""Karttan gelen tespitlerle mAP hesaplar ve tüm metrikleri tek tabloda toplar (PC'de).

Kullanım:
  pip install pycocotools
  python3 scripts/eval/eval_map.py --ann data/splits/instances_val2017_bench1000.json

Çıktı: results/summary.csv ve results/summary.json
"""
import argparse
import contextlib
import csv
import io
import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def evaluate(coco_gt, det_file):
    dets = json.loads(Path(det_file).read_text())
    if not dets:
        return {"mAP50_95": 0.0, "mAP50": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.imgIds = sorted(coco_gt.getImgIds())
        ev.evaluate(); ev.accumulate()
    ev.summarize()
    s = ev.stats
    return {"mAP50_95": round(float(s[0]) * 100, 2), "mAP50": round(float(s[1]) * 100, 2),
            "mAP_small": round(float(s[3]) * 100, 2), "mAP_medium": round(float(s[4]) * 100, 2),
            "mAP_large": round(float(s[5]) * 100, 2)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ann", default="data/splits/instances_val2017_bench1000.json")
    p.add_argument("--raw", default="results/raw")
    p.add_argument("--out", default="results")
    a = p.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(a.ann)
    rows = []
    for tfile in sorted(Path(a.raw).glob("*_timing.json")):
        t = json.loads(tfile.read_text())
        tag = tfile.name[: -len("_timing.json")]
        print(f"\n=== {tag} ===")
        m = evaluate(coco_gt, Path(a.raw) / f"{tag}_detections.json")
        rows.append({
            "model": tag, "runtime": t["runtime"], "accelerator": t["accelerator"],
            "input": t["input_size"], **m,
            "latency_mean_ms": t["inference"]["mean_ms"], "latency_p50_ms": t["inference"]["p50_ms"],
            "latency_p95_ms": t["inference"]["p95_ms"], "fps": t["fps"],
            "mem_load_mb": t["memory"]["used_by_load_mb"], "mem_peak_mb": t["memory"]["used_peak_mb"],
            "rss_peak_mb": t["memory"]["process_peak_rss_mb"],
            "pre_ms": t["preprocess_mean_ms"], "post_ms": t["postprocess_mean_ms"],
        })
    out = Path(a.out)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    print(f"\n{len(rows)} model -> {out/'summary.csv'}")


if __name__ == "__main__":
    main()
