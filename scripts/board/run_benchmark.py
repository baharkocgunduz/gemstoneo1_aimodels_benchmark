#!/usr/bin/env python3
"""Gemstone O1 kartında benchmark: gecikme, FPS, bellek ve tespit sonuçları.

Kartta, root olarak ve Edge AI ortamı yüklüyken çalıştırılır:
    sudo su
    source /opt/t3-edgeai-env
    cd ~/bench
    python3 scripts/board/run_benchmark.py --models ssd_mobilenetv2 yolox_tiny_lite

Ne ölçülür:
  * Gecikme (sadece model): sadece sess.run()/invoke() çağrısının süresi. Görüntü okuma,
    ön işleme ve son işleme (NMS vb.) bu süreye DAHİL DEĞİL, ayrıca kaydedilir.
    Önce ısınma turları yapılır (ilk çalıştırmalar yavaş olur, sonuca katılmaz).
  * FPS = 1000 / ortalama gecikme (ms).
  * Bellek: modeli yüklemeden önce ve sonra sistemdeki kullanılabilir RAM farkı ve
    sürecin tepe RAM kullanımı (ru_maxrss). Not: Hızlandırıcının kendine ayrılmış bellek
    bölgesi (kartta 4 GB'ın görünmeyen ~1.5 GB'ı) bu ölçümlere girmez.
  * Tespitler: COCO json formatında results/raw/<model>_detections.json dosyasına yazılır.
    mAP, PC'de scripts/eval/eval_map.py ile hesaplanır.

Çıktılar: results/raw/<model>_timing.json, results/raw/<model>_detections.json
"""
import argparse
import json
import os
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.models import ARTIFACTS_DIR, BOARD_MODELS, MODELS  # noqa: E402
from common.postprocess import POSTPROCESS  # noqa: E402
from common.preprocess import PREPROCESS  # noqa: E402


def mem_available_mb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024
    return float("nan")


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class OnnxRunner:
    def __init__(self, cfg, artifacts, cpu_only=False):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        if cpu_only:
            providers, opts = ["CPUExecutionProvider"], [{}]
        else:
            providers = ["TIDLExecutionProvider", "CPUExecutionProvider"]
            opts = [{"artifacts_folder": str(artifacts)}, {}]
        self.sess = ort.InferenceSession(cfg["file"], sess_options=so,
                                         providers=providers, provider_options=opts)
        self.inp = self.sess.get_inputs()[0].name

    def run(self, x):
        return self.sess.run(None, {self.inp: x})


class TfliteRunner:
    def __init__(self, cfg, artifacts, cpu_only=False):
        import tflite_runtime.interpreter as tflite
        delegates = [] if cpu_only else [
            tflite.load_delegate("libtidl_tfl_delegate.so", {"artifacts_folder": str(artifacts)})]
        self.it = tflite.Interpreter(model_path=cfg["file"], experimental_delegates=delegates)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]["index"]
        self.outs = self.it.get_output_details()

    def run(self, x):
        self.it.set_tensor(self.inp, x)
        self.it.invoke()
        return [self.it.get_tensor(o["index"]) for o in self.outs]

    def named_outputs(self, outs):
        """TFLite_Detection_PostProcess çıkışlarını şekillerine göre adlandırır."""
        d = {}
        for t in outs:
            if t.ndim == 3 and t.shape[-1] == 4:
                d["boxes"] = t
            elif t.size == 1:
                d["num"] = t
        rest = [t for t in outs if t.ndim == 2 and t.size > 1]
        # sınıflar tam sayı değerli, skorlar 0-1 arası ve çoğunlukla kesirli
        rest.sort(key=lambda t: float(np.abs(t - np.round(t)).sum()))
        d["classes"], d["scores"] = rest[0], rest[1]
        return d


def summarize(ms):
    ms_sorted = sorted(ms)
    return {
        "n": len(ms),
        "mean_ms": round(statistics.fmean(ms), 3),
        "p50_ms": round(ms_sorted[len(ms) // 2], 3),
        "p95_ms": round(ms_sorted[min(len(ms) - 1, int(len(ms) * 0.95))], 3),
        "min_ms": round(ms_sorted[0], 3),
        "max_ms": round(ms_sorted[-1], 3),
        "std_ms": round(statistics.pstdev(ms), 3),
    }


def bench_model(name, images, img_dir, out_dir, warmup, cpu_only, artifacts_root=ARTIFACTS_DIR):
    cfg = MODELS[name]
    artifacts = Path(artifacts_root) / name
    pre = PREPROCESS[cfg["preprocess"]]
    post = POSTPROCESS[cfg["postprocess"]]

    mem_before = mem_available_mb()
    t0 = time.perf_counter()
    runner = (OnnxRunner if cfg["runtime"] == "onnx" else TfliteRunner)(cfg, artifacts, cpu_only)
    load_s = time.perf_counter() - t0
    mem_after_load = mem_available_mb()

    # Isınma: ilk görüntüyle birkaç tur, sonuca katılmaz
    first = cv2.imread(str(img_dir / images[0][1]))
    x0, _ = pre(first, cfg["input_size"])
    for _ in range(warmup):
        runner.run(x0)

    infer_ms, pre_ms, post_ms, dets = [], [], [], []
    min_avail = mem_after_load
    for i, (image_id, fname) in enumerate(images):
        img = cv2.imread(str(img_dir / fname))
        t = time.perf_counter()
        x, meta = pre(img, cfg["input_size"])
        pre_ms.append((time.perf_counter() - t) * 1000)

        t = time.perf_counter()
        outs = runner.run(x)                       # <-- sadece model
        infer_ms.append((time.perf_counter() - t) * 1000)

        t = time.perf_counter()
        if cfg["runtime"] == "tflite":
            outs = runner.named_outputs(outs)
        if cfg["postprocess"] == "yolox":
            dets.extend(post(outs, meta, image_id, size=cfg["input_size"]))
        else:
            dets.extend(post(outs, meta, image_id))
        post_ms.append((time.perf_counter() - t) * 1000)

        if i % 100 == 0:
            min_avail = min(min_avail, mem_available_mb())
            print(f"  [{name}] {i}/{len(images)}  son gecikme {infer_ms[-1]:.2f} ms", flush=True)

    inf = summarize(infer_ms)
    result = {
        "model": name,
        "runtime": cfg["runtime"],
        "accelerator": "CPU" if cpu_only else "TIDL (C7x/MMA)",
        "input_size": cfg["input_size"],
        "warmup_runs": warmup,
        "inference": inf,
        "fps": round(1000.0 / inf["mean_ms"], 2),
        "preprocess_mean_ms": round(statistics.fmean(pre_ms), 3),
        "postprocess_mean_ms": round(statistics.fmean(post_ms), 3),
        "model_load_s": round(load_s, 2),
        "memory": {
            "available_before_mb": round(mem_before, 1),
            "used_by_load_mb": round(mem_before - mem_after_load, 1),
            "used_peak_mb": round(mem_before - min_avail, 1),
            "process_peak_rss_mb": round(peak_rss_mb(), 1),
        },
        "num_detections": len(dets),
        "host": platform.node(),
        "sdk": os.environ.get("EDGEAI_SDK_VERSION", ""),
    }
    suffix = "_cpu" if cpu_only else ""
    (out_dir / f"{name}{suffix}_timing.json").write_text(json.dumps(result, indent=2))
    (out_dir / f"{name}{suffix}_detections.json").write_text(json.dumps(dets))
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=BOARD_MODELS)
    p.add_argument("--artifacts-root", default=ARTIFACTS_DIR, help="Deneme derlemeleri için ayrı artifacts klasörü")
    p.add_argument("--ann", default="data/splits/instances_val2017_bench1000.json",
                   help="görüntü id'lerini almak için (sadece images bölümü okunur)")
    p.add_argument("--list", default="data/splits/benchmark_1000.txt")
    p.add_argument("--img-dir", default="datasets/coco/val2017")
    p.add_argument("--out", default="results/raw")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--limit", type=int, default=0, help="hızlı deneme için ilk N görüntü")
    p.add_argument("--cpu-only", action="store_true", help="karşılaştırma için hızlandırıcısız")
    a = p.parse_args()

    names = [l.strip() for l in Path(a.list).read_text().splitlines() if l.strip()]
    if Path(a.ann).exists():
        id_of = {im["file_name"]: im["id"] for im in json.loads(Path(a.ann).read_text())["images"]}
    else:  # COCO dosya adı = 12 haneli görüntü id'si
        id_of = {n: int(Path(n).stem) for n in names}
    images = [(id_of[n], n) for n in names]
    if a.limit:
        images = images[: a.limit]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.models:
        print(f"\n=== {name} ===", flush=True)
        bench_model(name, images, Path(a.img_dir), out, a.warmup, a.cpu_only, a.artifacts_root)


if __name__ == "__main__":
    main()
