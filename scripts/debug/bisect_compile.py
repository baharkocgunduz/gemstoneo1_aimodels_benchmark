#!/usr/bin/env python3
"""yolov8n'i belirli katmanlarda keserek küçük alt modeller üretir ve her birini TIDL ile derler.

Amaç: kartta hızlı modda takılmanın hangi katmandan sonra başladığını bulmak (ikiye bölme / bisect).
Her alt model, tam modelin girişinden (images) seçilen ara tensöre kadar olan kısımdır.
Hızlı olsun diye kalibrasyon 5 görüntü x 1 tur (doğruluk değil, sadece çalışıp çalışmadığı ölçülüyor).

Kullanım (container içinde, /home/root/bench):
  python3 scripts/debug/bisect_compile.py            # tüm kesimler
  python3 scripts/debug/bisect_compile.py --cuts 37
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import onnx
import onnx.utils

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compile.compile_models import calib_images, compile_onnx, tidl_options  # noqa: E402

SRC = "models/onnx/yolov8n_640.onnx"
OUT_ONNX = Path("models/onnx_debug")
OUT_ART = Path("models/artifacts_debug")
# TIDL katman no -> kesim noktası tensörü (artifacts/yolov8n/tempDir/*_netLog.txt'ten)
CUTS = {
    28: "/model.4/cv1/act/Mul_output_0",       # kontrol: kartta 0-35 normal modda geçti
    36: "/model.4/m.0/cv2/act/Mul_output_0",   # log'un kesildiği katman
    37: "/model.4/m.0/Add_output_0",           # ilk artık bağlantı (Add)
    45: "/model.4/Concat_output_0",            # C2f bloğu sonu
    51: "/model.5/act/Mul_output_0",           # ilk stride-2 Conv + SiLU
    60: "/model.6/m.0/cv2/act/Mul_output_0",   # 40x40 C2f içi
}


def extract_with_dangling(src: str, dst: Path, cut: str) -> None:
    """Alt modeli çıkarır. Kesimde kullanılmadan kalan ara çıkışları (ör. Split'in diğer yarısı)
    da model çıkışı yapar: sarkan tensör kalırsa TIDL derlemesi "Network Optimization failed" veriyor."""
    onnx.utils.extract_model(src, str(dst), ["images"], [cut])
    g = onnx.load(str(dst)).graph
    used = {i for nd in g.node for i in nd.input} | {o.name for o in g.output}
    dangling = [o for nd in g.node for o in nd.output if o and o not in used]
    if dangling:
        onnx.utils.extract_model(src, str(dst), ["images"], [cut] + dangling)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cuts", nargs="+", type=int, default=list(CUTS))
    p.add_argument("--n-calib", type=int, default=5)
    p.add_argument("--iters", type=int, default=1)
    a = p.parse_args()
    OUT_ONNX.mkdir(parents=True, exist_ok=True)
    summary = {}
    for n in a.cuts:
        name = f"yolov8n_cut{n:02d}"
        sub = OUT_ONNX / f"{name}.onnx"
        extract_with_dangling(SRC, sub, CUTS[n])
        out = OUT_ART / name
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        opts = tidl_options(out, a.n_calib, a.iters)
        images = list(calib_images(Path("data/splits/calib_100.txt"),
                                   Path("datasets/coco/val2017"), a.n_calib))
        t0 = time.time()
        cfg = {"file": str(sub), "preprocess": "yolov8", "input_size": 640}
        compile_onnx(cfg, opts, images)
        dt = time.time() - t0
        nodes = len(onnx.load(str(sub)).graph.node)
        ok = any(f.suffix == ".bin" for f in out.iterdir())
        summary[name] = {"cut_tensor": CUTS[n], "onnx_nodes": nodes, "seconds": round(dt), "bin": ok}
        print(f"[bisect] {name}: {nodes} düğüm, {dt:.0f} s, bin={ok}", flush=True)
    Path(OUT_ART / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
