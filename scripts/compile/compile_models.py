#!/usr/bin/env python3
"""Modelleri TIDL ile INT8 olarak derler (PC'de, edgeai-tidl-tools Docker container'ı içinde).

Ne yapar:
  1. Modeli TIDL'in "derleme" moduyla açar.
  2. Kalibrasyon görüntülerini (varsayılan: 50 görüntü × 2 tur) modelden geçirir. TIDL bu sırada her katmandaki
     sayıların hangi aralıkta olduğunu öğrenir ve 8 bitlik tam sayılara çevirmeyi buna göre ayarlar.
  3. Kartın hızlandırıcısına özel dosyaları models/artifacts/<model>/ altına yazar.
     Bu klasör olduğu gibi karta kopyalanacak.

Ön koşul: ONNX modellere önce scripts/export/tidl_onnx_fix.py uygulanmış olmalı.

Kullanım (PC'de, bench klasöründe; tidl_exec.sh ortam değişkenlerini verir):
  scripts/pc/tidl_exec.sh python3 scripts/compile/compile_models.py                 # tüm modeller
  scripts/pc/tidl_exec.sh python3 scripts/compile/compile_models.py --models yolov8n
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.models import ARTIFACTS_DIR, MODELS  # noqa: E402
from common.preprocess import PREPROCESS  # noqa: E402


def tidl_options(artifacts: Path, n_calib: int, iters: int, deny: str = "", bits: int = 8) -> dict:
    tools = os.environ.get("TIDL_TOOLS_PATH")
    if not tools:
        sys.exit("TIDL_TOOLS_PATH yok. Önce container içinde: export SOC=am67a && source ./setup.sh")
    opts = {
        "tidl_tools_path": tools,
        "artifacts_folder": str(artifacts),
        "tensor_bits": bits,                    # 8 = INT8 (benchmark), 16 = doğruluk teşhisi için
        "accuracy_level": 1,                    # kalibrasyonda ek ince ayar (TI varsayılanı)
        "debug_level": 0,
        "advanced_options:calibration_frames": n_calib,
        "advanced_options:calibration_iterations": iters,
    }
    if deny:
        # Bu düğümler TIDL'e verilmez, CPU'da çalışır (models.py'deki "tidl_deny")
        opts["deny_list:layer_name"] = deny
    return opts


def calib_images(list_file: Path, img_dir: Path, n: int):
    names = [l.strip() for l in list_file.read_text().splitlines() if l.strip()][:n]
    for name in names:
        img = cv2.imread(str(img_dir / name))
        if img is None:
            raise FileNotFoundError(img_dir / name)
        yield img


def compile_onnx(cfg, opts, images):
    import onnx
    import onnxruntime as ort
    # TIDL her katmanın giriş/çıkış boyutlarını ONNX dosyasında görmek ister; yoksa tüm katmanları
    # "Unknown input dimension" diye reddeder ve hiçbiri hızlandırıcıya gitmez. TI'ın kendi
    # örnekleri (examples/osrt_python/ort/onnxrt_ep.py) gibi boyutları dosyanın içine yazıyoruz.
    onnx.shape_inference.infer_shapes_path(cfg["file"], cfg["file"])
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(
        cfg["file"], sess_options=so,
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[opts, {}],
    )
    inp = sess.get_inputs()[0].name
    pre = PREPROCESS[cfg["preprocess"]]
    for img in images:
        x, _ = pre(img, cfg["input_size"])
        sess.run(None, {inp: x})


def compile_tflite(cfg, opts, images):
    import tflite_runtime.interpreter as tflite
    delegate = tflite.load_delegate(
        os.path.join(opts["tidl_tools_path"], "tidl_model_import_tflite.so"), opts)
    interp = tflite.Interpreter(model_path=cfg["file"], experimental_delegates=[delegate])
    interp.allocate_tensors()
    idx = interp.get_input_details()[0]["index"]
    pre = PREPROCESS[cfg["preprocess"]]
    for img in images:
        x, _ = pre(img, cfg["input_size"])
        interp.set_tensor(idx, x)
        interp.invoke()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--calib-list", default="data/splits/calib_100.txt")
    p.add_argument("--img-dir", default="datasets/coco/val2017")
    p.add_argument("--n-calib", type=int, default=50)   # 50 görüntü x 2 tur: 2026-12-12 kararı (100x5 PC taklidinde saatler sürüyordu)
    p.add_argument("--iters", type=int, default=2)
    p.add_argument("--tensor-bits", type=int, choices=(8, 16, 32), default=8)
    p.add_argument("--scale-type", type=int, default=None,
                   help="advanced_options:quantization_scale_type (TI AM67A için 4 = asimetrik önerir)")
    p.add_argument("--artifacts-root", default=ARTIFACTS_DIR,
                   help="Deneme derlemeleri için ayrı klasör (asıl models/artifacts'a dokunmamak için)")
    a = p.parse_args()

    for name in a.models:
        cfg = MODELS[name]
        if not Path(cfg["file"]).exists():
            print(f"[atla] {name}: {cfg['file']} yok, önce export edin")
            continue
        out = Path(a.artifacts_root) / name
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        opts = tidl_options(out, a.n_calib, a.iters, cfg.get("tidl_deny", ""), a.tensor_bits)
        opts.update(cfg.get("tidl_extra", {}))  # modele özel ek ayarlar (models.py)
        if a.scale_type is not None:
            opts["advanced_options:quantization_scale_type"] = a.scale_type
        print(f"[derle] {name} -> {out}")
        images = list(calib_images(Path(a.calib_list), Path(a.img_dir), a.n_calib))
        (compile_onnx if cfg["runtime"] == "onnx" else compile_tflite)(cfg, opts, images)
        files = sorted(f.name for f in out.iterdir())
        # Derleme "başarılı" görünüp hiçbir katmanı TIDL'e vermemiş olabilir; o zaman .bin dosyası çıkmaz
        if not any(f.endswith(".bin") for f in files):
            sys.exit(f"[HATA] {name}: TIDL artifacts (.bin) oluşmadı, log'daki 'not supported' satırlarına bakın. Dosyalar: {files}")
        print(f"[tamam] {name}: {files}")


if __name__ == "__main__":
    main()
