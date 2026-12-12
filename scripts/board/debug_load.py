"""Kartta: bir ONNX modelini TIDL ile yükleyip 3 kez çalıştırır, her adımı zamanla yazar.
Takılırsa 60 sn'de bir Python yığınını basar (hangi satırda beklediği görünsün diye)."""
import faulthandler, sys, time
from pathlib import Path
import numpy as np
faulthandler.dump_traceback_later(60, repeat=True)
sys.path.insert(0, "scripts")
from common.models import MODELS, ARTIFACTS_DIR
name = sys.argv[1]
cfg = MODELS[name]
t0 = time.time()
def log(msg): print(f"[{time.time()-t0:7.1f}s] {msg}", flush=True)
import onnxruntime as ort
log(f"ort {ort.__version__} providers {ort.get_available_providers()}")
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
opts = {"artifacts_folder": str(Path(ARTIFACTS_DIR) / name), "debug_level": 1}
log("session oluşturuluyor")
s = ort.InferenceSession(cfg["file"], sess_options=so, providers=["TIDLExecutionProvider", "CPUExecutionProvider"], provider_options=[opts, {}])
log(f"session hazır, providers={s.get_providers()}")
x = np.random.rand(1, 3, cfg["input_size"], cfg["input_size"]).astype(np.float32)
for i in range(3):
    log(f"run {i} başlıyor")
    out = s.run(None, {s.get_inputs()[0].name: x})
    log(f"run {i} bitti, çıkış {[o.shape for o in out]}")
log("TAMAM")
