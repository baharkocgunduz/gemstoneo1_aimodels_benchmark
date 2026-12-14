"""Kartta: bir ONNX modelini TIDL ile açıp 3 kez çalıştırır. Kullanım: ep_run.py model.onnx artifacts_klasörü [debug_level]"""
import sys, time
import numpy as np
import onnxruntime as ort
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
log("session açılıyor")
s = ort.InferenceSession(sys.argv[1], sess_options=so, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                         provider_options=[{"artifacts_folder": sys.argv[2], "debug_level": int(sys.argv[3]) if len(sys.argv) > 3 else 2}, {}])
log("session hazır")
i = s.get_inputs()[0]
shape = [d if isinstance(d, int) else 1 for d in i.shape]
x = np.random.rand(*shape).astype(np.uint8 if "uint8" in i.type else np.float32)
for k in range(3):
    t = time.time(); s.run(None, {i.name: x}); log(f"run {k}: {(time.time()-t)*1000:.1f} ms")
log("TAMAM")
