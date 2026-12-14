"""SSD TFLite modelini uint8 girişe çevirir; (x - mean) * scale modelin içine gömülür.

TI'ın kendi örneğindeki (examples/osrt_python, input_optimization=True) yöntemle aynı:
osrt_model_tools.tflite_tools.tidlTfliteModelOptimize. Float girişle TIDL INT8 doğruluğu
çöküyordu (kartta mAP 3,2 -> 15,9; asimetrik nicemlemeyle 28,3, float 29,0), 2026-12-14.
Kullanım (container içinde, osrt-model-tools PYTHONPATH'te):
  python3 scripts/export/ssd_uint8_input.py models/tflite/ssd_mobilenet_v2_300_float_maxdet100.tflite \
      models/tflite/ssd_mobilenet_v2_300_maxdet100_u8in.tflite
"""
import shutil
import sys

from osrt_model_tools.tflite_tools import tflite_model_opt as tfl_opt

MEAN = [127.5, 127.5, 127.5]
SCALE = [1 / 127.5] * 3


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    shutil.copyfile(src, dst)  # TI aracı dosyayı yerinde değiştiriyor; kaynağı koru
    tfl_opt.tidlTfliteModelOptimize(dst, dst, SCALE, MEAN)
    print(f"[tamam] {dst}: uint8 giriş, mean={MEAN}, scale={SCALE}")


if __name__ == "__main__":
    main()
