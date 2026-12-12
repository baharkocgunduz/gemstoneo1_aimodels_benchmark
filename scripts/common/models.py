"""Benchmark'taki modellerin tek yerden tanımı.

Hem PC'deki derleme scripti hem de karttaki benchmark scripti bu dosyayı kullanır.
Böylece ön işleme (görüntüyü modele hazırlama) iki tarafta birebir aynı olur.

"tidl_deny" (isteğe bağlı): TIDL'e verilmeyip CPU'da (kartta ARM'da) bırakılacak düğüm adları.
Derleme scripti bunları "deny_list:layer_name" TIDL ayarı olarak geçirir.
"""

# YOLOv8 çıkışındaki kutu koordinatı hesabı (dist2bbox) ve sınıf Sigmoid'i.
# TIDL bunları iki küçük ayrı alt grafik yapınca kalibrasyon sonsuza kadar takılıyor
# (2 görüntü x 1 turla bile 30 dk'da ilerlemedi, 2026-12-12). CPU'da bırakınca hızlandırıcıya
# tek alt grafik gidiyor. Bunlar 8400 kutu üzerinde basit toplama/çıkarma, ARM'da maliyeti küçük.
YOLOV8_DECODE_DENY = ",".join(f"/model.22/{n}" for n in [
    "Slice", "Slice_1", "Sub", "Add_1", "Add_2", "Div_1", "Sub_1",
    "Concat_2", "Mul_2", "Sigmoid", "Concat_3",
])

MODELS = {
    "yolov8n": {
        "file": "models/onnx/yolov8n_640.onnx",
        "tidl_deny": YOLOV8_DECODE_DENY,
        "runtime": "onnx",
        "input_size": 640,
        "preprocess": "yolov8",
        "postprocess": "yolov8",
    },
    "yolov8s": {
        "file": "models/onnx/yolov8s_640.onnx",
        "tidl_deny": YOLOV8_DECODE_DENY,
        "runtime": "onnx",
        "input_size": 640,
        "preprocess": "yolov8",
        "postprocess": "yolov8",
    },
    "yolox_s": {
        "file": "models/onnx/yolox_s_640.onnx",
        "runtime": "onnx",
        "input_size": 640,
        "preprocess": "yolox",
        "postprocess": "yolox",
    },
    "ssd_mobilenetv2": {
        "file": "models/tflite/ssd_mobilenet_v2_300_float.tflite",
        "runtime": "tflite",
        "input_size": 300,
        "preprocess": "ssd_tflite",
        "postprocess": "ssd_tflite",
    },
}

# Derlenmiş modellerin (TIDL artifacts) konacağı yer
ARTIFACTS_DIR = "models/artifacts"
