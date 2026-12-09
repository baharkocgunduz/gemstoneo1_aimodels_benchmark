"""Benchmark'taki modellerin tek yerden tanımı.

Hem PC'deki derleme scripti hem de karttaki benchmark scripti bu dosyayı kullanır.
Böylece ön işleme (görüntüyü modele hazırlama) iki tarafta birebir aynı olur.
"""

MODELS = {
    "yolov8n": {
        "file": "models/onnx/yolov8n_640.onnx",
        "runtime": "onnx",
        "input_size": 640,
        "preprocess": "yolov8",
        "postprocess": "yolov8",
    },
    "yolov8s": {
        "file": "models/onnx/yolov8s_640.onnx",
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
