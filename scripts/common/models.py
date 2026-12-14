"""Benchmark'taki modellerin tek yerden tanımı.

Hem PC'deki derleme scripti hem de karttaki benchmark scripti bu dosyayı kullanır.
Böylece ön işleme (görüntüyü modele hazırlama) iki tarafta birebir aynı olur.

"tidl_deny" (isteğe bağlı): TIDL'e verilmeyip CPU'da (kartta ARM'da) bırakılacak düğüm adları.
Derleme scripti bunları "deny_list:layer_name" TIDL ayarı olarak geçirir.
"tidl_extra" (isteğe bağlı): sadece o modele eklenecek ek TIDL derleme ayarları (sözlük).
"""

# YOLOv8 çıkışındaki kutu koordinatı hesabı (dist2bbox) ve sınıf Sigmoid'i.
# TIDL bunları iki küçük ayrı alt grafik yapınca kalibrasyon sonsuza kadar takılıyor
# (2 görüntü x 1 turla bile 30 dk'da ilerlemedi, 2026-12-12). CPU'da bırakınca hızlandırıcıya
# tek alt grafik gidiyor. Bunlar 8400 kutu üzerinde basit toplama/çıkarma, ARM'da maliyeti küçük.
YOLOV8_DECODE_DENY = ",".join(f"/model.22/{n}" for n in [
    "Slice", "Slice_1", "Sub", "Add_1", "Add_2", "Div_1", "Sub_1",
    "Concat_2", "Mul_2", "Sigmoid", "Concat_3",
])

# SSD'nin NMS'i modelin içinde (TFLite_Detection_PostProcess) ve TIDL onu kendi tespit katmanına
# çeviriyor. Resmi dosyada max_detections=10 ve skor eşiği 0.3: kartta 1000 görüntüde toplam 781
# tespit çıktı, bu mAP'i düşük gösterir (2026-12-12). COCO değerlendirmesi düşük skorlu tespitleri
# de ister. Tespit sayısı sınırı modelin içinden okunduğu için model dosyası
# patch_ssd_postprocess.py ile 100 tespit / 0.01 eşiğe ayarlandı; aşağıdaki TIDL ayarları da
# TI edgeai-benchmark'taki değerlendirme ayarlarıyla aynı.
SSD_DETECTION_THRESHOLDS = {
    "object_detection:confidence_threshold": 0.01,
    "object_detection:nms_threshold": 0.6,
    "object_detection:top_k": 200,
    "object_detection:keep_top_k": 100,
}

MODELS = {
    "yolov8n": {
        "file": "models/onnx/yolov8n_640_hswish.onnx",  # SiLU -> HardSwish (scripts/export/silu_to_hardswish.py), bkz. journal/03a_silu_takilma_hatasi.md
        "runtime": "onnx",
        "input_size": 640,
        "preprocess": "yolov8",
        "postprocess": "yolov8",
        "tidl_deny": YOLOV8_DECODE_DENY,
    },
    "yolov8s": {
        "file": "models/onnx/yolov8s_640_hswish.onnx",  # SiLU -> HardSwish
        "runtime": "onnx",
        "input_size": 640,
        "preprocess": "yolov8",
        "postprocess": "yolov8",
        "tidl_deny": YOLOV8_DECODE_DENY,
    },
    "yolox_s": {
        "file": "models/onnx/yolox_s_640_hswish.onnx",  # SiLU -> HardSwish
        "runtime": "onnx",
        "input_size": 640,
        "preprocess": "yolox",
        "postprocess": "yolox",
    },
    "ssd_mobilenetv2": {
        # patch_ssd_postprocess.py (100 tespit) + TI tidlTfliteModelOptimize (uint8 giriş, (x-127.5)/127.5 modelin içinde).
        # Float girişle INT8 doğruluk çöküyordu (50 görüntüde mAP 5,7 -> 22,0), 2026-12-14. Eski: artifacts_old/ssd_floatin_maxdet100
        "file": "models/tflite/ssd_mobilenet_v2_300_maxdet100_u8in.tflite",
        "runtime": "tflite",
        "input_size": 300,
        "preprocess": "ssd_tflite_u8",
        "postprocess": "ssd_tflite",
        # Asimetrik nicemleme (TI'ın AM67A önerisi, edgeai-tidl-tools nicemleme belgesi; bkz. journal/03b). Simetrikte ilk
        # depthwise bloklarda katman korelasyonu 0,63'e düşüyordu; 50 görüntüde mAP 24,1 -> 35,1 (float 34,3).
        "tidl_extra": {**SSD_DETECTION_THRESHOLDS, "advanced_options:quantization_scale_type": 4},
    },
    # Doğruluk teşhisi denemesi (2026-12-14): TI örneğindeki gibi uint8 giriş, ön işleme modelin içinde
    "ssd_mobilenetv2_u8in": {
        "file": "models/tflite/ssd_mobilenet_v2_300_maxdet100_u8in.tflite",  # tidlTfliteModelOptimize ile
        "runtime": "tflite",
        "input_size": 300,
        "preprocess": "ssd_tflite_u8",
        "postprocess": "ssd_tflite",
        "tidl_extra": SSD_DETECTION_THRESHOLDS,
    },
}

# Derlenmiş modellerin (TIDL artifacts) konacağı yer
ARTIFACTS_DIR = "models/artifacts"
