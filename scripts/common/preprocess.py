"""Her modelin beklediği şekilde görüntü hazırlama.

Modeller eğitilirken görüntüler belirli bir şekilde hazırlanmış. Benchmark'ta da aynı
şekilde hazırlamazsak doğruluk yapay olarak düşer. Farklar:

  yolov8     : RGB, en-boy oranı korunarak 640'a sığdırma, kenarlar gri (114) dolgu,
               ortalanmış (letterbox), piksel / 255.
  yolox      : BGR, en-boy oranı korunarak 640'a sığdırma, dolgu sağ-alt köşede (114),
               normalizasyon YOK (0-255).
  ssd_tflite : RGB, doğrudan 300x300'e yeniden boyutlandırma, (piksel - 127.5) / 127.5,
               NHWC düzeni (TFLite).

Her fonksiyon (tensor, meta) döndürür. meta, tespit kutularını orijinal görüntü
koordinatlarına geri çevirmek için gerekenleri tutar.
"""
import cv2
import numpy as np


def _letterbox(img, size, center):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    if center:
        top, left = (size - nh) // 2, (size - nw) // 2
    else:
        top, left = 0, 0
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, {"ratio": r, "pad": (left, top), "orig_hw": (h, w)}


def yolov8(img_bgr, size=640):
    img, meta = _letterbox(img_bgr, size, center=True)
    x = img[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), meta


def yolox(img_bgr, size=640):
    img, meta = _letterbox(img_bgr, size, center=False)
    x = img.astype(np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), meta


def ssd_tflite(img_bgr, size=300):
    h, w = img_bgr.shape[:2]
    img = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    x = (img[:, :, ::-1].astype(np.float32) - 127.5) / 127.5
    return np.ascontiguousarray(x[None]), {"orig_hw": (h, w)}


def ssd_tflite_u8(img_bgr, size=300):
    """TI'ın kendi örneğindeki gibi: uint8 RGB giriş; (x-127.5)/127.5 modelin içinde (tidlTfliteModelOptimize)."""
    h, w = img_bgr.shape[:2]
    img = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(img[:, :, ::-1][None]), {"orig_hw": (h, w)}


PREPROCESS = {"yolov8": yolov8, "yolox": yolox, "ssd_tflite": ssd_tflite, "ssd_tflite_u8": ssd_tflite_u8}
