#!/usr/bin/env python3
"""SSD TFLite modelinin içindeki TFLite_Detection_PostProcess ayarlarını COCO değerlendirmesine uygun yapar.

Resmi TFLite dosyasında max_detections=10 ve nms_score_threshold=0.3. Bu ayarlar görüntü başına
en fazla 10 tespit ve skoru 0.3'ün altındakileri atıyor; mAP ölçümü düşük çıkıyor (kartta 1000
görüntüde toplam 781 tespit, 2026-12-12). TIDL bu katmanı kendi tespit katmanına çevirirken
tespit sayısı sınırını bu değerden alıyor, derleme seçenekleri tek başına yetmiyor.

Ayarlar katmanın "custom options" alanında (flexbuffer). Değerler sabit 4 bayt genişlikte,
anahtar sırasına göre dizili; sadece iki sayı yerinde değiştirilir, dosyanın geri kalanı aynı kalır.

Kullanım: python3 scripts/export/patch_ssd_postprocess.py girdi.tflite çıktı.tflite
"""
import struct
import sys

import tflite

# flexbuffer map anahtarları alfabetik sıralı saklanır
KEYS = sorted(["y_scale", "nms_score_threshold", "max_detections", "x_scale", "w_scale",
               "nms_iou_threshold", "use_regular_nms", "h_scale", "max_classes_per_detection",
               "num_classes", "detections_per_class"])
NEW = {"max_detections": ("<i", 10, 100), "nms_score_threshold": ("<f", 0.3, 0.01)}


def custom_options_offset(buf: bytes) -> tuple[int, int]:
    m = tflite.Model.GetRootAsModel(buf, 0)
    g = m.Subgraphs(0)
    for i in range(g.OperatorsLength()):
        op = g.Operators(i)
        if m.OperatorCodes(op.OpcodeIndex()).CustomCode() == b"TFLite_Detection_PostProcess":
            co = op.CustomOptionsAsNumpy().tobytes()
            start = buf.find(co)
            if start < 0 or buf.find(co, start + 1) >= 0:
                sys.exit("custom options dosyada tek ve bulunabilir değil")
            return start, len(co)
    sys.exit("TFLite_Detection_PostProcess katmanı bulunamadı")


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    buf = bytearray(open(src, "rb").read())
    start, n = custom_options_offset(bytes(buf))
    co = bytes(buf[start:start + n])
    for k in KEYS:  # anahtar adlarının hepsi gerçekten bu katmanda mı
        if k.encode() + b"\x00" not in co:
            sys.exit(f"beklenmeyen ayar düzeni: {k} yok")
    # düzen: ... [11 x 4 bayt değer][11 tip baytı][kök ofseti, kök tipi, kök genişliği]
    if co[-1] != 1 or co[-2] >> 2 != 9 or (co[-2] & 3) != 2:
        sys.exit("kök 4 bayt genişlikte bir map değil")
    values = start + n - 3 - len(KEYS) - 4 * len(KEYS)
    for k, (fmt, old, new) in NEW.items():
        off = values + 4 * KEYS.index(k)
        cur = struct.unpack_from(fmt, buf, off)[0]
        if abs(cur - old) > 1e-6:
            sys.exit(f"{k}: beklenen {old}, dosyada {cur}")
        struct.pack_into(fmt, buf, off, new)
        print(f"{k}: {cur:g} -> {new:g}")
    open(dst, "wb").write(buf)
    print(f"yazıldı: {dst}")


if __name__ == "__main__":
    main()
