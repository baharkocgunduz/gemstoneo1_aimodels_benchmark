# Teşhis kayıtları (2026-12-13/14)

## silu_hang/ — YOLO modellerinin kartta takılması
- `silu_test_relu_vs_silu.txt`: aynı yapı ve ağırlıklarda küçük test ağı (scripts/debug/make_act_nets.py).
  ReLU OK (10,8 ms), SiLU (Sigmoid+Mul) HANG. Normal modda (debug_level 0), TIDL 11.0 C7x firmware.
- `hswish_test.txt`: aynı ağ HardSwish ile OK (10,9 ms).
- `board_logs/yolov8n_hswish_full_hang_2026-12-14.log`: SiLU→HardSwish çevrilmiş tam YOLOv8n de kartta
  takıldı. IPC/APP init tamamlandı, ilk çıkarım dönmedi. **SiLU tek sebep değil; tam modelde başka bir
  yapı da takılmaya yol açıyor (henüz bulunmadı).**
- `float_map_silu_vs_hardswish.txt`: HardSwish (yeniden eğitimsiz) float doğruluk kaybı 4-6 mAP.
- Ayrı bir durum: açılıştan ~30 sn sonra başlatılan koşuda "IPC: Unable to create TX channels for CPU [c7x_2]"
  hatası alındı ve süreç takıldı. YOLO takılmalarının hiçbirinde bu hata yok. Başlatıcı scriptler artık
  açılıştan 120 sn geçmesini bekliyor.

## ssd_int8/ — SSD-MobileNetV2 INT8 doğruluk kaybı
- Kart = PC emülasyonu (bit düzeyinde aynı skorlar) → sorun kart değil, derleme.
- TIDL 32-bit (float) modu = ONNX/TFLite float (50 görüntüde mAP 34,4 / 34,3) → sorun dönüşüm değil, 8-bit.
- `layer_compare_float_vs_int8_symmetric.txt`: simetrik nicemlemede ilk depthwise bloklarda korelasyon 0,63'e düşüyor.
- `layer_compare_float_vs_int8_asymmetric.txt`: `quantization_scale_type=4` ile aynı katmanlar ≥0,97.
- Sonuç (1000 görüntü, kart, resmi COCO): float 29,0 → INT8 28,3 mAP. Ayrıntı: results/ssd_eval/summary.csv
