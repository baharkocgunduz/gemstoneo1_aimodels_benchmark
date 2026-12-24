[Türkçe](../ssd_dogruluk.md) | **English**

# SSD-MobileNetV2: INT8 accuracy from 1.9 to 28.3 mAP

The first build ran fast on the board but detected almost nothing correctly. Three changes brought the accuracy close to the float level (29.0).

| # | Change (added to the previous row) | mAP@0.5:0.95 | mAP@0.5 | Latency (ms) |
|---|---|---|---|---|
| 1 | Original model settings | 1.9 | 3.2 | 13.8 |
| 2 | Detection limit per image 10 → 100, confidence threshold 0.3 → 0.01 | 3.2 | 6.0 | 18.7 |
| 3 | uint8 input, normalization inside the model | 15.9 | 26.5 | 18.4 |
| 4 | **Asymmetric quantization** | **28.3** | **45.1** | **18.8** |
| | Reference: PC, float | 29.0 | 45.7 | |

Board, 1000 images. Data: [`results/ssd/`](../../results/ssd/).

## Why did this happen?

**Detection limit.** The original TFLite file returns at most 10 detections per image. COCO evaluation also uses low-confidence detections, so the score comes out artificially low. The limit is read from inside the model file, so it was changed there (`patch_ssd_postprocess.py`). The 5 ms increase in latency comes from processing more boxes inside the model.

**Input.** The model expected floating-point input between −1 and +1. As in TI's example, the model now takes raw 0–255 pixels and does the normalization itself (`ssd_uint8_input.py`).

**Quantization.** The source of the problem was found by measurement:

- The board and the PC emulation give the same scores, so the board computes correctly.
- TIDL's 32-bit mode matches float accuracy (34.4 / 34.3 on 50 images), so the model conversion is correct. The loss appears when going down to 8 bits.
- A layer-by-layer comparison shows that the degradation starts at the first depthwise layer:

| Layer output | Correlation with float, symmetric | Asymmetric |
|---|---|---|
| 1 (first convolution) | 0.999 | 0.995 |
| 2 (first depthwise) | **0.859** | 0.995 |
| 3 | **0.629** | 0.975 |
| 4 | 0.683 | 0.992 |

The likely explanation is a known weakness of MobileNetV2: value ranges differ widely between channels in depthwise layers. Symmetric quantization leaves half of the 8-bit range unused for ReLU6 outputs, which are never negative. With the asymmetric setting, each tensor has its own lower and upper bound. All layers: [`results/diagnostics/ssd_int8/`](../../results/diagnostics/ssd_int8/).

## What did not work

- **16-bit compilation:** The compiler crashed.
- **Longer calibration** (100 images × 5 iterations, symmetric): 20.4 mAP on 50 images, compared with 24.1 for 50 × 2. The amount of calibration was not the problem.
