[Türkçe](README.md) | **English**

# T3 Gemstone O1 · Object Detection Benchmark

Accuracy and speed of object detection models on the C7x/MMA accelerator of the **T3 Gemstone O1** board (TI AM67A). All models were compiled to INT8 with TIDL, used without any extra training, and measured on the same 1000 COCO val2017 images.

**Summary**

- Five models processed all 1000 images on the board without problems: SSD-MobileNetV2 and TI's ReLU-based YOLOX-lite family (nano, tiny, s, m).
- The best candidate for real-time use is **YOLOX-tiny-lite** (29.0 mAP, 60 FPS). If accuracy comes first, choose **YOLOX-s-lite** (37.3 mAP, 23.5 FPS).
- There are **no** board results for the official YOLOv8n, YOLOv8s and YOLOX-s, which were the original targets: YOLOv8n hangs on the accelerator without an error. What is known and what is still open is described [below](#why-could-yolov8-and-yolox-s-not-be-measured).

## Results

Board, INT8, 1000 images, official COCO evaluation with pycocotools:

| Model | Input | mAP@0.5:0.95 | mAP@0.5 | mAP (small objects) | PC float mAP | INT8 loss | Latency (ms) | FPS | Peak extra RAM (MB) |
|---|---|---|---|---|---|---|---|---|---|
| YOLOX-nano-lite | 416 | 23.0 | 39.5 | 9.9 | 25.9 | 2.9 | 13.5 | 74 | 126 |
| **YOLOX-tiny-lite** | 416 | **29.0** | 46.4 | 13.6 | 31.1 | 2.1 | **16.6** | **60** | 128 |
| SSD-MobileNetV2 | 300 | 28.3 | 45.1 | 3.8 | 29.0 | 0.7 | 18.8 | 53 | 29 |
| **YOLOX-s-lite** | 640 | **37.3** | 56.6 | 22.4 | 38.7 | 1.4 | **42.6** | **23.5** | 220 |
| YOLOX-m-lite | 640 | 42.9 | 61.9 | 25.4 | 45.4 | 2.5 | 86.6 | 11.6 | 454 |
| YOLOv8n, YOLOv8s, YOLOX-s (official) | 640 | not measured | | | 36.1 / 45.5 / 41.2 | | | | |

**Reading the table:**

- **Latency and FPS cover model execution only.** With pre- and post-processing, SSD takes about 33 ms (30 FPS) and YOLOX-s-lite about 57 ms (17 FPS). Camera capture and drawing are not included in those figures either.
- **Tiny vs. SSD:** Speed and average accuracy are close, but tiny is much better on small objects (13.6 vs. 3.8).
- **Float accuracy agrees with TI:** TI publishes 24.8 / 30.5 / 38.3 / 44.4 mAP for the YOLOX-lite family (5000 images). Our float results on 1000 images are 0.4–1.1 points higher.
- **RAM:** Highest extra system memory compared with the state before the model was loaded. Memory reserved for the accelerator is not visible to Linux and is not included.
- **The first INT8 result for SSD was 1.9 mAP.** Asymmetric quantization, uint8 input and a correct detection limit raised it to 28.3: [docs/en/ssd_accuracy.md](docs/en/ssd_accuracy.md).

All numbers: [`results/ssd/summary.csv`](results/ssd/summary.csv), [`results/yolox_lite/summary.csv`](results/yolox_lite/summary.csv). Raw timing measurements for SSD are in the repo. For YOLOX-lite there is only a rounded summary; the raw measurement files are not in the repo.

## Why could YOLOv8 and YOLOX-s not be measured?

The model compiles on the PC without errors and gives correct results in emulation. On the board it waits forever on the first image, reports no error and locks the accelerator. Only a reboot clears the lock.

| | Finding |
|---|---|
| **Proven** | YOLOv8n hangs on its own on a freshly booted board. |
| **Proven** | SiLU alone can be enough to cause a hang: a small test network with identical structure and weights runs with ReLU and HardSwish but hangs with SiLU. |
| **Proven** | SiLU is not the only explanation: the full YOLOv8n with every SiLU replaced by HardSwish also hangs. |
| **Ruled out** | NMS, a broken model file, the board setup and a version mismatch. |
| **Unknown** | The other trigger in the full model, and the exact layer where it hangs. |
| **Expected** | YOLOv8s and YOLOX-s contain the same SiLU structure, so they are expected to hang in the same way. |

Experiments, evidence and suggested next steps: [docs/en/yolo_hang.md](docs/en/yolo_hang.md).

## Advice for deploying models on this board

1. Choose ReLU-based models. TI's "lite" models work on this board. Compilation and emulation on the PC **do not reveal** the hang, so try the architecture on the board before you start training.
2. The compiler version on the PC must match the board's SDK: for SDK 11.00 use `edgeai-tidl-tools` `11_00_06_00`.
3. Use asymmetric quantization for models with depthwise layers (MobileNet): `advanced_options:quantization_scale_type = 4`.
4. For TI's YOLOX-lite models, detection thresholds are read from the `.prototxt` file, not from the compile options. TI's threshold of 0.3 suits live use but is far too high for measuring mAP.
5. Wait at least 2 minutes after the board boots. A run started too early hung because communication with the accelerator could not be established.

## Method

| | |
|---|---|
| Board | T3 Gemstone O1, Ubuntu 22.04, Edge AI SDK 11.00 ([full environment output](results/board_env.txt)) |
| Data | 1000 images from COCO val2017 chosen with a fixed seed (42), 7433 annotations. A separate, non-overlapping list of 100 images for calibration |
| Compilation | INT8, first 50 images of the calibration list × 2 iterations. In YOLOX-lite, a few output layers are 16-bit, following TI's recipe |
| Latency | Only `sess.run()` / `invoke()` for each image, averaged after 20 warm-up runs. FPS = 1000 / mean latency |
| Accuracy | The board writes detections as COCO JSON; mAP is computed on the PC with pycocotools |

Model sources: SSD-MobileNetV2 (MLPerf, TFLite) and the YOLOX-lite models come from the TI model zoo, YOLOv8 from Ultralytics, YOLOX-s from Megvii. Box decoding and NMS run inside the model for SSD and YOLOX-lite (included in latency) and outside it for the official YOLO models.

## Reproducing the results

Setup, compilation and measurement commands: [docs/en/setup_and_run.md](docs/en/setup_and_run.md).

```
docs/           setup, YOLO hang report, SSD accuracy report (English versions in docs/en/)
data/splits/    benchmark (1000) and calibration (100) image lists
scripts/        data · export · compile · board · eval · debug (shared model definitions: common)
results/        measurements, board environment and diagnostic logs
```

COCO images, model weights and compiled models are not in the repo; the scripts recreate them. Code comments and script output are in Turkish.

## License

The code and documents in this repo are released under the [Apache License 2.0](LICENSE). Models, TI tools and COCO data downloaded by the scripts are subject to their own licenses; for example, Ultralytics YOLOv8 is offered under [AGPL-3.0 or a commercial license](https://www.ultralytics.com/license).
