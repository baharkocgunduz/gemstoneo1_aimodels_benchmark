[Türkçe](../yolo_takilma.md) | **English**

# Why do YOLO models hang on the board?

T3 Gemstone O1 (TI AM67A / J722S), Edge AI SDK 11.00, `arm-tidl-j722s` 11.0.0, compiler `edgeai-tidl-tools` `11_00_06_00`, INT8.

## Symptom

- YOLOv8n never returns from the first image. There is no error message and the CPU is idle. We waited for more than 12 minutes.
- If the process is killed, the accelerator stays locked. After that no model runs, including SSD, and **only rebooting the board** helps. T3's [object-tracker-o1](https://github.com/t3gemstone/object-tracker-o1) project notes the same lock-up.

## Experiments

| # | Experiment | Result | What it shows |
|---|---|---|---|
| 1 | SSD, then YOLOv8n in the same process | SSD ✅, YOLOv8n ❌ | The board and accelerator work · [log](../../results/diagnostics/yolo_hang/yolov8n_silu_hang.log) |
| 2 | YOLOv8n, YOLOX-s, YOLOv8s, SSD without a reboot (separate processes) | All ❌ | The accelerator was still locked from experiment 1; **this experiment says nothing about the models** |
| 3 | YOLOv8n alone on a freshly booted board | ❌ | The problem is not left over from an earlier process |
| 4 | The same ONNX file on the CPU | ✅ | The model file is sound |
| 5 | TI's YOLOX-s-lite, preinstalled on the board | ✅ about 35 ms | The board setup is sound |
| 6 | YOLOv8n with layer-by-layer tracing (`debug_level=3`) | ✅ plausible output | Every layer can be computed; the hang occurs only in normal mode |
| 7 | YOLOv8n, normal mode with logging (`debug_level=2`) | Layers 0–35 completed, log cut off at layer 36 | See the note below |
| 8 | Small network, **ReLU** | ✅ 10.8 ms | [summary](../../results/diagnostics/yolo_hang/mini_net_results.txt) · [log](../../results/diagnostics/yolo_hang/mini_relu_net.log) |
| 9 | Same network, **SiLU** | ❌ not finished in 60 s | SiLU can be enough to cause a hang · [log](../../results/diagnostics/yolo_hang/mini_silu_net.log) |
| 10 | Same network, **HardSwish** | ✅ 10.9 ms | [log](../../results/diagnostics/yolo_hang/mini_hswish_net.log) |
| 11 | Full YOLOv8n, SiLU → HardSwish, freshly booted board | ❌ first image not finished in 4.5 min | SiLU is not the only explanation · [log](../../results/diagnostics/yolo_hang/yolov8n_hardswish_hang.log) |

Raw logs for experiments 2–7 are not in the repo. Each experiment was run once, except experiment 6, which was run three times.

The small network in 8–10 has 5 convolutions, one residual connection (Add) and an output convolution. Weights and compile settings are identical in all three; only the activation differs. All three give correct results in emulation on the PC (correlation with float ≥ 0.999).

**About experiment 7:** The 36 layers that completed include SiLU layers, so SiLU does not hang everywhere it appears. The log may have been cut off by buffering, so layer 36 cannot be called "the layer that hangs".

## What follows from this?

**Proven**
- YOLOv8n does not run on this board in normal mode.
- SiLU (`Sigmoid` + `Mul` in ONNX) can cause a hang on its own in a suitable structure.
- Removing SiLU does not rescue the full model. Either there is a second trigger, or SiLU is just one of several structures that expose a more general problem.

**Ruled out**
- **NMS:** The official YOLO models were exported without NMS. SSD and YOLOX-lite, which do contain NMS, work.
- **Version mismatch:** The compiler and board versions match in TI's compatibility table. SSD, YOLOX-lite and the ReLU test network, compiled with the same tool, work.
- **Corrupted board firmware:** The C7x firmware is identical to the original backup kept on the board, and the preinstalled TI model works.

**Still open**
- The layer where the hang occurs, and the second trigger.
- How YOLOv8s and YOLOX-s behave alone on a freshly booted board. Both were tried only in the locked state of experiment 2.

## Differences between the working and hanging models

| | TI YOLOX-s-lite ✅ | YOLOX-s / YOLOv8n |
|---|---|---|
| Activation | ReLU, inside the convolution | SiLU: 80 / 57 separate Sigmoid and multiply layers |
| Layers combining two tensors (Eltwise) | 7 | 81 / 63 |
| Convolution, MaxPool and Resize types | same | same |

This table yields the two strongest suspects: SiLU and the large number of Eltwise layers. The second is **a hypothesis that has not been tested**. In the HardSwish version of YOLOv8n the SiLU multiplications are gone, but the residual additions remain.

## Accuracy cost of HardSwish

HardSwish does not fix the hang, and without retraining it also lowers accuracy. PC, float, 1000 images, official COCO evaluation ([data](../../results/diagnostics/yolo_hang/float_map_silu_vs_hardswish.txt)):

| Model | SiLU mAP@0.5:0.95 | HardSwish | Difference |
|---|---|---|---|
| YOLOv8n | 36.1 | 30.3 | −5.8 |
| YOLOv8s | 45.5 | 39.6 | −5.9 |
| YOLOX-s | 41.2 | 37.3 | −3.9 |

## A separate hang while compiling on the PC

YOLOv8 calibration also hung on the PC. TIDL was splitting the box computation at the output into two small subgraphs. Once these 11 nodes were left on the CPU with `deny_list`, a trial compilation with 2 images finished in 51 seconds (`YOLOV8_DECODE_DENY`, [`models.py`](../../scripts/common/models.py)). This is a **separate** problem from the hang on the board and fixing it did not solve that hang.

## What is known on TI's side

- We found no entry in TI's release notes about SiLU hanging on the device. The TIDL 11.2 releases contain two Sigmoid fixes: a wrong scale factor in symmetric quantization (TIDL-12568) and different results between emulation and device on AM62A (TIDL-12954). Neither describes a hang, but they show that the Sigmoid path has changed ([releases](https://github.com/TexasInstruments/edgeai-tidl-tools/releases)).
- There is a [TI forum thread](https://e2e.ti.com/support/microcontrollers/arm-based-microcontrollers-group/arm-based-microcontrollers/f/arm-based-microcontrollers-forum/1685235/am67a-tidl_subgraphrtcreate-hangs-indefinitely-on-am67a-target-beagle-y-ai-for-custom-yolo-style-backbone-no-error-no-crash-log) about a custom YOLO-style model hanging without an error on BeagleY-AI, which uses the same chip. It has not been confirmed to be the same bug.
- For licensing reasons TI does not distribute the ReLU-based "lite" version of YOLOv8 and suggests that users train it themselves ([TI forum](https://e2e.ti.com/support/processors-group/processors/f/processors-forum/1443278/sk-am62a-lp-how-to-run-yolov8-v11-in-this-board)).

## Suggested next steps

1. **Find the layer that hangs:** Scripts that cut YOLOv8n at 6 points are ready (`scripts/debug/bisect_compile.py`, `scripts/board/bisect_as_root.sh`) but have not been run on the board yet.
2. **Try YOLOv8s and YOLOX-s one at a time on a freshly booted board.** Reboot before every attempt.
3. **Try TIDL 11.2.** The board software and the compiler must be updated together. T3's image is built for 11.0, so take a backup first.

## Reproducing with the small network

Experiment 9 is the shortest way to reproduce the hang:

```bash
# PC, in the bench folder
scripts/pc/tidl_exec.sh python3 scripts/debug/make_act_nets.py
scripts/pc/tidl_exec.sh python3 scripts/debug/compile_act_nets.py
bash scripts/board/deploy_to_board.sh gemstone@<BOARD_IP>

# Board (freshly booted). Order: relu_net first, then silu_net
sudo bash /home/gemstone/bench/scripts/board/silu_test_as_root.sh
# after a reboot
sudo bash /home/gemstone/bench/scripts/board/silu_test_as_root.sh hswish_net
```
