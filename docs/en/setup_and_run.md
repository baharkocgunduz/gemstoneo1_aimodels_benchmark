[Türkçe](../kurulum_ve_calistirma.md) | **English**

# Setup and usage

Workflow: prepare and compile the model on the PC → copy it to the board → measure on the board → compute mAP on the PC.

## 1. Board

```bash
sudo apt update && sudo apt install t3-gem-o1-edgeai
sudo nano /boot/uEnv.txt      # append to the "overlays=" line: k3-am67a-t3-gem-o1-edgeai-apps.dtbo
sudo reboot
bash check_env.sh             # scripts/board/check_env.sh; c71_0 and c71_1 must be "running"
```

Source: [T3 Gemstone AI installation page (Turkish)](https://docs.t3gemstone.org/tr/boards/o1/ai/installation.md). Expected output: [`results/board_env.txt`](../../results/board_env.txt).

## 2. Compilation environment on the PC

TI's tools require Ubuntu 22.04 + Python 3.10, so Docker is used. This repo is cloned into TI's folder under the name `bench`, which also makes it visible inside the container (`/home/root/bench`).

```bash
git clone https://github.com/TexasInstruments/edgeai-tidl-tools.git ~/edgeai-tidl-tools
cd ~/edgeai-tidl-tools && git checkout 11_00_06_00
git clone https://github.com/baharkocgunduz/gemstoneo1_aimodels_benchmark.git bench

docker build --build-arg REPO_LOCATION= --build-arg PROXY=none \
  -f scripts/docker/Dockerfile -t edgeai_tidl_tools_x86_ubuntu_22 .

# Persistent container: TI's run_docker.sh opens a new one each time and installed packages are lost
docker run -d --name tidl -w /home/root --shm-size=4096m \
  --mount source=$HOME/edgeai-tidl-tools,target=/home/root,type=bind \
  edgeai_tidl_tools_x86_ubuntu_22 sleep infinity
docker exec -w /home/root tidl bash -lc 'export SOC=am67a && source ./setup.sh'   # once, ~20 min
```

Run the later commands from the `bench` folder with `scripts/pc/tidl_exec.sh <command>`. This script sets the required environment variables, whereas `setup.sh` reinstalls the packages on every call. If the PC has been restarted, run `docker start tidl` first.

| Setup problem | Solution |
|---|---|
| `ReadTimeoutError` or gigabytes of CUDA packages while downloading `torch` | In a copy of the Dockerfile, before the `COPY requirements_pc.txt` line: `ENV PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10 PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu` |
| `onnx-graphsurgeon` in `setup.sh`: `No module named 'numpy'` | `docker exec tidl pip3 install --no-build-isolation "git+https://github.com/NVIDIA/TensorRT@release/8.5#subdirectory=tools/onnx-graphsurgeon"` |

## 3. Data

```bash
bash scripts/data/download_coco_val2017.sh datasets/coco
python3 scripts/data/make_subsets.py --ann datasets/coco/annotations/instances_val2017.json --out data/splits
```

The lists are generated with a fixed seed. To verify, the output of `sha256sum data/splits/benchmark_1000.txt` must start with `e45981daf9a331d7…`.

## 4. Models

**YOLOX-lite** (the model plus an `_eval.prototxt` with thresholds set for measuring mAP):

```bash
bash scripts/export/get_ti_yolox_lite.sh models/onnx nano tiny s m
```

**SSD-MobileNetV2** (the `patch` step needs `pip install tflite`, the last step needs TI's `osrt_model_tools` package):

```bash
bash scripts/export/get_ssd_mobilenetv2.sh
T=models/tflite
scripts/pc/tidl_exec.sh python3 scripts/export/patch_ssd_postprocess.py $T/ssd_mobilenet_v2_300_float.tflite $T/ssd_mobilenet_v2_300_float_maxdet100.tflite
scripts/pc/tidl_exec.sh python3 scripts/export/ssd_uint8_input.py $T/ssd_mobilenet_v2_300_float_maxdet100.tflite $T/ssd_mobilenet_v2_300_maxdet100_u8in.tflite
```

**Official YOLO models** (they [hang](yolo_hang.md) on the board; for diagnosis only). Export them in a separate Python environment so the versions of TI's packages do not change:

```bash
python3 scripts/export/export_yolov8.py
bash scripts/export/export_yolox_s.sh
for m in yolov8n yolov8s yolox_s; do
  scripts/pc/tidl_exec.sh python3 scripts/export/tidl_onnx_fix.py models/onnx/${m}_640.onnx
  scripts/pc/tidl_exec.sh python3 scripts/export/silu_to_hardswish.py models/onnx/${m}_640.onnx models/onnx/${m}_640_hswish.onnx
done
```

`tidl_onnx_fix.py` replaces `Shape` nodes and large MaxPools, which TIDL does not support, with equivalents (output difference 0.0). `models.py` uses the HardSwish files; to compile the original SiLU model, change the `file` field there.

## 5. Compilation

```bash
scripts/pc/tidl_exec.sh python3 scripts/compile/compile_models.py --models ssd_mobilenetv2 yolox_tiny_lite
```

Output is written to `models/artifacts/<model>/`. Compilation is slow because the PC emulates the accelerator: about 6 minutes for SSD and 15–55 minutes for YOLOX-lite, depending on size. All model-specific settings are in [`scripts/common/models.py`](../../scripts/common/models.py).

## 6. Measuring on the board

```bash
# PC
bash scripts/board/deploy_to_board.sh gemstone@<BOARD_IP>

# Board: runs each model in its own process in the background and waits out the 2 minutes after boot by itself
sudo bash /home/gemstone/bench/scripts/board/start_benchmark_as_root.sh ssd_mobilenetv2 yolox_tiny_lite
tail -f /home/gemstone/bench/results/run_yolox_tiny_lite.log
```

If a model hangs, the results of the models after it are invalid; reboot the board.

## 7. mAP

```bash
mkdir -p results/raw && scp "gemstone@<BOARD_IP>:bench/results/raw/*" results/raw/
pip install pycocotools
python3 scripts/eval/eval_map.py        # results/summary.csv
```

For the float reference on the PC, use `run_benchmark.py --cpu-only` for SSD and `scripts/eval/cpu_float_detect.py` for the official YOLO models.

For the YOLOX-lite float reference, do not use the NMS inside the ONNX file: it leaves duplicate boxes for the same object and makes mAP look low (20.4 for YOLOX-s-lite). The float values in the table were measured by cutting the model at its detection heads and decoding the boxes with `yolox` in `postprocess.py`. The script for that measurement is not in the repo.
