**Türkçe** | [English](en/setup_and_run.md)

# Kurulum ve çalıştırma

Akış: PC'de modeli hazırla ve derle → karta kopyala → kartta ölç → PC'de mAP hesapla.

## 1. Kart

```bash
sudo apt update && sudo apt install t3-gem-o1-edgeai
sudo nano /boot/uEnv.txt      # "overlays=" satırının sonuna ekle: k3-am67a-t3-gem-o1-edgeai-apps.dtbo
sudo reboot
bash check_env.sh             # scripts/board/check_env.sh; c71_0 ve c71_1 "running" olmalı
```

Kaynak: [T3 Gemstone AI kurulum sayfası](https://docs.t3gemstone.org/tr/boards/o1/ai/installation.md). Beklenen çıktı: [`results/board_env.txt`](../results/board_env.txt).

## 2. PC'de derleme ortamı

TI araçları Ubuntu 22.04 + Python 3.10 istediği için Docker kullanılıyor. Bu repo TI klasörünün içine `bench` adıyla klonlanıyor, böylece container içinden de görünüyor (`/home/root/bench`).

```bash
git clone https://github.com/TexasInstruments/edgeai-tidl-tools.git ~/edgeai-tidl-tools
cd ~/edgeai-tidl-tools && git checkout 11_00_06_00
git clone https://github.com/baharkocgunduz/gemstoneo1_aimodels_benchmark.git bench

docker build --build-arg REPO_LOCATION= --build-arg PROXY=none \
  -f scripts/docker/Dockerfile -t edgeai_tidl_tools_x86_ubuntu_22 .

# Kalıcı container: TI'ın run_docker.sh'ı her seferinde yenisini açar ve kurulan paketler kaybolur
docker run -d --name tidl -w /home/root --shm-size=4096m \
  --mount source=$HOME/edgeai-tidl-tools,target=/home/root,type=bind \
  edgeai_tidl_tools_x86_ubuntu_22 sleep infinity
docker exec -w /home/root tidl bash -lc 'export SOC=am67a && source ./setup.sh'   # bir kez, ~20 dk
```

Sonraki komutlar `bench` klasöründen `scripts/pc/tidl_exec.sh <komut>` ile çalıştırılır. Bu script gerekli ortam değişkenlerini verir; `setup.sh` ise her çağrıda paketleri baştan kurar. Bilgisayar yeniden başladıysa önce `docker start tidl`.

| Kurulum sorunu | Çözüm |
|---|---|
| `torch` inerken `ReadTimeoutError` ya da GB'larca CUDA paketi | Dockerfile'ın bir kopyasında `COPY requirements_pc.txt` satırından önce: `ENV PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10 PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu` |
| `setup.sh` içinde `onnx-graphsurgeon`: `No module named 'numpy'` | `docker exec tidl pip3 install --no-build-isolation "git+https://github.com/NVIDIA/TensorRT@release/8.5#subdirectory=tools/onnx-graphsurgeon"` |

## 3. Veri

```bash
bash scripts/data/download_coco_val2017.sh datasets/coco
python3 scripts/data/make_subsets.py --ann datasets/coco/annotations/instances_val2017.json --out data/splits
```

Listeler sabit seed ile üretilir. Doğrulama: `sha256sum data/splits/benchmark_1000.txt` çıktısı `e45981daf9a331d7…` ile başlamalı.

## 4. Modeller

**YOLOX-lite** (model ve eşikleri mAP ölçümüne göre ayarlanmış `_eval.prototxt`):

```bash
bash scripts/export/get_ti_yolox_lite.sh models/onnx nano tiny s m
```

**SSD-MobileNetV2** (`patch` adımı `pip install tflite`, son adım TI'ın `osrt_model_tools` paketini ister):

```bash
bash scripts/export/get_ssd_mobilenetv2.sh
T=models/tflite
scripts/pc/tidl_exec.sh python3 scripts/export/patch_ssd_postprocess.py $T/ssd_mobilenet_v2_300_float.tflite $T/ssd_mobilenet_v2_300_float_maxdet100.tflite
scripts/pc/tidl_exec.sh python3 scripts/export/ssd_uint8_input.py $T/ssd_mobilenet_v2_300_float_maxdet100.tflite $T/ssd_mobilenet_v2_300_maxdet100_u8in.tflite
```

**Resmi YOLO'lar** ([takılma sorunu](yolo_takilma.md) nedeniyle yalnızca teşhis için). TI paketlerinin sürümü değişmesin diye export'u ayrı bir Python ortamında yapın:

```bash
python3 scripts/export/export_yolov8.py
bash scripts/export/export_yolox_s.sh
for m in yolov8n yolov8s yolox_s; do
  scripts/pc/tidl_exec.sh python3 scripts/export/tidl_onnx_fix.py models/onnx/${m}_640.onnx
  scripts/pc/tidl_exec.sh python3 scripts/export/silu_to_hardswish.py models/onnx/${m}_640.onnx models/onnx/${m}_640_hswish.onnx
done
```

`tidl_onnx_fix.py`, TIDL'in desteklemediği `Shape` düğümlerini ve büyük MaxPool'ları eşdeğerleriyle değiştirir (çıktı farkı 0,0). `models.py` HardSwish'li dosyaları kullanır; SiLU'lu özgün modeli derlemek için oradaki `file` alanını değiştirin.

## 5. Derleme

```bash
scripts/pc/tidl_exec.sh python3 scripts/compile/compile_models.py --models ssd_mobilenetv2 yolox_tiny_lite
```

Çıktı `models/artifacts/<model>/` altına yazılır. Derleme PC'de hızlandırıcıyı taklit ettiği için yavaştır: SSD yaklaşık 6, YOLOX-lite boya göre 15–55 dakika. Modele özel bütün ayarlar [`scripts/common/models.py`](../scripts/common/models.py) içindedir.

## 6. Kartta ölçüm

```bash
# PC
bash scripts/board/deploy_to_board.sh gemstone@<KART_IP>

# Kart: her modeli ayrı süreçte, arka planda çalıştırır; açılıştan sonra 2 dakikayı kendisi bekler
sudo bash /home/gemstone/bench/scripts/board/start_benchmark_as_root.sh ssd_mobilenetv2 yolox_tiny_lite
tail -f /home/gemstone/bench/results/run_yolox_tiny_lite.log
```

Bir model takılırsa sonraki modellerin sonucu geçersizdir; kartı yeniden başlatın.

## 7. mAP

```bash
mkdir -p results/raw && scp "gemstone@<KART_IP>:bench/results/raw/*" results/raw/
pip install pycocotools
python3 scripts/eval/eval_map.py        # results/summary.csv
```

PC'de float referans için: SSD'de `run_benchmark.py --cpu-only`, resmi YOLO'larda `scripts/eval/cpu_float_detect.py`.

YOLOX-lite float referansında ONNX'in içindeki NMS kullanılmamalı: aynı nesne için kopya kutular bırakıyor ve mAP'i düşük gösteriyor (YOLOX-s-lite'ta 20,4). Tablodaki float değerler, model tespit başlıklarından kesilip kutular `postprocess.py` içindeki `yolox` ile çözülerek ölçüldü. Bu ölçümün scripti repoda yok.
