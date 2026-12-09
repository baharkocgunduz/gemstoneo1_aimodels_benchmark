# 02 · Modelleri ONNX'e çevirme ve TIDL INT8 derleme

**Tarih:** 2026-12-09
**Durum:** devam ediyor (export scriptleri ve kurulum adımları hazır, PC'de kurulum bekleniyor)

Bu adımda hazır modelleri kartın anlayacağı biçime getiriyoruz. Süreç iki aşamalı:

1. **Export:** Her modelin kendi formatındaki dosyası (PyTorch `.pt` / `.pth`) ortak bir formata, **ONNX**'e çevriliyor. ONNX'i, farklı yapay zeka kütüphanelerinin ortak dili gibi düşünebilirsiniz.
2. **Derleme:** TI'ın TIDL aracı ONNX modelini alıyor, 100 kalibrasyon görüntüsünü modelden geçirip her katmandaki sayıların hangi aralıkta değiştiğini öğreniyor. Sonra modeli 8 bitlik tam sayılara (INT8) çevirip kartın hızlandırıcısına özel bir dosya hazırlıyor.

---

## 2.1 Hangi model nereden geliyor?

| Model | Kaynak | Giriş boyutu | Format |
|---|---|---|---|
| YOLOv8n | Ultralytics resmi ağırlık `yolov8n.pt` | 640×640 | ONNX |
| YOLOv8s | Ultralytics resmi ağırlık `yolov8s.pt` | 640×640 | ONNX |
| YOLOX-s | Megvii resmi ağırlık `yolox_s.pth` (release 0.1.1rc0) | 640×640 | ONNX |
| SSD-MobileNetV2 | TensorFlow Object Detection API'nin COCO modeli (TI model zoo'daki `ssd_mobilenet_v2_300_float.tflite`, MLPerf sürümü) | 300×300 | TFLite |

Hiçbir modele ek eğitim yapılmıyor.

**SSD-MobileNetV2 neden TFLite?** _(Bahar'ın kararı, 2026-12-09)_ Bu modelin orijinali TensorFlow ile eğitilmiş. Resmi ağırlıklarla ve ek eğitim yapmadan kullanılabilen, TIDL'in de hazır desteklediği sürümü TFLite formatında. ONNX'e zorla çevirmek ek hata riski getiriyor. Kartta TFLite çalıştırıcısı (`tflite_runtime 2.12` + TIDL delegate) zaten kurulu. İki format da aynı TIDL derleyicisini ve aynı hızlandırıcıyı kullandığı için "sadece model" gecikme ölçümü karşılaştırılabilir kalıyor.

## 2.2 Export kararları

- **NMS ve kutu çözümleme modelin dışında.** NMS, aynı nesne için üretilen üst üste binen kutulardan en iyisini seçme işi. YOLO modellerinde bu adım modelin dışında bırakılıyor, CPU'da ayrıca yapılacak. Böylece her modelde "sadece model" süresi aynı tanımla ölçülüyor. SSD'nin TFLite sürümünde son işlem katmanı modelin içinde geliyor. Bu fark sonuçlarda not edilecek.
- **opset 11.** ONNX'in sürüm numarası. TIDL'in sorunsuz desteklediği sürümlerden biri.
- **Sabit giriş boyutu.** TIDL değişken boyutlu girişle çalışmıyor.

Scriptler:
- `scripts/export/export_yolov8.py`: YOLOv8n ve YOLOv8s
- `scripts/export/export_yolox_s.sh`: YOLOX-s

## 2.3 Derleme aracı kurulumu (PC)

Kart SDK 11.00 kullandığı için `edgeai-tidl-tools` aracının **`11_00_06_00`** tag'i kurulacak (ayrıntı: journal/01, bölüm 1.3).

### Neden Docker?

PC'de **Ubuntu 24.04** var. TI aracı yalnızca **Ubuntu 22.04 + Python 3.10** üzerinde test edilmiş. Docker, bilgisayarın içinde ayrı ve kapalı bir Ubuntu 22.04 ortamı açmamızı sağlıyor. Böylece ana sisteme dokunmadan, TI'ın beklediği ortamı birebir kurmuş oluyoruz. TI de kurulum için Docker'ı öneriyor.

### Klasör düzeni

TI'ın Docker scripti, container'ın içine sadece `edgeai-tidl-tools` klasörünü taşıyor (container içinde `/home/root` olarak görünüyor). Bu yüzden benchmark reposunu **onun içine**, `bench` adıyla klonluyoruz. Böylece container içinden hem araca hem de bizim scriptlerimize ve verimize erişilebiliyor:

```
~/edgeai-tidl-tools/           (TI aracı, tag 11_00_06_00)  -> container içinde /home/root
└── bench/                      (bu repo)                     -> container içinde /home/root/bench
    ├── datasets/coco/          (COCO val2017, git'e girmez)
    └── models/                 (ONNX/TFLite ve derlenmiş modeller, git'e girmez)
```

### Komutlar (PC, bir kerelik)

```bash
# 1) Docker kurulu değilse
sudo apt update && sudo apt install -y docker.io git wget unzip
sudo systemctl enable --now docker

# 2) TI aracını doğru sürümde indir
cd ~
git clone https://github.com/TexasInstruments/edgeai-tidl-tools.git
cd edgeai-tidl-tools
git checkout 11_00_06_00

# 3) Bu repoyu içine klonla
git clone https://github.com/baharkocgunduz/gemstoneo1_aimodels_benchmark.git bench

# 4) Docker imajını hazırla (Ubuntu 22.04 içeren imaj, birkaç dakika sürer)
source ./scripts/docker/setup_docker.sh
source ./scripts/docker/build_docker.sh
```

> TI dokümanındaki `REPO_LOCATION` ve `PROXY` değişkenleri TI'ın şirket içi ağı için. Bizim **ayarlamamamız** gerekiyor.

### Her çalışmada (container'a girip ortamı yükleme)

```bash
cd ~/edgeai-tidl-tools
source ./scripts/docker/run_docker.sh      # container'a girer

# --- bundan sonrası container içinde ---
export SOC=am67a
source ./setup.sh                           # ilk seferde araçları indirir, uzun sürebilir
```

`setup.sh` her container açılışında tekrar çalıştırılmalı.

### Kurulumu doğrulama

```bash
# container içinde
mkdir -p build && cd build && cmake ../examples && make -j2 && cd ..
source ./scripts/run_python_examples.sh
```

Bu komutlar TI'ın örnek modellerini derleyip PC'de çalıştırıyor. Hatasız biterse araç çalışıyor demektir. Sonuçlar `model-artifacts/` ve `output_images/` klasörlerine düşüyor.

### Veri seti (container içinde)

```bash
cd /home/root/bench
bash scripts/data/download_coco_val2017.sh datasets/coco
python3 scripts/data/make_subsets.py --ann datasets/coco/annotations/instances_val2017.json --out data/splits
```

Bu komutlar 1. adımın kalan işini tamamlıyor. Oluşan `data/splits/` klasörü repoya gönderilecek. Böylece herkes aynı listeyle çalışıyor.

## Karşılaşılan sorunlar

| Sorun | Neden | Çözüm |
|---|---|---|
| | | |
