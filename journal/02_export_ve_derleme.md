# 02 · Modelleri ONNX'e çevirme ve TIDL INT8 derleme

**Tarih:** 2026-12-09
**Durum:** tamamlandı ✅ (2026-12-12). Dört model INT8 olarak derlendi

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
- `scripts/export/get_ssd_mobilenetv2.sh`: SSD-MobileNetV2 TFLite dosyasını TI model zoo'dan indirir. Aynı dosyayı TI'ın kendi örneği de (`od-tfl-ssd_mobilenet_v2_300_float`) kullanıyor.

## 2.2.1 Her modelin görüntü hazırlama şekli

Modeller eğitilirken görüntüler belli bir şekilde hazırlanmış. Benchmark'ta da birebir aynı şekilde hazırlamazsak doğruluk gereksiz yere düşer. Tüm ayarlar tek bir dosyada, `scripts/common/preprocess.py` içinde duruyor. Hem PC'deki derleme hem de karttaki benchmark bu dosyayı kullanıyor.

| Model | Renk sırası | Boyutlandırma | Piksel değerleri |
|---|---|---|---|
| YOLOv8n/s | RGB | Oran korunur, 640'a sığdırılır, boşluklar griyle (114) ortalanarak doldurulur | 0–1 arası (÷255) |
| YOLOX-s | BGR | Oran korunur, 640'a sığdırılır, boşluk sağ ve alt kenarda (114) | 0–255, olduğu gibi |
| SSD-MobileNetV2 | RGB | Doğrudan 300×300 (oran bozulur, model böyle eğitilmiş) | −1 ile +1 arası |

SSD'nin ayarları TI'ın `model_configs.py` dosyasındaki tanımla karşılaştırıldı ve aynı olduğu doğrulandı: mean 127.5, scale 1/127.5, oran korunmadan boyutlandırma. Bu modelin çıktısı TFLite'ın kendi son işlem katmanından geliyor. Kutular 0–1 arası (y1, x1, y2, x2) olarak, sınıflar da 90'lık COCO numaralandırmasıyla veriliyor.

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

### Kurulum günlüğü (2026-12-09) ve TI'ın standart kurulumundan farklar

Kurulum Bahar'ın bilgisayarında (Ubuntu 24.04, 12 çekirdek, 15 GB RAM, Docker 29.9.3) yapıldı.

- `~/edgeai-tidl-tools` klasörü zaten vardı ve tam olarak `11_00_06_00` tag'indeydi, üzerinde değişiklik yoktu. O kullanıldı. **TI'ın dosyalarında hiçbir değişiklik yapılmadı.**
- Kullanıcı `docker` grubunda olduğu için Docker komutları `sudo` olmadan çalıştırıldı. `setup_docker.sh` atlandı, çünkü bu script sadece Docker'ı kuruyor.
- `REPO_LOCATION` ve `PROXY` boş bırakıldı (TI şirket içi ayarları).
- **İnternet sorunu:** İlk iki imaj oluşturma denemesi, `torch` paketi (555 MB) inerken zaman aşımıyla yarıda kaldı:
  `ReadTimeoutError: HTTPSConnectionPool(host='files.pythonhosted.org', port=443): Read timed out.`
  Bu bir ayar hatası değil, bağlantının yavaş olmasından kaynaklandı (~20–45 KB/s).
- **Çözüm (TI Dockerfile'ının bir kopyası):** Dockerfile `~/tidl_setup_logs/Dockerfile.pip_retry` adıyla kopyalandı. Kopyaya, `COPY requirements_pc.txt` satırından önce tek bir satır eklendi:
  ```
  ENV PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10 PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu
  ```
  - İlk iki değer, pip'in yavaş bağlantıda pes etmeden önce daha uzun beklemesini ve daha çok denemesini sağlıyor.
  - Üçüncü değer `torch`'un sadece CPU sürümünü indiriyor. Normal sürümle birlikte birkaç GB'lık NVIDIA (CUDA) ekran kartı paketleri geliyor. Biz TIDL'in CPU araçlarını kullandığımız için bunlara ihtiyacımız yok. Derleme sonuçlarını bu değişiklik etkilemiyor.
- Bahar'ın isteğiyle 16:06'da tüm işlemler durduruldu. Daha stabil bir internetle devam edilecek. Hiçbir şey silinmedi. Docker'ın daha önce indirdiği kısımlar ve yarım kalan `val2017.zip` (22 MB / ~780 MB) duruyor. İkisi de kaldığı yerden devam edecek.

### Kurulumun tamamlanması (2026-12-11)

Daha stabil bir bağlantıyla (PyPI ~1.3 MB/s, COCO ~0.6 MB/s) kaldığımız yerden devam edildi:

| Adım | Süre | Sonuç |
|---|---|---|
| Docker imajı (5. deneme, CPU torch) | 26 dk | `edgeai_tidl_tools_x86_ubuntu_22`, 5.82 GB. `torch-2.14.1+cpu` indi, hiç NVIDIA paketi inmedi |
| COCO val2017 | 18 dk | 5000 görüntü ve etiketler |
| Alt kümeler | <1 dk | 1000 benchmark (7433 etiket) + 100 kalibrasyon, sha256 `e45981daf9a331d7` |
| `setup.sh` (SOC=am67a) | 22 dk | Başarılı (bir alt adım için aşağıdaki nota bakın) |

**Kalıcı container (`tidl`):** TI'ın `run_docker.sh` scripti her çalıştırmada yeni bir container açıyor. `setup.sh`'ın kurduğu paketler (onnxruntime_tidl, tflite_runtime, tvm, dlr) container'ın kendi içine yazılıyor. Container kapanınca bu paketler de siliniyor. Bu yüzden `tidl` adında, silinmeyen bir container oluşturuldu. `~/edgeai-tidl-tools` klasörü container'ın içinde `/home/root` olarak görünüyor.

```bash
docker start tidl                 # bilgisayar yeniden başladıysa
docker exec -it tidl bash         # container'a gir
# DİKKAT: setup.sh her çağrıldığında TI paketlerini yeniden indirip kuruyor (~8 dk).
# Ortam değişkenleri için setup.sh yerine yardımcı script kullanılıyor (aşağıya bakın).
```

**`setup.sh` içinde çıkan küçük hata:** NVIDIA'nın `onnx-graphsurgeon` paketi kurulurken `ModuleNotFoundError: No module named 'numpy'` hatası verdi. Bunun sebebi, pip'in paketi derlerken numpy'nin olmadığı ayrı ve boş bir ortam kullanması. Aynı sürüm `pip install --no-build-isolation` ile ayrıca kuruldu. Bu seçenek, pip'in mevcut ortamdaki numpy'yi kullanmasını sağlıyor. Şu an `onnx_graphsurgeon 0.3.26` yüklü.

**Doğrulama çıktısı:**
```
TIDL_TOOLS_PATH=/home/root/tools/AM67A/tidl_tools
libtidl_onnxrt_EP.so  libtidl_tfl_delegate.so  libvx_tidl_rt.so  ti_cnnperfsim.out  device_config.cfg ...
onnxruntime 1.15.0 ['TIDLExecutionProvider', 'TIDLCompilationProvider', 'CPUExecutionProvider']
tflite ok
onnx_graphsurgeon 0.3.26
torch 2.14.1+cpu
```
Listede `TIDLCompilationProvider` görünüyor. Bu, modelleri AM67A için derleyebileceğimiz anlamına geliyor.

**Devam komutları (2026-12-09'da yazıldı, artık tamamlandı):**

```bash
# 1) İmaj (CPU torch ile)
cd ~/edgeai-tidl-tools
docker build --build-arg REPO_LOCATION= --build-arg PROXY=none \
  -f ~/tidl_setup_logs/Dockerfile.pip_retry -t edgeai_tidl_tools_x86_ubuntu_22 . 2>&1 | tee ~/tidl_setup_logs/docker_build_try5.log
grep -E 'torch-|nvidia-' ~/tidl_setup_logs/docker_build_try5.log   # "+cpu" görünmeli, nvidia- olmamalı

# 2) TI kurulumu (container içinde)
docker run --rm -w /home/root --shm-size=4096m \
  --mount source=$HOME/edgeai-tidl-tools,target=/home/root,type=bind \
  edgeai_tidl_tools_x86_ubuntu_22 bash -lc 'export SOC=am67a && source ./setup.sh'

# 3) COCO (kaldığı yerden) ve alt kümeler
cd ~/edgeai-tidl-tools/bench
bash scripts/data/download_coco_val2017.sh datasets/coco
python3 scripts/data/make_subsets.py --ann datasets/coco/annotations/instances_val2017.json --out data/splits
```

### Veri seti (container içinde)

```bash
cd /home/root/bench
bash scripts/data/download_coco_val2017.sh datasets/coco
python3 scripts/data/make_subsets.py --ann datasets/coco/annotations/instances_val2017.json --out data/splits
```

Bu komutlar 1. adımın kalan işini tamamlıyor. Oluşan `data/splits/` klasörü repoya gönderilecek. Böylece herkes aynı listeyle çalışıyor.

### Export sonuçları (2026-12-11)

Export işlemi ayrı ve geçici bir container'da yapıldı (`docker run --rm`, torch CPU sürümü). Böylece TI'ın `tidl` container'ındaki paket sürümleri değişmedi.

| Dosya | Boyut | Giriş | Çıkış |
|---|---|---|---|
| `yolov8n_640.onnx` | 12.8 MB | `images` [1,3,640,640] | `output0` [1,84,8400] |
| `yolov8s_640.onnx` | 44.8 MB | `images` [1,3,640,640] | `output0` [1,84,8400] |
| `yolox_s_640.onnx` | 35.9 MB | `images` [1,3,640,640] | `output` [1,8400,85] |
| `ssd_mobilenet_v2_300_float.tflite` | 67.4 MB | [1,300,300,3] float32 | TFLite_Detection_PostProcess (4 tensör) |

Çıkışların anlamı:
- YOLOv8: 8400 aday kutu × (4 kutu koordinatı + 80 sınıf skoru).
- YOLOX: 8400 aday × (4 kutu + 1 "nesne var mı" skoru + 80 sınıf). YOLOX'ta kutular henüz çözülmemiş, yani ızgara konumuna göre ham değerler halinde geliyor.
- Üç ONNX modelde de NMS modelin dışında. Bu adımlar benchmark scriptinde CPU'da yapılacak.

**YOLOX export'unda çıkan hatalar ve çözümleri** (YOLOX'un resmi kodu yeni kütüphane sürümlerinden daha eski):

| Hata | Neden | Çözüm |
|---|---|---|
| `AssertionError: torch is required for pre-compiling ops` | Yeni setuptools, `pip install -e .` kurulumunu ayrı ve boş bir ortamda yapıyor, orada torch yok | Paket kurulmadı, YOLOX klasörü `PYTHONPATH`'e eklendi. Export için bu yeterli |
| `AttributeError: module 'torch.onnx' has no attribute '_export'` | Bu fonksiyon torch 2.14'te kaldırılmış | YOLOX'un koduna dokunmadan, çağrı `torch.onnx.export(..., dynamo=False)` fonksiyonuna yönlendirildi. Bu, klasik ONNX exporter'ı (ultralytics de aynısını kullanıyor) |
| `No module named 'onnxruntime'` (onnxsim adımı) | onnxsim sadeleştirmeyi doğrulamak için onnxruntime'a ihtiyaç duyuyor | Kurulum listesine onnxruntime eklendi. YOLOX'un scripti bu hatayı yutup "başarılı" yazdığı için, ONNX dosyasının gerçekten oluştuğu ayrıca kontrol ediliyor |

Düzeltmeler `scripts/export/export_yolox_s.sh` içine işlendi.

## 2.4 Derleme

Script: `scripts/compile/compile_models.py`, container içinde ve `/home/root/bench` klasöründe çalıştırılıyor.

```bash
pip install "ultralytics>=8.3,<9" onnx onnxsim        # sadece export için
python3 scripts/export/export_yolov8.py
bash    scripts/export/export_yolox_s.sh
bash    scripts/export/get_ssd_mobilenetv2.sh
python3 scripts/compile/compile_models.py             # 4 modeli sırayla derler
```

Derleme ayarları:

| Ayar | Değer | Anlamı |
|---|---|---|
| `tensor_bits` | 8 | INT8 |
| `advanced_options:calibration_frames` | 50 (önce 100'dü, 2026-12-12'de düşürüldü) | Kalibrasyonda kullanılan görüntü sayısı |
| `advanced_options:calibration_iterations` | 2 (önce 5'ti) | Kalibrasyonun kaç tur tekrarlanacağı |
| `accuracy_level` | 1 | Kalibrasyonda ek ince ayar (TI varsayılanı) |

Çıktı: `models/artifacts/<model>/`. Bu klasörler ve model dosyaları karta kopyalanacak.

### TIDL uyumluluk düzeltmeleri (2026-12-11)

YOLOv8n'in ilk iki derleme denemesinde TIDL iki yapıyı tanımadı. İkisi de modelin hesapladığı sonucu değiştirmeden dönüştürüldü (`scripts/export/tidl_onnx_fix.py`, üç ONNX modele uygulandı):

1. **5×5 MaxPool → art arda iki 3×3 MaxPool.** YOLOv8'in SPPF bloğundaki 5×5 MaxPool'u TIDL desteklemiyor. Art arda iki 3×3 MaxPool (stride 1) matematiksel olarak 5×5 ile aynı sonucu veriyor.
2. **`Shape` düğümü → sabit değer.** Çıkıştaki kutu hesaplama kısmında kalan bir `Shape` düğümü, onnxsim ile sabit bir sayıya çevrildi. Giriş boyutu sabit olduğu için bu güvenli.

Düzeltilmiş modellerin çıktısı orijinallerle birebir aynı (en büyük fark 0.0).

YOLOX'un SPP bloğundaki 9×9 ve 13×13 MaxPool'lar da aynı şekilde 4 ve 6 tane 3×3'e bölünüyor.

**Sıralama (yeni bir makinede):** export → `tidl_onnx_fix.py` → derleme

```bash
scripts/pc/tidl_exec.sh python3 scripts/export/tidl_onnx_fix.py \
    models/onnx/yolov8n_640.onnx models/onnx/yolov8s_640.onnx models/onnx/yolox_s_640.onnx
scripts/pc/tidl_exec.sh python3 scripts/compile/compile_models.py
```

`compile_models.py` dosyasına iki iyileştirme eklendi:
- **Boyut bilgisi:** Derlemeden önce boyut bilgisi ONNX dosyasına yazılıyor (`onnx.shape_inference`). Bu yapılmazsa TIDL her katmanı "Unknown input dimension" diye reddediyor ve hiçbir katman hızlandırıcıya gitmiyor.
- **Sessiz başarısızlık kontrolü:** Derleme "başarılı" görünüp hiçbir katmanı TIDL'e vermemiş olabiliyor. Bu durumda `.bin` dosyası oluşmuyor, script de artık bu durumda hata veriyor.

### Derleme durumu (2026-12-11 19:05, durduruldu)

Derleme beklenenden yavaş çıktı. TIDL kalibrasyonu PC'de tek çekirdekle, hızlandırıcıyı taklit ederek çalışıyor (100 görüntü × 5 tur = model başına 500 çalıştırma). Dört model paralel başlatıldı, sonra Bahar'ın isteğiyle ara verildi. Hiçbiri tamamlanmadı. TIDL kalibrasyonu yarıda kalınca devam edemiyor, bu yüzden bir dahaki sefere baştan derlenecekler.

| Model | Çalıştığı süre | Hızlandırıcıya (C7x) giden / CPU'da kalan işlem | Alt grafik | Kaldığı yer |
|---|---|---|---|---|
| YOLOv8n | 27 dk | 235 / 2 | 3 | 1. alt grafiğin kalibrasyonu |
| YOLOv8s | ~6 dk | 235 / 2 | 3 | 1. alt grafiğin kalibrasyonu |
| YOLOX-s | ~6 dk | 280 / 4 | 1 | kalibrasyon başında |
| SSD-MobileNetV2 | ~5 dk | 104 / 0 | 1 | ilk kalibrasyon turu, 83/100 |

Yorum: Dört modelin de neredeyse tamamı hızlandırıcıda çalışacak. YOLOv8'de CPU'da kalan işlemlerden biri, kutu hesaplamasındaki iki değişkenli bir çıkarma (`/model.22/Sub_1`). TIDL bu tür çıkarmayı desteklemiyor, ama işlem çok küçük.

**Yeniden başlatma (Bahar'ın bilgisayarında):**
```bash
docker start tidl        # bilgisayar yeniden başladıysa
cd ~/edgeai-tidl-tools/bench
scripts/pc/tidl_exec.sh python3 scripts/compile/compile_models.py --models ssd_mobilenetv2
# diğerleri: --models yolov8n / yolov8s / yolox_s (ayrı terminallerde paralel çalıştırılabilir)
```
`tidl_exec.sh`, `setup.sh`'ı çağırmadan onun ayarladığı ortam değişkenleriyle container içinde komut çalıştırıyor. Bunun sebebi, `setup.sh`'ın her çağrıldığında TI paketlerini yeniden indirip kurması (~8 dk).

`tidl_onnx_fix.py`, `scripts/pc/tidl_exec.sh` ve `compile_models.py` iyileştirmeleri 2026-12-12'de repoya eklendi.

**2026-12-12:** Bilgisayar yeniden başladığı için önce `docker start tidl` çalıştırıldı. Dört derleme aynı ayarlarla (100 görüntü × 5 tur) yeniden, paralel olarak başlatıldı.

### YOLOv8 derlemesinin takılması ve çözümü (2026-12-12)

**Sonuçlar:**
- ✅ **SSD-MobileNetV2:** 14 dk, 104/104 düğüm hızlandırıcıda, tek alt grafik. Derlenmiş ağ 18.5 MB.
- ✅ **YOLOX-s:** 89 dk, 284 düğümün 280'i hızlandırıcıda, tek alt grafik. Derlenmiş ağ 11.3 MB. CPU'da kalan 4 düğüm büyük ihtimalle giriş kısmındaki "Focus" bloğunun 2 adımlı dilimleme (Slice) işlemleri. TIDL bu dilimlemeyi desteklemiyor.
- ⚠️ **YOLOv8n ve YOLOv8s:** 2.5 saatten fazla, ilk alt grafiğin kalibrasyonunda ilerlemeden bekledi.

**Teşhis:** YOLOv8n sadece 2 görüntü × 1 turla ayrı bir klasöre derlendi. Bu deneme de 30 dakika boyunca aynı noktada kaldı, yani sorun yavaşlık değil, takılmaydı. TIDL, YOLOv8'in çıkışındaki kutu koordinatı hesabını (dist2bbox: Slice/Sub/Add/Div/Concat) ve sınıf skorlarının Sigmoid'ini iki küçük ayrı alt grafik olarak hızlandırıcıya almıştı. Takılma bu alt grafiklerin işlendiği yerde oluyordu. YOLOX'ta bu hesap modelin dışında kaldığı için orada sorun çıkmadı.

**Çözüm:** Bu 11 düğüm, TIDL'in `deny_list:layer_name` ayarıyla CPU'da bırakıldı (`scripts/common/models.py` → `YOLOV8_DECODE_DENY`):
`/model.22/` altındaki Slice, Slice_1, Sub, Add_1, Add_2, Div_1, Sub_1, Concat_2, Mul_2, Sigmoid, Concat_3

- 2 görüntülük deneme bu ayarla **51 saniyede** bitti.
- Yeni düğüm dağılımı (YOLOv8n): **226 hızlandırıcıda, 11 CPU'da, tek alt grafik**. Önceki dağılım 235/2 ve 3 alt grafikti.
- Takılan iki derleme durduruldu (kayıtları `compile_yolov8n_hung.log` ve `compile_yolov8s_hung.log` adıyla saklandı). YOLOv8n ve YOLOv8s, 16:40'ta tam ayarla (100 görüntü × 5 tur) yeniden başlatıldı.

**Ölçümlere etkisi:** CPU'da kalan işlemler 8400 kutu için basit aritmetik. Kartta bunlar ARM çekirdeğinde çalışacak ve YOLOv8'in "sadece model" süresine dahil olacak, çünkü `sess.run()` içinde gerçekleşiyorlar. Sonuç tablosunda bu not olarak belirtilecek.

### Kalibrasyon ayarının düşürülmesi (2026-12-12, Bahar'ın kararı)

YOLOv8'lerin takılma sorunu çözüldükten sonra bile 100 görüntü × 5 tur ayarıyla derleme çok yavaş ilerledi. YOLOv8n'in ilk turu ~32 dk sürdü. YOLOv8s bu hızla geceye sarkacaktı.

Neden bu kadar yavaş:
- PC'de TIDL, kartın C7x hızlandırıcısını yazılımla ve bit düzeyinde birebir taklit ediyor. Her model için de tek çekirdek kullanıyor.
- TI'ın kendi örneklerinde varsayılan ayar **2 görüntü × 5 tur** (`examples/osrt_python/common_utils.py`). Bizim 100 görüntü seçimimiz bunun 50 katı iş demekti.
- Bunun internetle bir ilgisi yok, derleme çevrimdışı çalışıyor.

**Karar:** Dört model de **en baştan, aynı ayarla, 50 görüntü × 2 tur** ile yeniden derlenecek. Böylece karşılaştırma adil kalıyor. Kalibrasyon görüntüleri `calib_100.txt` listesinin ilk 50'si. Bu görüntülerin hiçbiri benchmark'ta kullanılmıyor. `compile_models.py` dosyasında varsayılan değerler buna göre değiştirildi. INT8 kalibrasyonunda 25–50 görüntü genelde yeterli kabul ediliyor.

Önceki 100 × 5 ayarıyla derlenen SSD (14 dk) ve YOLOX-s (89 dk) sonuçlarının üzerine yazıldı.

### ✅ Derleme sonuçları (50 görüntü × 2 tur, 2026-12-12)

Dört model paralel derlendi (17:45'te başladı), hepsi hatasız:

| Model | Derleme süresi | Hızlandırıcı (C7x) / CPU düğüm | Alt grafik | Derlenmiş ağ |
|---|---|---|---|---|
| SSD-MobileNetV2 | 6 dk | 104 / 0 | 1 | 18.5 MB |
| YOLOX-s | 33 dk | 280 / 4 | 1 | 11.3 MB |
| YOLOv8n | 37 dk | 226 / 11 | 1 | 5.3 MB |
| YOLOv8s | 53 dk | 226 / 11 | 1 | ~13 MB |

- Her model **tek alt grafikle** derlendi, yani ağın neredeyse tamamı tek seferde hızlandırıcıda çalışacak.
- CPU'da kalanlar: YOLOv8'de çıkıştaki kutu hesabı ve sigmoid (`deny_list`), YOLOX'ta girişteki Focus dilimlemesi.
- Karta gidecekler: Her model için `models/artifacts/<model>/` klasörü (tempDir hariç, model başına 5–18 MB) ve ilgili `.onnx` / `.tflite` dosyası.

## Karşılaşılan sorunlar

| Sorun | Neden | Çözüm |
|---|---|---|
| Her terminal açılışında Label Studio başlıyordu | `~/.bashrc` dosyasının ilk 6 satırında eski bir otomatik başlatma komutu vardı | Satırlar silinmedi, başlarına `#` konarak etkisiz hale getirildi. Yedek: `~/.bashrc.yedek` |
| Private repo PC'ye klonlanamadı | Terminalde GitHub giriş bilgisi yoktu | Bahar kendi terminalinde klonladı (kullanıcı adı + token) |
| Docker imajı oluşturulurken `ReadTimeoutError` hatası | Yavaş internet, `torch` indirmesi zaman aşımına uğradı | pip için daha uzun bekleme süresi ve tekrar ayarı, CPU sürümü torch (yukarıya bakın) |
| `setup.sh` her çağrıldığında kurulumu baştan yapıyor (~8 dk) | Script ortam değişkenlerini ayarlamanın yanında paketleri de yeniden kuruyor | `setup.sh` yerine ortam değişkenlerini doğrudan veren `tidl_exec.sh` kullanıldı |
| TIDL 5×5 MaxPool ve `Shape` düğümünü desteklemiyor | TIDL katman desteği sınırlı | Eşdeğer dönüşümler (`tidl_onnx_fix.py`), çıktı farkı 0 |
| Derleme çok yavaş (model başına 30 dk – 2.5 saat tahmini) | Kalibrasyon PC'de tek çekirdekle, hızlandırıcı taklit edilerek yapılıyor | 4 model paralel derlendi (12 çekirdek) |
| YOLOv8 kalibrasyonu takılıyordu | TIDL, kutu çözme hesabını iki küçük alt grafiğe bölüyordu | Bu 11 düğüm `deny_list` ile CPU'da bırakıldı, deneme 51 sn'de bitti |
| COCO çok yavaş iniyordu (~20–45 KB/s) | Yavaş bağlantı ve aynı anda süren Docker indirmesi | Duraklatıldı, Docker bitince `wget -c` ile kaldığı yerden devam edecek |
