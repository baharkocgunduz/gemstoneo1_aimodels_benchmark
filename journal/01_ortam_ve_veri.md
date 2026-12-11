# 01 · Ortam ve veri seti hazırlığı

**Tarih:** 2026-12-09
**Durum:** tamamlandı ✅

Bu adımın amacı üç şey:

1. Kartın yapay zeka modellerini çalıştırabilecek durumda olduğundan emin olmak.
2. PC'de modelleri kart için derleyecek araçları kurmak.
3. Benchmark ve kalibrasyon için görüntü listelerini sabitlemek.

---

## 1.1 Repo iskeleti

```
journal/    adım adım süreç notları (bu dosyalar)
scripts/    kodlar
  data/     veri seti indirme ve alt küme oluşturma
  board/    kartta çalıştırılan scriptler
configs/    model ve derleme ayarları
data/splits benchmark ve kalibrasyon görüntü listeleri
results/    ham sonuçlar (CSV/JSON) ve grafikler
```

Büyük dosyalar (COCO görüntüleri, model ağırlıkları, derlenmiş modeller) `.gitignore` ile repo dışında tutuluyor. Repoda sadece onları yeniden üretmeye yarayan scriptler duruyor.

---

## 1.2 Kartın durumu

Kart eMMC'ye **minimal** imajla kuruldu. Minimal imajda sadece kartın temel çalışması için gereken paketler var. Yapay zeka çalıştırma kütüphaneleri büyük ihtimalle kurulu değil.

Gemstone'un kendi dokümanına göre ([AI kurulum sayfası](https://docs.t3gemstone.org/tr/boards/o1/ai/installation.md)) bu kütüphaneler tek bir paketle geliyor:

```bash
sudo apt update
sudo apt install t3-gem-o1-edgeai
```

Ardından hızlandırıcıların açılması için `/boot/uEnv.txt` dosyasındaki `overlays=` satırının sonuna bir boşluk bırakıp şunu eklemek gerekiyor:

```
k3-am67a-t3-gem-o1-edgeai-apps.dtbo
```

Overlay, kartın açılışta hangi donanım parçalarını nasıl ayarlayacağını belirten küçük bir ek dosya. Bu satır eklenmezse yapay zeka hızlandırıcıları devreye girmez.

Sonra `sudo reboot` ile kart yeniden başlatılıyor. Modeller her çalıştırılmadan önce de şu komutlar verilmeli:

```bash
sudo su
source /opt/t3-edgeai-env
```

**Kontrol scripti:** `scripts/board/check_env.sh` kartta çalıştırılıyor. Paketin kurulu olup olmadığını, overlay'in açık olup olmadığını, hızlandırıcı çekirdeklerinin çalışıp çalışmadığını ve kurulu TIDL sürümünü raporluyor.

```bash
bash check_env.sh 2>&1 | tee board_env.txt
```

> Neden sürüm önemli? PC'de modeli derleyen araçların sürümü, kartta modeli çalıştıran kütüphanenin sürümüyle **birebir aynı** olmalı. Farklı olursa kart derlenmiş modeli açarken "network version mismatch" hatası veriyor. TI forumlarında bu hata AM67A için sık görülüyor.

### Sonuç (2026-12-09)

`t3-gem-o1-edgeai` paketi kuruldu, overlay eklendi, kart yeniden başlatıldı. `check_env.sh` çıktısının özeti:

| Ne | Değer | Anlamı |
|---|---|---|
| İşletim sistemi | Ubuntu 22.04.5, kernel 6.12.24-ti (PREEMPT_RT) | Gemstone'un minimal imajı |
| Edge AI SDK | `EDGEAI_SDK_VERSION=11_00_00`, `SOC=j722s`, `DEVICE_NAME=AM67A` | Derleme aracını **SDK 11.00** ile eşleştirmemiz gerekiyor |
| TIDL runtime paketi | `arm-tidl-j722s 11.0.0` | Kartta modeli çalıştıran kütüphane |
| Hızlandırıcı çekirdekleri | `c71_0` ve `c71_1` **running** | İki yapay zeka hızlandırıcısı da açık ve çalışıyor |
| ONNX Runtime | 1.15.0, `TIDLExecutionProvider` mevcut | Modelleri hızlandırıcıda çalıştırabiliyoruz |
| TFLite runtime | 2.12.0 | Yedek olarak var |
| Python | 3.10.12, numpy 1.26.4, OpenCV 4.5.4 | Benchmark scripti için yeterli |
| pycocotools | **yok** | mAP hesabı için kurulacak (aşağıya bakın) |
| Görünen RAM | 2.5 GB (kartta 4 GB var) | Kalan kısım hızlandırıcılar ve yardımcı çekirdekler için ayrılmış. Bellek ölçümlerinde bunu dikkate alacağız |
| Swap | 0 | Bellek dolarsa program kapanır. Büyük modellerde dikkatli olmak gerekiyor |

Tam çıktı: [`results/board_env.txt`](../results/board_env.txt)

**Küçük not:** `uEnv.txt` dosyasında `k3-am67a-t3-gem-o1-edgeai-apps.dtbo` iki kez yazılmış. Zararı yok, ama ileride karışıklık çıkmasın diye bir tanesi silinebilir.


---

## 1.3 PC'de derleme araçları

Gemstone, TI araçlarını kendi kartına uyarlayıp [edgeai-tensorlab](https://github.com/t3gemstone/edgeai-tensorlab) adıyla paketlemiş. Bu paket Docker içinde (bilgisayarı kirletmeyen, kendi içinde kapalı bir çalışma ortamı) Ubuntu 22.04 kuruyor. Gemstone dokümanındaki örneklerde `target_device: 'AM67A'` ve `tensor_bits: 8` ayarları kullanılıyor, bu da bizim INT8 hedefimize uyuyor.

### Karar: TI `edgeai-tidl-tools`, tag `11_00_06_00`

Kart **SDK 11.00** kullanıyor. TI'ın uyumluluk tablosuna göre SDK 11.00 için varsayılan tag `11_00_06_00`. `11_00_08_00` aynı SDK'nın yama sürümü ve o da uyumlu ([TI forum: AM67A network version mismatch](https://e2e.ti.com/support/processors-group/processors/f/processors-forum/1587819/am67a-network-version-mismatch)). Aynı forumdaki AM67A kullanıcısı r11.1 araçlarıyla derlediğinde "network version mismatch" hatası almış. `11_00_06_00` tag'ine geçince modeli kartta çalıştırabilmiş.

Neden Gemstone'un `edgeai-tensorlab` paketini değil de bunu seçtik:
- `edgeai-tensorlab` daha çok TI'ın kendi model koleksiyonundaki "lite" modelleri yeniden eğitip derlemek için tasarlanmış. Biz hazır ağırlıkları olduğu gibi kullanıyoruz.
- `edgeai-tidl-tools` ise herhangi bir ONNX modelini doğrudan derliyor. Ayrıca sürümü tag ile tam olarak sabitlenebiliyor.

Kartta derlenmiş model açılırken sürüm hatası alırsak `11_00_08_00` tag'ini deneyeceğiz.

_Durum: PC'ye kurulum 2. adımda yapılacak._

---

## 1.4 Veri seti alt kümeleri

PC'de çalıştırılacak komutlar:

```bash
bash scripts/data/download_coco_val2017.sh datasets/coco
python3 scripts/data/make_subsets.py \
    --ann datasets/coco/annotations/instances_val2017.json \
    --out data/splits
```

`make_subsets.py` ne yapıyor:

- 5000 görüntüden en az bir etiketli nesne içerenleri alıyor. Bu sayı yaklaşık 4950.
- Bunları sabit seed (42) ile karıştırıyor. İlk 1000 görüntü benchmark'a, sonraki 100 görüntü kalibrasyona ayrılıyor. Seed sabit olduğu için script kim çalıştırırsa çalıştırsın aynı liste çıkıyor.
- Benchmark görüntülerinin etiketlerini ayrı bir `instances_val2017_bench1000.json` dosyasına yazıyor. mAP bu dosyaya göre hesaplanacak.
- Listenin parmak izini (sha256) yazdırıyor. Bu, listenin değişmediğini sonradan kontrol etmeye yarıyor.

Script sahte bir veriyle denendi: 1000 ve 100 görüntü ayrıldı, iki liste çakışmadı.

**Gerçek çıktı (2026-12-11):**
```
val2017 toplam görüntü: 5000, etiketli görüntü: 4952
benchmark: 1000 görüntü, 7433 etiket
kalibrasyon: 100 görüntü
benchmark listesi sha256 (ilk 16): e45981daf9a331d7
```
Tam sha256: `benchmark_1000.txt` e45981daf9a331d790108c6b3fe3d126bfae4d13ef3329aca680cca680f0dab3 · `calib_100.txt` 7318f09a9a0934029473cbead64171ca23e90b7b27f9eeb483231c4dffd58d2d

---

## Karşılaşılan sorunlar

| Sorun | Neden | Çözüm |
|---|---|---|
| `uEnv.txt` dosyasına nano ile yazılamadı | Dosya sistem dosyası, sadece yönetici değiştirebiliyor | `sudo nano /boot/uEnv.txt` ile açıldı |

---

## 1.5 mAP hesabı için pycocotools

Kartta `pycocotools` kurulu değil. İki seçenek var:

- Kartta `pip3 install pycocotools` komutuyla kurmak.
- Kart sadece tespit sonuçlarını bir JSON dosyasına yazar, mAP de PC'de hesaplanır.

İkinci yolu tercih ediyoruz. Böylece kartı mümkün olduğunca sade tutuyoruz ve tüm modellerin mAP'i aynı PC ortamında hesaplanıyor. Kartta kurulum çalışırsa birinci yol da kullanılabilir.
