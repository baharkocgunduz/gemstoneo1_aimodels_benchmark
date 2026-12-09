# 01 · Ortam ve veri seti hazırlığı

**Tarih:** 2026-12-09
**Durum:** devam ediyor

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

_Çıktı: (kartta çalıştırılınca buraya eklenecek)_

---

## 1.3 PC'de derleme araçları

Gemstone, TI araçlarını kendi kartına uyarlayıp [edgeai-tensorlab](https://github.com/t3gemstone/edgeai-tensorlab) adıyla paketlemiş. Bu paket Docker içinde (bilgisayarı kirletmeyen, kendi içinde kapalı bir çalışma ortamı) Ubuntu 22.04 kuruyor. Gemstone dokümanındaki örneklerde `target_device: 'AM67A'` ve `tensor_bits: 8` ayarları kullanılıyor, bu da bizim INT8 hedefimize uyuyor.

Karar (1.2'deki sürüm çıktısı görülünce kesinleşecek):

- **Tercih:** Gemstone'un `edgeai-tensorlab` paketi. Kartın paketiyle aynı sürüme ayarlı olması beklenir.
- **Yedek plan:** TI'ın resmi `edgeai-tidl-tools` aracını, karttaki TIDL sürümüne denk gelen tag ile kurmak.

_Durum: kurulmadı. Kart sürümü öğrenilince kurulacak._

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

_Gerçek çıktı: (PC'de çalıştırılınca liste dosyaları ve parmak izi buraya eklenecek)_

---

## Karşılaşılan sorunlar

| Sorun | Neden | Çözüm |
|---|---|---|
