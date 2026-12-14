# 03b · SSD-MobileNetV2: kartta doğruluğu düzeltmek

**Tarih:** 12–14 Aralık 2026
**Kısaca:** SSD-MobileNetV2 kartta ilk ölçümde çok hızlı çalıştı ama doğruluğu neredeyse sıfırdı (mAP 1,9). Üç ayrı sorun bulup düzelttik. Son durumda kartta INT8 doğruluk **28,3 mAP**. Bu, aynı modelin PC'de float (32 bit) doğruluğuna (29,0) çok yakın. Gecikme 18,8 ms, yani 53 FPS.

Tüm ölçümler: COCO val2017'den sabit 1000 benchmark görüntüsü, resmi COCO değerlendirmesi (pycocotools), kart T3 Gemstone O1 (SDK 11.0, C7x hızlandırıcı).

---

## 1. Son sonuç

| Çalıştırma | mAP@0.5:0.95 | mAP@0.5 | küçük | orta | büyük | Gecikme ort. (ms) | p50 / p95 (ms) | FPS |
|---|---|---|---|---|---|---|---|---|
| **Kart, INT8 (son hâli)** | **28,3** | **45,1** | 3,8 | 23,9 | 62,1 | **18,8** | 18,2 / 25,5 | **53,2** |
| PC işlemci, float (referans) | 29,0 | 45,7 | 3,9 | 24,3 | 63,8 | 79,7 | 79,4 / 87,2 | 12,6 |

- **Doğruluk kaybı:** 8 bite çevirmenin bedeli 0,7 mAP.
- **Gecikme sadece modelin çalışma süresi.** Görüntünün hazırlanması (ön işleme, 10,3 ms) ve tespitlerin COCO formatına çevrilmesi (son işleme, 4,1 ms) ayrıca ölçüldü ve bu süreye dahil değil.
- **Bellek:** Modeli yüklemek sistem RAM'inden 25 MB aldı. Çalışma sırasında en fazla 29 MB. Python sürecinin tepe kullanımı 193 MB (Python, OpenCV ve TFLite dahil). Hızlandırıcının kendine ayrılmış belleği Linux'tan görünmediği için bu sayılara girmiyor (bkz. [03](03_kartta_benchmark.md)).

Ham sonuçlar: [`results/ssd_eval/summary.csv`](../results/ssd_eval/summary.csv), her çalıştırmanın ayrıntısı `results/ssd_eval/raw/`.

## 2. Doğruluk adım adım nasıl yükseldi

Her satır kartta 1000 görüntüyle ölçüldü. Bir önceki satırdan tek bir şey değişti.

| # | Değişiklik | mAP@0.5:0.95 | mAP@0.5 | Gecikme (ms) |
|---|---|---|---|---|
| 1 | İlk hâl: modelin kendi ayarı, görüntü başına en fazla 10 tespit | 1,9 | 3,2 | 13,8 |
| 2 | En fazla tespit 10 → 100, güven eşiği → 0,01 | 3,2 | 6,0 | 18,7 |
| 3 | Giriş uint8, normalizasyon modelin içinde | 15,9 | 26,5 | 18,4 |
| 4 | **Asimetrik nicemleme** | **28,3** | **45,1** | 18,8 |
| — | Referans: PC float | 29,0 | 45,7 | 79,7 |

### Adım 2: Tespit sınırı

**Sorun:** Resmi TensorFlow modeli görüntü başına en fazla 10 nesne bildiriyor. COCO'da bir görüntüde 10'dan fazla nesne olabiliyor ve COCO değerlendirmesi düşük güvenli tespitleri de kullanarak hesap yapıyor. 10 tespitle mAP yapay olarak düşük çıkıyor.

**Düzeltme:** Modelin son katmanındaki (TFLite_Detection_PostProcess) sınırı 100'e çıkardık (`scripts/export/patch_ssd_postprocess.py`). TIDL'e de aynı eşikleri verdik (`SSD_DETECTION_THRESHOLDS`, `scripts/common/models.py`).

**Bedeli:** Gecikme 13,8 → 18,7 ms. Bu katman modelin içinde olduğu için daha çok kutuyu sıralamak "model süresine" ekleniyor.

Bu adım yardım etti ama asıl sorun değildi (3,2 mAP hâlâ çok düşük).

### Adım 3: uint8 giriş

**Sorun:** Model girişte -1 ile +1 arasında ondalıklı sayılar bekliyor. Biz görüntüyü bu aralığa PC'de çeviriyorduk, sonra TIDL bunu tekrar 8 bite sıkıştırıyordu. TI'ın kendi SSD örneği farklı yapıyor: modele doğrudan 0–255 arası piksel değerlerini (uint8) veriyor, -1..+1'e çevirmeyi modelin ilk katmanına gömüyor.

**Düzeltme:** TI'ın aracıyla (`tidlTfliteModelOptimize`) normalizasyonu modelin içine aldık (`scripts/export/ssd_uint8_input.py`). Kart artık ham görüntü piksellerini veriyor (`ssd_tflite_u8`, `scripts/common/preprocess.py`).

**Sonuç:** 3,2 → 15,9 mAP. Büyük bir iyileşme ama float'ın (29,0) hâlâ çok altında.

### Adım 4: Asimetrik nicemleme

Burada sebebi tahmin etmek yerine ölçtük.

**a) Sorun kartta mı, derlemede mi?** PC'deki taklit (emülasyon) ile kart aynı görüntülerde bit düzeyinde aynı skorları verdi. Demek ki kart doğru hesaplıyor, sorun derlenmiş modelde.

**b) Sorun modelin TIDL'e dönüşümünde mi, 8 bitte mi?** Modeli TIDL'de 32 bit (nicemlemesiz) derledik. 50 görüntüde float ile aynı sonucu verdi (34,4 / 34,3). Yani dönüşüm doğru, kayıp 8 bite inerken oluşuyor.

**c) Hangi katmanda bozuluyor?** Aynı görüntüyü 32 bit ve 8 bit modelden geçirip her katmanın çıktısını karşılaştırdık (`scripts/debug/trace_ssd_layers.py`, `scripts/debug/compare_traces.py`). Korelasyon 1'e ne kadar yakınsa iki çıktı o kadar benzer.

| Katman | Simetrik (eski) | Asimetrik (yeni) |
|---|---|---|
| 1. konvolüsyon | 0,999 | 0,995 |
| 2. katman (ilk depthwise) | **0,86** | 0,995 |
| 3. katman | **0,63** | 0,975 |
| Sonraki bloklar | 0,68–0,83 | 0,99 civarı |

Tam liste: [`results/diagnostics/ssd_int8/`](../results/diagnostics/ssd_int8/).

**Açıklama:** MobileNetV2'nin ilk "depthwise" katmanlarında her kanal farklı aralıkta değerler üretiyor. Bazı kanallar hep pozitif (ReLU6 sonrası 0..6), bazıları hem eksi hem artı. Simetrik nicemleme her tensör için sıfır etrafında simetrik bir aralık kullanıyor. Hep pozitif olan değerler için 8 bitin yarısı (eksi taraf) boşa gidiyor ve küçük kanallar kaba adımlarla temsil ediliyor. Bu MobileNetV2'nin bilinen bir sorunu. TI, AM67A için asimetrik nicemlemeyi (`advanced_options:quantization_scale_type = 4`) öneriyor. Bu ayarda her tensörün kendi alt ve üst sınırı oluyor.

**Düzeltme:** SSD için `quantization_scale_type = 4` (`tidl_extra`, `scripts/common/models.py`).

**Sonuç:** 50 görüntüde 24,1 → 35,1 (float 34,3). 1000 görüntüde 15,9 → **28,3** (float 29,0). Gecikme değişmedi (18,4 → 18,8 ms).

## 3. Denenip işe yaramayanlar

| Deneme | Sonuç | Neden bıraktık |
|---|---|---|
| 16 bit derleme | Derleyici çöktü (Network Compiler'da segfault) | Araç bu modelde 16 biti derleyemedi. Asimetrik 8 bit zaten yeterli oldu. |
| Daha uzun kalibrasyon (100 görüntü × 5 tur) | 50 görüntüde 20,4 (50 × 2 ile 24,1) | Daha kötü ve çok daha yavaş. Sorun kalibrasyon miktarı değil, nicemleme türüydü. |

## 4. Kullanılan scriptler

| Script | Ne yapar |
|---|---|
| `scripts/export/patch_ssd_postprocess.py` | Tespit sınırını 10 → 100 yapar |
| `scripts/export/ssd_uint8_input.py` | Normalizasyonu modelin içine alır, giriş uint8 olur |
| `scripts/compile/compile_models.py` | `--tensor-bits 8/16/32`, `--scale-type`, `--artifacts-root` seçenekleri eklendi |
| `scripts/debug/trace_ssd_layers.py`, `compare_traces.py` | Katman katman karşılaştırma |
| `scripts/eval/cpu_float_detect.py` | PC'de float referans ölçümü |
| `scripts/eval/eval_map.py` | Resmi COCO mAP (pycocotools) |
| `scripts/board/start_ssd_as_root.sh` | Kartta tek model koşusu. Açılıştan sonra 120 sn bekler, yoksa hızlandırıcı "IPC init failed" veriyor |

## 5. Bu karta MobileNet tabanlı model koyacaklar için notlar

1. Önce TIDL'de 32 bit derleyip float ile karşılaştırın. Aynıysa sorun dönüşümde değil, nicemlemede.
2. Depthwise konvolüsyonlu modellerde asimetrik nicemlemeyi (`quantization_scale_type = 4`) kullanın.
3. Normalizasyonu modelin içine alıp uint8 giriş verin (TI'ın örneklerindeki gibi).
4. COCO mAP ölçecekseniz modelin tespit sınırını kontrol edin. TensorFlow'un hazır SSD modeli 10 ile geliyor.
