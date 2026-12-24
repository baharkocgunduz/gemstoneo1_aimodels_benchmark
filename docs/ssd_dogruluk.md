**Türkçe** | [English](en/ssd_accuracy.md)

# SSD-MobileNetV2: INT8 doğruluğu 1,9'dan 28,3 mAP'e

İlk derleme kartta hızlı çalıştı ama neredeyse hiçbir şeyi doğru bulmadı. Üç değişiklikle doğruluk float seviyesine (29,0) yaklaştı.

| # | Değişiklik (bir öncekine eklenen) | mAP@0.5:0.95 | mAP@0.5 | Gecikme (ms) |
|---|---|---|---|---|
| 1 | Modelin özgün ayarları | 1,9 | 3,2 | 13,8 |
| 2 | Görüntü başına tespit sınırı 10 → 100, güven eşiği 0,3 → 0,01 | 3,2 | 6,0 | 18,7 |
| 3 | uint8 giriş, normalizasyon modelin içinde | 15,9 | 26,5 | 18,4 |
| 4 | **Asimetrik nicemleme** | **28,3** | **45,1** | **18,8** |
| | Referans: PC, float | 29,0 | 45,7 | |

Kart, 1000 görüntü. Veriler: [`results/ssd/`](../results/ssd/).

## Neden böyleydi?

**Tespit sınırı.** Özgün TFLite dosyası görüntü başına en fazla 10 tespit veriyor. COCO değerlendirmesi düşük güvenli tespitleri de kullandığı için sonuç yapay olarak düşüyor. Sınır model dosyasının içinden okunduğu için dosyada değiştirildi (`patch_ssd_postprocess.py`). Gecikmedeki 5 ms artış, daha çok kutunun model içinde işlenmesinden geliyor.

**Giriş.** Model −1..+1 arası ondalıklı giriş bekliyordu. TI'ın örneğindeki gibi ham 0–255 piksel verip normalizasyon modelin içine alındı (`ssd_uint8_input.py`).

**Nicemleme.** Sorunun yeri ölçülerek bulundu:

- Kart ile PC taklidi aynı skorları veriyor, yani kart doğru hesaplıyor.
- TIDL'in 32 bit modu float ile aynı doğrulukta (50 görüntüde 34,4 / 34,3), yani model dönüşümü doğru. Kayıp 8 bite inerken oluşuyor.
- Katman katman karşılaştırma, bozulmanın ilk depthwise katmanda başladığını gösteriyor:

| Katman çıktısı | Float ile korelasyon, simetrik | Asimetrik |
|---|---|---|
| 1 (ilk konvolüsyon) | 0,999 | 0,995 |
| 2 (ilk depthwise) | **0,859** | 0,995 |
| 3 | **0,629** | 0,975 |
| 4 | 0,683 | 0,992 |

Olası açıklama, MobileNetV2'nin bilinen zayıflığı: depthwise katmanlarda kanalların değer aralıkları çok farklı. Simetrik nicemleme, hep pozitif olan ReLU6 çıktılarında 8 bitin yarısını kullanmıyor. Asimetrik ayarda her tensörün kendi alt ve üst sınırı var. Tüm katmanlar: [`results/diagnostics/ssd_int8/`](../results/diagnostics/ssd_int8/).

## İşe yaramayanlar

- **16 bit derleme:** Derleyici çöktü.
- **Daha uzun kalibrasyon** (100 görüntü × 5 tur, simetrik): 50 görüntüde 20,4 mAP; 50 × 2 ile 24,1. Sorun kalibrasyon miktarı değildi.
