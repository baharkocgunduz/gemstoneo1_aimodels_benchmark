# 03a · Kartta takılma hatası: YOLO modelleri C7x'te hızlı modda takılıyor

**Tarih:** 12–13 Aralık 2026
**Kısaca:** YOLOv8n, YOLOv8s ve YOLOX-s kartın hızlandırıcısında (C7x) ilk görüntüde hata vermeden sonsuza kadar takıldı. SSD-MobileNetV2 ise sorunsuz çalıştı. İki minik test ağıyla **SiLU aktivasyonunun tek başına takılmaya yol açtığını** kanıtladık. Ancak SiLU'yu HardSwish ile değiştirdiğimiz tam YOLOv8n de takıldı (14.12.2026). Yani SiLU sebeplerden biri, **tek sebep değil.** Diğer sebep henüz bilinmiyor.

> **Düzeltme (14.12.2026):** Bu sayfanın ilk sürümünde HardSwish'i "çözüm" olarak yazmıştık. Bu yanlıştı: minik ağda işe yaradı ama tam modelde yaramadı. Aşağıda 11. deneme olarak eklendi.

> Bu sayfa, aynı kartı (T3 Gemstone O1 / TI AM67A, SDK 11.0) kullanacak herkes için yazıldı. Sorun açıkça bilinsin diye bütün denemeler ve sonuçları sırasıyla burada.

---

## 1. Ortam

| | Sürüm |
|---|---|
| Kart | T3 Gemstone O1 (TI AM67A / J722S), Ubuntu 22.04, PREEMPT_RT çekirdek |
| Kart SDK | 11_00_00 (`arm-tidl-j722s` 11.0.0-1) |
| C7x yazılımı (firmware) | TI RTOS SDK 11.00.00.06'dan derlenmiş, T3'ün yedeğiyle (`.distrib`) birebir aynı. T3 değiştirmemiş. |
| PC derleme aracı | edgeai-tidl-tools `11_00_06_00` (TI uyumluluk tablosunda RTOS 11.00.00.06'nın eşi) |
| Derleme ayarı | INT8, kalibrasyon 50 görüntü × 2 tur |

Sürüm uyumu ayrıca kontrol edildi: kart kütüphanelerindeki ve PC aracındaki firmware sürüm listeleri aynı. Hızlandırıcıya ayrılan bellek alanları (device tree) firmware'in yükleme adreslerine uyuyor.

## 2. Belirti

- SSD-MobileNetV2 (TFLite) 1000 görüntüyü sorunsuz bitirdi: ortalama 13,8 ms, 72,7 FPS.
- Aynı süreçte sırada olan YOLOv8n 12 dakikadan uzun süre tek görüntü işlemedi. İşlemci boştaydı, hata mesajı yoktu.
- Takılan süreç zorla durdurulunca hızlandırıcı kilitli kaldı. Ondan sonra SSD dahil hiçbir model çalışmadı. **Kilit sadece kartı yeniden başlatınca açılıyor.** T3'ün kendi örnek projesi de aynı davranışı not ediyor ([object-tracker-o1](https://github.com/t3gemstone/object-tracker-o1)).

## 3. Denemeler (sırasıyla)

| # | Deneme | Sonuç | Çıkarım |
|---|---|---|---|
| 1 | 4 model aynı süreçte | SSD ✅, YOLOv8n takıldı | — |
| 2 | Her model ayrı süreçte | Hepsi takıldı, SSD dahil | Hızlandırıcı 1. denemeden kilitli kalmıştı |
| 3 | Yeniden başlatma, temiz kartta YOLOv8n tek başına | Takıldı | Sorun önceki süreçte değil, modelde |
| 4 | Aynı ONNX işlemcide (CPU) | 0,5 sn'de açıldı, çalıştı | Model dosyası sağlam |
| 5 | TI'ın kartta hazır derlenmiş YOLOX-s-lite modeli | ✅ ~35 ms | Kart, kurulum, sürümler sağlam |
| 6 | YOLOv8n, katman katman izleme modu (`debug_level=3`) | ✅ baştan sona, 3 kez, çıktılar makul | Hesaplanamayan bir katman yok. Takılma sadece normal (hızlı) modda |
| 7 | YOLOv8n normal mod + C7x kaydı (`debug_level=2`) | İlk 36 katman geçti, kayıt sonrasında kesildi | Takılma 36. katmandan sonra |
| 8 | **Minik ReLU ağı** (5 conv + artık bağlantı + çıkış conv) | ✅ 10,8 ms | — |
| 9 | **Aynı ağ, SiLU ile** (aynı ağırlıklar, aynı ayarlar) | ❌ 60 sn'de bitmedi | **Sebep SiLU** |
| 10 | **Aynı ağ, HardSwish ile** | ✅ 10,9 ms | Minik ağda HardSwish takılmayı aşıyor, hız kaybı yok |
| 11 | **Tam YOLOv8n, SiLU → HardSwish** (temiz kart) | ❌ 4,5 dk'da tek görüntü yok | SiLU tek sebep değil, tam modelde başka bir yapı da takılmaya yol açıyor |

8, 9 ve 10. denemelerde yapı, ağırlıklar, derleme ayarları ve kart aynıydı. Tek fark aktivasyondu. Üç ağ da PC'deki taklitte (host emulation) doğru sonuç verdi (float ile korelasyon ≥ 0,999). Yani hata kartın hızlandırıcı tarafında.

NMS ayrıca kontrol edildi ve sebep değil: YOLO modelleri NMS'siz dışa aktarıldı, NMS kartın ARM işlemcisinde Python ile yapılıyor. NMS içeren tek model SSD, ve o çalışıyor.

## 4. Bizim modeller ile kartta çalışan TI modeli arasındaki fark

| | TI YOLOX-s-lite (çalışıyor) | Bizim YOLOX-s / YOLOv8n (takılıyor) |
|---|---|---|
| Aktivasyon | ReLU, konvolüsyonun içinde | SiLU: ayrı Sigmoid (80 / 57) + çarpma katmanı |
| İki tensörü birleştiren (EltWise) katman sayısı | 7 | 81 / 63 |
| Konvolüsyon ve pool desenleri | 1×1 pad 0, 3×3 pad 1, 3×3 MaxPool | aynı |
| Resize | nearest | aynı |

Kartta hazır gelen 14 TI modelinin hiçbiri SiLU/Sigmoid kullanmıyor. TI de bu çip için YOLO'ların ReLU'lu "lite" sürümlerini öneriyor.

## 5. TI ve T3 tarafında bilinenler

- TI'ın sürüm notlarında cihazda takılmaya yol açan başka hatalar var. Örnek: "standart dışı padding'li konvolüsyon kartta takılıyor" (TIDL-8902, 11.2'de düzeltildi). Bu hata bizde geçerli değil, çünkü tüm padding'lerimiz standart. SiLU/Sigmoid ile ilgili bir takılma kaydı bulamadık.
- TI forumunda aynı çipte (BeagleY-AI) "özel YOLO modeli C7x'te hatasız takılıyor" başlıklı bir konu var. [TI E2E](https://e2e.ti.com/support/microcontrollers/arm-based-microcontrollers-group/arm-based-microcontrollers/f/arm-based-microcontrollers-forum/1685235/am67a-tidl_subgraphrtcreate-hangs-indefinitely-on-am67a-target-beagle-y-ai-for-custom-yolo-style-backbone-no-error-no-crash-log)
- T3 için TIDL'e dair yayınlanmış bir hata kaydı bulamadık. T3 forumunda başka bir kullanıcı kendi modelini `11_00_06_00` ile derleyip çalıştırmış ([T3 forum](https://community.t3gemstone.org/t/kendi-yapay-sinir-agimi-dnn-edgeai-ile-derleyip-gemstone-uzerinde-calistirma/928)).

## 6. Denenen çözüm: SiLU → HardSwish (yeniden eğitim yok), tam modelde yetmedi

HardSwish, TIDL'de tek katman olarak destekleniyor (`TIDL_HardSwishLayer`) ve SiLU'ya şekil olarak yakın. Her `Sigmoid + Mul` çifti tek bir `HardSwish` düğümüyle değiştirildi (`scripts/export/silu_to_hardswish.py`). Ağırlıklar resmi ağırlıklarla aynı kaldı.

**Bedeli:** Ağırlıklar SiLU için eğitildiğinden doğruluk düşüyor. PC'de float, 1000 benchmark görüntüsü:

| Model | SiLU mAP@0.5:0.95 | HardSwish mAP@0.5:0.95 | Fark | SiLU mAP@0.5 | HardSwish mAP@0.5 |
|---|---|---|---|---|---|
| YOLOv8n | 35,6 | 29,8 | −5,8 | 49,1 | 42,7 |
| YOLOv8s | 45,0 | 39,1 | −5,9 | 60,6 | 54,2 |
| YOLOX-s | 40,7 | 36,8 | −3,9 | 58,6 | 55,5 |

(Bu ön ölçüm ultralytics'in mAP hesabıyla yapıldı. Kart sonuçları pycocotools ile hesaplanacak.)

**Not:** Tam YOLOv8n HardSwish ile de takıldığı için bu değişiklikle benchmark yapılamadı (11. deneme). Tablo, ileride HardSwish'li bir çözüm denenirse doğruluk bedelini göstermek için duruyor.

**HardSwish'li bir model ölçülürse:**
- Hız, FPS ve bellek karşılaştırması adil, çünkü modellerin yapısı ve hesap yükü neredeyse aynı.
- YOLO modellerinin doğruluğu orijinal modellerin doğruluğu değil. Kayıp, HardSwish ile kısa bir ince ayar eğitimiyle (fine-tune) geri kazanılabilir. Bu, benchmark tamamlandıktan sonra ayrı bir adım olarak planlandı.

## 7. Bu karta model koyacaklar için notlar

1. SiLU (Swish) kullanan modeller bu kartta (SDK 11.0) hızlandırıcıda takılıyor. SiLU'yu kaldırmak YOLOv8n için yetmedi. PC'deki derleme ve taklit bu takılmaları **göstermiyor**.
2. Bir model takılırsa süreci öldürmek hızlandırıcıyı açmıyor, kartı yeniden başlatmak gerekiyor.
3. Takılmayı izleme modu (`debug_level=3`) gizliyor. Model o modda çalışıyor.
4. Hızlı test için iki minik ağ yeterli: `scripts/debug/make_act_nets.py` ve `scripts/board/silu_test_as_root.sh`.
