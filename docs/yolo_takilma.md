**Türkçe** | [English](en/yolo_hang.md)

# YOLO modelleri kartta neden takılıyor?

T3 Gemstone O1 (TI AM67A / J722S), Edge AI SDK 11.00, `arm-tidl-j722s` 11.0.0, derleyici `edgeai-tidl-tools` `11_00_06_00`, INT8.

## Belirti

- YOLOv8n ilk görüntüde geri dönmüyor. Hata mesajı yok, işlemci boşta. 12 dakikadan uzun beklendi.
- Süreç zorla kapatılınca hızlandırıcı kilitli kalıyor. Sonrasında SSD dahil hiçbir model çalışmıyor, **yalnızca kartı yeniden başlatmak** çözüyor. T3'ün [object-tracker-o1](https://github.com/t3gemstone/object-tracker-o1) projesi de aynı kilitlenmeyi not ediyor.

## Deneyler

| # | Deney | Sonuç | Ne gösteriyor |
|---|---|---|---|
| 1 | SSD, ardından aynı süreçte YOLOv8n | SSD ✅, YOLOv8n ❌ | Kart ve hızlandırıcı çalışıyor · [kayıt](../results/diagnostics/yolo_hang/yolov8n_silu_hang.log) |
| 2 | Yeniden başlatmadan YOLOv8n, YOLOX-s, YOLOv8s, SSD (ayrı süreçler) | Hepsi ❌ | Hızlandırıcı 1. deneyden kilitliydi; **bu deney modeller hakkında bilgi vermez** |
| 3 | Temiz kartta yalnızca YOLOv8n | ❌ | Sorun önceki süreçten kalmıyor |
| 4 | Aynı ONNX, işlemcide | ✅ | Model dosyası sağlam |
| 5 | Kartta hazır gelen TI YOLOX-s-lite | ✅ yaklaşık 35 ms | Kart kurulumu sağlam |
| 6 | YOLOv8n, katman katman izleme (`debug_level=3`) | ✅ makul çıktı | Hesaplanamayan katman yok; takılma yalnızca normal modda |
| 7 | YOLOv8n, normal mod + kayıt (`debug_level=2`) | 0–35. katmanlar tamamlandı, kayıt 36. katmanda kesildi | Aşağıdaki nota bakın |
| 8 | Küçük ağ, **ReLU** | ✅ 10,8 ms | [özet](../results/diagnostics/yolo_hang/mini_net_results.txt) · [kayıt](../results/diagnostics/yolo_hang/mini_relu_net.log) |
| 9 | Aynı ağ, **SiLU** | ❌ 60 sn'de bitmedi | SiLU takılmaya yetebiliyor · [kayıt](../results/diagnostics/yolo_hang/mini_silu_net.log) |
| 10 | Aynı ağ, **HardSwish** | ✅ 10,9 ms | [kayıt](../results/diagnostics/yolo_hang/mini_hswish_net.log) |
| 11 | Tam YOLOv8n, SiLU → HardSwish, temiz kart | ❌ 4,5 dk'da ilk görüntü bitmedi | SiLU tek açıklama değil · [kayıt](../results/diagnostics/yolo_hang/yolov8n_hardswish_hang.log) |

2–7 numaralı deneylerin ham kayıtları repoda yok. Her deney bir kez yapıldı; yalnızca 6. deney üç kez tekrarlandı.

8–10'daki küçük ağ 5 konvolüsyon, bir artık bağlantı (Add) ve bir çıkış konvolüsyonundan oluşuyor. Üçünde ağırlıklar ve derleme ayarları aynı, yalnızca aktivasyon farklı. PC'deki taklitte üçü de doğru sonuç veriyor (float ile korelasyon ≥ 0,999).

**7. deney hakkında:** Tamamlanan ilk 36 katmanın içinde SiLU katmanları da var. Yani SiLU her geçtiği yerde takılmıyor. Kayıt ara bellekten dolayı kesilmiş olabilir, bu yüzden 36. katmana "takılan katman" denemez.

## Ne sonuç çıkıyor?

**Kanıtlanan**
- YOLOv8n bu kartta normal modda çalışmıyor.
- SiLU (ONNX'te `Sigmoid` + `Mul`) uygun bir yapıda tek başına takılmaya yetiyor.
- SiLU'yu kaldırmak tam modeli kurtarmıyor. Ya ikinci bir tetikleyici var ya da SiLU, daha genel bir sorunu ortaya çıkaran yapılardan yalnızca biri.

**Elenen**
- **NMS:** Resmi YOLO'lar NMS'siz dışa aktarıldı. NMS'i içinde olan SSD ve YOLOX-lite ise çalışıyor.
- **Sürüm uyuşmazlığı:** Derleyici ve kart sürümü TI'ın uyumluluk tablosunda eşleşiyor. Aynı araçla derlenen SSD, YOLOX-lite ve ReLU'lu test ağı çalışıyor.
- **Kart yazılımı bozuk mu:** C7x yazılımı, kartta duran özgün yedeğiyle birebir aynı ve hazır TI modeli çalışıyor.

**Açık kalan**
- Takılmanın hangi katmanda olduğu ve ikinci tetikleyici.
- YOLOv8s ile YOLOX-s'in temiz kartta tek başına davranışı. İkisi de yalnızca 2. deneydeki kilitli durumda denendi.

## Çalışan ve takılan model arasındaki fark

| | TI YOLOX-s-lite ✅ | YOLOX-s / YOLOv8n |
|---|---|---|
| Aktivasyon | ReLU, konvolüsyonun içinde | SiLU: 80 / 57 ayrı Sigmoid ve çarpma |
| İki tensörü birleştiren katman (Eltwise) | 7 | 81 / 63 |
| Konvolüsyon, MaxPool, Resize türleri | aynı | aynı |

En güçlü iki şüpheli bu tablodan çıkıyor: SiLU ve çok sayıdaki Eltwise katmanı. İkincisi **henüz test edilmemiş bir varsayım**. HardSwish'li YOLOv8n'de SiLU çarpımları kalkıyor, artık bağlantı toplamları kalıyor.

## HardSwish'in doğruluk bedeli

HardSwish takılmayı çözmediği gibi, yeniden eğitim olmadan doğruluğu da düşürüyor. PC, float, 1000 görüntü, resmi COCO değerlendirmesi ([veri](../results/diagnostics/yolo_hang/float_map_silu_vs_hardswish.txt)):

| Model | SiLU mAP@0.5:0.95 | HardSwish | Fark |
|---|---|---|---|
| YOLOv8n | 36,1 | 30,3 | −5,8 |
| YOLOv8s | 45,5 | 39,6 | −5,9 |
| YOLOX-s | 41,2 | 37,3 | −3,9 |

## PC'de derleme sırasındaki ayrı takılma

YOLOv8'in kalibrasyonu PC'de de takılıyordu. TIDL, çıkıştaki kutu hesabını iki küçük alt grafiğe ayırıyordu. Bu 11 düğüm `deny_list` ile işlemciye bırakılınca 2 görüntülük deneme derlemesi 51 saniyede bitti (`YOLOV8_DECODE_DENY`, [`models.py`](../scripts/common/models.py)). Bu, karttaki takılmadan **ayrı** bir sorundur ve onu çözmedi.

## TI tarafında bilinenler

- TI'ın sürüm notlarında SiLU'nun kartta takıldığına dair bir kayıt bulamadık. TIDL 11.2 sürümlerinde Sigmoid ile ilgili iki düzeltme var: simetrik nicemlemede yanlış ölçek (TIDL-12568) ve AM62A'da taklit ile kart sonucunun farklı olması (TIDL-12954). İkisi de takılma tarif etmiyor, ama Sigmoid tarafında değişiklik yapıldığını gösteriyor ([sürümler](https://github.com/TexasInstruments/edgeai-tidl-tools/releases)).
- Aynı çipi kullanan BeagleY-AI'da özel bir YOLO benzeri modelin hatasız takıldığı bir [TI forum konusu](https://e2e.ti.com/support/microcontrollers/arm-based-microcontrollers-group/arm-based-microcontrollers/f/arm-based-microcontrollers-forum/1685235/am67a-tidl_subgraphrtcreate-hangs-indefinitely-on-am67a-target-beagle-y-ai-for-custom-yolo-style-backbone-no-error-no-crash-log) var. Aynı hata olduğu doğrulanmadı.
- TI, YOLOv8'in ReLU'lu "lite" sürümünü lisans nedeniyle hazır paylaşmıyor, kullanıcının kendisinin eğitmesini öneriyor ([TI forumu](https://e2e.ti.com/support/processors-group/processors/f/processors-forum/1443278/sk-am62a-lp-how-to-run-yolov8-v11-in-this-board)).

## Önerilen sonraki adımlar

1. **Takılan katmanı bulmak:** YOLOv8n'i 6 noktadan kesen alt modeller hazır (`scripts/debug/bisect_compile.py`, `scripts/board/bisect_as_root.sh`), kartta henüz çalıştırılmadı.
2. **YOLOv8s ve YOLOX-s'i temiz kartta tek tek denemek.** Her denemeden önce kart yeniden başlatılmalı.
3. **TIDL 11.2 ile denemek.** Kart yazılımı ve derleyici birlikte güncellenmeli; T3 imajı 11.0 için hazırlandığından önce yedek alınmalı.

## Küçük ağla yeniden üretme

En kısa yeniden üretim yolu 9. deney:

```bash
# PC, bench klasöründe
scripts/pc/tidl_exec.sh python3 scripts/debug/make_act_nets.py
scripts/pc/tidl_exec.sh python3 scripts/debug/compile_act_nets.py
bash scripts/board/deploy_to_board.sh gemstone@<KART_IP>

# Kart (yeni açılmış). Sıra: önce relu_net, sonra silu_net
sudo bash /home/gemstone/bench/scripts/board/silu_test_as_root.sh
# yeniden başlattıktan sonra
sudo bash /home/gemstone/bench/scripts/board/silu_test_as_root.sh hswish_net
```
