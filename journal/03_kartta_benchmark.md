# 03 · Kartta benchmark

**Durum:** SSD-MobileNetV2 tamamlandı (kart INT8: 28,3 mAP, 18,8 ms, 53 FPS; ayrıntı [03b](03b_ssd_dogruluk.md)). YOLO modelleri kartta takılıyor ([03a](03a_silu_takilma_hatasi.md)).

## Süreç ve tahmini süreler

| # | Adım | Nerede | Tahmini süre |
|---|---|---|---|
| 1 | INT8 derleme (4 model) | PC (`tidl` container) | model başına 10–25 dk |
| 2 | Dosyaları karta kopyalama | PC → kart | ~10 dk |
| 3 | Benchmark (gecikme, FPS, bellek, tespitler) | Kart | model başına ~3–5 dk |
| 4 | mAP hesabı | PC | birkaç dakika |
| 5 | README tablo ve grafikleri | — | ~30 dk |

## Ne, nasıl ölçülüyor?

Script: `scripts/board/run_benchmark.py`

- **Gecikme (sadece model):** Sadece modelin çalıştırıldığı çağrının süresi ölçülüyor (`sess.run()` / `invoke()`). Görüntünün diskten okunması, ön işleme ve son işleme (kutuların çözülmesi, NMS) bu süreye dahil değil. Bu adımlar ayrıca ölçülüp kaydediliyor.
- **Isınma:** İlk çalıştırmalar donanımın "uyanması" nedeniyle yavaş oluyor. Bu yüzden ölçümden önce 20 ısınma turu yapılıyor ve bunlar sonuca katılmıyor.
- **İstatistikler:** 1000 görüntünün her biri için gecikme ölçülüyor. Bunlardan ortalama, medyan (p50), p95 (en yavaş %5'in sınırı), en küçük, en büyük ve standart sapma hesaplanıyor.
- **FPS:** 1000 / ortalama gecikme (ms).
- **Bellek:** Model yüklenmeden önce ve sonra sistemdeki kullanılabilir RAM ölçülüyor. Ayrıca çalışma sırasında görülen en düşük değer ve sürecin tepe RAM kullanımı (`ru_maxrss`) kaydediliyor. **Sınırlama:** Hızlandırıcının kendine ayrılmış bellek bölgesi Linux'a görünmüyor (kartta 4 GB'ın ~1.5 GB'ı), bu yüzden o bölgenin kullanımı bu ölçüme girmiyor.
- **Doğruluk:** Kart, tespit ettiği kutuları COCO formatında bir dosyaya yazıyor. mAP@0.5:0.95 ve mAP@0.5 değerleri PC'de `scripts/eval/eval_map.py` ile (pycocotools) hesaplanıyor.

### Son işleme eşikleri (her modelin resmi değerlendirme ayarı)

| Model | Güven eşiği | NMS IoU | En fazla tespit |
|---|---|---|---|
| YOLOv8n/s | 0.001 | 0.7 | 300 |
| YOLOX-s | 0.001 | 0.65 | 300 |
| SSD-MobileNetV2 | 0.001 | modelin içinde | modelin içinde |

## Komutlar

```bash
# PC'de (bench klasöründe): dosyaları karta gönder
bash scripts/board/deploy_to_board.sh gemstone@<KART_IP>

# Kartta
sudo su
source /opt/t3-edgeai-env
cd /home/gemstone/bench
python3 scripts/board/run_benchmark.py --limit 20       # hızlı deneme
python3 scripts/board/run_benchmark.py                  # 4 model × 1000 görüntü

# PC'de: sonuçları geri al ve mAP hesapla
scp -r gemstone@<KART_IP>:bench/results/raw results/
python3 scripts/eval/eval_map.py
```
