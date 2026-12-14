#!/bin/bash
# Tek bir modelin benchmarkini (1000 görüntü) arka planda başlatır; ssh kapansa da sürer.
# Kullanım (temiz açılmış kartta): sudo bash /home/gemstone/bench/scripts/board/start_model_as_root.sh <model>
# Örnek: sudo bash /home/gemstone/bench/scripts/board/start_model_as_root.sh yolox_s_lite
M="${1:?kullanım: $0 <model adı, örn. yolox_s_lite>}"
cd /home/gemstone/bench
source /opt/t3-edgeai-env >/dev/null
# Açılıştan hemen sonra C7x'in IPC kanalları (rpmsg) henüz hazır olmayabiliyor; o zaman TIDL
# "IPC init failed" verip sonsuza kadar bekliyor (2026-12-14). Açılıştan en az 2 dk geçmesini bekle.
MIN_UPTIME_S=120
up=$(cut -d. -f1 /proc/uptime)
if [ "$up" -lt "$MIN_UPTIME_S" ]; then
  echo "Kart $up sn önce açıldı, hızlandırıcının hazır olması için $((MIN_UPTIME_S - up)) sn bekleniyor..."
  sleep $((MIN_UPTIME_S - up))
fi
export M
setsid nohup bash -c '
  echo "=== START $M $(date +%T)"
  timeout -k 10 900 python3 -u scripts/board/run_benchmark.py --models $M > results/run_$M.log 2>&1
  echo "=== END $M exit=$? $(date +%T)"
  chown -R gemstone:gemstone results
' > results/start_$M.log 2>&1 < /dev/null &
sleep 3
if pgrep -f "run_benchmark.py --models $M" >/dev/null; then
  echo "BASLADI: $(head -1 results/start_$M.log)"
else
  echo "BASLAMADI:"; cat results/start_$M.log
fi
