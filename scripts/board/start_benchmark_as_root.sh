#!/bin/bash
# Birden fazla modelin benchmarkini (her biri 1000 görüntü, ayrı süreç) sırayla, arka planda çalıştırır.
# Kullanım (temiz açılmış kartta):
#   sudo bash /home/gemstone/bench/scripts/board/start_benchmark_as_root.sh yolox_nano_lite yolox_tiny_lite yolox_m_lite
[ $# -ge 1 ] || { echo "kullanım: $0 <model> [model ...]"; exit 1; }
cd /home/gemstone/bench && mkdir -p results
source /opt/t3-edgeai-env >/dev/null
# Açılıştan hemen sonra C7x'in IPC kanalları hazır olmayabiliyor ("IPC init failed"), 2 dk bekle.
MIN_UPTIME_S=120
up=$(cut -d. -f1 /proc/uptime)
if [ "$up" -lt "$MIN_UPTIME_S" ]; then
  echo "Kart $up sn önce açıldı, $((MIN_UPTIME_S - up)) sn bekleniyor..."
  sleep $((MIN_UPTIME_S - up))
fi
export MODELS_LIST="$*"
setsid nohup bash -c '
  for M in $MODELS_LIST; do
    echo "=== START $M $(date +%T)"
    # Takılan model 15 dk sonra kesilir. Not: takılma sonrası hızlandırıcı kilitli kalır, kalanlar da takılır.
    timeout -k 10 900 python3 -u scripts/board/run_benchmark.py --models $M > results/run_$M.log 2>&1
    echo "=== END $M exit=$? $(date +%T)"
  done
  chown -R gemstone:gemstone results
' > results/start_benchmark.log 2>&1 < /dev/null &
sleep 3
if pgrep -f "run_benchmark.py --models" >/dev/null; then
  echo "BASLADI: $(head -1 results/start_benchmark.log)"
else
  echo "BASLAMADI:"; cat results/start_benchmark.log
fi
