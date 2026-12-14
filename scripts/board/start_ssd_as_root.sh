#!/bin/bash
# Sadece SSD-MobileNetV2 benchmarkini (1000 goruntu) arka planda baslatir; ssh kapansa da surer.
# Kullanim (temiz acilmis kartta): sudo bash /home/gemstone/bench/scripts/board/start_ssd_as_root.sh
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
setsid nohup bash -c '
  echo "=== START ssd_mobilenetv2 $(date +%T)"
  timeout -k 10 900 python3 -u scripts/board/run_benchmark.py --models ssd_mobilenetv2 > results/run_ssd_mobilenetv2.log 2>&1
  echo "=== END ssd_mobilenetv2 exit=$? $(date +%T)"
  chown -R gemstone:gemstone results
' > results/run_ssd.log 2>&1 < /dev/null &
sleep 3
if pgrep -f "run_benchmark.py --models ssd_mobilenetv2" >/dev/null; then
  echo "BASLADI: $(head -1 results/run_ssd.log)"
else
  echo "BASLAMADI:"; cat results/run_ssd.log
fi
