#!/bin/bash
# Kartta root olarak, nohup ile: her model AYRI süreçte, 1000 görüntü. Takılan model 15 dk'da kesilir, sıradakine geçilir.
cd /home/gemstone/bench
source /opt/t3-edgeai-env >/dev/null
for m in yolov8n yolox_s yolov8s ssd_mobilenetv2; do
  echo "=== START $m $(date +%T)"
  timeout -k 10 900 python3 -u scripts/board/run_benchmark.py --models $m > results/run_$m.log 2>&1
  echo "=== END $m exit=$? $(date +%T)"
done
chown -R gemstone:gemstone results
echo "=== ALL DONE $(date +%T)"
