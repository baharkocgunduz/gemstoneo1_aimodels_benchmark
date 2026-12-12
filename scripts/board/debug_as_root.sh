#!/bin/bash
# Kartta root olarak çalıştırılır: takılan benchmark'ı durdurur, her ONNX modeli için kısa yükleme testi yapar.
cd /home/gemstone/bench
source /opt/t3-edgeai-env >/dev/null
pkill -f scripts/board/run_benchmark.py && sleep 3
mkdir -p results/debug
for m in yolov8n yolox_s yolov8s; do
  echo "=== $m $(date +%T)"
  timeout -k 10 180 python3 scripts/board/debug_load.py $m > results/debug/$m.log 2>&1
  echo "exit $?"
  grep -E '^\[|Thread|File "' results/debug/$m.log | tail -12
done
echo "=== ssd yeni eşik, 20 görüntü $(date +%T)"
timeout -k 10 300 python3 scripts/board/run_benchmark.py --models ssd_mobilenetv2 --limit 20 --warmup 5 --out results/debug > results/debug/ssd.log 2>&1
echo "exit $?"; grep -E 'mean_ms|num_detections|Error' results/debug/ssd.log
chown -R gemstone:gemstone results
echo BITTI
