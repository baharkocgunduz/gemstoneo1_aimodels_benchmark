#!/bin/bash
# yolov8n alt modellerini (models/onnx_debug/yolov8n_cutNN) küçükten büyüğe, her birini ayrı süreçte
# normal (hızlı) modda çalıştırır. İlk takılmada durur: takılan süreç C7x'i kilitler, sonrası anlamsız olur.
# Her sonuç satırı anında diske yazılır: results/bisect.txt
# Kullanım (temiz açılmış kartta): sudo bash /home/gemstone/bench/scripts/board/bisect_as_root.sh
cd /home/gemstone/bench
source /opt/t3-edgeai-env >/dev/null
mkdir -p results/bisect
OUT=results/bisect.txt
: > "$OUT"
log() { echo "$*" | tee -a "$OUT"; sync "$OUT"; }
log "=== bisect başladı $(date +%T)"
for n in 28 36 37 45 51 60; do
  m=yolov8n_cut$n
  timeout -k 5 60 python3 -u scripts/board/ep_run.py "models/onnx_debug/$m.onnx" "models/artifacts_debug/$m" 0 \
    > "results/bisect/$m.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    log "$m OK   $(grep -a 'run 2' "results/bisect/$m.log" | tr -s ' ')"
  elif [ $rc -eq 124 ] || [ $rc -eq 137 ]; then
    log "$m HANG (60 sn'de bitmedi) -> durduruldu"
    break
  else
    log "$m HATA rc=$rc: $(tail -2 "results/bisect/$m.log" | tr '\n' ' ')"
  fi
done
log "=== bitti $(date +%T)"
chown -R gemstone:gemstone results
echo "BITTI - HANG varsa kartı yeniden başlatmak gerekir"
