#!/bin/bash
# Karar testi: aynı yapıda iki minik ağ, tek fark aktivasyon (relu_net: ReLU, silu_net: SiLU = Sigmoid+Mul).
# Önce relu_net, sonra silu_net; her biri ayrı süreçte, normal (hızlı) modda, 60 sn sınırla.
# Takılan olursa durur (takılma C7x'i kilitler). Her sonuç satırı anında diske yazılır: results/silu_test.txt
# Kullanım (temiz açılmış kartta): sudo bash /home/gemstone/bench/scripts/board/silu_test_as_root.sh
cd /home/gemstone/bench
source /opt/t3-edgeai-env >/dev/null
mkdir -p results/silu_test
OUT=results/silu_test${1:+_$(echo "$@" | tr " " "_")}.txt
: > "$OUT"
log() { echo "$*" | tee -a "$OUT"; sync "$OUT"; }
log "=== silu testi başladı $(date +%T), açık kalma: $(uptime -p)"
# Varsayılan: relu_net silu_net. Başka ağlar argümanla verilebilir: ... silu_test_as_root.sh hswish_net
for m in ${@:-relu_net silu_net}; do
  timeout -k 5 60 python3 -u scripts/board/ep_run.py "models/onnx_debug/$m.onnx" "models/artifacts_debug/$m" 0 \
    > "results/silu_test/$m.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    log "$m OK   $(grep -a 'run 2' "results/silu_test/$m.log" | tr -s ' ')"
  elif [ $rc -eq 124 ] || [ $rc -eq 137 ]; then
    log "$m HANG (60 sn'de bitmedi) -> durduruldu"
    break
  else
    log "$m HATA rc=$rc: $(tail -2 "results/silu_test/$m.log" | tr '\n' ' ')"
  fi
done
log "=== bitti $(date +%T)"
chown -R gemstone:gemstone results
echo "BITTI"
