#!/bin/bash
# run_all_as_root.sh'i arka planda (ssh oturumu kapansa da sürecek şekilde) başlatır. Kullanım: sudo bash start_benchmark_as_root.sh
cd /home/gemstone/bench
setsid nohup bash run_all_as_root.sh > results/run_all.log 2>&1 < /dev/null &
sleep 3
if pgrep -f run_all_as_root.sh >/dev/null; then echo "BASLADI: $(head -1 results/run_all.log)"; else echo "BASLAMADI:"; cat results/run_all.log; fi
