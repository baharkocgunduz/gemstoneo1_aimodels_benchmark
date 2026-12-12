#!/usr/bin/env bash
# Kalıcı `tidl` container'ında, TI'ın setup.sh'ının ayarladığı ortamla (SOC=am67a) komut çalıştırır.
# setup.sh'ı tekrar çağırmaz; çünkü setup.sh her çağrıldığında TI paketlerini yeniden indirip kuruyor (~8 dk).
# Kullanım: scripts/pc/tidl_exec.sh <komut...>   (container içinde çalışma klasörü: /home/root/bench)
# Ön koşul: `tidl` container'ı açık olmalı (bilgisayar yeniden başladıysa: docker start tidl)
exec docker exec -w /home/root/bench \
  -e SOC=am67a -e TIDL_TOOLS_PATH=/home/root/tools/AM67A/tidl_tools \
  -e LD_LIBRARY_PATH=/home/root/tools/AM67A/tidl_tools:/home/root/tools/osrt_deps:/home/root/tools/osrt_deps/opencv_4.2.0_x86_u22/opencv/ \
  -e CGT7X_ROOT=/home/root/tools/ti-cgt-c7000_5.0.0.LTS \
  -e ARM64_GCC_PATH=/home/root/tools/arm-gnu-toolchain-13.2.Rel1-x86_64-aarch64-none-linux-gnu \
  tidl "$@"
