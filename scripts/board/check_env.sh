#!/usr/bin/env bash
# Gemstone O1 kartında çalıştırılır. Kartın yapay zeka için hazır olup olmadığını
# ve hangi sürümleri içerdiğini raporlar. Çıktıyı olduğu gibi journal'a ekleyeceğiz.
#
# Kullanım (kartta):  bash check_env.sh 2>&1 | tee board_env.txt

section() { echo; echo "===== $1 ====="; }

section "Sistem"
uname -a
cat /etc/os-release 2>/dev/null | grep -E '^(PRETTY_NAME|VERSION_ID)='
echo "Bellek:"; free -h
echo "Disk:"; df -h / | tail -1

section "Gemstone Edge AI paketleri"
dpkg -l 2>/dev/null | grep -Ei 't3-|edgeai|tidl|onnxruntime|tflite|tiovx' || echo "(eşleşen paket yok)"

section "Edge AI ortam dosyası"
if [ -f /opt/t3-edgeai-env ]; then
  echo "/opt/t3-edgeai-env mevcut:"; cat /opt/t3-edgeai-env
else
  echo "/opt/t3-edgeai-env YOK  -> 't3-gem-o1-edgeai' paketi kurulmamış olabilir"
fi

section "Device tree overlay (uEnv.txt)"
grep -E '^overlays=' /boot/uEnv.txt 2>/dev/null || echo "(uEnv.txt okunamadı)"
grep -q 'edgeai-apps' /boot/uEnv.txt 2>/dev/null \
  && echo "edgeai-apps overlay ETKİN" \
  || echo "edgeai-apps overlay ETKİN DEĞİL"

section "TIDL / TIOVX kütüphaneleri"
for f in libtidl_onnxrt_EP.so libtidl_tfl_delegate.so libvx_tidl_rt.so libtivision_apps.so; do
  path=$(find / -name "$f" 2>/dev/null | head -1)
  echo "$f: ${path:-BULUNAMADI}"
done

section "Hızlandırıcı çekirdekleri (remoteproc)"
for r in /sys/class/remoteproc/remoteproc*; do
  [ -e "$r" ] || continue
  echo "$(basename "$r"): $(cat "$r/name" 2>/dev/null) - $(cat "$r/state" 2>/dev/null) - fw: $(cat "$r/firmware" 2>/dev/null)"
done

section "Python ve çalışma ortamları"
python3 --version 2>&1
python3 - <<'EOF' 2>&1
for m in ("onnxruntime", "numpy", "cv2", "tflite_runtime", "pycocotools"):
    try:
        mod = __import__(m)
        print(f"{m}: {getattr(mod, '__version__', 'var')}")
        if m == "onnxruntime":
            print("  providers:", mod.get_available_providers())
    except Exception as e:
        print(f"{m}: YOK ({e.__class__.__name__})")
EOF

section "TIDL sürüm ipuçları"
find / -maxdepth 4 \( -iname '*tidl*version*' -o -iname 'TIDL_VERSION*' \) 2>/dev/null | head
strings "$(find / -name libvx_tidl_rt.so 2>/dev/null | head -1)" 2>/dev/null | grep -Eo '[0-9]{2}_[0-9]{2}_[0-9]{2}_[0-9]{2}' | sort -u | head
echo; echo "Bitti."
