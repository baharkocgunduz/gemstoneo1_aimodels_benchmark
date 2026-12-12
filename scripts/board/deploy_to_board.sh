#!/usr/bin/env bash
# Benchmark için gerekenleri PC'den karta kopyalar (PC'de, bench klasöründe çalıştırılır).
# Kopyalananlar: scriptler, görüntü listeleri, modeller + TIDL artifacts, 1000 benchmark görüntüsü.
#
# Kullanım: bash scripts/board/deploy_to_board.sh gemstone@<KART_IP> [hedef_klasör]
set -euo pipefail
TARGET="${1:?kullanım: $0 kullanici@kart_ip [hedef_klasör]}"
DEST="${2:-bench}"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/datasets/coco/val2017" "$STAGE/data"
cp -r scripts "$STAGE/"
cp -r data/splits "$STAGE/data/"
cp -r models "$STAGE/"
# tempDir sadece derleme sırasında hata ayıklama için (~100+ MB), kartta gerekmiyor
find "$STAGE/models/artifacts" -type d -name tempDir -prune -exec rm -rf {} + 2>/dev/null || true
while read -r f; do
  [ -n "$f" ] && ln "datasets/coco/val2017/$f" "$STAGE/datasets/coco/val2017/$f" 2>/dev/null \
    || cp "datasets/coco/val2017/$f" "$STAGE/datasets/coco/val2017/$f"
done < data/splits/benchmark_1000.txt
echo ">> karta gönderilecek boyut: $(du -sh "$STAGE" | cut -f1)"

ssh "$TARGET" "mkdir -p $DEST"
# rsync varsa kaldığı yerden devam edebilir, yoksa scp
if ssh "$TARGET" command -v rsync >/dev/null 2>&1 && command -v rsync >/dev/null; then
  rsync -a --info=progress2 "$STAGE/" "$TARGET:$DEST/"
else
  scp -r "$STAGE/." "$TARGET:$DEST/"
fi
echo ">> tamam: $TARGET:$DEST"
