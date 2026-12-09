#!/usr/bin/env bash
# COCO val2017 görüntülerini ve etiketlerini indirir (PC'de çalıştırılır).
# Kullanım: bash scripts/data/download_coco_val2017.sh [hedef_klasör]
# Varsayılan hedef: ./datasets/coco
set -euo pipefail

DEST="${1:-datasets/coco}"
mkdir -p "$DEST"
cd "$DEST"

if [ ! -d val2017 ]; then
  echo ">> val2017 görüntüleri indiriliyor (~780 MB)"
  wget -c http://images.cocodataset.org/zips/val2017.zip
  unzip -q val2017.zip && rm val2017.zip
fi

if [ ! -f annotations/instances_val2017.json ]; then
  echo ">> etiketler indiriliyor (~240 MB)"
  wget -c http://images.cocodataset.org/annotations/annotations_trainval2017.zip
  unzip -q annotations_trainval2017.zip && rm annotations_trainval2017.zip
fi

echo ">> görüntü sayısı: $(ls val2017 | wc -l) (5000 olmalı)"
