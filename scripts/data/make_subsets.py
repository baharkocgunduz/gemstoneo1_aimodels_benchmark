#!/usr/bin/env python3
"""COCO val2017'den sabit benchmark ve kalibrasyon alt kümelerini oluşturur.

Ne yapar (kısaca):
  * val2017'deki 5000 görüntüden, en az bir nesne etiketi olanları alır.
  * Sabit bir "seed" (rastgelelik tohumu) ile bunlardan 1000 tanesini benchmark için seçer.
    Seed sabit olduğu için script her çalıştığında aynı 1000 görüntü çıkar.
  * Geriye kalan görüntülerden 100 tanesini kalibrasyon için seçer.
    Böylece kalibrasyonda kullanılan görüntüler benchmark'ta asla yer almaz.
  * Benchmark görüntülerine ait etiketleri ayrı bir COCO json dosyasına yazar
    (mAP hesabında bu dosya kullanılır).

Kullanım:
  python3 scripts/data/make_subsets.py \
      --ann  /yol/annotations/instances_val2017.json \
      --out  data/splits

Sadece Python standart kütüphanesi kullanır, ek paket gerekmez.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

SEED = 42
N_BENCH = 1000
N_CALIB = 100


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ann", required=True, help="instances_val2017.json yolu")
    p.add_argument("--out", default="data/splits", help="çıktı klasörü")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--n-bench", type=int, default=N_BENCH)
    p.add_argument("--n-calib", type=int, default=N_CALIB)
    a = p.parse_args()

    coco = json.loads(Path(a.ann).read_text())
    imgs = {im["id"]: im for im in coco["images"]}

    # Kalabalık (iscrowd) olmayan en az bir etiketi olan görüntüler
    with_ann = sorted({an["image_id"] for an in coco["annotations"] if not an.get("iscrowd", 0)})
    print(f"val2017 toplam görüntü: {len(imgs)}, etiketli görüntü: {len(with_ann)}")

    rng = random.Random(a.seed)
    shuffled = with_ann[:]  # sıralı listeden başlamak sonucu her makinede aynı yapar
    rng.shuffle(shuffled)
    bench_ids = sorted(shuffled[: a.n_bench])
    calib_ids = sorted(shuffled[a.n_bench : a.n_bench + a.n_calib])
    assert not set(bench_ids) & set(calib_ids), "benchmark ve kalibrasyon kesişmemeli"

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def write_list(name: str, ids: list[int]) -> None:
        (out / name).write_text("\n".join(imgs[i]["file_name"] for i in ids) + "\n")

    write_list(f"benchmark_{a.n_bench}.txt", bench_ids)
    write_list(f"calib_{a.n_calib}.txt", calib_ids)

    bench_set = set(bench_ids)
    sub = {
        "info": coco.get("info", {}),
        "licenses": coco.get("licenses", []),
        "categories": coco["categories"],
        "images": [imgs[i] for i in bench_ids],
        "annotations": [an for an in coco["annotations"] if an["image_id"] in bench_set],
    }
    ann_path = out / f"instances_val2017_bench{a.n_bench}.json"
    ann_path.write_text(json.dumps(sub))

    # Herkesin aynı listeyi ürettiğini doğrulamak için parmak izi
    digest = hashlib.sha256((out / f"benchmark_{a.n_bench}.txt").read_bytes()).hexdigest()[:16]
    print(f"benchmark: {len(bench_ids)} görüntü, {len(sub['annotations'])} etiket")
    print(f"kalibrasyon: {len(calib_ids)} görüntü")
    print(f"benchmark listesi sha256 (ilk 16): {digest}")
    print(f"çıktılar: {out.resolve()}")


if __name__ == "__main__":
    main()
