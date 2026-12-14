"""İki TIDL iz klasörünü (debug_level=4, *_float.bin) katman katman karşılaştırır.

TI docs/tidl_osr_debug.md yöntemi. Kullanım: python3 scripts/debug/compare_traces.py <referans_izler> <test_izler>
Çıktı: dataId, şekil, referans min/max, korelasyon (1 = aynı), göreli ortalama hata.
"""
import re
import sys
from pathlib import Path

import numpy as np


def compare(ref_dir: Path, test_dir: Path):
    for fa in sorted(ref_dir.glob("*_float.bin")):
        fb = test_dir / fa.name
        if not fb.exists():
            continue
        a, b = np.fromfile(fa, np.float32), np.fromfile(fb, np.float32)
        if a.size == 0 or a.size != b.size:
            continue
        data_id = int(fa.name.split("_")[3])
        shape = re.search(r"(\d+)_(\d+x\d+)_float", fa.name)
        corr = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else float("nan")
        rel = np.abs(a - b).mean() / (np.abs(a).mean() + 1e-9)
        yield data_id, f"{int(shape.group(1))}ch {shape.group(2)}", a.min(), a.max(), corr, rel


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(f"{'dataId':>6} {'şekil':>14} {'ref_min':>8} {'ref_max':>8} {'korelasyon':>10} {'göreli_hata':>11}")
    for d, s, mn, mx, c, r in compare(Path(sys.argv[1]), Path(sys.argv[2])):
        print(f"{d:>6} {s:>14} {mn:8.2f} {mx:8.2f} {c:10.4f} {r:11.3f}")


if __name__ == "__main__":
    main()
