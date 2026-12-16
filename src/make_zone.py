# -*- coding: utf-8 -*-
"""
Создание зоны контроля качества (QC) водохранилища.

Зона = маска воды максимального наполнения (референсная сцена) + буфер (дилатация).
Используется в pipeline.py, чтобы отбраковывать сцены, на которых облака, тени или
снег/лёд закрывают само водохранилище (а не просто долю AOI).

Пример:
  python src/make_zone.py \
      --ref data/derived/masks/landsat_2024-04-19.tif \
      --dilate 15 --out data/derived/masks/reservoir_zone.tif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

BASE = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=str(BASE / "data/derived/masks/landsat_2024-04-19.tif"))
    ap.add_argument("--dilate", type=int, default=15, help="буфер в пикселях (30 м -> 15 = 450 м)")
    ap.add_argument("--out", default=str(BASE / "data/derived/masks/reservoir_zone.tif"))
    args = ap.parse_args()

    with rasterio.open(args.ref) as src:
        mask = src.read(1).astype(bool)
        crs = src.crs
        transform = src.transform
        height, width = src.height, src.width
        res = src.res[0]

    zone = ndimage.binary_dilation(mask, iterations=args.dilate) if args.dilate > 0 else mask

    with rasterio.open(
        args.out, "w", driver="GTiff", height=height, width=width, count=1,
        dtype="uint8", crs=crs, transform=transform, compress="deflate",
    ) as dst:
        dst.write(zone.astype(np.uint8), 1)

    px_km2 = (res * res) / 1e6
    print(f"mask={mask.sum() * px_km2:.1f} km2 -> zone={zone.sum() * px_km2:.1f} km2 "
          f"(dilate {args.dilate} px = {args.dilate * res:.0f} m)")
    print("saved:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
