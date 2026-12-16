# -*- coding: utf-8 -*-
"""
Объединение результатов нескольких запусков pipeline.py
(например, параллельных прогонов по разным годам) в один ряд.

Пример:
  python src/merge_runs.py data/derived/scenes_full_1984_2000.csv \
      data/derived/scenes_full_2001_2012.csv data/derived/scenes_full_2013_2025.csv \
      --out full_1984_2025
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data" / "derived"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="CSV со сценами (пути или glob)")
    ap.add_argument("--out", required=True, help="имя итогового ряда")
    args = ap.parse_args()

    files: list[str] = []
    for pat in args.inputs:
        if any(ch in pat for ch in "*?["):
            files.extend(sorted(glob.glob(pat)))
        else:
            files.append(pat)
    if not files:
        raise SystemExit("no input files")

    rej_frames = []
    for f in files:
        tag = Path(f).stem.removeprefix("scenes_")
        rej_path = DATA_DIR / f"rejections_{tag}.csv"
        if rej_path.exists():
            r = pd.read_csv(rej_path)
            r["run_tag"] = tag
            rej_frames.append(r)
    if rej_frames:
        rej = pd.concat(rej_frames, ignore_index=True)
        rej.to_csv(DATA_DIR / f"rejections_{args.out}.csv", index=False)
        print("rejections:", len(rej), rej["reason"].value_counts().to_dict())

    frames = [pd.read_csv(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["item_id"]).copy()
    df["date"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(None)
    df["month"] = df["date"].dt.to_period("M").astype(str)
    df = df.sort_values(["sensor", "date"]).reset_index(drop=True)

    scenes_path = DATA_DIR / f"scenes_{args.out}.csv"
    df.to_csv(scenes_path, index=False)

    monthly = (
        df.groupby(["sensor", "month"], as_index=False)
        .agg(
            area_km2=("area_km2", "median"),
            area_min=("area_km2", "min"),
            area_max=("area_km2", "max"),
            n_scenes=("area_km2", "size"),
            cloud_frac=("cloud_frac", "median"),
        )
        .sort_values(["sensor", "month"])
    )
    monthly.to_csv(DATA_DIR / f"monthly_{args.out}.csv", index=False)

    combined = (
        df.groupby("month", as_index=False)
        .agg(area_km2=("area_km2", "median"), n_scenes=("area_km2", "size"))
    )
    combined.to_csv(DATA_DIR / f"monthly_combined_{args.out}.csv", index=False)

    print(f"merged {len(files)} files, {len(df)} scenes -> {scenes_path}")
    print(df.groupby("sensor")["area_km2"].agg(["count", "min", "median", "max"]))
    print("monthly rows:", len(monthly), "combined:", len(combined))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
