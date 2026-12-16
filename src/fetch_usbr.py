# -*- coding: utf-8 -*-
"""
Загрузка независимых данных USBR Hydromet по American Falls Reservoir (AMF).

Источник (публичный, без авторизации):
  https://www.usbr.gov/pn-bin/daily?station=amf&format=html
      &year=1984&month=1&day=1&year=2026&month=12&day=31
      &pcode=fb&pcode=af&pcode=sa

Параметры:
  fb — Reservoir Water Surface Elevation, ft (1925–)
  af — Reservoir Water Storage, acre-feet (1925–)
  sa — Surface Area, acres (2018–2025, в месячных/дневных данных USBR)

Выход:
  data/derived/usbr_amf_daily.csv
    date, elev_ft, storage_af, area_acres, area_km2
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import requests

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data" / "derived"
URL = (
    "https://www.usbr.gov/pn-bin/daily"
    "?station=amf&format=html"
    "&year={y0}&month=1&day=1&year={y1}&month=12&day=31"
    "&pcode=fb&pcode=af&pcode=sa"
)
ACRE_KM2 = 0.0040468564224

ROW_RE = re.compile(
    r"<tr><td>(\d{4}-\d{2}-\d{2})</td><td>([^<]*)</td><td>([^<]*)</td><td>([^<]*)</td></tr>"
)


def parse_num(s: str):
    s = s.strip().replace(",", "")
    if s in ("", "m", "M", "NaN", "--"):
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=1984)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("--out", default=str(DATA_DIR / "usbr_amf_daily.csv"))
    ap.add_argument("--save-html", default=str(BASE / "data" / "raw" / "usbr_amf_daily.html"))
    args = ap.parse_args()

    url = URL.format(y0=args.start_year, y1=args.end_year)
    print("GET", url)
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    html = r.text
    Path(args.save_html).parent.mkdir(parents=True, exist_ok=True)
    Path(args.save_html).write_text(html, encoding="utf-8", errors="replace")

    rows = []
    for m in ROW_RE.finditer(html):
        date, fb, af, sa = m.groups()
        rows.append({
            "date": date,
            "elev_ft": parse_num(fb),
            "storage_af": parse_num(af),
            "area_acres": parse_num(sa),
        })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["area_km2"] = df["area_acres"] * ACRE_KM2
    df.to_csv(args.out, index=False)

    print(f"saved {len(df)} rows -> {args.out}")
    print("range:", df["date"].min().date(), "..", df["date"].max().date())
    print("non-null:", df.notna().sum().to_dict())
    print("elev range ft:", df["elev_ft"].min(), df["elev_ft"].max())
    print("area_km2 range:", df["area_km2"].min(), df["area_km2"].max())
    print(df.tail(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
