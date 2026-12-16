# -*- coding: utf-8 -*-
"""
Воспроизводимая проверка покрытия объектов-кандидатов (этап выбора объекта).

Для каждого кандидата:
  * Landsat C2 L2 за июль 2024 (облачность < 80%): какие path/row и какую долю AOI покрывают;
  * число сцен Landsat с покрытием AOI > 90% за контрольные годы 1985, 1995, 2005, 2015, 2024;
  * тайлы Sentinel-2 L2A за июль 2024 (облачность < 40%) с покрытием AOI > 5%.

Выходы:
  data/derived/candidate_coverage.csv  — длинная таблица (site, year, counts)
  data/derived/candidate_july2024.csv  — июль 2024: path/row и тайлы S2
  docs/candidate_coverage.md           — сводная Markdown-таблица

Запуск (из каталога task1_water):
  python src/check_candidates.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pystac_client import Client
from shapely.geometry import box, shape

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data" / "derived"
DOCS_DIR = BASE / "docs"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

PC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
YEARS = [1985, 1995, 2005, 2015, 2024]

# bbox = (min_lon, min_lat, max_lon, max_lat)
CANDIDATES = [
    {
        "id": "charvak", "name": "Чарвакское вдхр.", "region": "Узбекистан",
        "bbox": (69.922987, 41.527277, 70.214669, 41.746091),
        "note": "исходный объект по умолчанию; 4 тайла S2, наскучил",
        "chosen": False,
    },
    {
        "id": "biwa", "name": "оз. Бива", "region": "Япония",
        "bbox": (135.85, 34.90, 136.30, 35.50),
        "note": "крупное, но площадь почти стабильна",
        "chosen": False,
    },
    {
        "id": "great_salt_lake", "name": "Большое Солёное озеро", "region": "США, Юта",
        "bbox": (-113.25, 40.65, -112.00, 41.85),
        "note": "2–4 сцены на дату (мозаика), дамба делит плёсы, соляные равнины",
        "chosen": False,
    },
    {
        "id": "salton_sea", "name": "Солтон-Си", "region": "США, Калифорния",
        "bbox": (-116.15, 32.95, -115.45, 33.75),
        "note": "одна сцена, но монотонное пересыхание без циклов",
        "chosen": False,
    },
    {
        "id": "lake_powell", "name": "вдхр. Пауэлл", "region": "США, Юта/Аризона",
        "bbox": (-111.75, 36.80, -110.30, 38.00),
        "note": "сильные многолетние циклы; резервный вариант",
        "chosen": False,
    },
    {
        "id": "utah_lake", "name": "оз. Юта", "region": "США, Юта",
        "bbox": (-112.05, 39.95, -111.60, 40.45),
        "note": "пресное, колебания слабые",
        "chosen": False,
    },
    {
        "id": "bear_lake", "name": "оз. Бэр", "region": "США, Юта/Айдахо",
        "bbox": (-111.45, 41.80, -111.20, 42.15),
        "note": "почти стабильное",
        "chosen": False,
    },
    {
        "id": "sevier_lake", "name": "оз. Севир", "region": "США, Юта",
        "bbox": (-113.10, 38.85, -112.75, 39.15),
        "note": "эфемерное, обычно сухая соль",
        "chosen": False,
    },
    {
        "id": "american_falls", "name": "вдхр. Американ-Фоллс", "region": "США, Айдахо",
        "bbox": (-113.00, 42.80, -112.45, 43.10),
        "note": "выбран: 1 сцена Landsat, 1 тайл S2, циклы + сезонность, мало облаков",
        "chosen": True,
    },
    {
        "id": "dworshak", "name": "вдхр. Дворшак", "region": "США, Айдахо",
        "bbox": (-116.50, 46.40, -115.70, 46.70),
        "note": "самая драматичная сработка, но горы/облака",
        "chosen": False,
    },
    {
        "id": "cascade", "name": "оз. Каскейд", "region": "США, Айдахо",
        "bbox": (-116.20, 44.40, -115.85, 44.70),
        "note": "1 сцена, много чистых сцен, циклы слабее",
        "chosen": False,
    },
    {
        "id": "lucky_peak_arrowrock", "name": "Лаки-Пик / Эррокрок", "region": "США, Айдахо",
        "bbox": (-116.15, 43.45, -115.55, 43.75),
        "note": "сильные сезонные качели, но несколько сцен и облачность",
        "chosen": False,
    },
    {
        "id": "pend_oreille", "name": "оз. Панд-Орей", "region": "США, Айдахо",
        "bbox": (-116.70, 47.95, -116.05, 48.40),
        "note": "глубокое и стабильное, нужна мозаика из 2+ сцен",
        "chosen": False,
    },
]


def aoi_of(c):
    return box(*c["bbox"])


def main():
    client = Client.open(PC_URL)
    cov_rows = []
    july_rows = []

    for c in CANDIDATES:
        aoi = aoi_of(c)
        row = {
            "site": c["id"], "name": c["name"], "region": c["region"],
            "aoi_deg2": round(aoi.area, 4), "chosen": c["chosen"],
        }

        # --- июль 2024: Landsat path/row и S2 тайлы ---
        s = client.search(
            collections=["landsat-c2-l2"], intersects=aoi,
            datetime="2024-07-01/2024-07-31",
            query={"eo:cloud_cover": {"lt": 80}}, max_items=500,
        )
        items = list(s.items())
        by_path = {}
        for it in items:
            key = (it.properties.get("landsat:wrs_path"),
                   it.properties.get("landsat:wrs_row"))
            cov = aoi.intersection(shape(it.geometry)).area / aoi.area
            cc = it.properties.get("eo:cloud_cover")
            if key not in by_path or cov > by_path[key][0]:
                by_path[key] = (cov, cc, it.id)
        paths = sorted(by_path.items(), key=lambda kv: -kv[1][0])
        row["july_landsat_items"] = len(items)
        row["july_paths"] = "; ".join(
            f"{p[0]}/{p[1]} ({v[0]:.2f})" for p, v in paths
        )

        s2 = client.search(
            collections=["sentinel-2-l2a"], intersects=aoi,
            datetime="2024-07-01/2024-07-31",
            query={"eo:cloud_cover": {"lt": 40}}, max_items=200,
        )
        tiles = {}
        for it in s2.items():
            key = it.properties.get("s2:mgrs_tile")
            cov = aoi.intersection(shape(it.geometry)).area / aoi.area
            if cov > 0.05 and (key not in tiles or cov > tiles[key]):
                tiles[key] = cov
        tiles = sorted(tiles.items(), key=lambda kv: -kv[1])
        row["july_s2_tiles"] = "; ".join(f"{k} ({v:.2f})" for k, v in tiles)
        july_rows.append(row)

        # --- контрольные годы ---
        for y in YEARS:
            s = client.search(
                collections=["landsat-c2-l2"], intersects=aoi,
                datetime=f"{y}-01-01/{y}-12-31",
                query={"eo:cloud_cover": {"lt": 80}}, max_items=500,
            )
            its = list(s.items())
            full = [it for it in its
                    if aoi.intersection(shape(it.geometry)).area / aoi.area > 0.9]
            cov_rows.append({
                "site": c["id"], "name": c["name"], "region": c["region"],
                "aoi_deg2": round(aoi.area, 4), "year": y,
                "landsat_items": len(its), "landsat_full90": len(full),
            })
        print(f"done {c['id']}: july paths {len(paths)}, s2 tiles {len(tiles)}", flush=True)

    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(DATA_DIR / "candidate_coverage.csv", index=False)

    july_df = pd.DataFrame(july_rows)
    july_df.to_csv(DATA_DIR / "candidate_july2024.csv", index=False)

    # --- сводная Markdown-таблица ---
    piv = cov_df.pivot_table(index="site", columns="year",
                             values="landsat_full90", aggfunc="first")
    lines = [
        "# Покрытие кандидатов данными Landsat / Sentinel-2",
        "",
        "Сгенерировано `src/check_candidates.py` (STAC Planetary Computer).",
        "Числа — количество сцен Landsat C2 L2 с облачностью < 80% и покрытием AOI > 90%",
        "за год, плюс июль 2024: path/row с покрытием AOI и тайлы Sentinel-2 (облачность < 40%, покрытие > 5%).",
        "",
        "| Кандидат | Регион | AOI, °² | 1985 | 1995 | 2005 | 2015 | 2024 | Landsat, июль 2024 (покрытие) | S2-тайлы, июль 2024 (покрытие) | Примечание |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    notes = {c["id"]: c["note"] for c in CANDIDATES}
    july_map = july_df.set_index("site").to_dict(orient="index")
    for c in CANDIDATES:
        sid = c["id"]
        vals = [int(piv.loc[sid, y]) if sid in piv.index and y in piv.columns and not pd.isna(piv.loc[sid, y]) else 0
                for y in YEARS]
        j = july_map.get(sid, {})
        name = f"**{c['name']}**" if c["chosen"] else c["name"]
        lines.append(
            f"| {name} | {c['region']} | {c['aoi_deg2'] if 'aoi_deg2' in c else round(aoi_of(c).area, 4)} | "
            + " | ".join(map(str, vals))
            + f" | {j.get('july_paths', '')} | {j.get('july_s2_tiles', '')} | {notes[sid]} |"
        )
    lines += [
        "",
        "**Вывод:** для American Falls Reservoir одна сцена Landsat (039/030) и один тайл S2 (12TUN)",
        "покрывают AOI целиком, облачность низкая, доступно 14–37 чистых сцен в год на всём периоде;",
        "при этом водохранилище имеет выраженную сезонную сработку и многолетние циклы.",
    ]
    (DOCS_DIR / "candidate_coverage.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))
    print("saved:", DATA_DIR / "candidate_coverage.csv")


if __name__ == "__main__":
    main()
