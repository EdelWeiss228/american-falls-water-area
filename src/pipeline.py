# -*- coding: utf-8 -*-
"""
Площадь водной поверхности выбранного водоёма по Landsat/Sentinel-2 (задача I).

Метод
-----
  MNDWI = (Green - SWIR1) / (Green + SWIR1)
  вода = MNDWI > 0 и NIR < 0.2 на безоблачных пикселях
  берём крупнейшую 8-связную компоненту (водохранилище)
  площадь = число пикселей * площадь пикселя

Запуск
------
  python pipeline.py --site american_falls --start 2024-01 --end 2024-12 --tag pilot_2024

Выходы
------
  data/derived/scenes_<tag>.csv
  data/derived/monthly_<tag>.csv
  data/derived/monthly_combined_<tag>.csv
  data/derived/masks/<sensor>_<date>.tif  (для карт)
  figures/<tag>_series.png / .pdf
  figures/<tag>_maps.png / .pdf
  logs/<tag>.log
"""

from __future__ import annotations

import argparse
import calendar
import fcntl
import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import planetary_computer
import rasterio
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds
from scipy import ndimage
from shapely.geometry import box

from sites import SITES

# ---------------------------------------------------------------------------
# Пути и константы
# ---------------------------------------------------------------------------

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data" / "derived"
MASK_DIR = DATA_DIR / "masks"
FIG_DIR = BASE / "figures"
LOG_DIR = BASE / "logs"
for _d in (DATA_DIR, MASK_DIR, FIG_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

PC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTIONS = {"landsat": "landsat-c2-l2", "s2": "sentinel-2-l2a"}
ZONE_PATH = MASK_DIR / "reservoir_zone.tif"
SENSOR_LABELS = {"landsat": "Landsat 8/9", "s2": "Sentinel-2"}
SENSOR_COLORS = {"landsat": "#1f77b4", "s2": "#2ca02c"}

CLOUD_MAX = 80.0          # фильтр STAC по облачности сцены, %
CLOUD_FRAC_MAX = 0.40     # макс. доля невалидных пикселей внутри AOI
MIN_WATER_KM2 = 0.05      # минимальная площадь, чтобы считать сцену пригодной

LANDSAT_SCALE = (2.75e-5, -0.2)   # Collection 2 Level-2 surface reflectance
S2_SCALE = 1e-4
MNDWI_MIN = 0.0
NIR_MAX = 0.2

log = logging.getLogger("water")


def setup_logging(tag: str):
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(LOG_DIR / f"{tag}.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)


def write_run_manifest(tag: str, args, site: dict, grids: dict, df: pd.DataFrame,
                       monthly: pd.DataFrame, outputs: list[str], counts: dict,
                       started_at: datetime) -> None:
    """Сохраняет метаданные запуска (logs/run_<tag>.json) и добавляет строку в logs/runs.csv."""
    finished_at = datetime.now(timezone.utc)
    pkgs = ["rasterio", "pystac-client", "planetary-computer", "pandas", "numpy",
            "scipy", "statsmodels", "matplotlib", "pyproj", "shapely"]
    versions = {}
    for p in pkgs:
        try:
            versions[p] = version(p)
        except PackageNotFoundError:
            versions[p] = None
    grid_info = {}
    for s in args.sensors:
        g = grids[s]
        grid_info[s] = {
            "crs": g["crs"], "res_m": g["res"], "width": g["width"],
            "height": g["height"], "bounds_utm": [round(v, 2) for v in g["bounds"]],
        }
    manifest = {
        "tag": tag,
        "site": site["id"],
        "argv": sys.argv,
        "started_at": started_at.isoformat(timespec="seconds"),
        "finished_at": finished_at.isoformat(timespec="seconds"),
        "duration_s": round((finished_at - started_at).total_seconds(), 1),
        "parameters": {
            "start": args.start, "end": args.end, "sensors": args.sensors,
            "max_cloud_scene_pct": args.max_cloud,
            "max_cloud_frac_aoi": args.max_cloud_frac,
            "mndwi_min": MNDWI_MIN, "nir_max": NIR_MAX,
            "min_water_km2": MIN_WATER_KM2,
            "zone_valid_min": args.zone_valid_min,
            "zone_path": args.zone,
            "aoi_wgs84": list(site["aoi_wgs84"]), "utm": site["utm"],
            "landsat_path": site["landsat_path"], "landsat_row": site["landsat_row"],
            "s2_tile": site["s2_tile"],
        },
        "grids": grid_info,
        "counts": counts,
        "results": {
            "n_scenes": int(len(df)),
            "n_monthly_rows": int(len(monthly)),
            "first_scene": str(df["date"].min()),
            "last_scene": str(df["date"].max()),
            "area_min_km2": round(float(df["area_km2"].min()), 2),
            "area_max_km2": round(float(df["area_km2"].max()), 2),
            "area_median_km2": round(float(df["area_km2"].median()), 2),
        },
        "outputs": outputs,
        "environment": {"python": platform.python_version(), "packages": versions},
    }
    (LOG_DIR / f"run_{tag}.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    runs_csv = LOG_DIR / "runs.csv"
    row = {
        "tag": tag, "site": site["id"], "started_at": manifest["started_at"],
        "finished_at": manifest["finished_at"], "duration_s": manifest["duration_s"],
        "period": f"{args.start}..{args.end}", "sensors": "+".join(args.sensors),
        "n_scenes": manifest["results"]["n_scenes"],
        "n_monthly_rows": manifest["results"]["n_monthly_rows"],
        "area_min_km2": manifest["results"]["area_min_km2"],
        "area_max_km2": manifest["results"]["area_max_km2"],
    }
    with open(runs_csv, "a", newline="", encoding="utf-8") as fh:
        import csv
        fcntl.flock(fh, fcntl.LOCK_EX)
        header = fh.tell() == 0
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if header:
            writer.writeheader()
        writer.writerow(row)
        fh.flush()
        fcntl.flock(fh, fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# Сетка и чтение
# ---------------------------------------------------------------------------

def make_grid(site: dict, res: int) -> dict:
    xmin, ymin, xmax, ymax = transform_bounds(
        "EPSG:4326", site["utm"], *site["aoi_wgs84"]
    )
    width = int(round((xmax - xmin) / res))
    height = int(round((ymax - ymin) / res))
    return {
        "crs": site["utm"],
        "bounds": (xmin, ymin, xmax, ymax),
        "transform": from_origin(xmin, ymax, res, res),
        "width": width,
        "height": height,
        "res": res,
    }


def read_asset(item, key: str, grid: dict, resampling: Resampling):
    """Читает COG-ассет в общую сетку UTM, возвращает masked array."""
    asset = item.assets[key]
    with rasterio.open(asset.href) as src:
        with WarpedVRT(
            src,
            crs=grid["crs"],
            transform=grid["transform"],
            width=grid["width"],
            height=grid["height"],
            resampling=resampling,
        ) as vrt:
            return vrt.read(1, masked=True)


def read_asset_same_crs_window(item, key: str, grid: dict, resampling: Resampling):
    """Быстрое чтение, когда CRS ассета совпадает с сеткой (S2 тайл 12TUN в EPSG:32612).

    Вместо WarpedVRT (который на 10-м каналах S2 читает десятки блоков без
    использования overview и тратит ~50-70 с на канал) читаем только окно AOI
    с out_shape (GDAL использует overview) и локально перепроецируем массив
    в целевую сетку тем же resampling. На тесте апреля 2024: ~9 с/канал вместо ~70 с.
    """
    asset = item.assets[key]
    x0 = grid["transform"].c
    y0 = grid["transform"].f
    x1 = x0 + grid["width"] * grid["res"]
    y1 = y0 - grid["height"] * grid["res"]
    with rasterio.open(asset.href) as src:
        if src.crs.to_string() != grid["crs"]:
            with WarpedVRT(
                src, crs=grid["crs"], transform=grid["transform"],
                width=grid["width"], height=grid["height"],
                resampling=resampling,
            ) as vrt:
                return vrt.read(1, masked=True)
        win = from_bounds(x0, y1, x1, y0, transform=src.transform)
        w, h = grid["width"], grid["height"]
        arr = src.read(1, window=win, out_shape=(h, w), resampling=resampling)
        mask = src.read_masks(1, window=win, out_shape=(h, w),
                              resampling=Resampling.nearest)
        src_tr = src.window_transform(win) * Affine.scale(win.width / w, win.height / h)
        dst = np.zeros((h, w), dtype=arr.dtype)
        reproject(
            source=arr, destination=dst, src_transform=src_tr,
            src_crs=src.crs, dst_transform=grid["transform"], dst_crs=grid["crs"],
            resampling=resampling,
        )
        dst_mask = np.zeros((h, w), dtype=np.uint8)
        reproject(
            source=mask, destination=dst_mask, src_transform=src_tr,
            src_crs=src.crs, dst_transform=grid["transform"], dst_crs=grid["crs"],
            resampling=Resampling.nearest,
        )
        return np.ma.array(dst, mask=dst_mask == 0)


def asset_scale_offset(asset, default=(1.0, 0.0)):
    bands = asset.extra_fields.get("raster:bands") or []
    if bands:
        b = bands[0]
        return float(b.get("scale", default[0])), float(b.get("offset", default[1]))
    return default


def s2_offset(item) -> float:
    """Сдвиг яркости для Sentinel-2 L2A processing baseline >= 04.00."""
    pb = item.properties.get("s2:processing_baseline")
    try:
        return -1000.0 if pb is not None and float(pb) >= 4.0 else 0.0
    except (TypeError, ValueError):
        return 0.0


def to_reflectance(arr, scale: float, offset: float) -> np.ndarray:
    return arr.astype(np.float32).filled(np.nan) * scale + offset


# ---------------------------------------------------------------------------
# Маски валидности
# ---------------------------------------------------------------------------

def landsat_valid(qa_masked) -> np.ndarray:
    """QA_PIXEL: отбрасываем fill, dilated cloud, cirrus, cloud, shadow, snow."""
    qa = qa_masked.filled(0).astype(np.uint16)
    not_masked = ~np.ma.getmaskarray(qa_masked)
    bad = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)
    return not_masked & ((qa & bad) == 0)


def s2_valid(scl_masked) -> np.ndarray:
    """SCL: оставляем vegetation(4), bare(5), water(6), unclassified(7)."""
    scl = scl_masked.filled(0).astype(np.uint8)
    not_masked = ~np.ma.getmaskarray(scl_masked)
    return not_masked & np.isin(scl, [4, 5, 6, 7])


# ---------------------------------------------------------------------------
# Обработка сцены
# ---------------------------------------------------------------------------

def load_zone(grid: dict, path=None):
    """Зона QC водохранилища (bool-массив в сетке AOI) или None."""
    if path is None:
        path = ZONE_PATH
    path = Path(path)
    if not path.exists():
        return None
    with rasterio.open(path) as src:
        if (src.width, src.height) == (grid["width"], grid["height"]):
            return src.read(1).astype(bool)
        with WarpedVRT(
            src,
            crs=grid["crs"],
            transform=grid["transform"],
            width=grid["width"],
            height=grid["height"],
            resampling=Resampling.nearest,
        ) as vrt:
            return vrt.read(1).astype(bool)


def process_item(item, sensor: str, site: dict, grid: dict, zone=None) -> dict:
    item = planetary_computer.sign(item)

    if sensor == "landsat":
        green = read_asset(item, "green", grid, Resampling.bilinear)
        swir = read_asset(item, "swir16", grid, Resampling.bilinear)
        nir = read_asset(item, "nir08", grid, Resampling.bilinear)
        qa = read_asset(item, "qa_pixel", grid, Resampling.nearest)

        sg, og = asset_scale_offset(item.assets["green"], LANDSAT_SCALE)
        ss, os_ = asset_scale_offset(item.assets["swir16"], LANDSAT_SCALE)
        sn, on = asset_scale_offset(item.assets["nir08"], LANDSAT_SCALE)
        green = to_reflectance(green, sg, og)
        swir = to_reflectance(swir, ss, os_)
        nir = to_reflectance(nir, sn, on)
        valid = landsat_valid(qa)

        qa_f = qa.filled(0).astype(np.uint16)
        not_masked_qa = ~np.ma.getmaskarray(qa)
        snow = not_masked_qa & ((qa_f & (1 << 5)) > 0)
        cloud_shadow = not_masked_qa & ((qa_f & 0b011111) > 0) & ~snow
    else:
        green = read_asset_same_crs_window(item, "B03", grid, Resampling.bilinear)
        swir = read_asset_same_crs_window(item, "B11", grid, Resampling.bilinear)
        nir = read_asset_same_crs_window(item, "B08", grid, Resampling.bilinear)
        scl = read_asset_same_crs_window(item, "SCL", grid, Resampling.nearest)

        off = s2_offset(item) * S2_SCALE
        green = to_reflectance(green, S2_SCALE, off)
        swir = to_reflectance(swir, S2_SCALE, off)
        nir = to_reflectance(nir, S2_SCALE, off)
        valid = s2_valid(scl)

        scl_f = scl.filled(0).astype(np.uint8)
        not_masked_scl = ~np.ma.getmaskarray(scl)
        snow = not_masked_scl & (scl_f == 11)
        cloud_shadow = not_masked_scl & np.isin(scl_f, [0, 1, 2, 3, 8, 9, 10])

    valid &= np.isfinite(green) & np.isfinite(swir) & np.isfinite(nir)
    valid &= (green + swir) > 1e-3

    if zone is not None:
        zone_valid_frac = float(valid[zone].mean()) if zone.any() else np.nan
        zone_snow_frac = float(snow[zone].mean()) if zone.any() else np.nan
        zone_cloud_frac = float(cloud_shadow[zone].mean()) if zone.any() else np.nan
    else:
        zone_valid_frac = zone_snow_frac = zone_cloud_frac = np.nan

    mndwi = (green - swir) / (green + swir)
    water = valid & (mndwi > MNDWI_MIN) & (nir < NIR_MAX)

    res = grid["res"]
    px_km2 = res * res / 1e6

    labels, ncomp = ndimage.label(
        water, structure=np.ones((3, 3), dtype=np.uint8)
    )
    if ncomp == 0:
        sizes = np.zeros(1, dtype=np.int64)
        largest_idx = 0
        mask = np.zeros(water.shape, dtype=bool)
        area = 0.0
        second_area = 0.0
    else:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        order = np.argsort(sizes)[::-1]
        largest_idx = int(order[0])
        second_idx = int(order[1]) if len(order) > 1 else 0
        area = float(sizes[largest_idx] * px_km2)
        second_area = float(sizes[second_idx] * px_km2) if sizes[second_idx] > 0 else 0.0
        mask = labels == largest_idx if largest_idx > 0 else np.zeros(water.shape, dtype=bool)

    valid_frac = float(valid.mean())
    return {
        "area_km2": area,
        "second_km2": second_area,
        "water_total_km2": float(water.sum() * px_km2),
        "n_components": int(ncomp),
        "valid_frac": valid_frac,
        "cloud_frac": 1.0 - valid_frac,
        "water_frac": float(water.mean()),
        "zone_valid_frac": zone_valid_frac,
        "zone_snow_frac": zone_snow_frac,
        "zone_cloud_frac": zone_cloud_frac,
        "mask": mask,
        "valid": valid,
    }


# ---------------------------------------------------------------------------
# Поиск сцен
# ---------------------------------------------------------------------------

def month_range(year: int, month: int) -> str:
    last = calendar.monthrange(year, month)[1]
    return f"{year}-{month:02d}-01T00:00:00Z/{year}-{month:02d}-{last:02d}T23:59:59Z"


def search_items(client: Client, sensor: str, site: dict, year: int, month: int,
                 max_cloud: float):
    search = client.search(
        collections=[COLLECTIONS[sensor]],
        intersects=box(*site["aoi_wgs84"]),
        datetime=month_range(year, month),
        query={"eo:cloud_cover": {"lt": max_cloud}},
        max_items=500,
    )
    items = list(search.items())
    if sensor == "landsat":
        path = site["landsat_path"]
        row = site["landsat_row"]
        items = [
            it for it in items
            if str(it.properties.get("landsat:wrs_path")).zfill(3) == path
            and str(it.properties.get("landsat:wrs_row")).zfill(3) == row
        ]
    else:
        tile = site["s2_tile"]
        items = [it for it in items if it.properties.get("s2:mgrs_tile") == tile]
    return sorted(items, key=lambda it: it.datetime)


def month_iter(start: str, end: str):
    y0, m0 = map(int, start.split("-"))
    y1, m1 = map(int, end.split("-"))
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        yield y, m
        m += 1
        if m == 13:
            y += 1
            m = 1


# ---------------------------------------------------------------------------
# Карты и графики
# ---------------------------------------------------------------------------

def read_rgb(item, sensor: str, grid: dict) -> np.ndarray:
    item = planetary_computer.sign(item)
    if sensor == "landsat":
        r = read_asset(item, "red", grid, Resampling.bilinear)
        g = read_asset(item, "green", grid, Resampling.bilinear)
        b = read_asset(item, "blue", grid, Resampling.bilinear)
        sr, or_ = asset_scale_offset(item.assets["red"], LANDSAT_SCALE)
        sg, og = asset_scale_offset(item.assets["green"], LANDSAT_SCALE)
        sb, ob = asset_scale_offset(item.assets["blue"], LANDSAT_SCALE)
        r = to_reflectance(r, sr, or_)
        g = to_reflectance(g, sg, og)
        b = to_reflectance(b, sb, ob)
    else:
        off = s2_offset(item) * S2_SCALE
        r = to_reflectance(read_asset_same_crs_window(item, "B04", grid, Resampling.bilinear), S2_SCALE, off)
        g = to_reflectance(read_asset_same_crs_window(item, "B03", grid, Resampling.bilinear), S2_SCALE, off)
        b = to_reflectance(read_asset_same_crs_window(item, "B02", grid, Resampling.bilinear), S2_SCALE, off)

    rgb = np.dstack([r, g, b])
    with np.errstate(all="ignore"):
        p2 = np.nanpercentile(rgb, 2, axis=(0, 1))
        p98 = np.nanpercentile(rgb, 98, axis=(0, 1))
    rgb = (rgb - p2) / (p98 - p2 + 1e-6)
    return np.clip(rgb, 0, 1)


def save_mask(mask: np.ndarray, sensor: str, dt: datetime, grid: dict) -> Path:
    path = MASK_DIR / f"{sensor}_{dt:%Y-%m-%d}.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=grid["height"],
        width=grid["width"],
        count=1,
        dtype="uint8",
        crs=grid["crs"],
        transform=grid["transform"],
        compress="deflate",
    ) as dst:
        dst.write(mask.astype(np.uint8), 1)
    return path


def plot_series(df: pd.DataFrame, monthly: pd.DataFrame, site: dict, tag: str,
                sensors: list[str], year_label: str | None = None):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for sensor in sensors:
        sub_all = df[df["sensor"] == sensor]
        sub_m = monthly[monthly["sensor"] == sensor]
        if sub_m.empty:
            continue
        c = SENSOR_COLORS.get(sensor, None)
        label = SENSOR_LABELS.get(sensor, sensor)
        ax.scatter(sub_all["date"], sub_all["area_km2"], s=14, alpha=0.25, color=c,
                   edgecolors="none", zorder=1)
        x = pd.to_datetime(sub_m["month"] + "-01")
        ax.plot(x, sub_m["area_km2"], marker="o", ms=6, lw=1.8, color=c,
                label=f"{label}: медиана за месяц", zorder=3)
        if "area_min" in sub_m and "area_max" in sub_m:
            ax.fill_between(x, sub_m["area_min"], sub_m["area_max"], color=c,
                            alpha=0.12, zorder=0)
    title = f"Площадь водного зеркала: {site['name_ru']}"
    if year_label:
        title += f", {year_label}"
    ax.set_title(title)
    ax.set_xlabel("Дата")
    ax.set_ylabel("Площадь, км²")
    ax.grid(alpha=0.3)
    ax.set_ylim(bottom=0)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{tag}_series.{ext}", dpi=300)
    plt.close(fig)


def plot_maps(panels: list[dict], site: dict, tag: str, grid: dict):
    if not panels:
        return
    n = len(panels)
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 5.6 * nrows))
    axes = np.atleast_1d(axes).ravel()
    xmin, ymin, xmax, ymax = grid["bounds"]
    extent = (xmin / 1000, xmax / 1000, ymin / 1000, ymax / 1000)
    for ax, p in zip(axes, panels):
        ax.imshow(p["rgb"], extent=extent, origin="upper", interpolation="nearest")
        overlay = np.zeros((*p["mask"].shape, 4), dtype=np.float32)
        overlay[p["mask"]] = [0.0, 0.45, 1.0, 0.45]
        ax.imshow(overlay, extent=extent, origin="upper", interpolation="nearest")
        ax.set_title(f"{p['date']:%Y-%m-%d} · {SENSOR_LABELS.get(p['sensor'], p['sensor'])}"
                     f" · {p['area_km2']:.1f} км²")
        ax.set_xlabel("Easting, км")
        ax.set_ylabel("Northing, км")
        ax.set_aspect("equal")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(f"{site['name_ru']}: RGB и маска воды (крупнейшая компонента)",
                 fontsize=14)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{tag}_maps.{ext}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Water area time series (Task I)")
    parser.add_argument("--site", default="american_falls", choices=list(SITES))
    parser.add_argument("--start", default="2024-01", help="YYYY-MM")
    parser.add_argument("--end", default="2024-12", help="YYYY-MM")
    parser.add_argument("--sensors", nargs="+", default=["landsat", "s2"],
                        choices=["landsat", "s2"])
    parser.add_argument("--tag", default="pilot_2024")
    parser.add_argument("--max-cloud", type=float, default=CLOUD_MAX,
                        help="STAC filter eo:cloud_cover < X")
    parser.add_argument("--max-cloud-frac", type=float, default=CLOUD_FRAC_MAX)
    parser.add_argument("--maps", nargs="*", default=["01", "04", "07", "10"],
                        help="месяцы (MM) для панели карт; пусто = без карт")
    parser.add_argument("--no-masks", action="store_true")
    parser.add_argument("--res-landsat", type=int, default=None)
    parser.add_argument("--res-s2", type=int, default=None)
    parser.add_argument("--zone", default=str(ZONE_PATH),
                        help="GeoTIFF зоны QC; 'none' отключает")
    parser.add_argument("--zone-valid-min", type=float, default=0.95)
    args = parser.parse_args()

    setup_logging(args.tag)
    site = SITES[args.site]
    res_map = dict(site["res"])
    if args.res_landsat:
        res_map["landsat"] = args.res_landsat
    if args.res_s2:
        res_map["s2"] = args.res_s2
    grids = {s: make_grid(site, res_map[s]) for s in args.sensors}
    zone_path = None if str(args.zone).lower() in ("none", "off", "") else args.zone
    zones = {s: load_zone(grids[s], zone_path) for s in args.sensors}
    log.info("site=%s aoi=%s", site["id"], site["aoi_wgs84"])
    for s in args.sensors:
        g = grids[s]
        z = zones.get(s)
        z_km2 = (float(z.sum()) * g["res"] ** 2 / 1e6) if z is not None else float("nan")
        log.info("%s grid: res=%sm %dx%d bounds=%s zone=%s", s, g["res"], g["width"],
                 g["height"], tuple(round(v, 1) for v in g["bounds"]),
                 "none" if z is None else f"{z.sum()} px ({z_km2:.1f} km2), min_valid={args.zone_valid_min}")

    client = Client.open(PC_URL)
    records: list[dict] = []
    rejections: list[dict] = []
    best: dict[tuple[str, str], tuple[float, object, dict]] = {}
    outputs: list[str] = []
    counts = {
        "scenes_searched": 0, "accepted": 0, "skipped_cloudy": 0,
        "skipped_zone": 0, "skipped_no_water": 0, "failed": 0,
        "by_sensor": {
            s: {"scenes_searched": 0, "accepted": 0, "skipped_cloudy": 0,
                "skipped_zone": 0, "skipped_no_water": 0, "failed": 0}
            for s in args.sensors
        },
    }
    started_at = datetime.now(timezone.utc)
    t0 = time.time()

    for sensor in args.sensors:
        grid = grids[sensor]
        zone = zones.get(sensor)
        for year, month in month_iter(args.start, args.end):
            ym = f"{year}-{month:02d}"
            try:
                items = search_items(client, sensor, site, year, month, args.max_cloud)
            except Exception:
                log.exception("search failed %s %s, retry in 15s", sensor, ym)
                time.sleep(15)
                items = search_items(client, sensor, site, year, month, args.max_cloud)
            log.info("%s %s: %d scenes (STAC, path/tile filtered)", sensor, ym, len(items))
            counts["scenes_searched"] += len(items)
            counts["by_sensor"][sensor]["scenes_searched"] += len(items)
            for item in items:
                t1 = time.time()
                stats = None
                last_exc = None
                for attempt in range(3):
                    try:
                        stats = process_item(item, sensor, site, grid, zone=zone)
                        break
                    except Exception as exc:
                        last_exc = exc
                        log.warning("attempt %d failed %s: %s", attempt + 1, item.id, exc)
                        if attempt < 2:
                            time.sleep(5 * (attempt + 1))
                if stats is None:
                    log.error("failed: %s: %s", item.id, last_exc)
                    counts["failed"] += 1
                    counts["by_sensor"][sensor]["failed"] += 1
                    rejections.append({
                        "item_id": item.id, "sensor": sensor, "datetime": item.datetime,
                        "cloud_cover": item.properties.get("eo:cloud_cover"),
                        "reason": "failed", "detail": str(last_exc)[:200],
                    })
                    continue
                cloud_frac = stats["cloud_frac"]
                base_rej = {
                    "item_id": item.id, "sensor": sensor, "datetime": item.datetime,
                    "cloud_cover": item.properties.get("eo:cloud_cover"),
                    "cloud_frac_aoi": round(cloud_frac, 4),
                    "zone_valid_frac": round(stats["zone_valid_frac"], 4) if np.isfinite(stats["zone_valid_frac"]) else "",
                    "zone_cloud_frac": round(stats["zone_cloud_frac"], 4) if np.isfinite(stats["zone_cloud_frac"]) else "",
                    "zone_snow_frac": round(stats["zone_snow_frac"], 4) if np.isfinite(stats["zone_snow_frac"]) else "",
                    "area_km2": round(stats["area_km2"], 2),
                    "second_km2": round(stats["second_km2"], 2),
                }
                if cloud_frac > args.max_cloud_frac:
                    log.info("skip cloudy aoi=%.2f %s", cloud_frac, item.id)
                    counts["skipped_cloudy"] += 1
                    counts["by_sensor"][sensor]["skipped_cloudy"] += 1
                    rejections.append({**base_rej, "reason": "cloudy_aoi", "detail": ""})
                    continue
                if zone is not None and np.isfinite(stats["zone_valid_frac"]) and \
                        stats["zone_valid_frac"] < args.zone_valid_min:
                    log.info("skip zone valid=%.2f snow=%.2f cloud=%.2f %s",
                             stats["zone_valid_frac"], stats["zone_snow_frac"],
                             stats["zone_cloud_frac"], item.id)
                    counts["skipped_zone"] += 1
                    counts["by_sensor"][sensor]["skipped_zone"] += 1
                    rejections.append({**base_rej, "reason": "zone_invalid",
                                       "detail": f"zone_valid={stats['zone_valid_frac']:.3f} "
                                                 f"snow={stats['zone_snow_frac']:.3f} "
                                                 f"cloud={stats['zone_cloud_frac']:.3f}"})
                    continue
                if stats["area_km2"] < MIN_WATER_KM2:
                    log.info("skip no water %.3f km2 %s", stats["area_km2"], item.id)
                    counts["skipped_no_water"] += 1
                    counts["by_sensor"][sensor]["skipped_no_water"] += 1
                    rejections.append({**base_rej, "reason": "no_water", "detail": ""})
                    continue
                counts["accepted"] += 1
                counts["by_sensor"][sensor]["accepted"] += 1

                dt = pd.to_datetime(item.datetime, utc=True).tz_convert(None)
                rec = {
                    "item_id": item.id,
                    "sensor": sensor,
                    "platform": item.properties.get("platform"),
                    "tile": item.properties.get("s2:mgrs_tile"),
                    "wrs_path": item.properties.get("landsat:wrs_path"),
                    "wrs_row": item.properties.get("landsat:wrs_row"),
                    "datetime": item.datetime,
                    "cloud_cover": item.properties.get("eo:cloud_cover"),
                    "cloud_frac": cloud_frac,
                    "valid_frac": stats["valid_frac"],
                    "water_frac": stats["water_frac"],
                    "area_km2": stats["area_km2"],
                    "second_km2": stats["second_km2"],
                    "water_total_km2": stats["water_total_km2"],
                    "n_components": stats["n_components"],
                    "zone_valid_frac": round(stats["zone_valid_frac"], 4) if np.isfinite(stats["zone_valid_frac"]) else np.nan,
                    "zone_cloud_frac": round(stats["zone_cloud_frac"], 4) if np.isfinite(stats["zone_cloud_frac"]) else np.nan,
                    "zone_snow_frac": round(stats["zone_snow_frac"], 4) if np.isfinite(stats["zone_snow_frac"]) else np.nan,
                }
                records.append(rec)
                log.info(
                    "%s %s area=%.2f km2 second=%.2f cloud=%.2f valid=%.2f (%.1fs)",
                    sensor, dt.date(), stats["area_km2"], stats["second_km2"],
                    cloud_frac, stats["valid_frac"], time.time() - t1,
                )

                key = (sensor, ym)
                if key not in best or cloud_frac < best[key][0]:
                    best[key] = (cloud_frac, item, stats)

    if not records:
        log.error("no valid scenes")
        return 1

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(None)
    df["month"] = df["date"].dt.to_period("M").astype(str)
    df = df.sort_values(["sensor", "date"])
    scenes_path = DATA_DIR / f"scenes_{args.tag}.csv"
    df.to_csv(scenes_path, index=False)
    outputs.append(str(scenes_path.relative_to(BASE)))

    rej_path = DATA_DIR / f"rejections_{args.tag}.csv"
    if rejections:
        pd.DataFrame(rejections).to_csv(rej_path, index=False)
        outputs.append(str(rej_path.relative_to(BASE)))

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
    monthly.to_csv(DATA_DIR / f"monthly_{args.tag}.csv", index=False)
    outputs.append(f"data/derived/monthly_{args.tag}.csv")

    combined = (
        df.groupby("month", as_index=False)
        .agg(area_km2=("area_km2", "median"), n_scenes=("area_km2", "size"))
    )
    combined.to_csv(DATA_DIR / f"monthly_combined_{args.tag}.csv", index=False)
    outputs.append(f"data/derived/monthly_combined_{args.tag}.csv")

    year_label = args.start[:4] if args.start[:4] == args.end[:4] else f"{args.start[:4]}–{args.end[:4]}"
    plot_series(df, monthly, site, args.tag, args.sensors, year_label=year_label)
    outputs += [f"figures/{args.tag}_series.{ext}" for ext in ("png", "pdf")]

    # Карты: лучшая сцена (по cloud_frac) за выбранные месяцы
    panels = []
    for mm in args.maps or []:
        # допускаем разные годы: берём лучший месяц mm из периода
        candidates = []
        for (sensor, key_ym), (cf, item, stats) in best.items():
            if key_ym.endswith(f"-{mm}"):
                candidates.append((cf, sensor, key_ym, item, stats))
        if not candidates:
            continue
        cf, sensor, key_ym, item, stats = min(candidates, key=lambda t: t[0])
        dt = pd.to_datetime(item.datetime, utc=True).tz_convert(None).to_pydatetime()
        grid = grids[sensor]
        rgb = read_rgb(item, sensor, grid)
        if not args.no_masks:
            mask_path = save_mask(stats["mask"], sensor, dt, grid)
            outputs.append(str(mask_path.relative_to(BASE)))
        panels.append({
            "sensor": sensor, "date": dt, "area_km2": stats["area_km2"],
            "rgb": rgb, "mask": stats["mask"],
        })
    if panels:
        plot_maps(panels, site, args.tag, grids[panels[0]["sensor"]])
        outputs += [f"figures/{args.tag}_maps.{ext}" for ext in ("png", "pdf")]

    write_run_manifest(args.tag, args, site, grids, df, monthly, outputs,
                       counts, started_at)
    log.info("done in %.1fs: %d scenes, %d monthly rows -> %s",
             time.time() - t0, len(df), len(monthly), scenes_path)
    print("\nMonthly areas:\n", monthly.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
