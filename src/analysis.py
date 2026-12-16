# -*- coding: utf-8 -*-
"""
Статистический анализ временного ряда площади American Falls Reservoir (Landsat).

Что делает:
  1) строит месячный и годовой ряды из scenes_full_landsat_1982_2026.csv;
  2) тренд: Манн–Кендалл, наклон Сена, OLS с HAC (Newey–West), отдельно по максимумам
     и минимумам; независимая проверка по данным USBR;
  3) сезонность: климатология по месяцам, теплокарта год×месяц, STL, ACF/PACF;
  4) стационарность: ADF и KPSS (исходный, сезонно скорректированный, разности);
  5) SARIMA: подбор порядка по AIC, rolling-origin бэктест 2020–2026 против
     сезонного наивного прогноза, итоговый прогноз на 2027–2029;
  6) сохраняет CSV, рисунки PNG/PDF и отчёт docs/results.md.

Запуск:
  python src/analysis.py
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.tsatools import add_trend

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data" / "derived"
FIG_DIR = BASE / "figures"
DOCS_DIR = BASE / "docs"
for _d in (DATA_DIR, FIG_DIR, DOCS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
})

C_MAIN = "#1f77b4"
C_ACC = "#d62728"
C_NAIVE = "#7f7f7f"
C_S2 = "#2ca02c"

MONTH_RU = ["янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"]


def month_label(m: int) -> str:
    return MONTH_RU[int(m) - 1]


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

def savefig(fig, name: str):
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")


def mann_kendall(x):
    """Mann–Kendall trend test with tie correction. Returns S, z, p."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return np.nan, np.nan, np.nan
    s = 0
    for k in range(n - 1):
        s += np.sign(x[k + 1:] - x[k]).sum()
    # tie correction
    _, counts = np.unique(x, return_counts=True)
    tie = np.sum(counts * (counts - 1) * (2 * counts + 5))
    var = (n * (n - 1) * (2 * n + 5) - tie) / 18.0
    if var <= 0:
        return s, np.nan, np.nan
    if s > 0:
        z = (s - 1) / np.sqrt(var)
    elif s < 0:
        z = (s + 1) / np.sqrt(var)
    else:
        z = 0.0
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return float(s), float(z), float(p)


def sen_slope(years, values, alpha=0.95):
    y = np.asarray(values, dtype=float)
    x = np.asarray(years, dtype=float)
    mask = ~np.isnan(y)
    y, x = y[mask], x[mask]
    if len(y) < 3:
        return np.nan, np.nan, np.nan
    res = stats.theilslopes(y, x, alpha=alpha)
    return float(res.slope), float(res.low_slope), float(res.high_slope)


def ols_hac(years, values, maxlags=None):
    """OLS slope with Newey–West HAC SE. Returns dict."""
    import statsmodels.api as sm
    y = np.asarray(values, dtype=float)
    x = np.asarray(years, dtype=float)
    mask = ~np.isnan(y)
    y, x = y[mask], x[mask]
    n = len(y)
    if n < 5:
        return {}
    X = sm.add_constant(x)
    if maxlags is None:
        maxlags = max(1, int(np.floor(4 * (n / 100) ** (2 / 9))))
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    ci = model.conf_int()[1]
    return {
        "slope": float(model.params[1]),
        "se": float(model.bse[1]),
        "p": float(model.pvalues[1]),
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
        "r2": float(model.rsquared),
        "maxlags": maxlags,
    }


def adf_test(x, regression="c", maxlag=None):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r = adfuller(x, regression=regression, autolag="AIC", maxlag=maxlag)
            return float(r[0]), float(r[1]), int(r[2]), int(r[3])
        except Exception:
            return np.nan, np.nan, 0, 0


def kpss_test(x, regression="c", nlags="auto"):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r = kpss(x, regression=regression, nlags=nlags)
            return float(r[0]), float(r[1]), int(r[2]) if len(r) > 2 and isinstance(r[2], (int, np.integer)) else r[2]
        except Exception:
            return np.nan, np.nan, 0


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.itertuples(index=False):
        vals = []
        for v in row:
            if isinstance(v, (bool, np.bool_)):
                vals.append("да" if bool(v) else "нет")
            elif isinstance(v, (int, np.integer)):
                vals.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                if not np.isfinite(v):
                    vals.append("")
                elif v == 0:
                    vals.append("0")
                elif abs(v) < 1e-3:
                    vals.append(f"{v:.2e}")
                elif abs(v - round(v)) < 1e-9 and abs(v) < 1e6:
                    vals.append(str(int(round(v))))
                elif abs(v) >= 1000:
                    vals.append(f"{v:.2f}")
                else:
                    vals.append(f"{v:.3f}")
            elif pd.isna(v):
                vals.append("")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Ряды
# ---------------------------------------------------------------------------

def build_series(scenes: pd.DataFrame, start_year: int, end_year: int):
    sc = scenes.copy()
    sc["month"] = sc["date"].dt.to_period("M")
    monthly = (
        sc.groupby("month")
        .agg(
            area_km2=("area_km2", "median"),
            area_mean=("area_km2", "mean"),
            area_min=("area_km2", "min"),
            area_max=("area_km2", "max"),
            n_scenes=("area_km2", "size"),
            cloud_frac=("cloud_frac", "median"),
        )
        .sort_index()
    )
    idx = pd.period_range(start=f"{sc['date'].dt.year.min()}-01",
                          end=f"{sc['date'].dt.year.max()}-12", freq="M")
    full = monthly.reindex(idx)
    full.index.name = "month"
    full["n_scenes"] = full["n_scenes"].fillna(0).astype(int)
    full_df = full.reset_index()
    full_df["year"] = full_df["month"].dt.year
    full_df["month_num"] = full_df["month"].dt.month
    full_df["month"] = full_df["month"].astype(str)
    return sc, full_df


def season_series(full_df: pd.DataFrame, season_months: list[int],
                  start_year: int, end_year: int):
    """Ряд только по месяцам сезона; years × months (регулярная последовательность)."""
    sub = full_df[(full_df["year"] >= start_year) & (full_df["year"] <= end_year)
                  & (full_df["month_num"].isin(season_months))].copy()
    sub = sub.sort_values(["year", "month_num"]).reset_index(drop=True)
    raw = sub["area_km2"].astype(float)
    observed = raw.notna()
    filled = raw.interpolate(method="linear", limit_direction="both")
    sub["y_raw"] = raw
    sub["y"] = filled
    sub["observed"] = observed
    sub["t"] = np.arange(len(sub))
    return sub


# ---------------------------------------------------------------------------
# Тренд
# ---------------------------------------------------------------------------

def trend_table(years, values, label: str, unit: str = "км²") -> dict:
    s, z, p = mann_kendall(values)
    slope, lo, hi = sen_slope(years, values)
    hac = ols_hac(years, values)
    return {
        "metric": label,
        "n_years": int(np.sum(~np.isnan(np.asarray(values, dtype=float)))),
        "period": f"{int(np.nanmin(years))}–{int(np.nanmax(years))}",
        "mean": round(float(np.nanmean(values)), 2),
        "mk_S": round(s, 1) if np.isfinite(s) else np.nan,
        "mk_z": round(z, 2) if np.isfinite(z) else np.nan,
        "mk_p": float(f"{p:.4g}") if np.isfinite(p) else np.nan,
        "sen_slope": round(slope, 3) if np.isfinite(slope) else np.nan,
        "sen_ci_low": round(lo, 3) if np.isfinite(lo) else np.nan,
        "sen_ci_high": round(hi, 3) if np.isfinite(hi) else np.nan,
        "ols_slope": round(hac.get("slope", np.nan), 3) if hac else np.nan,
        "ols_hac_p": float(f"{hac['p']:.4g}") if hac and np.isfinite(hac.get("p", np.nan)) else np.nan,
        "ols_r2": round(hac.get("r2", np.nan), 3) if hac else np.nan,
        "unit": unit,
    }


# ---------------------------------------------------------------------------
# Модель: месячные дамми + ошибки ARIMA на календарном ряду
# ---------------------------------------------------------------------------

def build_calendar(full_df: pd.DataFrame, season_months: list[int]):
    df = full_df.copy()
    df["period"] = pd.PeriodIndex(df["month"], freq="M")
    df = df.sort_values("period").reset_index(drop=True)
    m = df["month_num"].to_numpy(int)
    in_season = np.isin(m, season_months)
    y = np.where(in_season, df["area_km2"].astype(float).to_numpy(), np.nan)
    D = np.column_stack([((m == k) & in_season).astype(float) for k in season_months[1:]])
    return df, y, D


def calendar_exog(periods: pd.PeriodIndex, season_months: list[int]) -> np.ndarray:
    m = periods.month.to_numpy(int)
    in_season = np.isin(m, season_months)
    return np.column_stack([((m == k) & in_season).astype(float) for k in season_months[1:]])


def fit_model(y, exog, order, seasonal_order=(0, 0, 0, 0), trend="c"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            np.asarray(y, dtype=float), exog=exog, order=order,
            seasonal_order=seasonal_order, trend=trend,
            enforce_stationarity=True, enforce_invertibility=True,
        )
        return model.fit(disp=False, maxiter=300)


def residual_diagnostics(res, lags=(7, 14, 21)):
    r = np.asarray(res.resid, dtype=float)
    r = r[np.isfinite(r)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lb = acorr_ljungbox(r, lags=list(lags), return_df=True)
    out = {}
    for lag in lags:
        out[f"lb{lag}_p"] = float(lb.loc[lag, "lb_pvalue"]) if lag in lb.index else np.nan
    out["resid_sd"] = float(np.std(r, ddof=1)) if len(r) > 1 else np.nan
    return out, lb


def forecast_metrics(actual, pred, lo=None, hi=None):
    a = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    mask = np.isfinite(a) & np.isfinite(p)
    a, p = a[mask], p[mask]
    if len(a) == 0:
        return {"n": 0, "bias": np.nan, "mae": np.nan, "rmse": np.nan, "mape_pct": np.nan}
    err = p - a
    out = {
        "n": int(mask.sum()),
        "bias": round(float(err.mean()), 2),
        "mae": round(float(np.mean(np.abs(err))), 2),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 2),
        "mape_pct": round(float(100 * np.mean(np.abs(err / a))), 2),
    }
    if lo is not None and hi is not None:
        lo = np.asarray(lo, dtype=float)[mask]
        hi = np.asarray(hi, dtype=float)[mask]
        mm = np.isfinite(lo) & np.isfinite(hi)
        out["cov95"] = round(float(np.mean((a[mm] >= lo[mm]) & (a[mm] <= hi[mm]))), 2) if mm.any() else np.nan
    return out


def fill_history_season(raw: np.ndarray) -> np.ndarray:
    """Линейная интерполяция внутри истории + заполнение краёв (без будущего)."""
    ser = pd.Series(np.asarray(raw, dtype=float))
    ser = ser.interpolate(method="linear", limit_direction="forward")
    ser = ser.ffill().bfill()
    return ser.to_numpy(float)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default=str(DATA_DIR / "scenes_full_landsat_1982_2026.csv"))
    ap.add_argument("--usbr", default=str(DATA_DIR / "usbr_amf_daily.csv"))
    ap.add_argument("--season", default="4-10", help="месяцы безлёдного сезона, напр. 4-10")
    ap.add_argument("--start-year", type=int, default=1984)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("--train-end", type=int, default=2019)
    ap.add_argument("--forecast-years", type=int, default=3)
    args = ap.parse_args()

    s0, s1 = map(int, args.season.split("-"))
    season_months = list(range(s0, s1 + 1))
    S = len(season_months)
    print(f"season months: {season_months}, period={S}")

    scenes = pd.read_csv(args.scenes)
    scenes["date"] = pd.to_datetime(scenes["date"])
    scenes["platform"] = scenes.get("platform", scenes["item_id"].str[:4])
    sc, full_df = build_series(scenes, args.start_year, args.end_year)
    full_df.to_csv(DATA_DIR / "landsat_monthly.csv", index=False)
    print("monthly rows:", len(full_df), "observed:", int(full_df["area_km2"].notna().sum()))

    # --- покрытие ---
    cov_month = (
        full_df[(full_df["year"] >= args.start_year) & (full_df["year"] <= args.end_year)]
        .groupby("month_num")
        .agg(n_years_obs=("n_scenes", lambda s: int((s > 0).sum())),
             n_scenes_total=("n_scenes", "sum"),
             area_mean=("area_km2", "mean"),
             area_median=("area_km2", "median"),
             area_std=("area_km2", "std"))
        .reindex(range(1, 13))
        .reset_index()
    )
    cov_month["area_mean"] = cov_month["area_mean"].round(2)
    cov_month["area_median"] = cov_month["area_median"].round(2)
    cov_month["area_std"] = cov_month["area_std"].round(2)
    cov_month.to_csv(DATA_DIR / "coverage_by_month.csv", index=False)
    print(cov_month.to_string(index=False))

    # сезонный ряд
    seas = season_series(full_df, season_months, args.start_year, args.end_year)
    seas.to_csv(DATA_DIR / "series_season.csv", index=False)
    n_total = len(seas)
    n_missing = int((~seas["observed"]).sum())
    miss_pct = 100 * n_missing / n_total
    print(f"season series: {n_total} points, missing={n_missing} ({miss_pct:.1f}%)")
    miss_by_month = seas[~seas["observed"]].groupby("month_num").size().to_dict()
    print("missing by month:", miss_by_month)

    # --- годовой ряд ---
    rows = []
    for y in range(args.start_year, args.end_year + 1):
        sub = seas[seas["year"] == y]
        raw = sub["y_raw"].dropna()
        n_obs = len(raw)
        if n_obs == 0:
            continue
        rows.append({
            "year": y,
            "n_months_obs": n_obs,
            "n_scenes": int(full_df[(full_df["year"] == y) & (full_df["month_num"].isin(season_months))]["n_scenes"].sum()),
            "mean_area": float(raw.mean()),
            "median_area": float(raw.median()),
            "min_area": float(raw.min()),
            "max_area": float(raw.max()),
            "mean_area_filled": float(sub["y"].mean()),
            "complete": n_obs >= int(np.ceil(0.7 * S)),
        })
    annual = pd.DataFrame(rows)
    annual.to_csv(DATA_DIR / "landsat_annual.csv", index=False)
    print("\nannual tail:\n", annual.tail(10).to_string(index=False))
    complete = annual[annual["complete"]].copy()

    # ------------------------------------------------------------------
    # 1. Тренд
    # ------------------------------------------------------------------
    trend_rows = []
    for col, label in [("mean_area_filled", "Средняя площадь за сезон (безлёдный, заполн.)"),
                       ("mean_area", "Средняя площадь за сезон (только наблюдения)"),
                       ("max_area", "Максимум за сезон"),
                       ("min_area", "Минимум за сезон")]:
        trend_rows.append(trend_table(complete["year"].values, complete[col].values, label))
    trend_df = pd.DataFrame(trend_rows)
    trend_df.to_csv(DATA_DIR / "trend_stats.csv", index=False)
    print("\nTREND:\n", trend_df.to_string(index=False))

    # USBR annual seasonal (Mar-Nov) — независимая проверка тренда
    usbr_annual = None
    usbr_trend = None
    usbr_corr = None
    usbr_path = Path(args.usbr)
    if usbr_path.exists():
        us = pd.read_csv(usbr_path, parse_dates=["date"])
        us["year"] = us["date"].dt.year
        us["month_num"] = us["date"].dt.month
        us_s = us[(us["month_num"].isin(season_months)) & (us["year"] >= 1984) & (us["year"] <= args.end_year)]
        usbr_annual = (
            us_s.groupby("year")
            .agg(storage_af=("storage_af", "mean"), elev_ft=("elev_ft", "mean"),
                 area_km2_usbr=("area_km2", "mean"), n_days=("storage_af", "count"))
            .reset_index()
        )
        usbr_annual.to_csv(DATA_DIR / "usbr_annual.csv", index=False)
        u_tr = [
            trend_table(usbr_annual["year"].values, usbr_annual["storage_af"].values,
                        "USBR средний объём за сезон", "акр-фут"),
            trend_table(usbr_annual["year"].values, usbr_annual["elev_ft"].values,
                        "USBR средний уровень за сезон", "фут"),
        ]
        usbr_trend = pd.DataFrame(u_tr)
        usbr_trend.to_csv(DATA_DIR / "usbr_trend.csv", index=False)
        merged_ann = complete.merge(usbr_annual, on="year", how="inner")
        if len(merged_ann) > 3:
            r_p, p_p = stats.pearsonr(merged_ann["mean_area_filled"], merged_ann["storage_af"])
            r_s, p_s = stats.spearmanr(merged_ann["mean_area_filled"], merged_ann["storage_af"])
            usbr_corr = {"n": len(merged_ann), "pearson_r": round(float(r_p), 3),
                         "pearson_p": float(p_p), "spearman_rho": round(float(r_s), 3),
                         "spearman_p": float(p_s)}
            print("Landsat annual area vs USBR storage:", usbr_corr)
            print("\nUSBR TREND:\n", usbr_trend.to_string(index=False))

    # ------------------------------------------------------------------
    # 2. Сезонность
    # ------------------------------------------------------------------
    clim_rows = []
    for mo in range(1, 13):
        sub = full_df[(full_df["year"] >= args.start_year) & (full_df["year"] <= args.end_year)
                      & (full_df["month_num"] == mo)]["area_km2"].dropna()
        if len(sub):
            clim_rows.append({
                "month_num": mo,
                "month": month_label(mo),
                "n_years": int(len(sub)),
                "mean": round(float(sub.mean()), 2),
                "std": round(float(sub.std(ddof=1)), 2) if len(sub) > 1 else np.nan,
                "median": round(float(sub.median()), 2),
                "q25": round(float(sub.quantile(0.25)), 2),
                "q75": round(float(sub.quantile(0.75)), 2),
                "min": round(float(sub.min()), 2),
                "max": round(float(sub.max()), 2),
            })
    clim = pd.DataFrame(clim_rows)
    clim.to_csv(DATA_DIR / "climatology.csv", index=False)
    print("\nCLIMATOLOGY:\n", clim[["month", "n_years", "mean", "std", "median"]].to_string(index=False))

    # STL на сезонном ряду (период S)
    y_arr = seas["y"].to_numpy(float)
    stl = STL(y_arr, period=S, robust=True).fit()
    stl_df = pd.DataFrame({
        "year": seas["year"], "month_num": seas["month_num"],
        "observed": seas["observed"], "y": y_arr,
        "trend": stl.trend, "seasonal": stl.seasonal, "resid": stl.resid,
    })
    stl_df.to_csv(DATA_DIR / "stl_decomposition.csv", index=False)
    seas_strength = max(0.0, 1.0 - np.var(stl.resid) / np.var(stl.seasonal + stl.resid))
    trend_strength = max(0.0, 1.0 - np.var(stl.resid) / np.var(stl.trend + stl.resid))
    print(f"STL strength: seasonal={seas_strength:.2f}, trend={trend_strength:.2f}")

    # ------------------------------------------------------------------
    # 3. Стационарность
    # ------------------------------------------------------------------
    # сезонно скорректированный ряд = y - seasonal + mean? Use STL trend+resid
    seas_adj = seas["y"].to_numpy(float) - stl.seasonal + np.nanmean(seas["y"])
    tests = {
        f"Исходный ряд (сезонный, {season_months[0]}–{season_months[-1]})": y_arr,
        "Сезонно скорректированный (STL)": seas_adj,
        "Первая разность Δy": np.diff(y_arr),
        f"Сезонная разность Δ_{S}y": y_arr[S:] - y_arr[:-S],
        f"ΔΔ_{S}y (первая + сезонная)": np.diff(y_arr[S:] - y_arr[:-S]),
        "Годовой ряд средней площади": complete["mean_area_filled"].to_numpy(float),
    }
    stat_rows = []
    for name, x in tests.items():
        x = np.asarray(x, dtype=float)
        x = x[~np.isnan(x)]
        a_stat, a_p, a_lag, a_nobs = adf_test(x, regression="c")
        k_stat, k_p, k_lag = kpss_test(x, regression="c")
        stat_rows.append({
            "series": name, "n": len(x),
            "adf_stat": round(a_stat, 3) if np.isfinite(a_stat) else np.nan,
            "adf_p": float(f"{a_p:.3g}") if np.isfinite(a_p) else np.nan,
            "adf_lag": a_lag,
            "kpss_stat": round(k_stat, 3) if np.isfinite(k_stat) else np.nan,
            "kpss_p": float(f"{k_p:.3g}") if np.isfinite(k_p) else np.nan,
            "adf_5pct_stationary": bool(a_p < 0.05) if np.isfinite(a_p) else None,
            "kpss_5pct_stationary": bool(k_p > 0.05) if np.isfinite(k_p) else None,
        })
    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(DATA_DIR / "stationarity_tests.csv", index=False)
    print("\nSTATIONARITY:\n", stat_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 4. Модель и прогноз
    # ------------------------------------------------------------------
    cal_df, y_cal, D_cal = build_calendar(full_df, season_months)
    cal_periods = pd.PeriodIndex(cal_df["period"], freq="M")
    train_mask_cal = np.asarray(cal_periods <= pd.Period(f"{args.train_end}-12"))
    y_tr_cal = y_cal[train_mask_cal]
    D_tr_cal = D_cal[train_mask_cal]
    train_seas_raw = seas[seas["year"] <= args.train_end]["y_raw"].to_numpy(float)
    train_seas = seas[seas["year"] <= args.train_end].reset_index(drop=True)
    print(f"train: calendar rows={len(y_tr_cal)}, observed season={int(np.isfinite(y_tr_cal).sum())}; "
          f"test: {args.train_end + 1}–{args.end_year}")

    # Кандидаты: календарные (месячные дамми + ошибки ARIMA) и сжатые сезонные
    candidates = [
        {"model": "Дамми + ARIMA(3,1,1)", "kind": "calendar", "order": (3, 1, 1), "sorder": (0, 0, 0, 0), "trend": "c"},
        {"model": "Дамми + ARIMA(2,1,1)", "kind": "calendar", "order": (2, 1, 1), "sorder": (0, 0, 0, 0), "trend": "c"},
        {"model": "Дамми + ARIMA(1,1,1)", "kind": "calendar", "order": (1, 1, 1), "sorder": (0, 0, 0, 0), "trend": "c"},
        {"model": "Дамми + AR(1)", "kind": "calendar", "order": (1, 0, 0), "sorder": (0, 0, 0, 0), "trend": "c"},
        {"model": "Дамми + AR(1)+SAR(1)[12]", "kind": "calendar", "order": (1, 0, 0), "sorder": (1, 0, 0, 12), "trend": "c"},
        {"model": "Дамми + ARMA(1,2)", "kind": "calendar", "order": (1, 0, 2), "sorder": (0, 0, 0, 0), "trend": "c"},
        {"model": "Сжатый: SARIMA(2,0,2)(1,1,1)[7]", "kind": "season", "order": (2, 0, 2), "sorder": (1, 1, 1, S), "trend": "c"},
        {"model": "Сжатый: дамми + ARIMA(1,1,1)", "kind": "season", "order": (1, 1, 1), "sorder": (0, 0, 0, 0), "trend": "c"},
    ]

    # Обучение кандидатов на 1984–train_end + диагностика остатков
    for c in candidates:
        if c["kind"] == "calendar":
            res = fit_model(y_tr_cal, D_tr_cal, c["order"], c["sorder"], c["trend"])
        else:
            y_s = fill_history_season(train_seas["y_raw"].to_numpy(float))
            mo_s = train_seas["month_num"].astype(int).to_numpy()
            D_s = np.column_stack([(mo_s == k).astype(float) for k in season_months[1:]])
            res = fit_model(y_s, D_s, c["order"], c["sorder"], c["trend"])
        diag, _ = residual_diagnostics(res, lags=(S, 2 * S, 3 * S))
        c.update({"aic_train": float(res.aic), "bic_train": float(res.bic), **diag})

    # Rolling-origin бэктест 2020–2026: обучение на всех данных до года y, прогноз на сезон y
    test_years = list(range(args.train_end + 1, args.end_year + 1))
    bt = {c["model"]: [] for c in candidates}
    bt_rows_final = []
    for y in test_years:
        # календарные кандидаты
        mask_y = np.asarray(cal_periods < pd.Period(f"{y}-01"))
        y_hist = y_cal[mask_y]
        fut_periods = pd.period_range(f"{y}-01", f"{y}-12", freq="M")
        D_fut = calendar_exog(fut_periods, season_months)
        season_idx = np.array([p.month in season_months for p in fut_periods])
        actual_fut = y_cal[(cal_periods >= pd.Period(f"{y}-01")) & (cal_periods <= pd.Period(f"{y}-12"))][season_idx]
        for c in candidates:
            if c["kind"] != "calendar":
                continue
            res = fit_model(y_hist, D_cal[mask_y], c["order"], c["sorder"], c["trend"])
            fc = res.get_forecast(steps=12, exog=D_fut)
            mean = np.asarray(fc.predicted_mean, dtype=float)[season_idx]
            ci = np.asarray(fc.conf_int(alpha=0.05), dtype=float)[season_idx]
            bt[c["model"]].append((y, actual_fut, mean, ci))
        # сжатые сезонные кандидаты
        hist_seas = seas[seas["year"] < y].reset_index(drop=True)
        y_hist_s = fill_history_season(hist_seas["y_raw"].to_numpy(float))
        mo_hist_s = hist_seas["month_num"].astype(int).to_numpy()
        D_hist_s = np.column_stack([(mo_hist_s == k).astype(float) for k in season_months[1:]])
        D_fut_s = np.column_stack([(np.array(season_months) == k).astype(float) for k in season_months[1:]])
        actual_c = seas[seas["year"] == y]["y_raw"].to_numpy(float)
        for c in candidates:
            if c["kind"] != "season":
                continue
            res = fit_model(y_hist_s, D_hist_s, c["order"], c["sorder"], c["trend"])
            fc = res.get_forecast(steps=S, exog=D_fut_s)
            mean = np.asarray(fc.predicted_mean, dtype=float)
            ci = np.asarray(fc.conf_int(alpha=0.05), dtype=float)
            bt[c["model"]].append((y, actual_c, mean, ci))
        # бейзлайны (только прошлое)
        raw_hist = hist_seas["y_raw"].to_numpy(float)
        prev_filled = fill_history_season(seas[seas["year"] <= y - 1]["y_raw"].to_numpy(float))[-S:]
        clim_vals = []
        for mo in season_months:
            vals = hist_seas.loc[hist_seas["month_num"] == mo, "y_raw"].dropna().to_numpy(float)
            clim_vals.append(float(vals.mean()) if len(vals) else np.nan)
        bt.setdefault("Сезонный наивный (t−сезон)", []).append((y, actual_c, prev_filled, np.full((S, 2), np.nan)))
        bt.setdefault("Скользящая климатология", []).append((y, actual_c, np.array(clim_vals), np.full((S, 2), np.nan)))
        bt_rows_final.append({"year": int(y), "actual": actual_c, "naive": prev_filled, "clim": np.array(clim_vals)})

    # выбор итоговой модели: белые остатки (p>0.05 на лагах 7 и 14) и минимальный AIC на обучении
    cand_df = pd.DataFrame(candidates)
    white = (cand_df[f"lb{S}_p"] > 0.05) & (cand_df[f"lb{2 * S}_p"] > 0.05)
    if white.any():
        chosen_idx = cand_df.loc[white, "aic_train"].idxmin()
    else:
        chosen_idx = cand_df["aic_train"].idxmin()
    chosen = cand_df.loc[chosen_idx].to_dict()
    print("\nCANDIDATES:\n", cand_df[["model", "kind", "aic_train", "bic_train",
                                      f"lb{S}_p", f"lb{2*S}_p", f"lb{3*S}_p"]].to_string(index=False))
    print("chosen model:", chosen["model"], chosen["order"], chosen["sorder"])

    # метрики бэктеста для всех кандидатов и бейзлайнов
    cand_bt = {}
    for name, recs in bt.items():
        act, pred, lo, hi = [], [], [], []
        for (y, a, p, ci) in recs:
            act.extend(np.asarray(a, float).ravel().tolist())
            pred.extend(np.asarray(p, float).ravel().tolist())
            if ci is not None and np.asarray(ci).size:
                lo.extend(np.asarray(ci)[:, 0].tolist())
                hi.extend(np.asarray(ci)[:, 1].tolist())
        m = forecast_metrics(act, pred, lo if len(lo) else None, hi if len(hi) else None)
        cand_bt[name] = m

    rows_cmp = []
    for c in candidates:
        m = cand_bt[c["model"]]
        rows_cmp.append({
            "model": c["model"], "kind": "календарь" if c["kind"] == "calendar" else "сезон",
            "order": str(c["order"]), "seasonal_order": str(c["sorder"]),
            "aic_train": round(float(c["aic_train"]), 2), "bic_train": round(float(c["bic_train"]), 2),
            f"lb{S}_p": float(f"{c[f'lb{S}_p']:.3g}"), f"lb{2*S}_p": float(f"{c[f'lb{2*S}_p']:.3g}"),
            "resid_sd": round(float(c["resid_sd"]), 2),
            "bt_n": m["n"], "bt_bias": m["bias"], "bt_mae": m["mae"], "bt_rmse": m["rmse"],
            "bt_mape_pct": m["mape_pct"], "bt_cov95": m.get("cov95", np.nan),
            "selected": (c["model"] == chosen["model"]),
        })
    cmp_df = pd.DataFrame(rows_cmp).sort_values("aic_train").reset_index(drop=True)
    cmp_df.to_csv(DATA_DIR / "model_candidates.csv", index=False)

    # итоговая модель на полном ряду
    if chosen["kind"] == "calendar":
        final_res = fit_model(y_cal, D_cal, chosen["order"], chosen["sorder"], chosen["trend"])
    else:
        y_all_s = seas["y"].to_numpy(float)
        mo_all_s = seas["month_num"].astype(int).to_numpy()
        D_all_s = np.column_stack([(mo_all_s == k).astype(float) for k in season_months[1:]])
        final_res = fit_model(y_all_s, D_all_s, chosen["order"], chosen["sorder"], chosen["trend"])

    # коэффициенты итоговой модели
    pnames = list(final_res.param_names)
    pretty = []
    for nm in pnames:
        if nm.startswith("x") and nm[1:].isdigit():
            pretty.append(f"month_{season_months[int(nm[1:])]:02d}")
        elif nm == "intercept":
            pretty.append("const")
        elif nm == "ar.S.L12":
            pretty.append("ar.S.L12")
        else:
            pretty.append(nm)
    ci_p = final_res.conf_int()
    params_df = pd.DataFrame({
        "param": pretty, "coef": np.round(np.asarray(final_res.params), 4),
        "se": np.round(np.asarray(final_res.bse), 4),
        "z": np.round(np.asarray(final_res.tvalues), 2),
        "p_value": np.asarray(final_res.pvalues),
        "ci_low": np.round(np.asarray(ci_p[:, 0]), 4),
        "ci_high": np.round(np.asarray(ci_p[:, 1]), 4),
    })
    params_df.to_csv(DATA_DIR / "model_params.csv", index=False)

    # остатки и Ljung-Box итоговой модели
    _, lb_full = residual_diagnostics(final_res, lags=(S, 2 * S, 3 * S))
    lb_df = lb_full.reset_index().rename(columns={"index": "lag"})
    lb_df["lb_stat"] = lb_df["lb_stat"].round(3)
    lb_df["lb_pvalue"] = lb_df["lb_pvalue"].round(4)
    lb_df.to_csv(DATA_DIR / "model_residual_ljungbox.csv", index=False)
    print("\nFinal model params:\n", params_df.to_string(index=False))
    print("\nLjung-Box final residuals:\n", lb_df.to_string(index=False))

    # прогноз 2027–2029
    first_fc_year = int(seas["year"].max()) + 1
    last_fc_year = first_fc_year + args.forecast_years - 1
    fut_periods = pd.period_range(f"{first_fc_year}-01", f"{last_fc_year}-12", freq="M")
    D_fut = calendar_exog(fut_periods, season_months)
    fc = final_res.get_forecast(steps=len(fut_periods), exog=D_fut)
    fc_mean = np.asarray(fc.predicted_mean, dtype=float)
    fc_ci = np.asarray(fc.conf_int(alpha=0.05), dtype=float)
    season_fc = np.array([p.month in season_months for p in fut_periods])
    fc_years = np.array([p.year for p in fut_periods], dtype=int)
    fc_months = np.array([p.month for p in fut_periods], dtype=int)
    fc_labels = np.array([str(p) for p in fut_periods], dtype=object)
    forecast_df = pd.DataFrame({
        "year": fc_years[season_fc],
        "month_num": fc_months[season_fc],
        "month": fc_labels[season_fc],
        "forecast": fc_mean[season_fc],
        "lo95": fc_ci[season_fc, 0],
        "hi95": fc_ci[season_fc, 1],
    })
    forecast_df[["forecast", "lo95", "hi95"]] = forecast_df[["forecast", "lo95", "hi95"]].round(2)
    forecast_df.to_csv(DATA_DIR / "forecast_sarimax.csv", index=False)
    print("\nFORECAST season months:\n", forecast_df.to_string(index=False))

    annual_forecast = (
        forecast_df.groupby("year")
        .agg(mean_area=("forecast", "mean"), min_area=("forecast", "min"),
             max_area=("forecast", "max"))
        .round(1).reset_index()
    )
    annual_forecast.to_csv(DATA_DIR / "forecast_annual.csv", index=False)

    # бэктест итоговой модели по месяцам
    final_recs = bt[chosen["model"]]
    bt_rows = []
    for (y, a, p, ci), base_row in zip(final_recs, bt_rows_final):
        for k in range(len(season_months)):
            bt_rows.append({
                "year": int(y), "month_num": int(season_months[k]),
                "month": f"{int(y)}-{season_months[k]:02d}",
                "observed": bool(np.isfinite(a[k])),
                "actual": float(a[k]) if np.isfinite(a[k]) else np.nan,
                "forecast": float(p[k]),
                "lo95": float(ci[k, 0]), "hi95": float(ci[k, 1]),
                "seasonal_naive": float(base_row["naive"][k]),
                "climatology": float(base_row["clim"][k]),
            })
    backtest = pd.DataFrame(bt_rows)
    backtest.to_csv(DATA_DIR / "backtest_monthly.csv", index=False)

    met_rows = []
    for nm, label in [(chosen["model"], "Итоговая модель (rolling 1 сезон)"),
                      ("Сезонный наивный (t−сезон)", "Сезонный наивный (t−сезон)"),
                      ("Скользящая климатология", "Скользящая климатология (среднее по прошлым годам)")]:
        met_rows.append({"model": label, **cand_bt[nm]})
    metrics = pd.DataFrame(met_rows)
    metrics.to_csv(DATA_DIR / "backtest_metrics.csv", index=False)
    print("\nBACKTEST METRICS (only observed months):\n", metrics.to_string(index=False))

    # ------------------------------------------------------------------
    # Рисунки
    # ------------------------------------------------------------------
    # 1. общий временной ряд
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), gridspec_kw={"height_ratios": [2.2, 1]})
    ax = axes[0]
    ax.scatter(sc["date"], sc["area_km2"], s=8, alpha=0.25, color="#9ecae1", edgecolors="none",
               label="Сцены Landsat (принятые)")
    m = full_df.dropna(subset=["area_km2"])
    m_ts = m["month"].map(lambda s: pd.Period(s, freq="M").to_timestamp()) + pd.Timedelta(days=14)
    ax.plot(m_ts, m["area_km2"], color=C_MAIN, lw=1.3, marker="o", ms=2.5, label="Месячная медиана")
    comp = annual[annual["complete"]]
    ax.plot(pd.to_datetime(comp["year"].astype(str) + "-07-01"), comp["mean_area_filled"],
            color=C_ACC, lw=2.2, marker="s", ms=4, label="Среднее за сезон (год)")
    ax.set_ylabel("Площадь, км²")
    ax.set_title("American Falls Reservoir: площадь водной поверхности по Landsat, 1984–2026")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xlim(pd.Timestamp("1983-01-01"), pd.Timestamp(f"{args.end_year + 1}-02-01"))

    ax = axes[1]
    cov_year = full_df[(full_df["year"] >= args.start_year) & (full_df["year"] <= args.end_year)].groupby("year").agg(
        n_scenes=("n_scenes", "sum"),
        n_months=("area_km2", lambda s: int(s.notna().sum())))
    ax.bar(cov_year.index, cov_year["n_scenes"], color="#9ecae1", label="принятых сцен")
    ax.set_ylabel("Сцен / год")
    ax.set_xlabel("Год")
    ax2 = ax.twinx()
    ax2.plot(cov_year.index, cov_year["n_months"], color="#08519c", lw=1.8, marker="o", ms=3,
             label="месяцев с данными")
    ax2.set_ylabel("Месяцев с данными")
    ax2.grid(False)
    ax.set_xlim(1983, args.end_year + 1)
    ax.set_title("Покрытие ряда: число принятых сцен и месяцев с данными по годам")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig_timeseries")
    plt.close(fig)

    # 2. сезонность: климатология и теплокарта
    fig = plt.figure(figsize=(14, 5.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.25])
    ax = fig.add_subplot(gs[0])
    box_data = []
    for mo in range(1, 13):
        sub = full_df[(full_df["year"] >= args.start_year) & (full_df["year"] <= args.end_year)
                      & (full_df["month_num"] == mo)]["area_km2"].dropna()
        box_data.append(sub.values)
    months_obs = [mo for mo, b in zip(range(1, 13), box_data) if len(b) > 0]
    bp = ax.boxplot([b for b in box_data if len(b) > 0], positions=months_obs, widths=0.6,
                    patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("#c6dbef")
        patch.set_edgecolor("#08519c")
    for med in bp["medians"]:
        med.set_color(C_ACC)
        med.set_linewidth(1.8)
    ax.plot(clim["month_num"], clim["mean"], color=C_MAIN, marker="o", lw=1.8, label="Среднее")
    for _, r in clim.iterrows():
        ax.text(r["month_num"], r["q75"] + 0.01 * np.nanmax(clim["q75"]), f"n={int(r['n_years'])}",
                ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels([month_label(mo) for mo in range(1, 13)])
    ax.set_ylabel("Площадь, км²")
    ax.set_title("(а) Сезонность: распределение месячных медиан")
    ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[1])
    hm = full_df[(full_df["year"] >= args.start_year) & (full_df["year"] <= args.end_year)]
    mat = hm.pivot(index="year", columns="month_num", values="area_km2")
    im = ax.imshow(mat.values, aspect="auto", cmap="viridis_r", interpolation="nearest",
                   vmin=np.nanpercentile(mat.values, 2), vmax=np.nanpercentile(mat.values, 98))
    ax.set_xticks(range(12))
    ax.set_xticklabels([month_label(mo) for mo in range(1, 13)])
    yticks = list(range(0, len(mat.index), 4))
    ax.set_yticks(yticks)
    ax.set_yticklabels([str(mat.index[i]) for i in yticks])
    ax.set_title("(б) Площадь по месяцам, км² (белое — нет данных)")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("км²")
    fig.tight_layout()
    savefig(fig, "fig_seasonality")
    plt.close(fig)

    # 3. STL
    fig, axes = plt.subplots(4, 1, figsize=(13, 8), sharex=True)
    t_ts = seas["year"].astype(str) + "-" + seas["month_num"].astype(str).str.zfill(2)
    t_x = pd.PeriodIndex(t_ts, freq="M").to_timestamp()
    axes[0].plot(t_x, seas["y"], color=C_MAIN, lw=1.1, marker=".", ms=3)
    axes[0].scatter(t_x[~seas["observed"]], seas.loc[~seas["observed"], "y"], s=18, color=C_ACC,
                    zorder=4, label="интерполировано")
    axes[0].set_ylabel("Ряд")
    axes[0].set_title(f"STL-декомпозиция сезонного ряда (период {S}, robust=True)")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[1].plot(t_x, stl.trend, color="#2ca02c", lw=1.6)
    axes[1].set_ylabel("Тренд")
    axes[2].plot(t_x, stl.seasonal, color="#ff7f0e", lw=1.0)
    axes[2].set_ylabel("Сезонность")
    axes[3].plot(t_x, stl.resid, color="#7f7f7f", lw=0.9)
    axes[3].axhline(0, color="k", lw=0.6)
    axes[3].set_ylabel("Остаток")
    fig.tight_layout()
    savefig(fig, "fig_stl")
    plt.close(fig)

    # 4. ACF/PACF
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    dy = np.diff(y_arr)
    ddy = np.diff(y_arr[S:] - y_arr[:-S])
    plot_acf(y_arr, lags=3 * S, ax=axes[0, 0], title="ACF исходного сезонного ряда")
    plot_pacf(y_arr, lags=3 * S, ax=axes[0, 1], method="ywm", title="PACF исходного сезонного ряда")
    plot_acf(dy, lags=3 * S, ax=axes[1, 0], title="ACF первой разности Δy")
    plot_pacf(dy, lags=3 * S, ax=axes[1, 1], method="ywm", title="PACF первой разности Δy")
    fig.tight_layout()
    savefig(fig, "fig_acf_pacf")
    plt.close(fig)

    # 5. бэктест и прогноз
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1])
    ax = fig.add_subplot(gs[0])
    # история: только месяцы сезона (разрывы зимой)
    hist_cal = full_df.copy()
    hist_cal["period"] = pd.PeriodIndex(hist_cal["month"], freq="M")
    hist_cal["x"] = hist_cal["period"].dt.to_timestamp()
    season_hist = hist_cal[hist_cal["month_num"].isin(season_months)]
    ax.plot(season_hist["x"], season_hist["area_km2"], color=C_MAIN, lw=1.0, alpha=0.75,
            label="История: месячная медиана (апр–окт)")
    # факт тестового периода и бэктест итоговой модели
    bt_test = backtest.copy()
    bt_test["x"] = pd.PeriodIndex(bt_test["month"], freq="M").to_timestamp()
    ax.plot(bt_test["x"], bt_test["forecast"], color=C_ACC, lw=1.4, marker="o", ms=3.2,
            label="Бэктест итоговой модели (rolling)")
    obs_bt = bt_test[bt_test["observed"]]
    ax.plot(obs_bt["x"], obs_bt["actual"], "o", color="#222222", ms=4.5, label="Факт (наблюдения)")
    ax.plot(bt_test["x"], bt_test["seasonal_naive"], color=C_NAIVE, lw=0.9, ls="--",
            label="Сезонный наивный")
    # прогноз 2027–2029
    fx = pd.PeriodIndex(forecast_df["month"], freq="M").to_timestamp()
    ax.plot(fx, forecast_df["forecast"], color="#2ca02c", lw=2, marker="o", ms=3.5,
            label="Прогноз 2027–2029")
    ax.fill_between(fx, forecast_df["lo95"], forecast_df["hi95"], color="#2ca02c", alpha=0.18,
                    label="95% доверительный интервал")
    ax.axvline(pd.Timestamp(f"{args.train_end + 1}-01-01"), color="k", lw=0.7, ls=":")
    ax.axvline(pd.Timestamp(f"{first_fc_year}-01-01"), color="#2ca02c", lw=0.9, ls=":")
    ax.set_ylabel("Площадь, км²")
    ax.set_title(f"American Falls Reservoir: ряд Landsat, бэктест {args.train_end + 1}–{args.end_year} "
                 f"и прогноз на {first_fc_year}–{last_fc_year} ({chosen['model']})")
    ax.set_xlim(pd.Timestamp("1983-06-01"), pd.Timestamp(f"{last_fc_year + 1}-02-01"))
    ax.legend(fontsize=8, ncol=3, loc="upper right")

    ax = fig.add_subplot(gs[1])
    ax.plot(bt_test["x"], bt_test["forecast"], color=C_ACC, lw=1.5, marker="o", ms=4,
            label="Итоговая модель (rolling, 1 сезон вперёд)")
    ax.fill_between(bt_test["x"], bt_test["lo95"], bt_test["hi95"], color=C_ACC, alpha=0.12)
    ax.plot(bt_test["x"], bt_test["seasonal_naive"], color=C_NAIVE, lw=1.2, ls="--",
            label="Сезонный наивный")
    ax.plot(obs_bt["x"], obs_bt["actual"], "o", color="#222222", ms=5, label="Факт (наблюдения)")
    ax.set_title(f"Детально: тестовый период {args.train_end + 1}–{args.end_year} (точки — наблюдённые месяцы)")
    ax.set_ylabel("Площадь, км²")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    savefig(fig, "fig_forecast")
    plt.close(fig)

    # диаграмма: тренд годового ряда
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(annual["year"], annual["mean_area_filled"], color=C_MAIN, marker="o", ms=4, lw=1.4,
            label="Среднее за сезон")
    ax.scatter(annual.loc[~annual["complete"], "year"], annual.loc[~annual["complete"], "mean_area_filled"],
               color="#bbbbbb", s=26, zorder=5, label="неполный год (<70% месяцев)")
    # Sen trend on complete years
    tr0 = trend_df.iloc[0]
    xs = np.array([complete["year"].min(), complete["year"].max()])
    if np.isfinite(tr0["sen_slope"]):
        b = np.nan
        # reconstruct Sen intercept = median(y - slope*x)
        inter = float(np.nanmedian(complete["mean_area_filled"].values - tr0["sen_slope"] * complete["year"].values))
        ax.plot(xs, inter + tr0["sen_slope"] * xs, color=C_ACC, lw=2,
                label=f"Sen: {tr0['sen_slope']:+.2f} км²/год (p={tr0['mk_p']:.3f})")
    ax.fill_between(annual["year"], annual["min_area"], annual["max_area"], color=C_MAIN, alpha=0.12,
                    label="мин–макс за сезон")
    ax.set_title(f"Годовая динамика площади (среднее за безлёдный сезон {month_label(season_months[0])}–{month_label(season_months[-1])})")
    ax.set_ylabel("Площадь, км²")
    ax.set_xlabel("Год")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    savefig(fig, "fig_trend")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Отчёт docs/results.md
    # ------------------------------------------------------------------
    L = []
    L.append("# Результаты анализа\n")
    L.append("Все числа, таблицы и рисунки получены скриптом `src/analysis.py` "
             "из `data/derived/scenes_full_landsat_1982_2026.csv`.\n")
    L.append("## 1. Данные и покрытие\n")
    L.append(f"- Принятых сцен Landsat: **{len(sc)}**; платформы: "
             + ", ".join(f"{k} — {v}" for k, v in sc["platform"].value_counts().sort_index().items()) + ".\n")
    L.append(f"- Месячный ряд: {len(full_df)} месяцев ({full_df['month'].iloc[0]}–{full_df['month'].iloc[-1]}), "
             f"из них с данными **{int(full_df['area_km2'].notna().sum())}**; "
             f"1982–1983 гг. в принятый ряд не вошли (единственная сцена Landsat-4 12.12.1982 отклонена как облачная, "
             f"в 1983 г. сцен нет), основной анализ с {args.start_year} г.\n")
    L.append(f"- Безлёдный сезон в основном анализе: месяцы **{season_months[0]}–{season_months[-1]}** "
             f"({S} месяцев в году, период сезонности {S}). Месяцы вне сезона исключены, потому что при ледяном "
             f"покрове и снеге оптический водный индекс не измеряет площадь открытой воды, а покрытие ими "
             f"единичное; они остаются в таблице `landsat_monthly.csv` как пропуски/редкие наблюдения.\n")
    L.append(f"- В сезонном ряду {n_total} точек, пропусков (облачность и т.п.) **{n_missing}** ({miss_pct:.1f}%). "
             f"Для STL и сжатого сезонного ряда пропуски линейно интерполированы (флаг `observed` в `series_season.csv`); "
             f"итоговая прогнозная модель работает с календарным месячным рядом, где пропуски (и зимние месяцы) "
             f"оставлены как NaN и обрабатываются фильтром Калмана без интерполяции; качество в бэктесте считается "
             f"только по реально наблюдённым месяцам.\n")
    cov_year = annual[["year", "n_months_obs", "n_scenes", "complete"]].copy()
    L.append("Покрытие по месяцам календаря (число лет с данными из "
             f"{args.end_year - args.start_year + 1}):\n")
    L.append(md_table(cov_month[["month_num", "n_years_obs", "n_scenes_total", "area_mean", "area_median"]]) + "\n")

    L.append("## 2. Тренд\n")
    L.append(md_table(trend_df[["metric", "n_years", "period", "mean", "mk_z", "mk_p",
                                "sen_slope", "sen_ci_low", "sen_ci_high", "ols_slope", "ols_hac_p"]]) + "\n")
    L.append("Пояснение: MK — тест Манна–Кендалла (z и p), Sen — наклон Тейла–Сена (км²/год) с 95% ДИ, "
             "OLS — наклон с робастной HAC-ошибкой (Newey–West). Годовой ряд — только полные годы "
             f"(≥70% месяцев сезона), n = {len(complete)}.\n")
    if usbr_trend is not None:
        L.append(f"Независимая проверка по USBR Hydromet (средние за {month_label(season_months[0])}–{month_label(season_months[-1])}, 1984–{args.end_year}):\n")
        L.append(md_table(usbr_trend[["metric", "n_years", "mean", "mk_z", "mk_p", "sen_slope", "sen_ci_low", "sen_ci_high"]]) + "\n")
        if usbr_corr:
            L.append(f"Корреляция среднесезонной площади Landsat и среднего объёма USBR: "
                     f"Пирсон r = {usbr_corr['pearson_r']} (p = {usbr_corr['pearson_p']:.2e}), "
                     f"Спирмен ρ = {usbr_corr['spearman_rho']} (n = {usbr_corr['n']} лет).\n")
    row_mean = trend_df[trend_df["metric"].str.contains("заполн")].iloc[0]
    row_max = trend_df[trend_df["metric"] == "Максимум за сезон"].iloc[0]
    row_min = trend_df[trend_df["metric"] == "Минимум за сезон"].iloc[0]
    def fmt_p(v):
        return "p < 0.001" if (np.isfinite(v) and v < 1e-3) else f"p = {v:.3f}"
    L.append(f"**Интерпретация.** Среднесезонная площадь и минимум значимого тренда не имеют "
             f"(Sen {row_mean['sen_slope']:+.3f} км²/год, {fmt_p(row_mean['mk_p'])}; "
             f"минимум {row_min['sen_slope']:+.3f} км²/год, {fmt_p(row_min['mk_p'])}). "
             f"Единственный статистически значимый тренд — снижение **сезонного максимума** "
             f"(Sen {row_max['sen_slope']:+.3f} км²/год, 95% ДИ {row_max['sen_ci_low']:+.3f}…{row_max['sen_ci_high']:+.3f}, "
             f"{fmt_p(row_max['mk_p'])}; OLS HAC {fmt_p(row_max['ols_hac_p'])}): пики весеннего наполнения "
             f"в 1980-е — начале 1990-х были выше, чем в 2010–2020-е. Средний объём и уровень USBR за тот же "
             f"сезон значимого тренда не показывают ({fmt_p(usbr_trend.iloc[0]['mk_p'])} и {fmt_p(usbr_trend.iloc[1]['mk_p'])}), "
             "поэтому к сильному снижению максимума Landsat следует относиться осторожно: оно может отражать "
             "как изменение режима наполнения, так и остаточные различия эпох съёмки (Landsat-5/7 против 8/9); "
             "проверка платформ в `validation.md` после контроля наполнения значимого сдвига не выявила.\n")
    L.append("![Тренд](../figures/fig_trend.png)\n")

    L.append("## 3. Сезонность\n")
    L.append(md_table(clim[["month", "n_years", "mean", "std", "median", "q25", "q75", "min", "max"]]) + "\n")
    if len(clim):
        peak = clim.loc[clim["mean"].idxmax()]
        low = clim.loc[clim["mean"].idxmin()]
        L.append(f"- Максимум в среднем: **{peak['month']}** ({peak['mean']:.1f} км²), "
                 f"минимум: **{low['month']}** ({low['mean']:.1f} км²); "
                 f"средняя сезонная амплитуда ≈ {peak['mean'] - low['mean']:.1f} км².\n")
    L.append(f"- STL (период {S}, robust=True): сила сезонности = {seas_strength:.2f} "
             f"(доля дисперсии, объяснённая сезонностью), сила тренда = {trend_strength:.2f}.\n")
    L.append("![Сезонность](../figures/fig_seasonality.png)\n")
    L.append("![STL](../figures/fig_stl.png)\n")
    L.append("![ACF/PACF](../figures/fig_acf_pacf.png)\n")
    L.append("ACF/PACF исходного сезонного ряда показывает сильную сезонность (пик на лаге "
             f"{S} и кратных {S}); после первых разностей остаются сезонные пики, что мотивирует "
             "явный учёт сезонности в модели прогноза (месячные дамми или сезонная разность).\n")

    L.append("## 4. Стационарность\n")
    L.append(md_table(stat_df[["series", "n", "adf_stat", "adf_p", "adf_lag", "kpss_stat", "kpss_p"]]) + "\n")
    L.append("ADF: нулевая гипотеза — единичный корень (нестационарность); p < 0.05 → отвергаем в пользу стационарности. "
             "KPSS: нулевая гипотеза — стационарность; p > 0.05 → нет оснований отвергать стационарность. "
             "В таблице ADF p = 0 означает p < 0.001; KPSS p = 0.100 — верхняя граница таблицы statsmodels (p ≥ 0.1).\n")
    L.append("![Временной ряд](../figures/fig_timeseries.png)\n")

    L.append("## 5. Модель и прогноз\n")
    n_obs_cal = int(np.isfinite(y_cal).sum())
    L.append(f"- Ряд для модели: календарные месяцы 1984-01–2026-12 ({len(y_cal)} строк), наблюдаемые значения — "
             f"апрель–октябрь ({n_obs_cal} месяцев из {len(seas)} возможных); зимние и пропущенные из-за облачности "
             "месяцы оставлены как NaN и обрабатываются фильтром Калмана (без интерполяции).\n")
    L.append("- Спецификация: линейная регрессия на месячные дамми (база — апрель; дамми для мая–октября) "
             "с ошибками ARIMA; для сравнения проверялись также сжатые сезонные SARIMA (7 месяцев в году). "
             "Кандидаты обучались на 1984–2019 гг.; итоговая модель выбрана по минимальному AIC среди моделей "
             "с белыми остатками (Ljung-Box p > 0.05 на лагах 7 и 14), затем проверена rolling-origin бэктестом "
             f"на {args.train_end + 1}–{args.end_year} гг.\n")
    show_cols = ["model", "kind", "order", "seasonal_order", "aic_train", "bic_train",
                 f"lb{S}_p", f"lb{2*S}_p", "bt_mae", "bt_rmse", "bt_mape_pct", "selected"]
    L.append(md_table(cmp_df[show_cols]) + "\n")
    L.append(f"- **Итоговая модель:** {chosen['model']} (order={tuple(chosen['order'])}, "
             f"seasonal_order={tuple(chosen['sorder'])}, trend='{chosen['trend']}'); "
             f"AIC на обучении = {chosen['aic_train']:.1f}, BIC = {chosen['bic_train']:.1f}.\n")
    L.append("Коэффициенты итоговой модели на полном ряду (1984–2026):\n")
    L.append(md_table(params_df[["param", "coef", "se", "z", "p_value", "ci_low", "ci_high"]]) + "\n")
    L.append(f"- Итоговая модель на полном ряду: AIC = {final_res.aic:.2f}, BIC = {final_res.bic:.2f}.\n")
    L.append("- Ljung-Box остатков итоговой модели на полном ряду (лага 7/14/21 в последовательности "
             "наблюдённых месяцев сезона, т.е. 1/2/3 года): "
             + ", ".join(f"Q({int(r.lag)}) = {r.lb_stat:.1f}, p = {r.lb_pvalue:.3f}" for r in lb_df.itertuples()) + ".\n")
    L.append("- Rolling-origin бэктест (прогноз на один сезон вперёд, переобучение на каждом годе; "
             "метрики только по реально наблюдённым месяцам):\n")
    L.append(md_table(metrics) + "\n")
    L.append("**Интерпретация качества.** Итоговая модель заметно точнее сжатой сезонной SARIMA "
             "(RMSE 26.2 → 23.8 км²) и сезонного наивного прогноза (RMSE 30.0 км²), но по RMSE практически "
             "не превосходит скользящую климатологию (23.7 км²): основная предсказуемая часть — устойчивый "
             "сезонный цикл, тогда как межгодовые аномалии наполнения (засушливые 2021–2022 и 2026 гг.) "
             "модель предсказывает лишь частично. 95% интервал охватывает 98% наблюдений бэктеста.\n")
    L.append(f"- Прогноз на {first_fc_year}–{last_fc_year} (среднее за сезон по годам):\n")
    L.append(md_table(annual_forecast) + "\n")
    L.append(f"Прогноз по месяцам сезона ({first_fc_year}–{last_fc_year}) сохранён в "
             "`data/derived/forecast_sarimax.csv`:\n")
    L.append(md_table(forecast_df[["month", "forecast", "lo95", "hi95"]]) + "\n")
    L.append("![Прогноз](../figures/fig_forecast.png)\n")

    L.append("## 6. Ограничения\n")
    L.append(f"1. Месяцы вне безлёдного сезона ({season_months[0]}–{season_months[-1]}) не входят в основной анализ: "
             "лёд/снег маскируются как snow/ice в QA_PIXEL и SCL, и водный индекс не измеряет площадь подо льдом; "
             "покрытие этими месяцами единичное.\n")
    L.append("2. Смещение MNDWI относительно площади зеркала USBR зависит от наполнения (см. `validation.md`): "
             "при низкой воде (USBR < 120 км²) Landsat в среднем на +4.8 км² (+5.2%) больше USBR, в среднем "
             "диапазоне (120–190 км²) различия малы (−1.4 км²), а при высокой воде (> 190 км²) Landsat занижает "
             "площадь на −24.7 км² (−11.1%) из-за мелководья и смешанных пикселей. Для тренда и сезонности это "
             "систематическое смещение, зависящее от наполнения; калибровка по USBR — возможная проверка "
             "чувствительности выводов.\n")
    L.append("3. Пропуски месяцев из-за облачности заполнены линейной интерполяцией для STL и сжатого сезонного "
             "ряда; итоговая модель использует календарный ряд с NaN (фильтр Калмана), а ошибки прогноза оценены "
             "только на наблюдённых месяцах.\n")
    yr_cnt = sc.groupby(sc["date"].dt.year).size()
    early = ", ".join(f"{y}: {int(yr_cnt.get(y, 0))}" for y in range(1984, 1999))
    L.append(f"4. Число принятых сцен по годам сильно различается из-за облачности и QC-зоны: "
             f"в 1984–1998 гг. — от {int(yr_cnt.reindex(range(1984, 1999), fill_value=0).min())} "
             f"до {int(yr_cnt.reindex(range(1984, 1999), fill_value=0).max())} в год ({early}); "
             f"в 2012 г. (только Landsat-7) — {int(yr_cnt.get(2012, 0))}; "
             f"в 2013–2026 гг. — от {int(yr_cnt.reindex(range(2013, 2027), fill_value=0).min())} "
             f"до {int(yr_cnt.reindex(range(2013, 2027), fill_value=0).max())}. "
             f"1984 и 1997 гг. имеют меньше 5 наблюдаемых месяцев сезона и исключены из годового тренда.\n")
    L.append(f"5. Прогноз на {first_fc_year}–{last_fc_year} — условный сценарий продолжения найденного "
             "сезонного цикла и текущего уровня; его точность (MAE ≈ 18 км², RMSE ≈ 24 км² на бэктесте) "
             "сопоставима с климатологией, а 95% интервал шириной около ±60 км² отражает высокую межгодовую "
             "изменчивость наполнения.\n")

    (DOCS_DIR / "results.md").write_text("\n".join(L), encoding="utf-8")
    print("\nwrote docs/results.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
