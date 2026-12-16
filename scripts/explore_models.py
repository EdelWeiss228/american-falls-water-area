# -*- coding: utf-8 -*-
import sys, time, warnings
import numpy as np, pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf
warnings.filterwarnings("ignore")

BASE="/home/georgiy/Documents/sputnik"
seas=pd.read_csv(f"{BASE}/data/derived/series_season.csv")
mon=pd.read_csv(f"{BASE}/data/derived/landsat_monthly.csv")
print("seas cols", list(seas.columns))

def fill_raw(raw):
    s=pd.Series(raw, dtype=float)
    return s.interpolate(method="linear", limit_direction="both").to_numpy(float)

train=seas[seas["year"]<=2019].copy().reset_index(drop=True)
y_train=fill_raw(train["y_raw"].to_numpy(float))
y_raw_train=train["y_raw"].to_numpy(float)
print("train n", len(y_train), "raw missing", int(np.isnan(y_raw_train).sum()))

def try_model(name, y, exog=None, **kw):
    t=time.time()
    try:
        res=SARIMAX(y, exog=exog, enforce_stationarity=True, enforce_invertibility=True, **kw).fit(disp=False, maxiter=300)
        r=np.asarray(res.resid, float)
        # use only finite residuals
        rr=r[np.isfinite(r)]
        lb=acorr_ljungbox(rr, lags=[7,14], return_df=True)
        a=acf(rr, nlags=14, fft=False)
        p7=float(lb.loc[7,"lb_pvalue"]) if 7 in lb.index else float(lb.iloc[0,1])
        p14=float(lb.loc[14,"lb_pvalue"]) if 14 in lb.index else float(lb.iloc[1,1])
        print(f"{name}: OK {time.time()-t:.1f}s aic={res.aic:.1f} bic={res.bic:.1f} resid_sd={np.nanstd(rr):.2f} lb7_p={p7:.3g} lb14_p={p14:.3g} acf1..7={np.round(a[1:8],2).tolist()} acf14={a[14]:.2f}")
        return res
    except Exception as e:
        print(f"{name}: FAIL {time.time()-t:.1f}s {type(e).__name__}: {e}")
        return None

print("\n--- A. current SARIMA on compressed season series ---")
try_model("SARIMA(2,0,2)(1,1,1,7)c", y_train, order=(2,0,2), seasonal_order=(1,1,1,7), trend="c")
try_model("SARIMA(1,1,1)(1,1,1,7)n", y_train, order=(1,1,1), seasonal_order=(1,1,1,7), trend="n")
try_model("SARIMA(2,0,2)(0,1,1,7)c", y_train, order=(2,0,2), seasonal_order=(0,1,1,7), trend="c")
try_model("SARIMA(0,0,1)(0,1,1,7)c", y_train, order=(0,0,1), seasonal_order=(0,1,1,7), trend="c")

print("\n--- B. month dummies (Apr-Oct) + ARMA on compressed season series ---")
months=train["month_num"].astype(int).to_numpy()
D=np.column_stack([(months==m).astype(float) for m in [5,6,7,8,9,10]])  # Apr baseline via constant? use trend='c' + 6 dummies
for order in [(1,0,0),(1,0,1),(2,0,1),(2,0,0),(1,1,1),(0,1,1),(2,1,1),(3,0,1)]:
    try_model(f"Dummies+ARIMA{order} +c", y_train, exog=D, order=order, seasonal_order=(0,0,0,0), trend="c")
# dummies without constant (7 cols)
D7=np.column_stack([(months==m).astype(float) for m in range(4,11)])
try_model("Dummies7+AR(1) no trend", y_train, exog=D7, order=(1,0,0), seasonal_order=(0,0,0,0), trend="n")
try_model("Dummies7+MA(1) no trend", y_train, exog=D7, order=(0,0,1), seasonal_order=(0,0,0,0), trend="n")

print("\n--- C. full calendar monthly with NaN for winter/missing, month dummies + ARIMA ---")
mon["month"]=pd.PeriodIndex(mon["month"], freq="M")
mon=mon[mon["month"]<=pd.Period("2019-12")]
months12=mon["month"].dt.month.to_numpy()
obs_mask=np.isin(months12, range(4,11))
y_full=np.where(obs_mask, mon["area_km2"].astype(float).to_numpy(), np.nan)
print("full n", len(y_full), "observed", int(np.isfinite(y_full).sum()), "NaN", int(np.isnan(y_full).sum()))
# 6 dummies for May-Oct + intercept
Dfull=np.column_stack([((months12==m)&obs_mask).astype(float) for m in [5,6,7,8,9,10]])
for order in [(1,0,0),(0,0,1),(1,1,0),(1,1,1),(2,0,1)]:
    try_model(f"cal12 Dummies+ARIMA{order}", y_full, exog=Dfull, order=order, seasonal_order=(0,0,0,0), trend="c")
# seasonal ARIMA with NaN, period 12
try_model("cal12 SARIMA(1,0,1)(1,0,0,12)c", y_full, order=(1,0,1), seasonal_order=(1,0,0,12), trend="c")
try_model("cal12 SARIMA(0,0,1)(0,1,1,12)c", y_full, order=(0,0,1), seasonal_order=(0,1,1,12), trend="c")
