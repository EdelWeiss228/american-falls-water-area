# -*- coding: utf-8 -*-
"""Подбор и бэктест моделей прогноза (черновая проверка)."""
import time, warnings
import numpy as np, pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf
warnings.filterwarnings("ignore")
BASE="/home/georgiy/Documents/sputnik"
seas=pd.read_csv(f"{BASE}/data/derived/series_season.csv")
mon=pd.read_csv(f"{BASE}/data/derived/landsat_monthly.csv")

def lb_ps(resid):
    r=np.asarray(resid,float); r=r[np.isfinite(r)]
    lb=acorr_ljungbox(r, lags=[7,14,21], return_df=True)
    return [float(lb.loc[l,"lb_pvalue"]) for l in (7,14,21)], float(np.std(r))

def fit(y, exog=None, **kw):
    return SARIMAX(y, exog=exog, enforce_stationarity=True, enforce_invertibility=True, **kw).fit(disp=False, maxiter=300)

# ---------- full calendar series, observed Apr-Oct only ----------
mon["period"]=pd.PeriodIndex(mon["month"], freq="M")
mon=mon.sort_values("period").reset_index(drop=True)
months_all=mon["period"].dt.month.to_numpy()
obs_season=np.isin(months_all, range(4,11))
y_full=np.where(obs_season, mon["area_km2"].astype(float).to_numpy(), np.nan)
Dfull=np.column_stack([((months_all==m)&obs_season).astype(float) for m in [5,6,7,8,9,10]])

train_mask=mon["period"]<=pd.Period("2019-12")
y_tr=y_full[train_mask.to_numpy()]; D_tr=Dfull[train_mask.to_numpy()]
print("=== full-calendar grid on 1984-2019 (n_rows=%d, obs=%d) ===" % (len(y_tr), np.isfinite(y_tr).sum()), flush=True)
rows=[]
for d in (0,1):
    for p in (0,1,2,3):
        for q in (0,1,2,3):
            if p==0 and q==0 and d==0: continue
            t=time.time()
            try:
                res=fit(y_tr, exog=D_tr, order=(p,d,q), seasonal_order=(0,0,0,0), trend="c")
                ps,sd=lb_ps(res.resid)
                rows.append(dict(p=p,d=d,q=q,aic=res.aic,bic=res.bic,sd=sd,lb7=ps[0],lb14=ps[1],lb21=ps[2],sec=round(time.time()-t,1)))
            except Exception as e:
                print("fail", p,d,q, repr(e), flush=True)
g=pd.DataFrame(rows).sort_values("aic")
print(g.head(25).to_string(index=False), flush=True)
print("\n--- white-residual candidates (lb7>0.05 and lb14>0.05), sorted by BIC ---")
print(g[(g.lb7>0.05)&(g.lb14>0.05)].sort_values("bic").head(15).to_string(index=False), flush=True)

# maybe seasonal AR lag 12
print("\n--- add seasonal AR(P,0,0,12) or MA(0,0,Q,12) on best few ---", flush=True)
for (p,d,q) in [(1,0,0),(2,0,1),(1,1,1),(2,0,2),(1,0,1)]:
    for P,Q in [(1,0),(0,1),(1,1)]:
        try:
            res=fit(y_tr, exog=D_tr, order=(p,d,q), seasonal_order=(P,0,Q,12), trend="c")
            ps,sd=lb_ps(res.resid)
            print(f"cal ({p},{d},{q})({P},0,{Q})12: aic={res.aic:.1f} bic={res.bic:.1f} sd={sd:.2f} lb={np.round(ps,3).tolist()}", flush=True)
        except Exception as e:
            print("fail seasonal", p,d,q,P,Q, repr(e), flush=True)
