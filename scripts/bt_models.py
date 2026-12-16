# -*- coding: utf-8 -*-
import time, warnings
import numpy as np, pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
warnings.filterwarnings("ignore")
BASE="/home/georgiy/Documents/sputnik"
seas=pd.read_csv(f"{BASE}/data/derived/series_season.csv")
mon=pd.read_csv(f"{BASE}/data/derived/landsat_monthly.csv")
seas["month"]=pd.PeriodIndex(seas["month"], freq="M")
mon["period"]=pd.PeriodIndex(mon["month"], freq="M")
mon=mon.sort_values("period").reset_index(drop=True)

# full calendar arrays 1984-01..2026-12
idx=pd.period_range("1984-01","2026-12",freq="M")
full=mon.set_index("period").reindex(idx)
months12=idx.month.to_numpy()
obs_mask=np.isin(months12, range(4,11))
y_full=np.where(obs_mask, full["area_km2"].astype(float).to_numpy(), np.nan)
Dfull=np.column_stack([((months12==m)&obs_mask).astype(float) for m in [5,6,7,8,9,10]])

# seasonal compressed raw array (43 seasons * 7)
years=np.arange(1984,2027)
raw_seas=seas.set_index(["year","month_num"])["y_raw"].reindex(
    pd.MultiIndex.from_product([years, range(4,11)], names=["year","month_num"])).to_numpy(float)
seas_months=np.tile(np.arange(4,11), len(years))
seas_years=np.repeat(years, 7)

def fill_hist(raw):
    s=pd.Series(raw, dtype=float)
    # interpolate internal; ffill/bfill edges (only past data available)
    s=s.interpolate(method="linear", limit_direction="forward")
    s=s.ffill().bfill()
    return s.to_numpy(float)

def fit(y, exog=None, order=(1,0,0), sorder=(0,0,0,0), trend="c"):
    return SARIMAX(y, exog=exog, order=order, seasonal_order=sorder, trend=trend,
                   enforce_stationarity=True, enforce_invertibility=True).fit(disp=False, maxiter=300)

def metrics(actual, pred):
    a=np.asarray(actual,float); p=np.asarray(pred,float)
    m=np.isfinite(a)&np.isfinite(p); a,p=a[m],p[m]
    e=p-a
    return dict(n=int(m.sum()), bias=round(float(e.mean()),2), mae=round(float(np.abs(e).mean()),2),
                rmse=round(float(np.sqrt((e**2).mean())),2), mape=round(float(100*np.abs(e/a).mean()),2))

# candidate definitions
full_cands={
 "F (1,0,0)": ((1,0,0),(0,0,0,0)),
 "F (1,0,0)(1,0,0)12": ((1,0,0),(1,0,0,12)),
 "F (1,0,0)(0,0,1)12": ((1,0,0),(0,0,1,12)),
 "F (1,1,1)": ((1,1,1),(0,0,0,0)),
 "F (2,1,1)": ((2,1,1),(0,0,0,0)),
 "F (3,1,1)": ((3,1,1),(0,0,0,0)),
 "F (1,1,3)": ((1,1,3),(0,0,0,0)),
 "F (2,1,3)": ((2,1,3),(0,0,0,0)),
 "F (1,1,1)(1,0,0)12": ((1,1,1),(1,0,0,12)),
 "F (2,1,1)(0,0,1)12": ((2,1,1),(0,0,1,12)),
}
comp_cands={
 "C dummies (1,1,1)": ((1,1,1),(0,0,0,0)),
 "C dummies (2,1,1)": ((2,1,1),(0,0,0,0)),
 "C dummies (1,1,0)": ((1,1,0),(0,0,0,0)),
 "C classic (2,0,2)(1,1,1)7": ((2,0,2),(1,1,1,7)),
}

test_years=list(range(2015,2027))
results={}
t_start=time.time()
for y in test_years:
    # ---- full calendar ----
    train_periods=idx[idx < pd.Period(f"{y}-01")]
    ntr=len(train_periods)
    ytr=y_full[:ntr]; Dtr=Dfull[:ntr]
    # forecast 12 months of year y
    ny=pd.PeriodIndex([pd.Period(f"{y}-{m:02d}") for m in range(1,13)], freq="M")
    nf=pd.PeriodIndex(idx[idx >= pd.Period(f"{y}-01")][:12])
    month_f=nf.month.to_numpy(); obs_f=np.isin(month_f, range(4,11))
    Df=np.column_stack([((month_f==m)&obs_f).astype(float) for m in [5,6,7,8,9,10]])
    actual_full=y_full[len(train_periods):len(train_periods)+12][3:10]  # Apr-Oct
    for name,(order,sorder) in full_cands.items():
        try:
            res=fit(ytr, exog=Dtr, order=order, sorder=sorder, trend="c")
            fc=res.get_forecast(steps=12, exog=Df)
            pred=np.asarray(fc.predicted_mean)[3:10]
            ci=np.asarray(fc.conf_int(alpha=0.05))[3:10]
            results.setdefault(name,[]).append((y,actual_full,pred,ci))
        except Exception as e:
            print("FAIL", name, y, repr(e), flush=True)
    # ---- compressed season ----
    hmask=seas_years < y
    raw_tr=raw_seas[hmask]; ytr_c=fill_hist(raw_tr)
    months_tr=seas_months[hmask]
    Dtr_c=np.column_stack([(months_tr==m).astype(float) for m in [5,6,7,8,9,10]])
    months_f=np.arange(4,11)[None,:].repeat(1,axis=0)[0]
    Df_c=np.column_stack([(months_f==m).astype(float) for m in [5,6,7,8,9,10]])
    actual_c=raw_seas[seas_years==y]  # 7 values maybe NaN
    for name,(order,sorder) in comp_cands.items():
        try:
            res=fit(ytr_c, exog=Dtr_c, order=order, sorder=sorder, trend="c")
            fc=res.get_forecast(steps=7, exog=Df_c)
            pred=np.asarray(fc.predicted_mean); ci=np.asarray(fc.conf_int(alpha=0.05))
            results.setdefault(name,[]).append((y,actual_c,pred,ci))
        except Exception as e:
            print("FAIL", name, y, repr(e), flush=True)
    # ---- baselines from history only ----
    raw_hist=raw_seas[seas_years<y]
    filled_hist=fill_hist(raw_hist)
    # seasonal naive: previous year's filled same month
    if y-1 >= 1984 and np.any(seas_years==y-1):
        prev=fill_hist(raw_seas[(seas_years>=1984)&(seas_years<=y-1)])
        pred_naive=prev[-7:]
    else:
        pred_naive=np.full(7,np.nan)
    # rolling climatology: mean observed raw by month over history
    clim=[]
    for m in range(4,11):
        vals=raw_seas[(seas_years<y)&(seas_months==m)]
        vals=vals[np.isfinite(vals)]
        clim.append(float(np.mean(vals)) if len(vals) else np.nan)
    pred_clim=np.array(clim)
    results.setdefault("Seasonal naive",[]).append((y,raw_seas[seas_years==y],pred_naive,np.full((7,2),np.nan)))
    results.setdefault("Climatology (rolling)",[]).append((y,raw_seas[seas_years==y],pred_clim,np.full((7,2),np.nan)))
    print("done year", y, "elapsed", round(time.time()-t_start,1), flush=True)

print("\n=== BACKTEST METRICS (observed months only), test years ===", flush=True)
for subset_name, ys in [("2020-2026", list(range(2020,2027))), ("2015-2026", list(range(2015,2027)))]:
    print("\n--", subset_name, "--", flush=True)
    rows=[]
    for name,recs in results.items():
        act=[]; pred=[]; lo=[]; hi=[]
        for (y,a,p,ci) in recs:
            if y not in ys: continue
            act.extend(np.asarray(a,float).ravel().tolist())
            pred.extend(np.asarray(p,float).ravel().tolist())
            if ci.size:
                lo.extend(np.asarray(ci)[:,0].tolist()); hi.extend(np.asarray(ci)[:,1].tolist())
        m=metrics(act,pred)
        # coverage (only where ci finite)
        act_a=np.asarray(act,float); lo_a=np.asarray(lo,float); hi_a=np.asarray(hi,float)
        if len(lo_a)==len(act_a):
            mm=np.isfinite(act_a)&np.isfinite(lo_a)&np.isfinite(hi_a)
            cov=round(float(((act_a[mm]>=lo_a[mm])&(act_a[mm]<=hi_a[mm])).mean()),2) if mm.any() else None
        else:
            cov=None
        rows.append(dict(model=name, **m, cov95=cov))
    df=pd.DataFrame(rows).sort_values("rmse")
    print(df.to_string(index=False), flush=True)
