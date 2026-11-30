# Monthly walk-forward on the 15y BSE panel. Recipe identical to research/mover_model/wf_monthly.py
# (same features, per-date rank normalisation, month column, LightGBM params, 37-day purge),
# expanding window from 2012-07. Variants are switched on by extra args (none = unchanged recipe).
# usage: python wf15.py PANEL_DIR OUT.pkl LABEL FIRST_MONTH LAST_MONTH [variant ...]
import sys, time, numpy as np, pandas as pd, lightgbm as lgb
pdir, outp, LAB, m0, m1 = sys.argv[1:6]; VAR = set(sys.argv[6:])
P = pd.read_pickle(pdir + '/bpanel.pkl')
feats = [c for c in P.columns if c not in ('date', 'ticker') and not c[:2] in ('up', 'dn') and not c.startswith(('end', 'pnl', 'mae'))]
mkt = ['nifty_r20', 'breadth50', 'univ_r5']
X = P[feats].copy()
for f in feats:
    if f not in mkt: X[f] = P.groupby('date')[f].rank(pct=True)
X['month'] = P.date.dt.month
X = X.apply(pd.to_numeric, errors='coerce').astype('float32')
y = P[LAB].astype(int)
if 'ranklab' in VAR: y = pd.read_pickle(pdir + '/bpanel_hi.pkl').rl.astype(int)   # top-7% of the day by 21d max-high
if 'reg' in VAR: y = P.groupby('date')[LAB].rank(pct=True).astype('float32')       # per-date pct-rank of a continuous label
print('rows', len(P), 'features', X.shape[1], 'label', LAB, 'base', round(y.mean(), 4), 'variants', VAR or '-', flush=True)
out = []
for m in pd.period_range(m0, m1, freq='M'):
    t0 = time.time(); start = m.start_time; end = (m + 1).start_time
    cut = pd.Timestamp(m.year, 1, 1) if 'yearly' in VAR else start      # yearly: one fit per calendar year
    tr = (P.date < cut - pd.Timedelta(days=37)).values
    te = ((P.date >= start) & (P.date < end)).values
    if not te.any(): continue
    seeds = (0, 1, 2) if 'ens' in VAR else (0,)
    p = np.zeros(te.sum())
    if 'yearly' in VAR and m.month != 1 and m != pd.Period(m0, 'M'): p = sum(md.predict(X[te]) for md in mdls) / len(mdls); seeds = ()
    else: mdls = []
    for sd in seeds:
        kw = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=500,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=sd)
        mdl = lgb.LGBMRegressor(**kw) if 'reg' in VAR else lgb.LGBMClassifier(**kw)
        mdl.fit(X[tr], y[tr]); mdls.append(mdl)
        p += (mdl.predict(X[te]) if 'reg' in VAR else mdl.predict_proba(X[te])[:, 1]) / len(seeds)
    out.append(pd.DataFrame({'date': P.date[te].values, 'ticker': P.ticker[te].values, 'p': p}))
    print(m, int(tr.sum()), int(te.sum()), f'{time.time() - t0:.0f}s', flush=True)
    pd.concat(out).to_pickle(outp)
print('done', flush=True)
