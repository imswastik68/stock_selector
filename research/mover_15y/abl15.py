# Leave-one-family-out ablation of the shipped R2 recipe (yearly refit, reg on per-date rank of pnl21).
# Same panel, transform, params, purge as wf15.py 'reg yearly'. Diagnostic only, nothing ships from it.
# Also writes a transparent equal-weight 3-factor rule (no fitting): rank(dist_52wh)+rank(r250)-rank(atr14),
# signs fixed from the literature (52w-high momentum, 12m momentum, low volatility) before any result.
# usage: python abl15.py PANEL_DIR [check]
import sys, time, numpy as np, pandas as pd, lightgbm as lgb
pdir = sys.argv[1]; CHECK = 'check' in sys.argv[2:]
P = pd.read_pickle(pdir + '/bpanel.pkl')
feats = [c for c in P.columns if c not in ('date', 'ticker') and not c[:2] in ('up', 'dn') and not c.startswith(('end', 'pnl', 'mae'))]
mkt = ['nifty_r20', 'breadth50', 'univ_r5']
X = P[feats].copy()
for f in feats:
    if f not in mkt: X[f] = P.groupby('date')[f].rank(pct=True)
X['month'] = P.date.dt.month
X = X.apply(pd.to_numeric, errors='coerce').astype('float32')
y = P.groupby('date')['pnl21'].rank(pct=True).astype('float32')
FAM = {'regime': ['month', 'nifty_r20', 'breadth50', 'univ_r5'], 'month': ['month'], 'price': ['price'],
       'trend': ['r20', 'r60', 'r120', 'r250', 'rel_r20', 'ma20', 'ma50', 'ma200', 'brk20', 'brk250', 'dist_52wh', 'dist_52wl', 'days_since_hh'],
       'vol': ['atr14', 'vol20', 'atr_ratio', 'bbw_rank', 'max_ret_20'], 'short': ['r1', 'r5', 'day_ret', 'gap', 'clv', 'rsi'],
       'volume': ['vr1', 'vr5', 'to20']}
allc = set(X.columns); named = set(sum([v for k, v in FAM.items() if k not in ('month', 'regime')], [])) | set(FAM['regime'])
assert named == allc, (allc - named, named - allc)
print('rows', len(P), 'cols', X.shape[1], flush=True)
te_all = (P.date >= '2014-01-01') & (P.date < '2026-11-01')
r = X.loc[te_all, ['dist_52wh', 'r250', 'atr14']]
pd.DataFrame({'date': P.date[te_all].values, 'ticker': P.ticker[te_all].values,
              'p': (r.dist_52wh + r.r250 - r.atr14 + 1).values / 3}).to_pickle(pdir + '/abl_rule3.pkl')
runs = {'base': []} if CHECK else {k: v for k, v in FAM.items()}
kw = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.8,
          subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
for name, drop in runs.items():
    cols = [c for c in X.columns if c not in drop]; out = []; t0 = time.time()
    for yr in ([2014] if CHECK else range(2014, 2027)):
        cut = pd.Timestamp(yr, 1, 1)
        tr = (P.date < cut - pd.Timedelta(days=37)).values
        te = ((P.date >= cut) & (P.date < min(pd.Timestamp(yr + 1, 1, 1), pd.Timestamp('2026-11-01')))).values
        mdl = lgb.LGBMRegressor(**kw).fit(X.loc[tr, cols], y[tr])
        out.append(pd.DataFrame({'date': P.date[te].values, 'ticker': P.ticker[te].values, 'p': mdl.predict(X.loc[te, cols])}))
    pd.concat(out).to_pickle(pdir + f'/abl_{name}.pkl')
    print(name, 'dropped', len(drop), f'{time.time() - t0:.0f}s', flush=True)
print('done', flush=True)
