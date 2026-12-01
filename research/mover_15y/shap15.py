# Per-factor weight and direction of the shipped R2 model via TreeSHAP (diagnostic only).
# selection weight = mean over dates of the within-date SD of a feature's SHAP value
#   (only within-date differences can change which 5 stocks rank top on a day).
# direction = mean SHAP in the feature's top decile minus bottom decile (pct-rank features).
# picks profile = median feature percentile among out-of-sample top-5 picks (ALERTS pkl).
# usage: python shap15.py PANEL_DIR MODEL_TXT ALERTS_PKL [n_dates]
import sys, numpy as np, pandas as pd, lightgbm as lgb
pdir, mtxt, apkl = sys.argv[1:4]; nd = int(sys.argv[4]) if len(sys.argv) > 4 else 150
P = pd.read_pickle(pdir + '/bpanel.pkl')
bst = lgb.Booster(model_file=mtxt); feats = bst.feature_name()
mkt = ['nifty_r20', 'breadth50', 'univ_r5']
X = pd.DataFrame({'date': P.date.values, 'ticker': P.ticker.values})
for f in feats:
    if f == 'month': X[f] = P.date.dt.month.values
    elif f in mkt: X[f] = pd.to_numeric(P[f], errors='coerce').values
    else: X[f] = P.groupby('date')[f].rank(pct=True).values
X[feats] = X[feats].astype('float32')
FAM = {'trend': ['r20', 'r60', 'r120', 'r250', 'rel_r20', 'ma20', 'ma50', 'ma200', 'brk20', 'brk250', 'dist_52wh', 'dist_52wl', 'days_since_hh'],
       'vol': ['atr14', 'vol20', 'atr_ratio', 'bbw_rank', 'max_ret_20'], 'short': ['r1', 'r5', 'day_ret', 'gap', 'clv', 'rsi'],
       'volume': ['vr1', 'vr5', 'to20'], 'price': ['price'], 'regime': ['month'] + mkt}
fam = {f: k for k, v in FAM.items() for f in v}; assert set(fam) == set(feats)
# out-of-sample picks profile (all test years)
A = pd.read_pickle(apkl); print('alerts cols', list(A.columns)[:12], len(A))
dc = 'date' if 'date' in A.columns else A.columns[0]
M = A[[dc, 'ticker']].rename(columns={dc: 'date'}).merge(X, on=['date', 'ticker'], how='left')
print('picks matched', M[feats[0]].notna().sum(), 'of', len(M))
# SHAP on sampled whole dates
rng = np.random.default_rng(0)
dts = np.sort(X.date[(X.date >= '2014-01-01') & (X.date < '2026-11-01')].unique())
pick = rng.choice(dts, size=min(nd, len(dts)), replace=False)
S = X[X.date.isin(pick)].reset_index(drop=True)
C = bst.predict(S[feats].values, pred_contrib=True, num_threads=4)[:, :-1]
C = pd.DataFrame(C, columns=feats); C['date'] = S.date.values
sel = C.groupby('date')[feats].std().mean()            # within-date spread
tot = C[feats].abs().mean()                            # plain mean |SHAP|
dmean = C.groupby('date')[feats].mean().abs().mean()   # date-level shift (cannot change picks)
out = pd.DataFrame({'fam': pd.Series(fam), 'sel_%': 100 * sel / sel.sum(), 'absshap_%': 100 * tot / tot.sum(),
                    'date_shift': dmean / tot})
dirs, shape = {}, {}
for f in feats:
    if f == 'month' or f in mkt: continue
    q = pd.qcut(S[f].rank(method='first'), 10, labels=False)
    m = C[f].groupby(q).mean()
    dirs[f] = m.iloc[-1] - m.iloc[0]; shape[f] = int(m.values.argmax()) + 1
out['top-bot'] = pd.Series(dirs); out['best_dec'] = pd.Series(shape)
out['pick_med_pct'] = M[feats].median()
pd.set_option('display.width', 200)
print('rows', len(S), 'dates', S.date.nunique())
print(out.sort_values('sel_%', ascending=False).round(3).to_string())
print('\nfamily sel_%:'); print(out.groupby('fam')['sel_%'].sum().sort_values(ascending=False).round(1).to_string())
print('\nfamily absshap_%:'); print(out.groupby('fam')['absshap_%'].sum().sort_values(ascending=False).round(1).to_string())
# month and regime: what do they do? mean pick-month spread of SHAP for month, by month
print('\nmonth SHAP within-date spread by month:'); print(C.assign(m=S.month.values).groupby('m')['month'].apply(lambda s: s.abs().mean()).round(4).to_string())
