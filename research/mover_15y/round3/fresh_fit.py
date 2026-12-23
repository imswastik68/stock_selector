# Fit the 2026 walk-forward models again (same recipe, seed 0) and score the tail. usage: fresh_fit.py PANEL_DIR LABEL THREADS
import sys, json, numpy as np, pandas as pd, lightgbm as lgb
pdir, lab, thr = sys.argv[1], sys.argv[2], int(sys.argv[3])
X = np.load(pdir + '/X.npy', mmap_mode='r'); Y = pd.read_pickle(pdir + '/Y.pkl'); d = Y.date.values; y = Y[lab].values
tr = np.flatnonzero(d < np.datetime64('2026-01-01') - np.timedelta64(37, 'D'))
kw = dict(objective='regression' if lab[0] == 'R' else 'binary', learning_rate=0.03, num_leaves=31, min_data_in_leaf=500, bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8, verbosity=-1, seed=0, num_threads=thr)
m = lgb.train(kw, lgb.Dataset(X[tr], y[tr], free_raw_data=True), 400)
T = pd.read_pickle(pdir + '/tail.pkl'); f = list(json.load(open(pdir + '/feats.json')).values()); mk = ['nifty_r20', 'breadth50', 'univ_r5']
Q = np.column_stack([T[c].values if c in mk else (T.date.dt.month.values if c == 'month' else T.groupby('date')[c].rank(pct=True).values) for c in f]).astype('float32')
np.save(f'{pdir}/tail_{lab}.npy', m.predict(Q))
# agreement with the walk-forward scores on the overlap
z = np.load(f'{pdir}/p_{lab}_2026.npz'); w = pd.DataFrame({'date': d[z['te']], 'p': z['p']}); w['ticker'] = pd.read_pickle(pdir + '/bpanel.pkl').ticker.astype(str).values[z['te']]
o = w.merge(T[['date']].assign(ticker=T.ticker.astype(str), q=m.predict(Q)), on=['date', 'ticker']); print(lab, 'overlap rows', len(o), 'corr', round(np.corrcoef(o.p, o.q)[0, 1], 6))
