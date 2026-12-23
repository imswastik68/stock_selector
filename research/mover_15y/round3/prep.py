# Shared, compact inputs for the walk-forward jobs: features exactly as wf15.py (per-date pct ranks, raw market, month).
# usage: prep.py PANEL_DIR
import sys, numpy as np, pandas as pd
pdir = sys.argv[1]; P = pd.read_pickle(pdir + '/bpanel.pkl'); HI = pd.read_pickle(pdir + '/hi.pkl')
feats = [c for c in P.columns if c not in ('date', 'ticker') and not c[:2] in ('up', 'dn') and not c.startswith(('end', 'pnl', 'mae'))]
mkt = ['nifty_r20', 'breadth50', 'univ_r5']
code = pd.factorize(P.date, sort=True)[0]
X = np.empty((len(P), len(feats) + 1), 'float32')
for i, f in enumerate(feats):
    X[:, i] = P[f].values if f in mkt else P[f].groupby(code).rank(pct=True).values
X[:, -1] = P.date.dt.month.values
np.save(pdir + '/X.npy', X); pd.Series(feats + ['month']).to_json(pdir + '/feats.json')
Y = pd.DataFrame({'date': P.date})
for k in (5, 21):
    Y[f'H{k}'] = (HI[f'hi{k}'].groupby(code).rank(pct=True) > 0.93).astype('int8')     # mover label: top 7% of the day
    Y[f'R{k}'] = P[f'pnl{k}'].groupby(code).rank(pct=True).astype('float32')           # profit label: rank of trade P&L
Y.to_pickle(pdir + '/Y.pkl')
print('X', X.shape, len(feats), 'features+month', feats); print(Y.groupby(Y.date.dt.year).size().to_string())
print('last label date', Y.date.max().date())
