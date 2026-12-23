# How much do the daily top 5 depend on training noise? Same recipe, three seeds. usage: overlap.py PANEL_DIR
import sys, glob, numpy as np, pandas as pd
pdir = sys.argv[1]; P = pd.read_pickle(pdir + '/bpanel.pkl')[['date', 'ticker']]; n = len(P); S = {}
for sub in ('.', 's1', 's2'):
    for l in ('H21', 'R21', 'H5', 'R5'):
        s = np.full(n, np.nan, 'float32')
        for f in glob.glob(f'{pdir}/{sub}/p_{l}_*.npz'): z = np.load(f); s[z['te']] = z['p']
        S[sub, l] = s
m = ((P.date >= '2014-01-01') & (P.date < '2026-11-01')).values; d = pd.factorize(P.date[m], sort=True)[0]; q = P.date[m].values >= np.datetime64('2026-01-01')
rk = lambda x: pd.Series(x[m]).groupby(d).rank(pct=True).values
for nm, ls in (('R2', ['R21']), ('M1', ['H21', 'R21']), ('W1', ['H5', 'R5'])):
    X = [sum(rk(S[s, l]) for l in ls) for s in ('.', 's1', 's2')]; T = []
    for x in X: o = np.lexsort((-x, d)); r = np.empty(len(o), int); r[o] = np.arange(len(o)); st = np.searchsorted(d, d); T.append(r - st < 5)
    f = lambda a, b, w: (T[a] & T[b] & w).sum() / (T[a] & w).sum()
    w = np.ones(len(d), bool); print(f'{nm}: shared names in the top 5 between two seeds', ' / '.join(f'{5 * f(a, b, w):.1f}' for a, b in ((0, 1), (0, 2), (1, 2))), 'of 5 | rank corr', round(np.corrcoef(X[0], X[1])[0, 1], 3), '| 2026:', f'{5 * f(0, 1, q):.1f} of 5, corr', round(np.corrcoef(X[0][q], X[1][q])[0, 1], 3))
