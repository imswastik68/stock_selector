# Try to break the strong-pick rule. usage: stress_strong.py R3 R4 FROM TO X
import sys, numpy as np, pandas as pd
from ev4 import Ev, nw
from limit import Px, BAR
from bookdip import dipbook, stats
r3, r4, a, b, XX = *sys.argv[1:5], float(sys.argv[5]); K = 5; E = Ev(r3, r4, a, b); X = Px(r3, E); E.cal = pd.DatetimeIndex(np.load(r3 + '/panel/wide.npz')['cal'])
def raw(spec, l, sd):
    v = np.full(len(E.d_all), np.nan, 'float32')
    for y in np.unique(E.yr): i, j = np.searchsorted(E.d_all, [np.datetime64(f'{y}-01-01'), np.datetime64(f'{y + 1}-01-01')]); v[i:j] = np.load(f'{r4}/p/{spec}_{l}_s{sd}_{y}.npy')
    return v[E.m]
hit = E.P.up5.values; pnl = E.P.pnl5.values; md = E.P.groupby(E.dc).pnl5.mean()
def pick(seeds):
    U = np.mean([raw('U-now', 'U5', s) for s in seeds], axis=0); R = E.rk(sum(E.pred('B-now', 'R5', s) for s in seeds)); sc = np.where(R > .8, U, -1); idx = E.top(sc, 3); idx = idx[sc[idx] >= XX]; return idx
def show(n, t, p=None):
    p = pnl[t] if p is None else p; q = pd.DataFrame({'d': E.dc[t], 'p': p}); g = q.groupby('d').p.mean(); print(f'{n:52s} {len(t):4d} alerts hit {100 * hit[t].mean():4.1f}%  P&L {p.mean():+.2f}% (t {nw(g.values, K):.1f})  vs average stock {(g - md.reindex(g.index)).mean():+.2f} (t {nw((g - md.reindex(g.index)).values, K):.1f})', flush=True)
idx = pick((0, 1, 2)); t = E.trades(idx, K); show('all', t)
for s in (0, 1, 2): show(f'  one model only, seed {s}', E.trades(pick((s,)), K))
i, j = E.i[t], X.j[t]; o = X.O[i + 1, j]; gap = 100 * (o / X.C[i, j] - 1); P = pd.Series(pnl[t]); dd = E.dc[t]
bd = P.groupby(dd).sum().nlargest(10).index; show('without the 10 most profitable days', t[~np.isin(dd, bd)]); c = P.groupby(dd).size().nlargest(10).index; show('without the 10 busiest days', t[~np.isin(dd, c)])
tk = E.P.ticker.astype(str).values[t]; bs = P.groupby(tk).sum().nlargest(10).index; show('without the 10 most profitable stocks', t[~np.isin(tk, bs)])
lockd = (gap > 1.8) & (X.H[i + 1, j] <= X.L[i + 1, j] * 1.0005); show('locked at upper circuit ALL day (cannot buy), removed', t[~lockd]); print(f'   removed {lockd.sum()}')
show('opened > 3% higher', t[gap > 3]); show('skip those', t[gap <= 3]); show('opened lower', t[gap < 0])
to = E.P['to20'].values[t] if 'to20' in E.P else None
if to is not None: z = pd.qcut(to, 3, labels=False); [show(f'{n} traded third (from {to[z == g].min():.3g})', t[z == g]) for g, n in enumerate(('least', 'middle', 'most'))]
print('spread', P.quantile([.01, .05, .25, .5, .75]).round(1).to_dict(), 'worst', round(P.min(), 1), 'winners', round(100 * (P > 0).mean(), 1))
ix = idx[~E.lock[idx]]; gx = 100 * (X.O[E.i[ix] + 1, X.j[ix]] / X.C[E.i[ix], X.j[ix]] - 1); full = (gx > 1.8) & (X.H[E.i[ix] + 1, X.j[ix]] <= X.L[E.i[ix] + 1, X.j[ix]] * 1.0005)
for nm, use in (('all buyable', ix[~full]), ('skip opens > 3% up', ix[~full & (gx <= 3)])):
    u = E.trades(use, K); show('list: ' + nm, u); y = pd.DataFrame({'y': E.yr[E.dc[u]], 'h': hit[u], 'p': pnl[u]}).groupby('y').agg(n=('h', 'size'), h=('h', 'mean'), p=('p', 'mean')); print('   ', ' '.join(f'{k % 100}:{int(r.n)}/{100 * r.h:.0f}/{r.p:+.1f}' for k, r in y.iterrows()))
    r = stats(*dipbook(E, X, use, K, -100, 10)); print(f"    book 10 slots: {r['cagr']:+.1f}% a year, worst fall {r['dd']:.0f}%, {r['n']:.0f} trades, hit {r['hit']:.1f}%, {r['pnl']:+.2f}%/trade, {r['yr']}")
print('gap lead on the plain W1 list (top 5, 3 seeds):'); G = {}
for s in (0, 1, 2):
    w = E.trades(E.top(E.score('B-now', K, s), 5), K); gw = 100 * (X.O[E.i[w] + 1, X.j[w]] / X.C[E.i[w], X.j[w]] - 1); G[s] = (w, gw)
W = np.concatenate([G[s][0] for s in G]); GW = np.concatenate([G[s][1] for s in G]); f = pd.DataFrame({'d': E.dc[W], 'p': pnl[W], 'h': hit[W], 'big': GW > 3}); m = f.groupby(['d', 'big']).p.mean().unstack(); df = (m[True] - m[False]).dropna()
print('   ', f.groupby('big').agg(n=('p', 'size'), hit=('h', 'mean'), pnl=('p', 'mean')).round(3).to_dict('index'), f'big minus rest same day {df.mean():+.2f} (t {nw(df.values, K):.1f})')
from exam import dedup
dp = []
for s in (0, 1, 2): q = E.top(E.score('B-now', K, s), 10); q = X.run(q[~E.lock[q]], K, 7); dp.append(set(q.row.iloc[dedup(E, q.row.values, K)]))
print('strong alerts that are also dip fills:', round(np.mean([len(x & set(t)) for x in dp]), 1), 'of', len(t))
