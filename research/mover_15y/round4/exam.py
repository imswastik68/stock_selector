# One fixed dip rule, judged on one period with every pre-registered check.
# usage: exam.py R3 R4 FROM TO SPEC SEEDS(0,1,2 | avg) HORIZON(1|5|21) ORDERS DIP
import sys, numpy as np, pandas as pd
from ev4 import Ev, nw
from limit import Px, BAR
def dedup(E, rows, K):
    last, keep = {}, []
    for n, r in enumerate(rows):
        t, i = E.tk[r], E.i[r]
        if t in last and i - last[t] <= K: continue
        last[t] = i; keep.append(n)
    return keep
def day1(E, X, idx, L, cost=.3, thru=.003, T=5.71):   # same-day exit; hit only if the close proves it (lower bound)
    i, j = E.i[idx], X.j[idx]; lim = X.C[i, j] * (1 - L / 100); o = X.O[i + 1, j]; at = o <= lim; ok = np.isfinite(o) & (at | (X.L[i + 1, j] <= lim * (1 - thru))); f = np.where(at, o, lim)
    c = 100 * (X.C[i + 1, j] / f - 1); h = 100 * (X.H[i + 1, j] / f - 1); hit = (c >= T) | (at & (h >= T)); return pd.DataFrame({'row': idx, 'hit': hit, 'maybe': h >= T, 'pnl': np.where(hit, T, c) - cost, 'd': E.dc[idx]})[ok]
def fills(E, X, idx, K, L, cost=.3):
    idx = idx[~E.lock[idx]]; q = day1(E, X, idx, L, cost) if K == 1 else X.run(idx, K, L, cost=cost); return q if K == 1 else q.iloc[dedup(E, q.row.values, K)]
def allsame(E, X, K, L):   # every tradable stock with the same order, per-day mean P&L and pooled hit
    r = np.arange(len(E.P)); r = r[~E.lock]; q = day1(E, X, r, L) if K == 1 else X.run(r, K, L); return q.groupby('d').pnl.mean(), q.groupby('d').hit.mean(), q.hit.mean(), q.pnl.mean()
def report(E, X, spec, seeds, K, k, L, rnd=None):
    Q = [fills(E, X, E.top(E.score(spec, K, s), k), K, L) for s in seeds]; q = pd.concat(Q); rp, rh, ph, pp = rnd or allsame(E, X, K, L); yrs = len(E.days) / 247.6; m = lambda f: float(np.mean([f(x) for x in Q]))
    t = m(lambda x: nw(x.groupby('d').pnl.mean().values, K)); ex = m(lambda x: (g := x.groupby('d').pnl.mean()).sub(rp.reindex(g.index)).mean()); tx = m(lambda x: nw((g := x.groupby('d').pnl.mean()).sub(rp.reindex(g.index)).values, K)); y = q.assign(y=E.yr[q.d]).groupby('y').agg(n=('hit', 'size'), hit=('hit', 'mean'), pnl=('pnl', 'mean')); y['n'] //= len(seeds)
    o = q.d.map(rh).mean()
    print(f"{spec} {K}-day bar, {k} orders at -{L:g}%: {m(len) / yrs:.0f} fills a year on {m(lambda x: x.d.nunique()) / yrs:.0f} days | hit {100 * q.hit.mean():.1f}%{' (at most %.0f%%)' % (100 * q.maybe.mean()) if K == 1 else ''} | P&L {q.pnl.mean():+.2f}% (t {t:.1f}), at 0.60% cost {q.pnl.mean() - .3:+.2f}, median {q.pnl.median():+.2f} | same order, all stocks, same days: hit {100 * o:.1f}%, P&L diff {ex:+.2f} (t {tx:.1f}) | by year n/hit/P&L", ' '.join(f"{a % 100}:{int(r.n)}/{100 * r.hit:.0f}/{r.pnl:+.1f}" for a, r in y.iterrows()), flush=True)
    return Q, (rp, rh, ph, pp)
if __name__ == '__main__':
    r3, r4, a, b, spec, sd = sys.argv[1:7]; K, k, L = int(sys.argv[7]), int(sys.argv[8]), float(sys.argv[9]); E = Ev(r3, r4, a, b); X = Px(r3, E); report(E, X, spec, [(0, 1, 2)] if sd == 'avg' else [int(x) for x in sd.split(',')], K, k, L)
