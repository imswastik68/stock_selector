# One Rs 10L account: strong picks at the open + dip orders. usage: combo.py R3 R4 FROM TO X
import sys, numpy as np, pandas as pd
from ev4 import Ev, nw
from limit import Px, BAR
from bookdip import stats
r3, r4, a, b, XX = *sys.argv[1:5], float(sys.argv[5]); K = 5; BR = BAR[5]; E = Ev(r3, r4, a, b); X = Px(r3, E); cal = pd.DatetimeIndex(np.load(r3 + '/panel/wide.npz')['cal']); O, H, Lo, C, Cf = X.O, X.H, X.L, X.C, X.Cf
def raw(l, s):
    v = np.full(len(E.d_all), np.nan, 'float32')
    for y in np.unique(E.yr): i, j = np.searchsorted(E.d_all, [np.datetime64(f'{y}-01-01'), np.datetime64(f'{y + 1}-01-01')]); v[i:j] = np.load(f'{r4}/p/U-now_{l}_s{s}_{y}.npy')
    return v[E.m]
U = np.mean([raw('U5', s) for s in (0, 1, 2)], axis=0); R = E.rk(sum(E.pred('B-now', 'R5', s) for s in (0, 1, 2))); sc = np.where(R > .8, U, -1); t = E.top(sc, 3); t = E.trades(t[sc[t] >= XX], K); gap = 100 * (O[E.i[t] + 1, X.j[t]] / C[E.i[t], X.j[t]] - 1)
def book(orders, S, cost=.3):   # orders: list of (row, L or None); None = at the open. Cash is blocked per order.
    s = cost / 200; B = 1 + BR / 100; by = {}; [by.setdefault(E.i[r], []).append((r, L)) for r, L in orders]; d0, d1 = min(by) + 1, min(max(by) + K + 1, len(cal)); cash = eq = 1e6; op, cur, tr = [], [], []
    for d in range(d0, d1):
        keep = []
        for p in op:
            j, e, sh, e0 = p
            if np.isfinite(H[d, j]) and H[d, j] >= e * B: cash += sh * e * B * (1 - s); tr.append((e0, d, j, True, BR - cost))
            elif d - e0 >= K - 1: cash += sh * Cf[d, j] * (1 - s); tr.append((e0, d, j, False, 100 * (Cf[d, j] / e - 1) - cost))
            else: keep.append(p)
        op = keep; z = eq / S; free = int(cash // z) if z > 0 else 0; held = {p[0] for p in op}
        for r, L in by.get(d - 1, ()):
            if free <= 0: break
            j = X.j[r]
            if j in held: continue
            free -= 1; o = O[d, j]; lim = np.inf if L is None else C[d - 1, j] * (1 - L / 100)
            if not np.isfinite(o): continue
            if o <= lim: f, at = o, True
            elif Lo[d, j] <= lim * .997: f, at = lim, False
            else: continue
            held.add(j); sh = z * (1 - s) / f; cash -= z
            if at and H[d, j] >= f * B: cash += sh * f * B * (1 - s); tr.append((d, d, j, True, BR - cost))
            else: op.append((j, f, sh, d))
        eq = cash + sum(sh * Cf[d, j] for j, _, sh, _ in op); cur.append((cal[d], eq, len(op)))
    return stats(pd.DataFrame(cur, columns=['date', 'eq', 'n']).set_index('date'), pd.DataFrame(tr, columns=['e0', 'd', 'j', 'hit', 'pnl']))
P = E.P.pnl5.values; h = E.P.up5.values; g3 = t[gap <= 3]; md = E.P.groupby(E.dc).pnl5.mean(); g = pd.Series(P[g3]).groupby(E.dc[g3]).mean(); x = g - md.reindex(g.index)
print(f"strong, skip opens > 3% up: {len(g3)} alerts, hit {100 * h[g3].mean():.1f}%, P&L {P[g3].mean():+.2f} (t {nw(g.values, K):.1f}), vs average stock {x.mean():+.2f} (t {nw(x.values, K):.1f}) | " + ' '.join(f"{y % 100}:{(m := E.yr[E.dc[g3]] == y).sum()}/{100 * h[g3][m].mean():.0f}/{P[g3][m].mean():+.1f}" for y in np.unique(E.yr)))
def say(n, R): m = {c: np.mean([r[c] for r in R]) for c in R[0] if c != 'yr'}; print(f"{n:38s} {m['cagr']:+.1f}% a year, worst fall {m['dd']:.0f}%, {m['n']:.0f} trades a year, hit {m['hit']:.1f}%, {m['pnl']:+.2f}%/trade, open {m['pos']:.1f}, {R[0]['yr']}", flush=True)
st = [(r, None) for r in t]; sg = [(r, None) for r in g3]; say('strong', [book(st, 10)]); say('strong + gap skip', [book(sg, 10)]); dips = []
for s in (0, 1, 2): q = E.top(E.score('B-now', K, s), 10); dips.append([(r, 7) for r in q[~E.lock[q]]])
say('dip', [book(q, 10) for q in dips]); say('strong + dip', [book(st + q, 10) for q in dips]); say('strong + gap skip + dip', [book(sg + q, 10) for q in dips]); say('same at 0.60% cost', [book(sg + q, 10, .6) for q in dips])
