# Rs 10L book for dip orders. Cash for every order is blocked when placed (as a broker does), size = equity / slots.
# usage: bookdip.py R3 R4 FROM TO SPEC SEEDS(0,1,2 = each alone | avg) HORIZON ORDERS DIP SLOTS[,SLOTS] [COST]
import sys, numpy as np, pandas as pd
from ev4 import Ev, nw
from limit import Px, BAR
def dipbook(E, X, idx, K, L, S, cost=0.30, thru=0.003):
    """idx = rows, best first within each day. Returns equity Series, trades frame."""
    O, H, Lo, C, Cf = X.O, X.H, X.L, X.C, X.Cf; s = cost / 200; B = 1 + BAR[K] / 100; by = {}; cal = E.cal
    for r in idx: by.setdefault(E.i[r], []).append(r)
    d0, d1 = E.i[idx].min() + 1, min(E.i[idx].max() + K + 1, len(cal)); cash = eq = 1e6; op, cur, tr = [], [], []
    for d in range(d0, d1):
        keep = []
        for p in op:      # exits first: target, else close of the last bar
            j, e, sh, e0 = p
            if np.isfinite(H[d, j]) and H[d, j] >= e * B: cash += sh * e * B * (1 - s); tr.append((e0, d, j, True, BAR[K] - cost))
            elif d - e0 >= K - 1: cash += sh * Cf[d, j] * (1 - s); tr.append((e0, d, j, False, 100 * (Cf[d, j] / e - 1) - cost))
            else: keep.append(p)
        op = keep; z = eq / S; free = int(cash // z) if z > 0 else 0; held = {p[0] for p in op}
        for r in by.get(d - 1, ()):
            if free <= 0: break
            j = X.j[r]
            if j in held: continue
            free -= 1; o, lim = O[d, j], C[d - 1, j] * (1 - L / 100)      # the order is placed and blocks cash whether or not it fills
            if not np.isfinite(o): continue
            if o <= lim: f, at = o, True
            elif Lo[d, j] <= lim * (1 - thru): f, at = lim, False
            else: continue
            sh = z * (1 - s) / f; cash -= z
            if at and H[d, j] >= f * B: cash += sh * f * B * (1 - s); tr.append((d, d, j, True, BAR[K] - cost))
            else: op.append((j, f, sh, d))
        eq = cash + sum(sh * Cf[d, j] for j, _, sh, _ in op); cur.append((cal[d], eq, len(op)))
    q = pd.DataFrame(cur, columns=['date', 'eq', 'n']).set_index('date'); return q, pd.DataFrame(tr, columns=['e0', 'd', 'j', 'hit', 'pnl'])
def stats(q, T):
    e = q['eq']; y = (e.index[-1] - e.index[0]).days / 365.25; yr = e.resample('YE').last(); yr = 100 * (yr / yr.shift().fillna(1e6) - 1)
    return dict(cagr=100 * ((e.iloc[-1] / 1e6) ** (1 / y) - 1), dd=100 * (e / e.cummax() - 1).min(), n=len(T) / y, hit=100 * T.hit.mean(), pnl=T.pnl.mean(), pos=q.n.mean(), worst=yr.min(), yr={k.year: round(v) for k, v in yr.items()})
if __name__ == '__main__':
    r3, r4, a, b, spec, sd = sys.argv[1:7]; K, k, L = int(sys.argv[7]), int(sys.argv[8]), float(sys.argv[9]); SL = [int(x) for x in sys.argv[10].split(',')]; cost = float(sys.argv[11]) if len(sys.argv) > 11 else .3
    E = Ev(r3, r4, a, b); E.cal = pd.DatetimeIndex(np.load(r3 + '/panel/wide.npz')['cal']); X = Px(r3, E); seeds = [(0, 1, 2)] if sd == 'avg' else [int(x) for x in sd.split(',')]
    for S in SL:
        R = [stats(*dipbook(E, X, E.top(E.score(spec, K, s), k), K, L, S, cost)) for s in seeds]; m = {c: np.mean([r[c] for r in R]) for c in R[0] if c != 'yr'}
        print(f"{spec} {K}-day, {k} orders at -{L:g}%, {S} slots, cost {cost}: {m['cagr']:+.1f}% a year, worst fall {m['dd']:.0f}%, {m['n']:.0f} trades a year, hit {m['hit']:.1f}%, {m['pnl']:+.2f}%/trade, avg open {m['pos']:.1f}, worst year {m['worst']:+.0f}% | {R[0]['yr']}", flush=True)
