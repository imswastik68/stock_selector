# DESIGN grid for dip orders. usage: grid.py R3 R4 FROM TO HORIZON SPEC [SPEC ...]
import sys, numpy as np, pandas as pd
from ev4 import Ev, nw
from limit import Px
from exam import fills, allsame
r3, r4, a, b = sys.argv[1:5]; K = int(sys.argv[5]); E = Ev(r3, r4, a, b); X = Px(r3, E); yrs = len(E.days) / 247.6; A = {L: allsame(E, X, K, L)[0] for L in (3, 5, 7)}
for spec in sys.argv[6:]:
    for k in (5, 10, 20):
        for L in (3, 5, 7):
            Q = [fills(E, X, E.top(E.score(spec, K, s), k), K, L) for s in (0, 1, 2)]; q = pd.concat(Q); y = q.assign(y=E.yr[q.d]).groupby('y').pnl.mean(); n = len(q) / 3 / yrs
            tx = np.mean([nw((g := x.groupby('d').pnl.mean()).sub(A[L].reindex(g.index)).values, K) for x in Q]); t = np.mean([nw(x.groupby('d').pnl.mean().values, K) for x in Q])
            print(f"{spec} {K}d {k:2d} orders -{L}%: {n:4.0f}/yr hit {100 * q.hit.mean():.1f}% P&L {q.pnl.mean():+.2f} (t {t:.1f}) vs same order t {tx:.1f} | total/yr {n * q.pnl.mean():4.0f} | worst year {y.min():+.1f}, years up {(y > 0).sum()}/{len(y)}", flush=True)
