# Limit-order entries on a pick list, straight from the wide price arrays. Used as a module and as a script (DESIGN look).
import sys, numpy as np, pandas as pd
from ev4 import Ev, nw
BAR = {1: 5.71, 5: 12.63, 21: 27.54}
class Px:
    def __init__(s, r3, E):
        Z = np.load(r3 + '/panel/wide.npz'); s.O, s.H, s.L, s.C = (Z[k] for k in 'OHLC'); s.Cf = pd.DataFrame(s.C).ffill(limit=21).values; s.j = pd.Index(Z['ids'].astype(str)).get_indexer(E.P.ticker.astype(str)); s.E = E
    def run(s, idx, K, L, thru=0.003, cost=0.30):
        """L None = buy at the open. Returns a frame of filled trades: row, hit, pnl, entry/prev close - 1, filled share."""
        i, j = s.E.i[idx], s.j[idx]; O, H, Lo, C, Cf = s.O, s.H, s.L, s.C, s.Cf; o = O[i + 1, j]
        if L is None: ent, at_open = o, np.ones(len(idx), bool); ok = np.isfinite(o)
        else:
            lim = C[i, j] * (1 - L / 100); at_open = o <= lim; deep = Lo[i + 1, j] <= lim * (1 - thru); ok = np.isfinite(o) & (at_open | deep); ent = np.where(at_open, o, lim)
        hi = np.where(at_open, H[i + 1, j], -np.inf)
        for d in range(2, K + 1): hi = np.fmax(hi, H[i + d, j])
        hit = hi >= ent * (1 + BAR[K] / 100); end = 100 * (Cf[i + K, j] / ent - 1); pnl = np.where(hit, BAR[K], end) - cost
        return pd.DataFrame({'row': idx, 'hit': hit, 'pnl': pnl, 'd': s.E.dc[idx]})[ok & np.isfinite(pnl)]
if __name__ == '__main__':
    r3, r4, a, b = sys.argv[1:5]; k = int(sys.argv[5]) if len(sys.argv) > 5 else 5; E = Ev(r3, r4, a, b); X = Px(r3, E); yrs = len(np.unique(E.yr))
    rng = np.random.default_rng(0); allr = np.arange(len(E.P)); samp = np.sort(rng.choice(allr, 150000, replace=False)); samp = samp[~E.lock[samp]]
    for K, nm in ((21, 'M1'), (5, 'W1')):
        tr = [E.trades(E.top(E.score('B-now', K, s), k), K) for s in (0, 1, 2)]; print(f'{nm} top {k}: entry | trades a year | hit | P&L/trade | median | total profit vs open entry || random stocks with the same order: hit, P&L')
        base = None
        for L in (None, 0, 1, 2, 3, 4, 5, 7):
            Q = [X.run(t, K, L) for t in tr]; n = np.mean([len(q) for q in Q]); h = np.mean([q.hit.mean() for q in Q]); p = np.mean([q.pnl.mean() for q in Q]); base = base or n * p; r = X.run(samp, K, L)
            q = Q[0].groupby('d').pnl.mean(); print(f"  {'open ' if L is None else '-%d%%  ' % L} {n / yrs:5.0f}  {100 * h:5.1f}%  {p:+.2f}%  {np.mean([q.pnl.median() for q in Q]):+.2f}  {100 * n * p / base:4.0f}%  || {100 * r.hit.mean():.1f}%  {r.pnl.mean():+.2f}%   t(P&L) {nw(q.values, K):.1f}", flush=True)
