# Same dip orders on BSE prices and on NSE prices (Yahoo, stocks still listed). usage: limit_nse.py R3 R4 REPO FROM TO [SPEC] [K list]
import sys, os, glob, numpy as np, pandas as pd
from multiprocessing import Pool
from ev4 import Ev, nw
from limit import Px, BAR
r3, r4, repo, a, b = sys.argv[1:6]; spec = sys.argv[6] if len(sys.argv) > 6 else 'B-now'
def nse(sym):
    f = f'{repo}/cache/backtest_ohlcv/{sym}_NS.csv'
    if not os.path.exists(f): return None
    d = pd.read_csv(f, parse_dates=['Date']); d = d[(d.Volume > 0) & (d.Open > 0) & (d.Low > 0)].drop_duplicates('Date').set_index('Date').sort_index(); return d[['Open', 'High', 'Low', 'Close']]
if __name__ == '__main__':
    live = sorted(glob.glob(repo + '/cache/bse_bhav/202*.csv'))[::20]; m = pd.concat(pd.read_csv(f, usecols=['FinInstrmId', 'ISIN'], dtype=str) for f in live).drop_duplicates('FinInstrmId', keep='last')
    e = pd.read_csv(repo + '/cache/nse_equity_l.csv'); e.columns = [c.strip() for c in e.columns]; i2n = dict(zip(e['ISIN NUMBER'].str.strip(), e['SYMBOL'].str.strip())); id2n = {k.strip(): i2n[v.strip()] for k, v in zip(m.FinInstrmId, m.ISIN) if v.strip() in i2n}
    E = Ev(r3, r4, a, b); X = Px(r3, E); cal = pd.DatetimeIndex(np.load(r3 + '/panel/wide.npz')['cal']); tk = E.P.ticker.astype(str).values; tr = {}
    for K in (5, 21):
        for s in (0, 1, 2): idx = E.top(E.score(spec, K, s), 10); tr[K, s] = idx[~E.lock[idx]]
    names = sorted({id2n[t] for v in tr.values() for t in np.unique(tk[v]) if t in id2n})
    with Pool(6) as p: N = {n: d for n, d in zip(names, p.map(nse, names, chunksize=20)) if d is not None}
    W = {c: np.full((len(cal), len(np.unique(X.j))), np.nan) for c in 'OHLC'}   # NSE on the BSE calendar, column = X.j
    ids = np.load(r3 + '/panel/wide.npz')['ids'].astype(str); W = {c: np.full((len(cal), len(ids)), np.nan, 'float32') for c in 'OHLC'}
    for j, t in enumerate(ids):
        if id2n.get(t) in N:
            d = N[id2n[t]].reindex(cal)
            for c, col in zip('OHLC', ('Open', 'High', 'Low', 'Close')): W[c][:, j] = d[col].values
    class Nx: pass
    Y = Nx(); Y.O, Y.H, Y.L, Y.C = W['O'], W['H'], W['L'], W['C']; Y.Cf = pd.DataFrame(Y.C).ffill(limit=21).values; Y.j = X.j; Y.E = E
    def dd(q, K):
        last, keep = {}, []
        for n, r in enumerate(q.row.values):
            t, i = E.tk[r], E.i[r]
            if t in last and i - last[t] <= K: continue
            last[t] = i; keep.append(n)
        return q.iloc[keep]
    g = lambda q: f"{len(q) / 3:5.0f} fills, hit {100 * q.hit.mean():.1f}%, P&L {q.pnl.mean():+.2f}%"
    for K, nm in ((5, 'W1'), (21, 'M1')):
        for L in (None, 3, 5, 7):
            A, B, C_ = [], [], []
            for s in (0, 1, 2):
                idx = tr[K, s]; i, j = E.i[idx], X.j[idx]; ok = np.isfinite(Y.C[i, j]) & np.isfinite(Y.O[i + 1, j]) & np.isfinite(Y.Cf[i + K, j]); idx = idx[ok]
                A.append(dd(X.run(idx, K, L), K)); B.append(dd(Px.run(Y, idx, K, L), K))
                x, y = X.run(idx, K, L), Px.run(Y, idx, K, L); C_.append(len(set(x.row) & set(y.row)) / max(1, len(set(x.row))))
            print(f"{nm} 10 orders {'open' if L is None else '-%d%%' % L}: BSE {g(pd.concat(A))}  ||  NSE {g(pd.concat(B))}  | BSE fills that also fill on NSE {100 * np.mean(C_):.0f}%", flush=True)
