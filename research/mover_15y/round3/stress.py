# Try to break the round-3 results: fills, costs, delay, circuits, liquidity, concentration. Uses the alerts already saved.
# usage: stress.py PANEL_DIR OUTDIR
import sys, numpy as np, pandas as pd
pdir, out = sys.argv[1:3]; BARS = {5: 12.63, 21: 27.54}
Z = np.load(pdir + '/wide.npz'); cal = pd.DatetimeIndex(Z['cal']); ids = Z['ids'].astype(str)
O, H, L, C, V, TO, CR, LIQ, OK = (Z[k] for k in ('O', 'H', 'L', 'C', 'V', 'TO', 'CR', 'LIQ', 'OK'))
Cf = pd.DataFrame(C).ffill().values; VW = np.where(V > 0, TO / np.where(V > 0, V, 1), np.nan)         # adjusted day VWAP
sym = pd.read_pickle(pdir + '/bsym.pkl'); n = len(cal)
def nw_t(x, lag):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; m = len(x); u = x - x.mean(); s = u @ u / m
    for l in range(1, min(lag, m - 1) + 1): s += 2 * (1 - l / (lag + 1)) * (u[l:] @ u[:-l]) / m
    return x.mean() / np.sqrt(s / m)
def pnl_matrix(K, how, delay=0):
    """gross % for buying every stock after signal day i. how: open | vwap | close (of the entry day). window = K bars from entry day."""
    e = 1 + delay; sh = lambda X, j: np.vstack([X[j:], np.full((j, X.shape[1]), np.nan, X.dtype)])
    E = sh({'open': O, 'vwap': VW, 'close': C}[how], e); hi = np.full(E.shape, np.nan, 'float32')
    for j in range(e if how == 'open' else e + 1, e + K): hi = np.fmax(hi, sh(H, j))                    # entry-day high only counts for an open fill
    end = sh(Cf, e + K - 1); b = BARS[K]
    with np.errstate(all='ignore'): h = (hi / E - 1) * 100 >= b; return np.where(h, b, (end / E - 1) * 100), h
def line(nm, i, j, K, G, Hh, cost=0.30, keep=None):
    g, h = G[i, j], Hh[i, j]; m = OK.copy(); m[:, :] = OK; R = np.where(OK & np.isfinite(G), G, np.nan)
    rb = np.nanmean(R, axis=1); rh = np.nanmean(np.where(OK & np.isfinite(G), Hh, np.nan), axis=1)
    k = np.isfinite(g) if keep is None else np.isfinite(g) & keep
    d = pd.DataFrame({'i': i[k], 'p': g[k] - cost, 'x': g[k] - rb[i[k]]}).groupby('i').mean()
    print(f"  {nm:34s} n {k.sum():5d} hit {100*h[k].mean():5.1f}% ({h[k].mean()/rh[i[k]].mean():.2f}x) P&L {g[k].mean()-cost:+.2f} rand {rb[i[k]].mean()-cost:+.2f} ex {(g[k]-rb[i[k]]).mean():+.2f} t_ex {nw_t(d.x, K):.1f} t_pnl {nw_t(d.p, K):.1f}")
for nm in ('R2', 'M1', 'M2', 'W1', 'W2'):
    T = pd.read_pickle(f'{out}/alerts_{nm}.pkl'); K = 5 if nm[0] == 'W' else 21; i, j = T.i.values, T.j.values
    print(f'\n=== {nm} ({K} bars)'); M = {}
    for how in ('open', 'vwap', 'close'): M[how] = pnl_matrix(K, how)
    line('as tested (buy at open, 0.30%)', i, j, K, *M['open'])
    for c in (0.60, 0.90, 1.20): line(f'  cost {c:.2f}%', i, j, K, *M['open'], cost=c)
    line('buy at day average price (VWAP)', i, j, K, *M['vwap']); line("buy at entry-day close", i, j, K, *M['close'])
    line('one day late (open, t+2)', i, j, K, *pnl_matrix(K, 'open', 1))
    pc, o, h1, c1 = Cf[i, j], O[i + 1, j], H[i + 1, j], C[i + 1, j]; gap = (o / pc - 1) * 100
    line('skip if opens >4.5% up', i, j, K, *M['open'], keep=gap <= 4.5); line('skip if signal day closed at high, >=4.5% up', i, j, K, *M['open'],
         keep=~((C[i, j] >= H[i, j] * .999) & (C[i, j] / Cf[i - 1, j] - 1 >= .045)))
    lq = LIQ[i, j] / 1e7
    for a, b in ((1, 3), (3, 10), (10, 1e9)): line(f'BSE turnover {a}-{b if b < 1e8 else "inf"} cr/day', i, j, K, *M['open'], keep=(lq >= a) & (lq < b))
    g = M['open'][0][i, j] - .3; s = pd.Series(g).groupby(T.ticker.astype(str).values).sum().sort_values(ascending=False)
    print(f"  names {s.size}, top 10 names = {100*s.head(10).sum()/g.sum():.0f}% of total P&L; without best 1% of trades: {np.sort(g)[:int(.99*len(g))].mean():+.2f}%; worst trade {g.min():.0f}%; loses >15%: {100*(g<-15).mean():.1f}%; median gap at entry {np.median(gap):+.2f}% (mean {gap.mean():+.2f}%)")
