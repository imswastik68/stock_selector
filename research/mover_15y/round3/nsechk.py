# Same trades, independent prices: signals from BSE data, fills and exits from Yahoo NSE prices (cache/backtest_ohlcv).
# usage: nsechk.py PANEL_DIR OUTDIR REPO
import sys, os, glob, numpy as np, pandas as pd
from multiprocessing import Pool
pdir, out, repo = sys.argv[1:4]; BARS = {5: 12.63, 21: 27.54}
live = sorted(glob.glob(repo + '/cache/bse_bhav/2026*.csv'))[::20] + sorted(glob.glob(repo + '/cache/bse_bhav/2025*.csv'))[::20]
m = pd.concat(pd.read_csv(f, usecols=['FinInstrmId', 'ISIN', 'TckrSymb'], dtype=str) for f in live).drop_duplicates('FinInstrmId', keep='last')
e = pd.read_csv(repo + '/cache/nse_equity_l.csv'); e.columns = [c.strip() for c in e.columns]
i2n = dict(zip(e['ISIN NUMBER'].str.strip(), e['SYMBOL'].str.strip())); id2n = {k: i2n[v] for k, v in zip(m.FinInstrmId.str.strip(), m.ISIN.str.strip()) if v in i2n}
Z = np.load(pdir + '/wide.npz'); cal = pd.DatetimeIndex(Z['cal'])
A = []
for nm in ('R2', 'M1', 'M2', 'W1', 'W2'): t = pd.read_pickle(f'{out}/alerts_{nm}.pkl'); t['nm'] = nm; A.append(t)
A = pd.concat(A, ignore_index=True); A['ticker'] = A.ticker.astype(str); A['ns'] = A.ticker.map(id2n); A['ed'] = cal[A.i.values + 1]
def one(a):
    ns, t = a; f = f'{repo}/cache/backtest_ohlcv/{ns}_NS.csv'
    if not os.path.exists(f): return None
    d = pd.read_csv(f, parse_dates=['Date']); d = d[(d.Volume > 0) & (d.Open > 0)].drop_duplicates('Date').set_index('Date').sort_index(); ix = d.index; o, h, c = d.Open.values, d.High.values, d.Close.values; r = []
    for q in t.itertuples():
        K = 5 if q.nm[0] == 'W' else 21; p = ix.searchsorted(q.ed)
        if p >= len(ix) or ix[p] != q.ed or p + K > len(ix): r.append((q.Index, np.nan, np.nan, np.nan)); continue
        b = BARS[K]; hit = (h[p:p + K].max() / o[p] - 1) * 100 >= b; r.append((q.Index, (b if hit else (c[p + K - 1] / o[p] - 1) * 100) - 0.30, hit, o[p]))
    return r
if __name__ == '__main__':
    with Pool(4) as pool: R = [x for y in pool.map(one, list(A[A.ns.notna()].groupby('ns')), chunksize=25) if y for x in y]
    R = pd.DataFrame(R, columns=['ix', 'npnl', 'nhit', 'no']).set_index('ix'); A = A.join(R); A['yr'] = A.date.dt.year
    print('share of trades with NSE prices by period:'); 
    for nm, t in A.groupby('nm'):
        g = t[t.npnl.notna()]; d = (g.npnl - g.pnl)
        print(f"{nm}: matched {len(g)}/{len(t)} | same trades: BSE P&L {g.pnl.mean():+.2f} hit {100*g.up.mean():.1f}%  ->  NSE P&L {g.npnl.mean():+.2f} hit {100*g.nhit.astype(float).mean():.1f}% | median diff {d.median():+.2f}, |diff|>3pt {100*(d.abs()>3).mean():.0f}%")
        for a, b in ((2014, 2020), (2021, 2026)):
            s = g[(g.yr >= a) & (g.yr <= b)]; u = t[(t.yr >= a) & (t.yr <= b)]
            print(f"     {a}-{b}: matched {len(s)}/{len(u)}  BSE {s.pnl.mean():+.2f} / NSE {s.npnl.mean():+.2f}  (all trades BSE {u.pnl.mean():+.2f}; unmatched {u[u.npnl.isna()].pnl.mean():+.2f})")
