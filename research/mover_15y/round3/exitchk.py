# Could the paper exit really be sold? Trades whose time-exit day had no trade in the stock: re-price at the next day it traded. Also what a limit order needs: exits at the bar.
# usage: exitchk.py PANEL_DIR OUTDIR
import sys, numpy as np, pandas as pd
Z = np.load(sys.argv[1] + '/wide.npz'); O, H, C, TO, L = Z['O'], Z['H'], Z['C'], Z['TO'], Z['L']; n = C.shape[0]
for v in ('R2', 'M1', 'M2', 'W1'):
    T = pd.read_pickle(f'{sys.argv[2]}/alerts_{v}.pkl'); K = 5 if v[0] == 'W' else 21; new = T.pnl.values.astype(float).copy(); bad = never = lock = 0
    for q, r in enumerate(T.itertuples()):
        if r.up: continue
        x = r.i + K
        e = O[r.i + 1, r.j]
        if not np.isfinite(C[x, r.j]):
            bad += 1; f = np.flatnonzero(np.isfinite(O[x:, r.j]))
            if len(f): new[q] = (O[x + f[0], r.j] / e - 1) * 100 - .3
            else: never += 1; new[q] = -100.0
        else:
            pc = C[x - 1, r.j]                                                     # closed locked at lower circuit: no buyers, sell at the next open
            if np.isfinite(pc) and C[x, r.j] <= L[x, r.j] * 1.0001 and C[x, r.j] / pc - 1 <= -0.0475 and x + 1 < n and np.isfinite(O[x + 1, r.j]):
                lock += 1; new[q] = (O[x + 1, r.j] / e - 1) * 100 - .3
    liq = np.array([np.nanmean(TO[max(0, a - 19):a + 1, b]) for a, b in zip(T.i, T.j)]) / 1e7
    print(f'{v}: {len(T)} trades | no trade on exit day {bad} (never traded again {never}) | closed at the day low, down 4.75%+ on exit day {lock} | P&L {T.pnl.mean():+.3f} -> {new.mean():+.3f} | 20-day turnover of picks, Rs cr: 10th pct {np.nanpercentile(liq, 10):.1f}, median {np.nanmedian(liq):.1f}')
