# Could a real crash be hidden as a "split"? For every trade, find bars inside the holding window where the panel GUESSED a corporate action
# from the open gap alone (no official BSE adjusted previous close), and re-score the trade as if that gap were a real move.
# usage: gapchk.py PANEL_DIR OUTDIR
import sys, gc, numpy as np, pandas as pd, warnings
warnings.simplefilter('ignore'); pdir, out = sys.argv[1:3]; BARS = {5: 12.63, 21: 27.54}; COST = .30
Z = np.load(pdir + '/wide.npz'); cal = pd.DatetimeIndex(Z['cal']); ids = Z['ids'].astype(str); O, H, C = Z['O'], Z['H'], Z['C']; Cf = pd.DataFrame(C).ffill().values
TR = {v: pd.read_pickle(f'{out}/alerts_{v}.pkl') for v in ('R2', 'M1', 'M2', 'W1', 'W2')}
need = set().union(*[set(t.ticker.astype(str)) for t in TR.values()])
D = pd.read_pickle(pdir + '/ohlc.pkl'); D = D[D.id.isin(need)]; gc.collect()
D = D[(D.close > 0) & (D.open > 0) & (D.high > 0) & (D.low > 0)].sort_values(['id', 'date']).reset_index(drop=True)
g = D.groupby('id', sort=False); pc, nc = g.close.shift(), g.close.shift(-1); sp = (np.log(D.close / pc).abs() > .3) & (np.log(nc / pc).abs() < .1)
D = D[~sp].reset_index(drop=True); g = D.groupby('id', sort=False); pc = g.close.shift()
f0 = np.where((D.prev > 0) & ((D.prev / pc - 1).abs() >= .005), D.prev / pc, 1.0); gap = D.open / (f0 * pc); isA = D.grp.astype(str) == 'A'
D['gap'] = gap; D['f0'] = f0; D['ca'] = np.where(isA, (gap < .70) | (gap > 1.43), (gap < .79) | (gap > 1.27)) & pc.notna()
F = D[D.ca]; pos = {d: i for i, d in enumerate(cal)}; col = {t: j for j, t in enumerate(ids)}
flag = {}
for r in F.itertuples():
    if r.date in pos and r.id in col: flag.setdefault(col[r.id], []).append((pos[r.date], float(r.gap), str(r.grp)))
nice = sorted({a / b for a in range(1, 21) for b in range(1, 21) if a / b < 1 and (a == 1 or b - a <= 5 or a in (1, 2, 3, 4))}); snap = lambda x: min(abs(x / q - 1) for q in nice)
print('guessed splits in the traded names:', len(F))
for v, T in TR.items():
    K = 5 if v[0] == 'W' else 21; B = BARS[K]; new = T.pnl.values.copy(); rows = []
    for n, r in enumerate(T.itertuples()):
        fl = [(b, q, gr) for b, q, gr in flag.get(r.j, ()) if r.i + 1 < b <= r.i + K]
        if not fl: continue
        e = O[r.i + 1, r.j]; pn = None; mult = 1.0; fd = dict((b, q) for b, q, _ in fl)
        for b in range(r.i + 1, r.i + K + 1):
            mult *= fd.get(b, 1.0)
            if np.isfinite(H[b, r.j]) and H[b, r.j] * mult >= e * (1 + B / 100): pn = B - COST; break
        if pn is None: pn = (Cf[r.i + K, r.j] * mult / e - 1) * 100 - COST
        new[n] = pn; rows.append((r.date.date(), r.ticker, round(fl[0][1], 3), fl[0][2], str(cal[fl[0][0]].date()), round(r.pnl, 1), round(pn, 1), round(snap(fl[0][1]), 3)))
    R = pd.DataFrame(rows, columns='signal id gap grp gapday pnl pnl_if_real off_ratio'.split()); x = R[(R.gap < 1)]
    print(f'\n{v}: {len(T)} trades, {len(R)} with a guessed split while held ({len(x)} down). P&L as scored {T.pnl.mean():+.3f} -> if EVERY guess were a real move {new.mean():+.3f}; hit rate {100 * T.up.mean():.1f}%')
    y = x[x.off_ratio > .06]; print(f'   down gaps not near a round split ratio (>6% off): {len(y)}'); print(y.sort_values('off_ratio', ascending=False).head(14).to_string(index=False) if len(y) else '')
    R.to_pickle(f'{out}/gaps_{v}.pkl')
