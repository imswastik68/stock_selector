# Fresh check: signals 2026-11-02..2026-12-21, never used before. Same trade rules as rep3.py; open trades marked at the last close.
# usage: fresh.py PANEL_DIR OUTDIR
import sys, numpy as np, pandas as pd
pdir, out = sys.argv[1:3]; COST, TOP = 0.30, 5; BARS = {5: 12.63, 21: 27.54}
Z = np.load(pdir + '/wide.npz'); cal = pd.DatetimeIndex(Z['cal']); ids = Z['ids'].astype(str); O, H, C = Z['O'], Z['H'], Z['C']; Cf = pd.DataFrame(C).ffill().values
T0 = pd.read_pickle(pdir + '/tail.pkl')[['date', 'ticker', 'r250']]; T0['ticker'] = T0.ticker.astype(str)
for l in ('H21', 'R21', 'H5', 'R5'): T0[l] = np.load(f'{pdir}/tail_{l}.npy'); T0[l + 'k'] = T0.groupby('date')[l].rank(pct=True)
pos = {d: i for i, d in enumerate(cal)}; col = {t: j for j, t in enumerate(ids)}; last_i = len(cal) - 1
T0['i'] = T0.date.map(pos); T0['j'] = T0.ticker.map(col); T0 = T0[T0.i < last_i].copy(); i, j = T0.i.values, T0.j.values; ent = O[i + 1, j]
T0 = T0[np.isfinite(ent) & (ent > 0)].copy(); i, j = T0.i.values, T0.j.values; ent = O[i + 1, j]
for K, B in BARS.items():
    hit = np.zeros(len(T0), bool); mx = np.full(len(T0), -np.inf)
    for k in range(1, K + 1):
        ok = i + k <= last_i; h = np.where(ok, H[np.minimum(i + k, last_i), j], np.nan); mx = np.fmax(mx, h)
    hit = mx >= ent * (1 + B / 100); ex = Cf[np.minimum(i + K, last_i), j]
    T0[f'up{K}'] = hit; T0[f'pnl{K}'] = np.where(hit, B, (ex / ent - 1) * 100) - COST; T0[f'done{K}'] = (i + K <= last_i); T0[f'mx{K}'] = (mx / ent - 1) * 100
# sanity: finished rows must equal the panel's own labels
Q = pd.read_pickle(pdir + '/bpanel.pkl')[['date', 'ticker', 'up5', 'up21', 'pnl5', 'pnl21']]; Q = Q[Q.date >= '2026-10-01'].copy(); Q['ticker'] = Q.ticker.astype(str)
m = T0.merge(Q, on=['date', 'ticker'], suffixes=('', '_p')); print('panel overlap', len(m), '| label mismatches up21', int((m.up21 != m.up21_p).sum()), 'up5', int((m.up5 != m.up5_p).sum()), '| max pnl21 diff', round(float((m.pnl21 - m.pnl21_p).abs().max()), 4), 'pnl5', round(float((m.pnl5 - m.pnl5_p).abs().max()), 4), '| last bar', cal[-1].date())
P = T0; V = {'R2 (live)': (21, P.R21, None), 'M1': (21, P.H21k + P.R21k, None), 'M2': (21, P.H21, P.R21k > 0.8), 'W1': (5, P.H5k + P.R5k, None), 'W2': (5, P.H5, P.R5k > 0.8)}
sym = pd.read_pickle(pdir + '/bsym.pkl')
def go(K, s, mk):
    R = P.assign(p=s.values); b = R.groupby('date').agg(rh=(f'up{K}', 'mean'), rp=(f'pnl{K}', 'mean'))
    if mk is not None: R = R[mk.values]
    R['rk'] = R.groupby('date').p.rank(ascending=False, method='first'); c = R[R.rk <= TOP].sort_values(['date', 'rk']).join(b, on='date'); last, keep = {}, []
    for r in c.itertuples():
        if r.ticker in last and r.i - last[r.ticker] <= K: continue
        last[r.ticker] = r.i; o, h, cl, pv = O[r.i + 1, r.j], H[r.i + 1, r.j], C[r.i + 1, r.j], C[r.i, r.j]
        if o >= h * 0.999 and cl >= h * 0.999 and o / pv - 1 >= 0.019: continue
        keep.append(r.Index)
    return c.loc[keep]
ln = lambda t, K: f"n {len(t):3d} | hit {100 * t[f'up{K}'].mean():5.1f}% vs random {100 * t.rh.mean():4.1f}% = {t[f'up{K}'].mean() / t.rh.mean():.2f}x | P&L {t[f'pnl{K}'].mean():+.2f}% vs random {t.rp.mean():+.2f}% = {t[f'pnl{K}'].mean() - t.rp.mean():+.2f} | win {100 * (t[f'pnl{K}'] > 0).mean():.0f}% | median {t[f'pnl{K}'].median():+.2f}"
for nm, (K, s, mk) in V.items():
    t = go(K, s, mk); t = t[(t.date >= '2026-11-02') & (t.date <= '2026-12-21')]; f = t[t[f'done{K}']]; o = t[~t[f'done{K}']]; t.to_pickle(f'{out}/fresh_{nm.split()[0]}.pkl')
    print(f'\n== {nm} ({K} bars)'); print('  finished', ln(f, K), '|', f.date.min().date(), '..', f.date.max().date())
    if len(o): print('  open    ', ln(o, K)); print('  all     ', ln(t, K))
    g = t.assign(m=t.date.dt.strftime('%Y-%m')).groupby('m'); print('  by signal month', {k: f"{len(x)} tips, {int(x[f'up{K}'].sum())} hit, P&L {x[f'pnl{K}'].mean():+.1f} vs {x.rp.mean():+.1f}" for k, x in g})
    d = (t.groupby('date')[f'pnl{K}'].mean() - t.groupby('date').rp.mean()); print('  days ahead of random', int((d > 0).sum()), 'of', len(d))
