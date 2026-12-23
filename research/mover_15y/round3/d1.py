# 1-day list (D1 in PREREG.md): pct-rank(H1) + pct-rank(R1), top 5/day, buy at the open, sell at +5.71% or that day's close, not repeated the next day.
# Book: each day's equity split over 5 slots. usage: d1.py PANEL_DIR OUTDIR
import sys, glob, numpy as np, pandas as pd
pdir, out = sys.argv[1:3]; Z = np.load(pdir + '/wide.npz'); cal = pd.DatetimeIndex(Z['cal']); ids = Z['ids'].astype(str); O, H, C, OK = (Z[k] for k in ('O', 'H', 'C', 'OK'))
P = pd.read_pickle(pdir + '/bpanel.pkl')[['date', 'ticker', 'up1', 'pnl1']]
for l in ('H1', 'R1'):
    s = np.full(len(P), np.nan, 'float32')
    for f in glob.glob(f'{pdir}/p_{l}_*.npz'): z = np.load(f); s[z['te']] = z['p']
    P[l] = s
P = P[(P.date >= '2014-01-01') & (P.date < '2026-11-01')].copy(); g = P.groupby('date'); assert P[['H1', 'R1']].notna().all().all()
P['s'] = g.H1.rank(pct=True) + g.R1.rank(pct=True); b = g.agg(rh=('up1', 'mean'), rp=('pnl1', 'mean')); pos = {d: i for i, d in enumerate(cal)}; col = {t: j for j, t in enumerate(ids)}
def nw(x, lag):
    x = np.asarray(x, float); u = x - x.mean(); m = len(x); s = u @ u / m
    for l in range(1, lag + 1): s += 2 * (1 - l / (lag + 1)) * (u[l:] @ u[:-l]) / m
    return x.mean() / np.sqrt(s / m)
def trades(key):
    top = P.sort_values(['date', key], ascending=[True, False], kind='stable').groupby('date').head(5); last, rows = {}, []
    for r in top.itertuples():
        i, j = pos[r.date], col[str(r.ticker)]
        if j in last and i - last[j] <= 1: continue
        last[j] = i; o, h, c, pv = O[i + 1, j], H[i + 1, j], C[i + 1, j], C[i, j]
        if o >= h * .999 and c >= h * .999 and o / pv - 1 >= .019: continue
        rows.append((r.date, r.up1, r.pnl1))
    T = pd.DataFrame(rows, columns=['date', 'up', 'pnl']).join(b, on='date'); T['ex'] = T.pnl - T.rp; T['yr'] = T.date.dt.year; return T
def line(t):
    d = t.groupby('date')[['pnl', 'ex']].mean()
    return f"n {len(t):5d} hit {100 * t.up.mean():5.1f}% vs {100 * t.rh.mean():4.1f}% = {t.up.mean() / t.rh.mean():.2f}x | P&L {t.pnl.mean():+.2f} (rand {t.rp.mean():+.2f}) ex {t.ex.mean():+.2f} t_ex {nw(d.ex, 1):.2f} t_pnl {nw(d.pnl, 1):.2f} win {100 * (t.pnl > 0).mean():.0f}%"
ew = pd.DataFrame(C).pct_change(fill_method=None).where(pd.DataFrame(OK).shift(1, fill_value=False)).mean(axis=1).clip(-.2, .2).values
for nm, key in (('D1 sum', 's'), ('  H1 alone (info)', 'H1'), ('  R1 alone (info)', 'R1')):
    T = trades(key); print(f'== {nm}\n  all     {line(T)}')
    if key != 's': continue
    T.to_pickle(out + '/alerts_D1.pkl'); print('  2014-20', line(T[T.yr <= 2020])); print('  2021-26', line(T[T.yr >= 2021]))
    Y = T.groupby('yr').agg(up=('up', 'mean'), rh=('rh', 'mean'), pnl=('pnl', 'mean'), ex=('ex', 'mean')); x = Y.up / Y.rh; days = P.date.unique(); yrs = (days[-1] - days[0]) / np.timedelta64(1, 'D') / 365.25
    for c in (.30, .10, .60):
        e = (1 + (T.pnl + .30 - c).groupby(T.date).sum().reindex(days).fillna(0) / 500).cumprod(); print(f'  book cost {c:.2f}%: Rs {10 * e.iloc[-1]:.1f}L CAGR {100 * (e.iloc[-1] ** (1 / yrs) - 1):+.1f}% DD {100 * (e / e.cummax() - 1).min():.0f}%')
    k = [pos[d] + 1 for d in days]; bk = np.prod(1 + ew[k]); print(f'  basket CAGR {100 * (bk ** (1 / yrs) - 1):+.1f}% | trades per year {len(T) / yrs:.0f}')
    d = T.groupby('date').ex.mean(); print('  gate', {'>=2x': bool(T.up.mean() / T.rh.mean() >= 2), 'P&L>0 @0.60%': bool(T.pnl.mean() - .3 > 0), '>=2x in 2/3 yrs': bool((x >= 2).mean() >= 2 / 3), 'no yr<1x': bool((x >= 1).all()), 't_ex>=3': bool(nw(d, 1) >= 3), 't_pnl>=3': bool(nw(T.groupby('date').pnl.mean(), 1) >= 3)})
    print('  x by year', x.round(1).to_dict()); print('  P&L by year', Y.pnl.round(2).to_dict())
