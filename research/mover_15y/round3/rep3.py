# Round-3 replay: same trade rules as rep15.py, generalised to 1-week / 1-month windows; prints pre-registered gates.
# usage: rep3.py PANEL_DIR OUTDIR [SUBDIR of PANEL_DIR with other seeds, "." = main] [variants, e.g. M1,W1]
import sys, glob, json, numpy as np, pandas as pd
pdir, out = sys.argv[1:3]; sub = sys.argv[3] if len(sys.argv) > 3 else "."; TOP, COST = 5, 0.30; BARS = {5: 12.63, 21: 27.54}
P = pd.read_pickle(pdir + '/bpanel.pkl')[['date', 'ticker', 'r250', 'up5', 'up21', 'pnl5', 'pnl21', 'mae21', 'mae5']]
n = len(P)
def pred(lab):
    s = np.full(n, np.nan, 'float32')
    for f in glob.glob(f'{pdir}/{sub}/p_{lab}_*.npz'): z = np.load(f); s[z['te']] = z['p']
    return s
for lab in ('H21', 'R21', 'H5', 'R5'): P[lab] = pred(lab)
P = P[(P.date >= '2014-01-01') & (P.date < '2026-11-01')].copy(); g = P.groupby('date')
for lab in ('H21', 'R21', 'H5', 'R5'): P[lab + 'k'] = g[lab].rank(pct=True)
assert P[['H21', 'R21']].notna().all().all(), 'missing predictions'
W = pd.read_pickle(pdir + '/bwide.pkl'); O, H, C, OK = W['O'], W['H'], W['C'], W['OK']
cal = C.index; pos = {d: i for i, d in enumerate(cal)}; col = {t: j for j, t in enumerate(C.columns)}
Ov, Hv, Cv, Cf = O.values, H.values, C.values, C.ffill().values
ew = C.pct_change(fill_method=None).where(OK.shift(1, fill_value=False)).mean(axis=1).clip(-0.2, 0.2)
V = {'R2 (live now)': (21, P.R21, None), 'M1 sum 1m': (21, P.H21k + P.R21k, None), 'M2 gate 1m': (21, P.H21, P.R21k > 0.8),
     'M3 mom 1m': (21, P.r250, None), 'M4 momR 1m': (21, P.r250, P.R21k > 0.8),
     'W1 sum 1w': (5, P.H5k + P.R5k, None), 'W2 gate 1w': (5, P.H5, P.R5k > 0.8)}
def nw_t(x, lag):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; m = len(x); u = x - x.mean(); s = u @ u / m
    for l in range(1, min(lag, m - 1) + 1): s += 2 * (1 - l / (lag + 1)) * (u[l:] @ u[:-l]) / m
    return x.mean() / np.sqrt(s / m)
def replay(K, score, mask):
    R = P[['date', 'ticker']].assign(p=score.values, up=P[f'up{K}'].values, pnl=P[f'pnl{K}'].values, mae=P[f'mae{K}'].values)
    b = R.groupby('date').agg(r_hit=('up', 'mean'), r_pnl=('pnl', 'mean'))
    if mask is not None: R = R[mask.values]
    R = R[R.p.notna()]; R['rk'] = R.groupby('date').p.rank(ascending=False, method='first')
    cand = R[R.rk <= TOP].sort_values(['date', 'rk']).merge(b, left_on='date', right_index=True).sort_values(['date', 'rk'])
    last, rows = {}, []
    for r in cand.itertuples():
        i, j = pos[r.date], col[r.ticker]
        if i + K >= len(cal) or (r.ticker in last and i - last[r.ticker] <= K): continue
        last[r.ticker] = i
        o, h, c, pv = Ov[i + 1, j], Hv[i + 1, j], Cv[i + 1, j], Cv[i, j]
        if o >= h * 0.999 and c >= h * 0.999 and o / pv - 1 >= 0.019: continue           # locked at upper circuit
        rows.append((r.date, i, j, r.ticker, r.up, r.pnl, r.mae, r.r_hit, r.r_pnl))
    T = pd.DataFrame(rows, columns='date i j ticker up pnl mae r_hit r_pnl'.split()); T['ex'] = T.pnl - T.r_pnl
    return T
def summ(t, K):
    d = t.groupby('date')[['pnl', 'ex']].mean().sort_index()
    return dict(alerts=len(t), hit=100 * t.up.mean(), rand=100 * t.r_hit.mean(), x=t.up.mean() / t.r_hit.mean(), pnl=t.pnl.mean(),
                rpnl=t.r_pnl.mean(), ex=t.ex.mean(), t_pnl=nw_t(d.pnl, K), t_ex=nw_t(d.ex, K), win=100 * (t.pnl > 0).mean(), med=t.pnl.median())
def book(T, K, SLOTS):
    BAR = BARS[K]; cash = eq = 1e6; op, curve, skip = [], [], 0; by = {i: x for i, x in T.groupby('i')}
    for d in range(T.i.min() + 1, min(T.i.max() + K + 1, len(cal))):
        still = []
        for j, ent, sh, e0 in op:
            hi, tgt = Hv[d, j], ent * (1 + BAR / 100)
            if np.isfinite(hi) and hi >= tgt: cash += sh * tgt * (1 - COST / 200)
            elif d - e0 >= K - 1: cash += sh * Cf[d, j] * (1 - COST / 200)
            else: still.append((j, ent, sh, e0))
        op = still
        for r in (by[d - 1].itertuples() if d - 1 in by else ()):
            size, o = eq / SLOTS, Ov[d, r.j]
            if cash < size: skip += 1; continue
            if not np.isfinite(o) or o <= 0: continue
            sh = size * (1 - COST / 200) / o; cash -= size
            if np.isfinite(Hv[d, r.j]) and Hv[d, r.j] >= o * (1 + BAR / 100): cash += sh * o * (1 + BAR / 100) * (1 - COST / 200)
            else: op.append((r.j, o, sh, d))
        eq = cash + sum(sh * Cf[d, j] for j, _, sh, _ in op); curve.append((cal[d], eq, len(op)))
    E = pd.DataFrame(curve, columns=['date', 'eq', 'pos']).set_index('date'); y = (E.index[-1] - E.index[0]).days / 365.25
    bk = (1 + ew.loc[E.index].iloc[1:]).cumprod(); f = lambda s: (100 * (s.iloc[-1] ** (1 / y) - 1), 100 * (s / s.cummax() - 1).min())
    m, b = f(E['eq'] / 1e6), f(bk)
    return dict(final_L=E['eq'].iloc[-1] / 1e5, cagr=m[0], dd=m[1], basket_cagr=b[0], basket_dd=b[1], pos=E.pos.mean(), skip=skip), E
if len(sys.argv) > 4: V = {k: v for k, v in V.items() if k.split()[0] in sys.argv[4].split(',')}
res = {}
for nm, (K, sc, mk) in V.items():
    T = replay(K, sc, mk); T['yr'] = T.date.dt.year; T.to_pickle(f"{out}/alerts_{nm.split()[0]}.pkl")
    Y = pd.DataFrame({y: summ(x, K) for y, x in T.groupby('yr')}).T
    a, d_, c_ = summ(T, K), summ(T[T.yr <= 2020], K), summ(T[T.yr >= 2021], K); b30, E = book(T, K, 30); b10, _ = book(T, K, 10); E.to_pickle(f"{out}/book_{nm.split()[0]}.pkl")
    gate = {'>=2x': a['x'] >= 2, 'P&L>0 @0.60%': a['pnl'] - 0.3 > 0, '>=2x in 2/3 yrs': (Y.x >= 2).mean() >= 2 / 3, 'no yr<1x': (Y.x >= 1).all(),
            't_ex>=3': a['t_ex'] >= 3, 't_pnl>=3': a['t_pnl'] >= 3, 'book>basket': b30['cagr'] > b30['basket_cagr']}
    res[nm] = dict(all=a, design=d_, confirm=c_, book30=b30, book10=b10, gate={k: bool(v) for k, v in gate.items()}, yrs_ge2=float((Y.x >= 2).mean()), min_x=float(Y.x.min()))
    f = lambda s: f"n {s['alerts']:5d} hit {s['hit']:5.1f}% vs {s['rand']:4.1f}% = {s['x']:.2f}x | P&L {s['pnl']:+.2f} (rand {s['rpnl']:+.2f}) ex {s['ex']:+.2f} t_ex {s['t_ex']:.2f} t_pnl {s['t_pnl']:.2f} win {s['win']:.0f}% med {s['med']:+.2f}"
    print(f'\n=== {nm}'); print('  all    ', f(a)); print('  2014-20', f(d_)); print('  2021-26', f(c_))
    print(f"  book 30 slots Rs {b30['final_L']:.1f}L CAGR {b30['cagr']:+.1f}% DD {b30['dd']:.1f}% (basket {b30['basket_cagr']:+.1f}% DD {b30['basket_dd']:.1f}%) avg pos {b30['pos']:.0f} | 10 slots CAGR {b10['cagr']:+.1f}% DD {b10['dd']:.1f}%")
    print('  gate', {k: 'ok' if v else 'NO' for k, v in gate.items()}); print('  x by year', Y.x.round(1).to_dict()); print('  ex by year', Y.ex.round(1).to_dict(), 'P&L', Y.pnl.round(1).to_dict())
json.dump(res, open(out + '/round3.json', 'w'), indent=1, default=float)
