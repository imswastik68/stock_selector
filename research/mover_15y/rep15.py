# Replay the live rules (research/mover_model/bt_live.py) on 15y walk-forward predictions.
#  signal at close t -> buy next open; top-TOP by model prob per day (universe = BSE A/B/X, >= Rs 20,
#  prior-20d BSE turnover >= 1 cr, which matches the old NSE >= 5 cr filter); first signal only
#  (no re-alert inside an open 21-bar window); skip entries locked at upper circuit;
#  exit limit at +27.54% else close of bar 21; 0.30% cost (0.60% sensitivity).
# usage: python rep15.py PANEL_DIR PRED.pkl [top=5] [thr=x] [mult=x] [book]
#   thr=x : only alert when model prob >= x;  mult=x : only when prob >= x * that day's base rate (regime throttle)
import sys, numpy as np, pandas as pd
pdir, pred = sys.argv[1:3]; A_ = dict(a.split('=') for a in sys.argv[3:] if '=' in a)
TOP = int(A_.get('top', 5)); THR = float(A_.get('thr', 0)); MULT = float(A_.get('mult', 0)); HOLD, BAR, COST = 21, 27.54, 0.30
BOOK = 'book' in sys.argv[3:]
P = pd.read_pickle(pdir + '/bpanel.pkl')[['date', 'ticker', 'up1', 'up5', 'up21', 'end21', 'pnl21', 'mae21']]
R = pd.read_pickle(pred).merge(P, on=['date', 'ticker'])
base = R.groupby('date').agg(r_hit=('up21', 'mean'), r_pnl=('pnl21', 'mean'), r_p=('p', 'mean'))
R = R.merge(base, left_on='date', right_index=True)
R['rk'] = R.groupby('date').p.rank(ascending=False, method='first')
cand = R[(R.rk <= TOP) & (R.p >= THR) & (R.p >= MULT * R.r_p)].sort_values(['date', 'rk'])
Wd = pd.read_pickle(pdir + '/bwide.pkl'); O, H, C = Wd['O'], Wd['H'], Wd['C']
cal = C.index; pos = {d: i for i, d in enumerate(cal)}; col = {t: j for j, t in enumerate(C.columns)}
Ov, Hv, Cv = O.values, H.values, C.values
last, rows = {}, []
for r in cand.itertuples():
    i = pos[r.date]; j = col[r.ticker]
    if i + HOLD >= len(cal): continue
    if r.ticker in last and i - last[r.ticker] <= HOLD: continue
    last[r.ticker] = i
    o, h, c, prev = Ov[i + 1, j], Hv[i + 1, j], Cv[i + 1, j], Cv[i, j]
    locked = bool(o >= h * 0.999 and c >= h * 0.999 and o / prev - 1 >= 0.019)
    rows.append(dict(date=r.date, i=i, j=j, ticker=r.ticker, p=r.p, up1=r.up1, up5=r.up5, up21=r.up21, pnl=r.pnl21,
                     end=r.end21, mae=r.mae21, locked=locked, r_hit=r.r_hit, r_pnl=r.r_pnl))
A = pd.DataFrame(rows); T = A[~A.locked].copy(); T['ex'] = T.pnl - T.r_pnl

def nw_t(x, lag):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x); u = x - x.mean(); g = u @ u / n
    for l in range(1, min(lag, n - 1) + 1): g += 2 * (1 - l / (lag + 1)) * (u[l:] @ u[:-l]) / n
    return x.mean() / np.sqrt(g / n)

def summ(g):
    d = g.groupby('date')[['pnl', 'ex']].mean().sort_index()
    return pd.Series({'alerts': len(g), 'days': g.date.nunique(), 'hit%': 100 * g.up21.mean(), 'rand%': 100 * g.r_hit.mean(),
                      'x_rand': g.up21.mean() / g.r_hit.mean(), 'pnl': g.pnl.mean(), 'pnl@.6': g.pnl.mean() - 0.30,
                      'rand_pnl': g.r_pnl.mean(), 'excess': g.ex.mean(), 't_pnl': nw_t(d.pnl.values, HOLD),
                      't_excess': nw_t(d.ex.values, HOLD), 'win%': 100 * (g.pnl > 0).mean(), 'mae_med': g.mae.median(),
                      'hit1w%': 100 * g.up5.mean()})
T['yr'] = T.date.dt.year
tab = pd.concat({**{y: summ(g) for y, g in T.groupby('yr')}, 'ALL': summ(T)}, axis=1).T
pd.set_option('display.width', 220)
print(f'{pred.split("/")[-1]} top={TOP} thr={THR} mult={MULT}: candidates {len(cand)}, first-signal {len(A)}, '
      f'UC-locked {A.locked.sum()} ({A.locked.mean():.0%}) -> alerts {len(T)} on {T.date.nunique()} of {R.date.nunique()} days')
print(tab.round(2).to_string())
yrs = tab.drop('ALL'); v = tab.loc['ALL']
gate = {'pooled >=2x random': v.x_rand >= 2, '>=2x in >=2/3 of years': (yrs.x_rand >= 2).mean() >= 2 / 3,
        'no year <1x': (yrs.x_rand >= 1).all(), 'P&L>0 at 0.60% cost': v['pnl@.6'] > 0, 't(P&L)>=2': v.t_pnl >= 2,
        'beats same-day random (t>=2)': v.t_excess >= 2, 'stretch: hit>=30%': v['hit%'] >= 30}
print('GATE:', 'PASS' if all(list(gate.values())[:-1]) else 'FAIL', {k: bool(x) for k, x in gate.items()})
T.to_pickle(pred.replace('.pkl', f'_alerts_top{TOP}_thr{THR}_mult{MULT}.pkl'))
if BOOK:
    Cf = C.ffill().values; SLOTS = 30
    cash, eq, open_, curve, skipped = 1e6, 1e6, [], [], 0
    by = T.groupby('i')
    for d in range(T.i.min() + 1, min(T.i.max() + HOLD + 1, len(cal))):
        still = []
        for tk, j, ent, sh, e0 in open_:
            hi = Hv[d, j]; tgt = ent * (1 + BAR / 100)
            if np.isfinite(hi) and hi >= tgt: cash += sh * tgt * (1 - COST / 200); continue
            if d - e0 >= HOLD - 1: cash += sh * Cf[d, j] * (1 - COST / 200); continue
            still.append((tk, j, ent, sh, e0))
        open_ = still
        if d - 1 in by.groups:
            for r in by.get_group(d - 1).itertuples():
                size = eq / SLOTS
                if cash < size: skipped += 1; continue
                o = Ov[d, r.j]
                if not np.isfinite(o) or o <= 0: continue
                sh = size * (1 - COST / 200) / o; cash -= size
                if np.isfinite(Hv[d, r.j]) and Hv[d, r.j] >= o * (1 + BAR / 100): cash += sh * o * (1 + BAR / 100) * (1 - COST / 200)
                else: open_.append((r.ticker, r.j, o, sh, d))
        eq = cash + sum(sh * Cf[d, j] for _, j, _, sh, _ in open_)
        curve.append((cal[d], eq, len(open_)))
    K = pd.DataFrame(curve, columns=['date', 'equity', 'pos']).set_index('date')
    OK = Wd['OK']; ret = C.pct_change(fill_method=None)
    ew = ret.where(OK.shift(1, fill_value=False)).mean(axis=1).loc[K.index].iloc[1:]
    U = pd.concat([pd.Series([1e6], index=[K.index[0]]), (1 + ew.clip(-0.2, 0.2)).cumprod() * 1e6])
    N = pd.read_csv(pdir + '/../nifty/nsei.csv', skiprows=[1, 2], index_col=0); N.index = pd.to_datetime(N.index)
    n = pd.to_numeric(N.Close, errors='coerce').reindex(K.index).ffill(); n = n / n.iloc[0] * 1e6
    y = (K.index[-1] - K.index[0]).days / 365.25
    def line(nm, s): print(f'  {nm:<16} Rs {s.iloc[-1] / 1e5:7.1f}L  CAGR {(s.iloc[-1] / 1e6) ** (1 / y) - 1:+.1%}  max DD {(s / s.cummax() - 1).min():.1%}')
    print(f'\nRs 10L book {K.index[0]:%Y-%m-%d}..{K.index[-1]:%Y-%m-%d} ({y:.1f}y), {SLOTS} slots, skipped for cash {skipped}, avg positions {K.pos.mean():.0f}')
    line('model', K.equity); line('EW basket (univ)', U); line('NIFTY', n)
    yr = lambda s: (s.resample('YE').last() / pd.concat([pd.Series([1e6]), s.resample('YE').last()]).shift().iloc[1:].values - 1) * 100
    print(pd.DataFrame({'model %': yr(K.equity), 'EW basket %': yr(U.iloc[1:]), 'NIFTY %': yr(n)}).round(1).to_string())
    K.to_pickle(pred.replace('.pkl', '_book.pkl'))
