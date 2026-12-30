# src/mover_book.py itself, fed the walk-forward picks of every day 2014-01..2026-10: results and stop levels of a round-4 list.
# usage: book4.py REPO R3 R4 dip|likely SEED [CHANCE_TAG]     SEED = avg: mean of the 3 profit and the 3 chance models (= live) or one seed of each; CHANCE_TAG default L-now
import sys, dataclasses, warnings, numpy as np, pandas as pd
from ev4 import Ev
repo, r3, r4, nm = sys.argv[1:5]; sd = (0, 1, 2) if sys.argv[5] == 'avg' else int(sys.argv[5]); tag = sys.argv[6] if len(sys.argv) > 6 else 'L-now'; sys.path.insert(0, repo)
from src import mover_book as mb
ru = dataclasses.replace({'dip': mb.DIP, 'likely': mb.LIKELY}[nm], kill_dd=-9, kill_excess=-9, warn_excess=-9); E = Ev(r3, r4, '2014-01-01', '2026-11-01'); K = 5
if nm == 'dip': sc = E.score('B-now', K, sd); idx = E.top(sc, ru.top)
else:
    def raw(s):
        v = np.full(len(E.d_all), np.nan, 'float32')
        for y in np.unique(E.yr): i, j = np.searchsorted(E.d_all, [np.datetime64(f'{y}-01-01'), np.datetime64(f'{y + 1}-01-01')]); v[i:j] = np.load(f'{r4}/p/{tag}_U5_s{s}_{y}.npy')
        return v[E.m]
    ss = sd if isinstance(sd, tuple) else (sd,); U = np.mean([raw(s) for s in ss], axis=0); sc = np.where(E.rk(sum(E.pred('B-now', 'R5', s) for s in ss)) > .8, U, -1); idx = E.top(sc, ru.top); idx = idx[sc[idx] >= .25]
Z = np.load(r3 + '/panel/wide.npz'); cal = pd.DatetimeIndex(Z['cal']); S = 1000.; O, H, L, C = (Z[k].astype(float) * S for k in 'OHLC'); OK = Z['OK'].astype(bool); col = pd.Index(Z['ids'].astype(str)).get_indexer(E.P.ticker.astype(str)); by = {}   # x1000: ticks and 2-decimal rounding stay tiny on split-adjusted prices
for r in idx: by.setdefault(E.i[r], []).append((str(col[r]), float(sc[r])))
r = pd.DataFrame(C).pct_change(fill_method=None).values; ew = np.full(len(cal), 0.); ok = np.vstack([np.zeros((1, OK.shape[1]), bool), OK[:-1]])
with np.errstate(all='ignore'), warnings.catch_warnings(): warnings.simplefilter('ignore'); ew = np.clip(np.nanmean(np.where(ok, r, np.nan), axis=1), -.2, .2)
bk = mb.new_book(); i0 = np.searchsorted(cal, np.datetime64('2014-01-01')); i1 = max(by) + K + 1; nf = no = 0; why = {}
for i in range(i0, min(i1 + 1, len(cal))):
    need = {p['id'] for p in bk['positions']} | {p['id'] for p in bk['pending']}
    bars = {t: {'open': O[i, int(t)], 'high': H[i, int(t)], 'low': L[i, int(t)], 'close': C[i, int(t)], 'f': 1., 'sym': t} for t in need if np.isfinite(C[i, int(t)])}
    ev = mb.step(bk, str(cal[i].date()), bars, float(ew[i]) if i > i0 else 0., [{'id': t, 'sym': t, 'p': p, 'close': C[i, int(t)]} for t, p in by.get(i, [])], ru); nf += len(ev['unfilled']); no += len(ev['alerts'])
    for x in ev['skipped']: why[x['why']] = why.get(x['why'], 0) + 1
T = pd.DataFrame(bk['closed']); T['y'] = T.entry_date.str[:4].astype(int); T['hit'] = T.why == 'target'; c = pd.DataFrame(bk['curve']); e, b = c.equity, c.basket; x = (e / e.shift(126) - b / b.shift(126)).dropna(); yrs = len(c) / 247.6
g = lambda q: f'{len(q)} trades, hit {100 * q.hit.mean():.1f}%, P&L {q.pnl_pct.mean():+.2f}%'
print(f"{nm} seed {sd}: alerts/orders {no}, unfilled {nf}, skipped {why} | 2014-20 {g(T[T.y < 2021])} | 2021-26 {g(T[T.y > 2020])}\n   book {100 * ((e.iloc[-1] / 1e6) ** (1 / yrs) - 1):+.1f}% a year, basket {100 * ((b.iloc[-1] / 1e6) ** (1 / yrs) - 1):+.1f}% | worst drawdown {(e / e.cummax() - 1).min():.1%} | 126-bar excess worst {x.min():.1%}, 5th pct {x.quantile(.05):.1%}, below 0 {100 * (x < 0).mean():.0f}% | by year " + ' '.join(f"{y % 100}:{len(q)}/{100 * q.hit.mean():.0f}/{q.pnl_pct.mean():+.1f}" for y, q in T.groupby('y')), flush=True)
if nm == 'likely': print('   ' + ' | '.join(f"{a}: all {g(q)}, 2014-20 {g(q[q.y < 2021])}, 2021-26 {g(q[q.y > 2020])}" for a, q in (('marked STRONG (chance >= 40%)', T[T.p >= .4]), ('the other picks', T[T.p < .4]))), flush=True)
