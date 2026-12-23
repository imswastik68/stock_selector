# Try to break one dip rule. usage: stress.py R3 R4 FROM TO SPEC HORIZON ORDERS DIP
import sys, numpy as np, pandas as pd
from ev4 import Ev, nw
from limit import Px, BAR
from exam import dedup
r3, r4, a, b, spec = sys.argv[1:6]; K, k, L = int(sys.argv[6]), int(sys.argv[7]), float(sys.argv[8]); E = Ev(r3, r4, a, b); X = Px(r3, E); C, O, H, Lo, Cf = X.C, X.O, X.H, X.L, X.Cf
def run(s, thru=.003, kk=k):
    idx = E.top(E.score(spec, K, s), kk); idx = idx[~E.lock[idx]]; q = X.run(idx, K, L, thru=thru); return q.iloc[dedup(E, q.row.values, K)].assign(seed=s)
def show(n, q, extra=''): 
    if len(q) < 5: print(f'{n:46s} {len(q)} trades'); return
    t = np.mean([nw(g.groupby('d').pnl.mean().values, K) for _, g in q.groupby('seed')]); print(f'{n:46s} {len(q) / 3:5.0f} trades  hit {100 * q.hit.mean():4.1f}%  P&L {q.pnl.mean():+.2f}%  t {t:4.1f} {extra}', flush=True)
Q = pd.concat([run(s) for s in (0, 1, 2)]); i, j = E.i[Q.row], X.j[Q.row]; pc = C[i, j]; lim = pc * (1 - L / 100); o = O[i + 1, j]; Q['ent'] = np.where(o <= lim, o, lim); Q['gap'] = 100 * (o / pc - 1); Q['y'] = E.yr[Q.d]
show('all', Q)
for y0, y1 in ((2021, 2023), (2024, 2026)) if a >= '2021' else ((2014, 2017), (2018, 2020)): show(f'years {y0}-{y1}', Q[Q.y.between(y0, y1)])
c = Q.groupby('d').size(); show('without the 10 busiest days', Q[~Q.d.isin(c.nlargest(10).index)])
dp = Q.groupby('d').pnl.sum(); show('without the 10 most profitable days', Q[~Q.d.isin(dp.nlargest(10).index)])
tk = E.P.ticker.astype(str).values[Q.row]; tp = Q.assign(tk=tk).groupby('tk').pnl.sum().nlargest(10).index; show('without the 10 most profitable stocks', Q[~np.isin(tk, tp)])
show('filled at a lower open', Q[Q.gap <= -L]); show('filled during the day', Q[Q.gap > -L]); show('opened > 15% lower (bad data or a disaster?)', Q[Q.gap < -15]); show('  all without those', Q[Q.gap >= -15])
for th in (.01, .02): show(f'must trade {100 * th:g}% below my price to fill', pd.concat([run(s, th) for s in (0, 1, 2)]))
to = E.P['to20'].values[Q.row] if 'to20' in E.P else np.nanmedian(np.stack([(X.C)[i - n, j] for n in range(1)]), 0)
if 'to20' in E.P:
    z = pd.qcut(to, 3, labels=['least', 'middle', 'most']); [show(f'{g} traded third (from {to[z == g].min():.3g})', Q[z == g]) for g in ('least', 'middle', 'most')]
# stuck at lower circuit on the last day: cannot sell there, sell at the next day's open that is not locked
p = Q.pnl.values.copy(); st = 0
for n in np.where(~Q.hit.values)[0]:
    e, d, jj = Q.ent.values[n], i[n] + K, j[n]; m = 0
    while m < 10 and d + 1 < len(C) and np.isfinite(C[d, jj]) and C[d, jj] <= Lo[d, jj] * 1.0005 and C[d, jj] / Cf[d - 1, jj] - 1 < -.018 and (H[d, jj] <= Lo[d, jj] * 1.001 or min(abs(100 * (C[d, jj] / Cf[d - 1, jj] - 1) + v) for v in (2, 5, 10, 20)) < .15): d += 1; m += 1
    if m: st += 1; x = O[d, jj] if np.isfinite(O[d, jj]) else Cf[d, jj]; p[n] = 100 * (x / e - 1) - .3
show('stuck at lower circuit -> sold later', Q.assign(pnl=p), f'| {st / 3:.0f} trades were stuck')
hi = np.nanmax(np.stack([H[i + n, j] for n in range(1, K + 1)]), 0); print(f'stock itself rose {BAR[K]}% above the signal close: {100 * np.mean(hi >= pc * (1 + BAR[K] / 100)):.1f}% of fills')
ql = Q.pnl.quantile([.01, .05, .25, .5, .75]).round(1).to_dict(); print('P&L spread', ql, 'worst', round(Q.pnl.min(), 1), '| share of winners', round(100 * (Q.pnl > 0).mean(), 1)); fc = 100 * (C[i + 1, j] / Q.ent.values - 1); print(f'fill-day close vs my price {np.nanmean(fc):+.2f}%, bought at that close instead: P&L {np.nanmean(100 * (Cf[i + K, j] / C[i + 1, j] - 1)) - .3:+.2f}% (no target)')
