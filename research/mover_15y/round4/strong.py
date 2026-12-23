# "Strong pick" rule: day's top 20% by profit rank R, best N by U (chance of touching the bar), alert only if U >= X.
# usage: strong.py R3DIR R4DIR FROM TO SEEDS HORIZON RSPEC USPEC [X]
import sys, os, numpy as np, pandas as pd
from ev4 import Ev, nw
r3, r4, a, b = sys.argv[1:5]; seeds = tuple(int(x) for x in sys.argv[5].split(',')); K = int(sys.argv[6]); rs, us = sys.argv[7:9]; XS = [float(sys.argv[9])] if len(sys.argv) > 9 else [0, .10, .15, .20, .25, .30, .35, .40]
E = Ev(r3, r4, a, b)
def raw(spec, l, sd):
    v = np.full(len(E.d_all), np.nan, 'float32')
    for y in np.unique(E.yr): i, j = np.searchsorted(E.d_all, [np.datetime64(f'{y}-01-01'), np.datetime64(f'{y + 1}-01-01')]); v[i:j] = np.load(f'{r4}/p/{spec}_{l}_s{sd}_{y}.npy')
    return v[E.m]
U = np.mean([raw(us, f'U{K}', s) for s in seeds], axis=0); R = E.rk(sum(E.pred(rs, f'R{K}', s) for s in seeds)); hit = E.P[f'up{K}'].values; pnl = E.P[f'pnl{K}'].values
print('is the predicted chance honest? (all tradable stocks)'); q = pd.cut(U, [0, .02, .05, .1, .15, .2, .25, .3, .35, .4, .5, 1]); g = pd.DataFrame({'q': q, 'said': U, 'came': hit, 'pnl': pnl}).groupby('q', observed=True).agg(n=('said', 'size'), said=('said', 'mean'), came=('came', 'mean'), pnl=('pnl', 'mean')); print((g * [1, 100, 100, 1]).round(1).to_string())
for N in (3,):
    sc = np.where(R > .8, U, -1); idx = E.top(sc, N); idx = idx[sc[idx] >= 0]
    for X in XS:
        t = E.trades(idx[U[idx] >= X], K)
        if len(t) < 20: print(f'N {N} X {X:.2f}: {len(t)} alerts'); continue
        s = E.summ(t, K); y = pd.DataFrame({'y': E.yr[E.dc[t]], 'h': hit[t], 'p': pnl[t]}).groupby('y').agg(n=('h', 'size'), hit=('h', 'mean'), pnl=('p', 'mean'))
        print(f"best {N}/day, chance >= {100 * X:.0f}%: {s['n']} alerts on {len(np.unique(E.dc[t]))} days, said {100 * U[t].mean():.0f}% came {s['hit']:.1f}% ({s['x']:.2f}x) P&L {s['pnl']:+.2f} (t {s['t_pnl']:.1f}) ex {s['ex']:+.2f} (t {s['t_ex']:.1f}) | by year n/hit/P&L", ' '.join(f"{k % 100}:{int(r.n)}/{100 * r.hit:.0f}/{r.pnl:+.1f}" for k, r in y.iterrows()), flush=True)
