# Does a literature rule ("big up-day with no own news fades") improve the 1-month model's picks?
# Filter: drop a candidate if today's return >= +8% and no filing / exchange query in the last 5 days; take next-ranked.
import sys, numpy as np, pandas as pd
M = '/tmp/claude-1000/-home-swastik-Downloads-Projects/df22b15e-c342-40dc-9f41-34bc3d2710cf/scratchpad/mdl/'
H = int(sys.argv[1]) if len(sys.argv) > 1 else 21
P = pd.read_pickle(M + 'panel.pkl')[['date', 'ticker', 'to20', 'day_ret', f'up{H}', f'pnl{H}']]
NF = pd.read_pickle(M + 'newsfeat.pkl')[['date', 'ticker', 'news_5d', 'query_5d']]
R = pd.read_pickle(M + f'pred_{H}.pkl').merge(P, on=['date', 'ticker']).merge(NF, on=['date', 'ticker'])
R = R[10 ** R.to20 / 1e7 >= 5].copy(); R['up'] = R[f'up{H}'].astype(float); R['pnl'] = R[f'pnl{H}']
R['spike'] = (R.day_ret >= 0.08) & (R.news_5d == 0) & (R.query_5d == 0)
def nw_t(x, lag):
    x = np.asarray(x, float); n = len(x); u = x - x.mean(); g = u @ u / n
    for l in range(1, min(lag, n - 1) + 1): g += 2 * (1 - l / (lag + 1)) * (u[l:] @ u[:-l]) / n
    return x.mean() / np.sqrt(g / n)
R['rk'] = R.groupby('date').p_base.rank(ascending=False, method='first')
top = R[R.rk <= 5]
print(f'H={H}: model top-5 picks that are no-news spikes: {top.spike.mean():.1%} (all stocks {R.spike.mean():.1%})')
for f, g in top.groupby('spike'): print(f'   spike={f}: n={len(g)} hit {g.up.mean():.1%} P&L {g.pnl.mean():+.2f}%')
F = R[~R.spike].copy(); F['rk2'] = F.groupby('date').p_base.rank(ascending=False, method='first')
a = top.groupby('date').pnl.mean(); b = F[F.rk2 <= 5].groupby('date').pnl.mean()
ah = top.groupby('date').up.mean(); bh = F[F.rk2 <= 5].groupby('date').up.mean()
d = (b - a).dropna(); yr = pd.to_datetime(d.index).year
print(f'filtered minus unfiltered P&L/day: {d.mean():+.3f}% (NW t {nw_t(d.values, H):+.2f}); hit {100 * bh.mean():.1f}% vs {100 * ah.mean():.1f}%')
print('by year:', {y: round(g.mean(), 3) for y, g in d.groupby(yr)})
