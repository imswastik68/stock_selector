# Standalone checks of the three research ideas. Returns are from next open (EOD signal), demeaned per day
# against all tradable stocks that day; t-stats are across days (Newey-West, lag = horizon).
import numpy as np, pandas as pd
M = '/tmp/claude-1000/-home-swastik-Downloads-Projects/df22b15e-c342-40dc-9f41-34bc3d2710cf/scratchpad/mdl/'
P = pd.read_pickle(M + 'panel.pkl'); NF = pd.read_pickle(M + 'newsfeat.pkl')
P = pd.concat([P, NF.drop(columns=['date', 'ticker'])], axis=1)
P = P[(P.date >= '2021-10-11') & (P.date <= '2026-06-30')].copy()
P['per'] = np.where(P.date < '2024-07-01', 'train', 'unseen')
for h in (5, 21):
    P[f'x{h}'] = P[f'end{h}'] - P.groupby('date')[f'end{h}'].transform('mean')
    P[f'u{h}'] = P[f'up{h}'].astype(float); P[f'ru{h}'] = P.groupby('date')[f'u{h}'].transform('mean')
def nw_t(x, lag):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x)
    if n < 10: return np.nan
    u = x - x.mean(); g = u @ u / n
    for l in range(1, min(lag, n - 1) + 1): g += 2 * (1 - l / (lag + 1)) * (u[l:] @ u[:-l]) / n
    return x.mean() / np.sqrt(g / n)
def rep(name, mask):
    rows = []
    for per in ('train', 'unseen'):
        g = P[mask & (P.per == per)]
        for h in (5, 21):
            d = g.groupby('date')[[f'x{h}', f'u{h}', f'ru{h}']].mean()
            rows.append(f'{per} {h:>2}d: n={len(g):>6} days={len(d):>4} excess {d[f"x{h}"].mean():+5.2f}% (t {nw_t(d[f"x{h}"], h):+4.1f}) '
                        f'hit {100 * g[f"u{h}"].mean():4.1f}% vs {100 * g[f"ru{h}"].mean():4.1f}%')
    print(f'-- {name}\n   ' + '\n   '.join(rows))
print('\n### (a) PRE-RESULTS / POST-RESULTS timing: trading days since last results filing')
for lo, hi in ((0, 5), (6, 20), (21, 40), (41, 52), (53, 65), (66, 199)):
    rep(f'days_since_res {lo}-{hi}', P.days_since_res.between(lo, hi))
print('\n### (b) BIG MOVE TODAY, with vs without own news (fade the no-news ones?)')
for s, m in (('up >= +8%', P.day_ret >= 0.08), ('down <= -8%', P.day_ret <= -0.08)):
    rep(f'{s}, NO filing in last 5d', m & (P.news_5d == 0) & (P.query_5d == 0))
    rep(f'{s}, own filing today', m & (P.news_1d > 0))
print('\n### (c) SECTOR MOMENTUM: 20 most-correlated peers, last-month return quintile (per day)')
q = P.groupby('date').peer_r20.rank(pct=True)
for i, (lo, hi) in enumerate(((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01))):
    rep(f'peer_r20 quintile {i + 1}', (q > lo) & (q <= hi))
