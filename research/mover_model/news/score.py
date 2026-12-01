# Score pred_{H}.pkl against the pre-registered gate in wf_compare.py.
import sys, numpy as np, pandas as pd
M = '/tmp/claude-1000/-home-swastik-Downloads-Projects/df22b15e-c342-40dc-9f41-34bc3d2710cf/scratchpad/mdl/'
H = int(sys.argv[1]); TOP, MIN_CR = 5, 5.0
P = pd.read_pickle(M + 'panel.pkl')[['date', 'ticker', 'to20', f'up{H}', f'pnl{H}']].rename(columns={f'up{H}': 'up', f'pnl{H}': 'pnl'})
R = pd.read_pickle(M + f'pred_{H}.pkl').merge(P, on=['date', 'ticker'])
R = R[10 ** R.to20 / 1e7 >= MIN_CR].copy(); R['up'] = R.up.astype(float)
cal = {d: i for i, d in enumerate(sorted(R.date.unique()))}
def nw_t(x, lag):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x); u = x - x.mean(); g = u @ u / n
    for l in range(1, min(lag, n - 1) + 1): g += 2 * (1 - l / (lag + 1)) * (u[l:] @ u[:-l]) / n
    return x.mean() / np.sqrt(g / n)
def picks(col, first_only):
    E = R.assign(rk=R.groupby('date')[col].rank(ascending=False, method='first'))
    E = E[E.rk <= TOP].sort_values(['date', 'rk'])
    if not first_only: return E
    last, keep = {}, []
    for r in E.itertuples():
        i = cal[r.date]
        if r.ticker in last and i - last[r.ticker] <= H: keep.append(False); continue
        last[r.ticker] = i; keep.append(True)
    return E[keep]
rnd = R.groupby('date').agg(r_hit=('up', 'mean'), r_pnl=('pnl', 'mean'))
for first_only in (False, True):
    print(f'\n===== H={H}  top{TOP}/day  >=Rs{MIN_CR:.0f}cr  {"FIRST SIGNAL ONLY (live rule)" if first_only else "all top-5 (gate)"} =====')
    D = {}
    for m in ('base', 'news'):
        E = picks('p_' + m, first_only); D[m] = E.groupby('date').agg(hit=('up', 'mean'), pnl=('pnl', 'mean'), n=('up', 'size'))
    J = D['base'].join(D['news'], lsuffix='_b', rsuffix='_n', how='outer').join(rnd)
    J['yr'] = pd.to_datetime(J.index).year
    rows = {}
    for k, g in list(J.groupby('yr')) + [('ALL', J)]:
        both = g.dropna(subset=['pnl_b', 'pnl_n'])
        rows[k] = {'days': len(g), 'alerts_b': int(g.n_b.sum()), 'alerts_n': int(g.n_n.sum()),
                   'hit_base%': 100 * np.average(g.hit_b.dropna(), weights=g.n_b.dropna()),
                   'hit_news%': 100 * np.average(g.hit_n.dropna(), weights=g.n_n.dropna()), 'hit_random%': 100 * g.r_hit.mean(),
                   'pnl_base': np.average(g.pnl_b.dropna(), weights=g.n_b.dropna()), 'pnl_news': np.average(g.pnl_n.dropna(), weights=g.n_n.dropna()),
                   'pnl_random': g.r_pnl.mean(), 'diff/day': (both.pnl_n - both.pnl_b).mean(), 'NW_t': nw_t((both.pnl_n - both.pnl_b).values, H)}
    T = pd.DataFrame(rows).T
    print(T.astype(float).round(2).to_string())
    if not first_only:
        a = T.loc['ALL']; yrs = T.drop('ALL')
        g = {'(1) diff>0 & NW t>=2': bool(a['diff/day'] > 0 and a.NW_t >= 2), '(2) hit news>=base': bool(a['hit_news%'] >= a['hit_base%']),
             '(3) diff>0 in >=3 of 4 yrs': int((yrs['diff/day'] > 0).sum()) >= 3}
        print('GATE:', 'ADOPT' if all(g.values()) else 'NO-ADOPT', g)
imp = pd.read_pickle(M + f'imp_{H}.pkl'); imp = imp.div(imp.sum()).mean(1).sort_values(ascending=False)
news_f = [c for c in pd.read_pickle(M + 'newsfeat.pkl').columns if c not in ('date', 'ticker')]
print('\nnews model gain share: news features total', round(imp[imp.index.isin(news_f)].sum() * 100, 1), '%')
print('top 15:', (imp.head(15) * 100).round(1).to_dict())
print('top news features:', (imp[imp.index.isin(news_f)].head(10) * 100).round(2).to_dict())
