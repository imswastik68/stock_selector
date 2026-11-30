# Average move of the top-N gainers / losers per day, calendar week and calendar month.
# Same method as the 2026-11-11 bar: BSE group A/B/X, prev close >= 20, prior-20-day avg turnover >= 1 cr,
# daily |move| >= 50% dropped (splits/bonuses/bad data), week/month = chained daily moves, first+last period dropped,
# eligibility taken on the period's first day.   usage: python3 -I topn.py IN.pkl START END [NS...]
import sys, numpy as np, pandas as pd
D = pd.read_pickle(sys.argv[1]); start, end = pd.Timestamp(sys.argv[2]), pd.Timestamp(sys.argv[3])
NS = tuple(int(x) for x in sys.argv[4:] if x.isdigit()) or (10, 30, 50)
CLEAN = 'clean' in sys.argv[4:]; YEARS = 'years' in sys.argv[4:]
FIX = next((int(a[4:]) for a in sys.argv[4:] if a.startswith('fix=')), 0)   # fix=K: keep only the K most liquid eligible stocks per period
def fix(E): return E[E.groupby('p').liq.rank(ascending=False, method='first') <= FIX] if FIX else E
D = D[(D.date <= end)]
D = D[(D.prev > 0) & (D.close > 0)].sort_values(['id', 'date'])
D['r'] = D.close / D.prev - 1
D['liq'] = D.groupby('id').tov.transform(lambda s: s.shift(1).rolling(20, min_periods=10).mean())
D['ok'] = D.grp.isin({'A', 'B', 'X', 'XC', 'XD'}) & (D.prev >= 20) & (D.liq >= 1e7)  # XC/XD = 2015-11..2017-11 groups later folded into B/X
D = D[D.r.abs() < 0.5]
if CLEAN:   # non-A groups trade inside price bands of at most 20%, so a bigger close-to-prev move is a split/bonus/bad print
    D = D[~((D.grp != 'A') & (D.r.abs() > 0.205))]
def top(E):
    E = E.sort_values(['p', 'r'], ascending=[True, False])
    E['k'] = E.groupby('p').cumcount(); E['kr'] = E.groupby('p').r.transform('size') - 1 - E.k
    out = {}
    for n in NS:
        out[f'g{n}'] = E[E.k < n].groupby('p').r.mean() * 100
        out[f'l{n}'] = E[E.kr < n].groupby('p').r.mean() * 100
    o = pd.DataFrame(out); o['n'] = E.groupby('p').size(); return o
res = {}
X = fix(D[D.ok][['date', 'id', 'r', 'liq']].rename(columns={'date': 'p'}))
res['day'] = top(X[X.p >= start]); res['day']['yr'] = res['day'].index.year
for fq, nm in (('W', 'week'), ('M', 'month')):
    X = D.assign(p=D.date.dt.to_period(fq), lr=np.log1p(D.r))
    g = X.groupby(['p', 'id'])
    E = pd.DataFrame({'r': np.expm1(g.lr.sum()), 'ok': g.ok.first(), 't0': g.date.min(), 'liq': g.liq.first()}).reset_index()
    ps = sorted(E.p.unique())[1:-1]; E = fix(E[E.ok & E.p.isin(ps) & (E.t0 >= start)])
    o = top(E[['p', 'id', 'r']]); o['yr'] = [p.start_time.year for p in o.index]; res[nm] = o
cols = [f'g{n}' for n in NS] + [f'l{n}' for n in NS]
print(f'window {start.date()} .. {end.date()}', '(clean)' if CLEAN else '(original method)', f'[{FIX} most liquid only]' if FIX else '')
print('periods & avg eligible stocks:', {k: (len(v), int(v.n.mean())) for k, v in res.items()})
T = pd.DataFrame({k: v[cols].mean() for k, v in res.items()}).T
print('\nAVERAGE over all periods (g = top-N gainers avg %, l = top-N losers avg %)'); print(T.round(2).to_string())
if YEARS:
    for k, v in res.items():
        Y = v.groupby('yr')[cols + ['n']].mean(); Y['periods'] = v.groupby('yr').size()
        print(f'\nBY YEAR — {k}'); print(Y.round(2).to_string())
    pd.concat({k: v for k, v in res.items()}).to_csv(sys.argv[1].replace('.pkl', f'_topn_{start.date()}_{end.date()}{"_clean" if CLEAN else ""}{f"_fix{FIX}" if FIX else ""}.csv'))
