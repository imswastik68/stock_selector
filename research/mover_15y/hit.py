# Share of eligible stocks whose period-end move reaches the fixed 1y bar, by year (same eligibility/returns as topn.py).
import sys, numpy as np, pandas as pd
D = pd.read_pickle(sys.argv[1]); start = pd.Timestamp('2011-12-01')
D = D[(D.prev > 0) & (D.close > 0)].sort_values(['id', 'date'])
D['r'] = D.close / D.prev - 1
D['liq'] = D.groupby('id').tov.transform(lambda s: s.shift(1).rolling(20, min_periods=10).mean())
D['ok'] = D.grp.isin({'A', 'B', 'X', 'XC', 'XD'}) & (D.prev >= 20) & (D.liq >= 1e7)
D = D[D.r.abs() < 0.5]
BAR = {'day': (0.0571, -0.0444), 'week': (0.1263, -0.0965), 'month': (0.2754, -0.1971)}
out, tot = {}, {}
X = D[D.ok & (D.date >= start)]
fr = {'day': (X.r, X.date.dt.year)}
for fq, nm in (('W', 'week'), ('M', 'month')):
    Z = D.assign(p=D.date.dt.to_period(fq), lr=np.log1p(D.r)); g = Z.groupby(['p', 'id'])
    E = pd.DataFrame({'r': np.expm1(g.lr.sum()), 'ok': g.ok.first(), 't0': g.date.min()}).reset_index()
    ps = sorted(E.p.unique())[1:-1]; E = E[E.ok & E.p.isin(ps) & (E.t0 >= start)]
    fr[nm] = (E.r, E.p.dt.start_time.dt.year)
for nm, (r, y) in fr.items():
    up, dn = r >= BAR[nm][0], r <= BAR[nm][1]
    out[nm] = pd.DataFrame({'up': up.groupby(y.values).mean(), 'dn': dn.groupby(y.values).mean()}) * 100
    tot[nm] = (round(up.mean() * 100, 1), round(dn.mean() * 100, 1))
T = pd.concat(out, axis=1); print(T.round(1).to_string()); print('all 15y (up, dn):', tot)
