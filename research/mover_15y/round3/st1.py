# Stage 1 of bpanel.py, low memory: split adjustment + eligibility, long -> wide arrays. Same maths.
import sys, gc, numpy as np, pandas as pd, warnings
warnings.simplefilter('ignore')
src, out = sys.argv[1:3]; ELIG = {'A', 'B', 'X', 'XC', 'XD'}
D = pd.read_pickle(src)
D = D[(D.close > 0) & (D.open > 0) & (D.high > 0) & (D.low > 0)]
k, ids = pd.factorize(D.id); grp = D.grp.astype(str).values
el = np.isin(grp, list(ELIG)); isA = grp == 'A'; del grp
s = D.sym.astype(str).values; ne = s != ''
sym = pd.Series(s[ne]).groupby(k[ne]).last(); sym.index = ids[sym.index]; sym.to_pickle(out + '/bsym.pkl'); del s, ne
D = D[['date', 'open', 'high', 'low', 'close', 'prev', 'vol', 'tov']].assign(k=k.astype('int32'), el=el, isA=isA); del k; gc.collect()
# exact-equivalent prefilter: eligibility needs an eligible-group row >= Rs 20 and at least one >= 1 cr day
a = D.groupby('k').tov.max() >= 1e7; b = D.loc[D.el & (D.close >= 20), 'k'].unique()
D = D[D.k.isin(np.intersect1d(a.index[a], b))].reset_index(drop=True); gc.collect(); print('rows', len(D), flush=True)
g = D.groupby('k', sort=False); pc, nc = g.close.shift(), g.close.shift(-1)
spike = (np.log(D.close / pc).abs() > 0.3) & (np.log(nc / pc).abs() < 0.1)
D = D[~spike].reset_index(drop=True); del pc, nc, spike; gc.collect()
g = D.groupby('k', sort=False); pc = g.close.shift()
f0 = np.where((D.prev > 0) & ((D.prev / pc - 1).abs() >= 0.005), D.prev / pc, 1.0)
gap = D.open / (f0 * pc)
ca = np.where(D.isA, (gap < 0.70) | (gap > 1.43), (gap < 0.79) | (gap > 1.27)) & pc.notna()
f = np.where(ca, f0 * gap, f0); f = np.where(np.isfinite(f) & (f > 0), f, 1.0)
D['lf'] = np.log(f); F = np.exp(D.groupby('k', sort=False).lf.transform('sum') - D.groupby('k', sort=False).lf.cumsum()).values
print('ca flags', int(ca.sum()), flush=True); del f0, gap, ca, f, pc; D = D.drop(columns=['lf', 'prev', 'isA']); gc.collect()
D['liq'] = D.groupby('k', sort=False).tov.transform(lambda s: s.shift(1).rolling(20, min_periods=10).mean())
D['ok'] = D.el & (D.close >= 20) & (D.liq >= 1e7)
use = D.loc[D.ok & (D.date >= '2012-01-01'), 'k'].unique(); m = D.k.isin(use).values; D = D[m]; F = F[m]
print('ids ever eligible', len(use), flush=True)
cal = np.sort(D.date.unique()); ku = np.sort(use); order = np.argsort(np.asarray(ids[ku], dtype=object)); ku = ku[order]
r = np.searchsorted(cal, D.date.values); inv = np.full(ku.max() + 1, -1); inv[ku] = np.arange(len(ku)); c = inv[D.k.values]
def wide(v, fill=np.nan, dt='float32'):
    M = np.full((len(cal), len(ku)), fill, dt); M[r, c] = v; return M
np.savez(out + '/wide.npz', cal=cal, ids=np.asarray(ids[ku], dtype='U12'), O=wide(D.open.values * F), H=wide(D.high.values * F), L=wide(D.low.values * F),
         C=wide(D.close.values * F), V=wide(D.vol.values / F), TO=wide(D.tov.values), CR=wide(D.close.values), LIQ=wide(D.liq.values), OK=wide(D.ok.values, False, bool))
print('wide', len(cal), len(ku), cal[0], cal[-1])
