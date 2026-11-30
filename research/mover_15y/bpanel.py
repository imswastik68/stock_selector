# 15y survivor-free panel from BSE bhavcopy, same features + labels as research/mover_model/panel.py.
# Differences forced by the data (all deliberate):
#  - prices adjusted for splits/bonuses detected from overnight gaps no price band allows
#    (non-A gap outside [0.79,1.27], A outside [0.70,1.43]); the true gap on those days is assumed 0
#  - turnover = BSE NET_TURNOV; universe = the bar's universe (group A/B/X(+XC/XD), close >= 20,
#    prior-20-row avg BSE turnover >= 1 cr)
#  - 'price' feature uses the RAW close (adjusted level would leak future splits)
#  - window-end price = last close inside the window (stock may skip days / delist)
# usage: python3 -I bpanel.py OHLC.pkl NSEI.csv OUTDIR
import sys, numpy as np, pandas as pd, warnings
warnings.simplefilter('ignore')
src, nsei, out = sys.argv[1:4]
ELIG = {'A', 'B', 'X', 'XC', 'XD'}
D = pd.read_pickle(src)
D = D[(D.close > 0) & (D.open > 0) & (D.high > 0) & (D.low > 0)].copy()
D['grp'] = D.grp.astype(str)
g = D.groupby('id', sort=False)
pc, nc = g.close.shift(), g.close.shift(-1)
spike = (np.log(D.close / pc).abs() > 0.3) & (np.log(nc / pc).abs() < 0.1)
D = D[~spike].copy(); g = D.groupby('id', sort=False); pc = g.close.shift()
f0 = np.where((D.prev > 0) & ((D.prev / pc - 1).abs() >= 0.005), D.prev / pc, 1.0)
gap = D.open / (f0 * pc)
isA = D.grp.eq('A')
ca = np.where(isA, (gap < 0.70) | (gap > 1.43), (gap < 0.79) | (gap > 1.27)) & pc.notna()
f = np.where(ca, f0 * gap, f0); f = np.where(np.isfinite(f) & (f > 0), f, 1.0)
D['lf'] = np.log(f)
tot = D.groupby('id', sort=False).lf.transform('sum'); cum = D.groupby('id', sort=False).lf.cumsum()
F = np.exp(tot - cum)                                   # product of factors strictly after each row
for c in ('open', 'high', 'low', 'close'): D['a' + c] = (D[c] * F).astype('float32')
D['avol'] = (D.vol / F).astype('float32')
D['liq'] = D.groupby('id', sort=False).tov.transform(lambda s: s.shift(1).rolling(20, min_periods=10).mean())
D['ok'] = D.grp.isin(ELIG) & (D.close >= 20) & (D.liq >= 1e7)
ids = D.loc[D.ok & (D.date >= '2012-01-01'), 'id'].unique()
D = D[D.id.isin(ids)]
print('ca flags kept', int(ca.sum()), 'ids ever eligible', len(ids), flush=True)

def W(col): return D.pivot(index='date', columns='id', values=col).sort_index()
O, H, L, C, V, TO, CR = (W(c).astype('float32') for c in ('aopen', 'ahigh', 'alow', 'aclose', 'avol', 'tov', 'close'))
OK = W('ok').fillna(False).astype(bool); LIQ = W('liq').astype('float32')
GRP = D.pivot(index='date', columns='id', values='grp').sort_index()
cal = C.index
N = pd.read_csv(nsei, skiprows=[1, 2], index_col=0); N.index = pd.to_datetime(N.index)
nC = pd.to_numeric(N['Close'], errors='coerce').reindex(cal).ffill()
ret = C.pct_change(fill_method=None)
Fe = {}
for k in (1, 5, 20, 60, 120, 250): Fe[f'r{k}'] = C / C.shift(k) - 1
hh250 = H.rolling(250, min_periods=120).max(); ll250 = L.rolling(250, min_periods=120).min()
Fe['dist_52wh'] = C / hh250 - 1; Fe['dist_52wl'] = C / ll250 - 1
tr = np.maximum(H - L, np.maximum((H - C.shift()).abs(), (L - C.shift()).abs()))
Fe['atr14'] = tr.rolling(14).mean() / C
Fe['atr_ratio'] = tr.rolling(5).mean() / tr.rolling(50).mean()
Fe['vol20'] = ret.rolling(20).std()
Fe['vr1'] = V / V.rolling(20).mean().shift(1)
Fe['vr5'] = V.rolling(5).mean() / V.rolling(60).mean().shift(5)
Fe['to20'] = np.log10(TO.rolling(20).mean())
Fe['price'] = np.log10(CR)
Fe['clv'] = ((C - L) / (H - L)).where(H > L)
Fe['gap'] = O / C.shift() - 1
Fe['day_ret'] = ret
up = (ret > 0).astype('float32'); Fe['up_streak'] = up.rolling(5).sum()
for w in (20, 50, 200): Fe[f'ma{w}'] = C / C.rolling(w).mean() - 1
d = C.diff(); gg = d.clip(lower=0).ewm(alpha=1/14).mean(); ll = (-d.clip(upper=0)).ewm(alpha=1/14).mean(); Fe['rsi'] = 100 - 100 / (1 + gg / ll)
bbw = C.rolling(20).std() / C.rolling(20).mean(); Fe['bbw_rank'] = bbw.rolling(120, min_periods=60).rank(pct=True)
Fe['brk20'] = (C >= H.rolling(20).max().shift(1)).astype('float32')
Fe['brk250'] = (C >= hh250.shift(1)).astype('float32')
# days since the 250-day high (first occurrence of the max, as np.argmax), chunked sliding window
Hv = H.values; ds = np.full(Hv.shape, np.nan, dtype='float32')
from numpy.lib.stride_tricks import sliding_window_view
for j0 in range(0, Hv.shape[1], 200):
    blk = Hv[:, j0:j0 + 200]; pad = np.vstack([np.full((249, blk.shape[1]), np.nan, 'float32'), blk])
    win = sliding_window_view(pad, 250, axis=0)                 # (T, cols, 250)
    cnt = np.isfinite(win).sum(-1); am = np.argmax(np.where(np.isfinite(win), win, -np.inf), -1)
    ds[:, j0:j0 + 200] = np.where(cnt >= 120, 249 - am, np.nan)
Fe['days_since_hh'] = pd.DataFrame(ds, index=cal, columns=C.columns)
Fe['max_ret_20'] = ret.rolling(20).max()
Fe['rel_r20'] = Fe['r20'].sub(nC / nC.shift(20) - 1, axis=0)
breadth = (C > C.rolling(50).mean()).where(OK).mean(axis=1)
mkt = pd.DataFrame({'nifty_r20': nC / nC.shift(20) - 1, 'breadth50': breadth, 'univ_r5': ret.rolling(5).sum().where(OK).median(axis=1)})
print('features done', flush=True)
E = O.shift(-1)
Cf = C.ffill(limit=21)
def fmax(X, k): return np.fmax.reduce([X.shift(-j).values for j in range(1, k + 1)])
def fmin(X, k): return np.fmin.reduce([X.shift(-j).values for j in range(1, k + 1)])
lab = {}
for k, ub, db in ((1, 5.71, -4.44), (5, 12.63, -9.65), (21, 27.54, -19.71)):
    hi = fmax(H, k) / E.values * 100 - 100; lo = fmin(L, k) / E.values * 100 - 100
    end = Cf.shift(-k).values / E.values * 100 - 100
    lab[f'up{k}'] = hi >= ub; lab[f'dn{k}'] = lo <= db; lab[f'end{k}'] = end
    lab[f'pnl{k}'] = np.where(hi >= ub, ub, end) - 0.30
    lab[f'mae{k}'] = lo
valid = OK.values & np.isfinite(E.values) & np.isfinite(Cf.shift(-21).values)
dates = np.repeat(cal.values[:, None], C.shape[1], 1)[valid]
tick = np.repeat(C.columns.values[None, :], C.shape[0], 0)[valid]
P = pd.DataFrame({'date': dates, 'ticker': tick})
for k, X in Fe.items(): P[k] = X.values[valid].astype('float32')
for k, X in lab.items(): P[k] = X[valid]
P = P.merge(mkt, left_on='date', right_index=True, how='left')
keep = P.date >= '2012-07-01'
P = P[keep].reset_index(drop=True)
M = pd.DataFrame({'cr': LIQ.values[valid][keep.values] / 1e7, 'grp': GRP.values[valid][keep.values]})
P.to_pickle(out + '/bpanel.pkl'); M.to_pickle(out + '/bpanel_meta.pkl')
pd.to_pickle({'O': O, 'H': H, 'L': L, 'C': C, 'CR': CR, 'OK': OK, 'LIQ': LIQ}, out + '/bwide.pkl')
sym = D[D.sym.astype(str) != ''].groupby('id').sym.last(); sym.to_pickle(out + '/bsym.pkl')
print(P.shape, P.date.min().date(), P.date.max().date(), 'stocks/day median', int(P.groupby('date').size().median()))
print('base rates %:', {k: round(P[k].mean() * 100, 2) for k in ('up1', 'up5', 'up21', 'dn1', 'dn5', 'dn21')})
print(P.groupby(P.date.dt.year).agg(n=('up21', 'size'), up21=('up21', 'mean'), dn21=('dn21', 'mean')).round(3).to_string())
