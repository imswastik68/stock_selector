# Stage 2 of bpanel.py, low memory: features + labels, keeping only valid rows of each feature. Same maths.
import sys, gc, numpy as np, pandas as pd, warnings
from numpy.lib.stride_tricks import sliding_window_view
warnings.simplefilter('ignore')
nsei, out = sys.argv[1:3]; Z = np.load(out + '/wide.npz'); cal = pd.DatetimeIndex(Z['cal']); ids = Z['ids'].astype(object)
fr = lambda k: pd.DataFrame(Z[k], index=cal, columns=ids)
O, H, L, C, V, TO, CR, LIQ, OK = (fr(k) for k in ('O', 'H', 'L', 'C', 'V', 'TO', 'CR', 'LIQ', 'OK'))
N = pd.read_csv(nsei, skiprows=[1, 2], index_col=0); N.index = pd.to_datetime(N.index)
nC = pd.to_numeric(N['Close'], errors='coerce').reindex(cal).ffill()
E = O.shift(-1); Cf = C.ffill(limit=21)
valid = OK.values & (cal >= '2026-10-01')[:, None]
ri, ci = np.nonzero(valid); P = {}
def put(k, X): P[k] = np.asarray(X.values if hasattr(X, 'values') else X)[valid].astype('float32')
ret = C.pct_change(fill_method=None)
for k in (1, 5, 20, 60, 120, 250): put(f'r{k}', C / C.shift(k) - 1)
hh = H.rolling(250, min_periods=120).max(); ll = L.rolling(250, min_periods=120).min()
put('dist_52wh', C / hh - 1); put('dist_52wl', C / ll - 1); del ll
tr = np.maximum(H - L, np.maximum((H - C.shift()).abs(), (L - C.shift()).abs()))
put('atr14', tr.rolling(14).mean() / C); put('atr_ratio', tr.rolling(5).mean() / tr.rolling(50).mean()); del tr
put('vol20', ret.rolling(20).std()); put('vr1', V / V.rolling(20).mean().shift(1)); put('vr5', V.rolling(5).mean() / V.rolling(60).mean().shift(5))
put('to20', np.log10(TO.rolling(20).mean())); put('price', np.log10(CR)); put('clv', ((C - L) / (H - L)).where(H > L)); put('gap', O / C.shift() - 1)
put('day_ret', ret); put('up_streak', (ret > 0).astype('float32').rolling(5).sum()); gc.collect()
for w in (20, 50, 200): put(f'ma{w}', C / C.rolling(w).mean() - 1)
d = C.diff(); gg = d.clip(lower=0).ewm(alpha=1/14).mean(); lo = (-d.clip(upper=0)).ewm(alpha=1/14).mean(); put('rsi', 100 - 100 / (1 + gg / lo)); del d, gg, lo; gc.collect()
bbw = C.rolling(20).std() / C.rolling(20).mean(); put('bbw_rank', bbw.rolling(120, min_periods=60).rank(pct=True)); del bbw
put('brk20', (C >= H.rolling(20).max().shift(1)).astype('float32')); put('brk250', (C >= hh.shift(1)).astype('float32')); del hh; gc.collect()
Hv = H.values; ds = np.full(Hv.shape, np.nan, 'float32')
for j0 in range(0, Hv.shape[1], 60):
    blk = Hv[:, j0:j0 + 60]; pad = np.vstack([np.full((249, blk.shape[1]), np.nan, 'float32'), blk]); win = sliding_window_view(pad, 250, axis=0)
    fin = np.isfinite(win); cnt = fin.sum(-1); am = np.argmax(np.where(fin, win, -np.inf), -1); ds[:, j0:j0 + 60] = np.where(cnt >= 120, 249 - am, np.nan)
put('days_since_hh', ds); del ds, win, fin, cnt, am; gc.collect()
put('max_ret_20', ret.rolling(20).max()); put('rel_r20', (C / C.shift(20) - 1).sub(nC / nC.shift(20) - 1, axis=0))
mk = pd.DataFrame({'nifty_r20': nC / nC.shift(20) - 1, 'breadth50': (C > C.rolling(50).mean()).where(OK).mean(axis=1), 'univ_r5': ret.rolling(5).sum().where(OK).median(axis=1)})
print('features done', flush=True)
P = pd.DataFrame({'date': cal.values[ri], 'ticker': pd.Categorical.from_codes(ci, ids), **P})
for c in mk: P[c] = mk[c].values[ri]
P.to_pickle(out + '/tail.pkl'); print('tail', P.shape, P.date.min().date(), P.date.max().date())
