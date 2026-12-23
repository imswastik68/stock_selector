# Round-4 inputs as per-date pct ranks on the panel rows. usage: feat4.py R3DIR R4DIR GROUP(deliv|trades|price)
import sys, json, numpy as np, pandas as pd, warnings
from multiprocessing import Pool
warnings.simplefilter('ignore'); r3, r4 = sys.argv[1:3]
Z = np.load(r3 + '/panel/wide.npz'); cal = pd.DatetimeIndex(Z['cal']); ids = Z['ids'].astype(str); _c = {}
def W(k):
    if k not in _c: _c[k] = pd.DataFrame(np.load(r3 + '/panel/wide.npz')[k])    # own file handle per worker
    return _c[k]
def ext(name, i): return pd.DataFrame(np.load(f'{r4}/{name}.npy', mmap_mode='r')[i].copy())
def rm(x, w, mp=None): return x.rolling(w, min_periods=mp or int(w * .6)).mean()
def lr(): return np.log(W('C') / W('C').shift(1))
def dp():
    q, v = ext('deliv', 0), ext('deliv', 2); return (100 * q / v.where(v > 0)).clip(0, 100)
def dval(): return ext('deliv', 1)
# ---- delivery
def dp1(): return dp()
def dp5(): return rm(dp(), 5, 3)
def dp20(): return rm(dp(), 20, 12)
def dz(): x = dp(); return rm(x, 5, 3) - rm(x, 60, 40)
def dvr1(): x = dval(); return x / rm(x, 20, 12).shift(1)
def dvr5(): x = dval(); return rm(x, 5, 3) / rm(x, 60, 36).shift(5)
def dpacc():   # delivery % on up days minus on down days, 20 bars
    x, r = dp(), lr(); return x.where(r > 0).rolling(20, min_periods=4).mean() - x.where(r < 0).rolling(20, min_periods=4).mean()
# ---- trades
def ts(): t = ext('trades', 0); return W('TO') / t.where(t > 0)
def ats1(): x = ts(); return x / rm(x, 20, 12).shift(1)
def ats5(): x = ts(); return rm(x, 5, 3) / rm(x, 60, 36).shift(5)
def lats(): return rm(ts(), 20, 12)
def ntr5(): t = ext('trades', 0); return rm(t, 5, 3) / rm(t, 60, 36).shift(5)
# ---- price inputs with published priors
def on_(): return np.log(W('O') / W('C').shift(1))
def in_(): return np.log(W('C') / W('O'))
def on20(): return rm(on_(), 20)
def in20(): return rm(in_(), 20)
def on120(): return rm(on_(), 120)
def in120(): return rm(in_(), 120)
def disc250():   # frog in the pan: steadiness of the 12-month trend
    r = lr(); s = np.sign(W('C') / W('C').shift(250) - 1); return s * ((r < 0).where(r.notna()).rolling(250, min_periods=150).mean() - (r > 0).where(r.notna()).rolling(250, min_periods=150).mean())
def amih20(): return rm(lr().abs() / W('TO').where(W('TO') > 0), 20)
def _mk(): r = lr(); return r, r.where(W('OK')).mean(axis=1)
def beta250():
    r, m = _mk(); mm = m.rolling(250, min_periods=150).mean(); v = m.rolling(250, min_periods=150).var(ddof=0)
    return (r.mul(m, axis=0).rolling(250, min_periods=150).mean() - r.rolling(250, min_periods=150).mean().mul(mm, axis=0)).div(v, axis=0)
def ivol60(): r, m = _mk(); return r.sub(m, axis=0).rolling(60, min_periods=36).std()
def skew60(): return lr().rolling(60, min_periods=36).skew()
def ltr(): return W('C').shift(250) / W('C').shift(750) - 1
def seas1(): return W('C').shift(229) / W('C').shift(250) - 1
def uc20():     # closes at the day's high after a >= 1.9% gain (circuit-like)
    C, H = W('C'), W('H'); return ((C >= H * .999) & (C / C.shift(1) - 1 >= .019)).astype('float32').rolling(20, min_periods=12).sum()
def pvcorr(): r = lr(); v = np.log(W('V').where(W('V') > 0)).diff(); return r.rolling(60, min_periods=36).corr(v)
def max5(): r = lr(); return sum(r.rolling(20, min_periods=12).quantile(q) for q in (.8, .85, .9, .95, 1.0))
def totr(): return rm(W('TO'), 20) / rm(W('TO'), 250)
G = dict(deliv=['dp1', 'dp5', 'dp20', 'dz', 'dvr1', 'dvr5', 'dpacc'], trades=['ats1', 'ats5', 'lats', 'ntr5'],
         price=['on20', 'in20', 'on120', 'in120', 'disc250', 'amih20', 'beta250', 'ivol60', 'skew60', 'ltr', 'seas1', 'uc20', 'pvcorr', 'max5', 'totr'])
P = pd.read_pickle(r3 + '/panel/bpanel.pkl')[['date', 'ticker']]; ri = cal.get_indexer(P.date); ci = pd.Index(ids).get_indexer(P.ticker.astype(str)); code = pd.factorize(P.date, sort=True)[0]; del P
assert (ri >= 0).all() and (ci >= 0).all()
def one(f):
    v = globals()[f]().values.astype('float32')[ri, ci]; v[~np.isfinite(v)] = np.nan
    np.save(f'{r4}/f_{f}.npy', pd.Series(v).groupby(code).rank(pct=True).values.astype('float32')); np.save(f'{r4}/raw_{f}.npy', v)
    y = pd.DatetimeIndex(cal[ri]).year; return f, float(np.isfinite(v).mean()), {int(k): round(float(np.isfinite(v[y == k]).mean()), 2) for k in (2013, 2015, 2020, 2026)}, [round(float(x), 4) for x in np.nanpercentile(v, (1, 50, 99))]
if __name__ == '__main__':
    with Pool(4) as p:
        for r in p.imap(one, G[sys.argv[3]]): print(*r, flush=True)
