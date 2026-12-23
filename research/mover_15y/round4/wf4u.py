# Yearly walk-forward, one binned dataset per (inputs, year, seed), reused for all labels.
# usage: wf4u.py R3DIR R4DIR YEARS SEEDS LABELS PROCS THREADS TAG[:SETTING] ...   (TAG = B | D | T | A or a name in sets.json; SETTING = now | calm | fade)
import sys, os, json, time, numpy as np, pandas as pd, lightgbm as lgb
from concurrent.futures import ProcessPoolExecutor, as_completed
r3, r4 = sys.argv[1:3]; yr = lambda s: [y for p in s.split(',') for y in (range(int(p.split('-')[0]), int(p.split('-')[-1]) + 1))]
YE, SE, LA, NP, TH = yr(sys.argv[3]), yr(sys.argv[4]), sys.argv[5].split(','), int(sys.argv[6]), int(sys.argv[7])
DEL = ['dp1', 'dp5', 'dp20', 'dz', 'dvr1', 'dvr5', 'dpacc']; TRD = ['ats1', 'ats5', 'lats', 'ntr5']
PRI = ['on20', 'in20', 'on120', 'in120', 'disc250', 'amih20', 'beta250', 'ivol60', 'skew60', 'ltr', 'seas1', 'uc20', 'pvcorr', 'max5', 'totr']
SETS = dict(B=[], D=DEL, T=DEL + TRD, A=DEL + TRD + PRI)
if os.path.exists(r4 + '/sets.json'): SETS.update(json.load(open(r4 + '/sets.json')))
def job(a):
    tag, st, y, sd = a; t0 = time.time(); X = np.load(r3 + '/panel/X.npy', mmap_mode='r'); Y = pd.read_pickle(r4 + '/Y4u.pkl'); d = Y.date.values
    cut = np.datetime64(f'{y}-01-01'); ntr = int(np.searchsorted(d, cut - np.timedelta64(37, 'D'))); a0, a1 = np.searchsorted(d, cut), np.searchsorted(d, np.datetime64(f'{y + 1}-01-01'))   # rows are date-sorted
    ex = [np.load(f'{r4}/f_{f}.npy', mmap_mode='r') for f in SETS[tag]]; get = lambda i, j: np.column_stack([X[i:j]] + [e[i:j] for e in ex]) if ex else np.array(X[i:j])
    kw = dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=500, bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8, verbosity=-1, seed=sd, num_threads=TH); nt = 400
    if st == 'calm': kw.update(learning_rate=0.02, num_leaves=15, min_data_in_leaf=2000, feature_fraction=0.4); nt = 800
    w = np.power(0.5, (d[ntr - 1] - d[:ntr]).astype('timedelta64[D]').astype(float) / (3 * 365.25)).astype('float32') if st == 'fade' else None
    ds = lgb.Dataset(get(0, ntr), Y[LA[0]].values[:ntr], weight=w, params={**kw, 'objective': 'regression'}, free_raw_data=True).construct(); Xt = get(a0, a1); gn = {}
    for l in LA:
        ds.set_label(Y[l].values[:ntr].astype('float32')); m = lgb.train({**kw, 'objective': 'binary' if l[0] in 'HU' else 'regression'}, ds, nt)
        np.save(f'{r4}/p/{tag}-{st}_{l}_s{sd}_{y}.npy', m.predict(Xt, num_threads=TH).astype('float32')); g = m.feature_importance('gain'); gn[l] = round(float(g[32:].sum() / g.sum()), 3)
    return a, ntr, gn, round(time.time() - t0)
if __name__ == '__main__':
    if not os.path.exists(r4 + '/Y4u.pkl'):
        Y = pd.read_pickle(r3 + '/panel/Y.pkl'); P = pd.read_pickle(r3 + '/panel/bpanel.pkl')[['date', 'pnl1', 'pnl5', 'pnl21']]; HI = pd.read_pickle(r3 + '/panel/hi.pkl'); c = pd.factorize(P.date, sort=True)[0]
        assert (np.diff(c) >= 0).all(), 'rows not date-sorted'
        for k in (1, 5, 21): g = P[f'pnl{k}'].groupby(c); Y[f'Z{k}'] = ((P[f'pnl{k}'] - g.transform('mean')) / g.transform('std')).clip(-4, 4).astype('float32')
        Y['H1'] = (HI['hi1'].groupby(c).rank(pct=True) > 0.93).astype('int8'); Y['R1'] = P.pnl1.groupby(c).rank(pct=True).astype('float32'); Y.to_pickle(r4 + '/Y4u.pkl')
    J = [(t.split(':')[0], (t.split(':') + ['now'])[1], y, s) for t in sys.argv[8:] for s in SE for y in YE]
    J = [j for j in J if not all(os.path.exists(f'{r4}/p/{j[0]}-{j[1]}_{l}_s{j[3]}_{j[2]}.npy') for l in LA)]; J.sort(key=lambda j: -j[2]); t0 = time.time(); print(len(J), 'jobs', flush=True)
    with ProcessPoolExecutor(NP) as ex:
        for i, f in enumerate(as_completed([ex.submit(job, j) for j in J])): print(i + 1, *f.result(), f'| {time.time() - t0:.0f}s', flush=True)
