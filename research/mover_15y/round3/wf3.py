# Yearly walk-forward, same recipe as wf15.py / the shipped model. One label per process.
# usage: wf3.py PANEL_DIR LABEL(H21|R21|H5|R5) THREADS YEAR [YEAR ...]
import sys, time, os, numpy as np, pandas as pd, lightgbm as lgb
pdir, lab, thr = sys.argv[1], sys.argv[2], int(sys.argv[3]); years = [int(y) for y in sys.argv[4:]]
X = np.load(pdir + '/X.npy', mmap_mode='r'); Y = pd.read_pickle(pdir + '/Y.pkl'); d = Y.date.values; y = Y[lab].values
# native API = same recipe as LGBMRegressor/LGBMClassifier(n_estimators=400, ...) without needing scikit-learn
kw = dict(objective='regression' if lab[0] == 'R' else 'binary', learning_rate=0.03, num_leaves=31, min_data_in_leaf=500, bagging_fraction=0.8,
          bagging_freq=1, feature_fraction=0.8, verbosity=-1, seed=0, num_threads=thr)
for yr in years:
    t0 = time.time(); cut = np.datetime64(f'{yr}-01-01')
    tr = np.flatnonzero(d < cut - np.timedelta64(37, 'D')); te = np.flatnonzero((d >= cut) & (d < np.datetime64(f'{yr + 1}-01-01')))
    ds = lgb.Dataset(X[tr], y[tr], free_raw_data=True); m = lgb.train(kw, ds, 400)
    p = m.predict(X[te], num_threads=thr)
    np.savez(f'{pdir}/p_{lab}_{yr}.npz', te=te, p=p.astype('float32'))
    print(lab, yr, len(tr), len(te), f'{time.time() - t0:.0f}s', flush=True)
