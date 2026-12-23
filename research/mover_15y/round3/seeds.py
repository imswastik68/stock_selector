# Same recipe, other random seeds. usage: seeds.py PANEL_DIR LABEL SEED THREADS YEAR...
import sys, numpy as np, pandas as pd, lightgbm as lgb
pdir, lab, sd, thr = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
X = np.load(pdir + '/X.npy', mmap_mode='r'); Y = pd.read_pickle(pdir + '/Y.pkl'); d = Y.date.values; y = Y[lab].values
kw = dict(objective='regression' if lab[0] == 'R' else 'binary', learning_rate=0.03, num_leaves=31, min_data_in_leaf=500, bagging_fraction=0.8,
          bagging_freq=1, feature_fraction=0.8, verbosity=-1, seed=sd, num_threads=thr)
for yr in map(int, sys.argv[5:]):
    cut = np.datetime64(f'{yr}-01-01'); tr = np.flatnonzero(d < cut - np.timedelta64(37, 'D')); te = np.flatnonzero((d >= cut) & (d < np.datetime64(f'{yr + 1}-01-01')))
    p = lgb.train(kw, lgb.Dataset(X[tr], y[tr], free_raw_data=True), 400).predict(X[te], num_threads=thr)
    np.savez(f'{pdir}/s{sd}/p_{lab}_{yr}.npz', te=te, p=p.astype('float32')); print(lab, sd, yr, flush=True)
