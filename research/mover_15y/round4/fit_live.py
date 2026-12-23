# Live models of the likely-movers list: 2 extra seeds of the profit model (mover_r5 is seed 0) and 3 seeds of the chance model. Same recipe as wf4u.py.
# usage: fit_live.py R3 R4 OUTDIR CUTOFF PROCS THREADS     inputs: raw4.py, feat4.py, raw_u.py outputs in R4; set L of sets.json
import sys, json, numpy as np, pandas as pd, lightgbm as lgb
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
r3, r4, out, cutoff = sys.argv[1:5]; NP, TH = int(sys.argv[5]), int(sys.argv[6])
def job(a):
    name, lab, sd, names = a; X = np.load(r3 + '/panel/X.npy', mmap_mode='r'); Y = pd.read_pickle(r4 + '/Y4u.pkl'); d = Y.date.values; n = int(np.searchsorted(d, np.datetime64(cutoff) - np.timedelta64(37, 'D')))   # rows are date-sorted
    A = np.column_stack([X[:n]] + [np.load(f'{r4}/f_{f}.npy', mmap_mode='r')[:n] for f in names]) if names else np.array(X[:n])
    kw = dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=500, bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8, verbosity=-1, seed=sd, num_threads=TH, objective='binary' if lab[0] == 'U' else 'regression')
    m = lgb.train(kw, lgb.Dataset(A, Y[lab].values[:n].astype('float32'), free_raw_data=True), 400); m.save_model(f'{out}/{name}.txt'); feats = list(json.load(open(r3 + '/panel/feats.json')).values()); assert feats[-1] == 'month'
    meta = {'features': feats[:-1], **({'extra': names} if names else {}), 'params': {'n_estimators': 400, 'learning_rate': .03, 'num_leaves': 31, 'min_child_samples': 500, 'subsample': .8, 'subsample_freq': 1, 'colsample_bytree': .8, 'random_state': sd}, 'label': 'up5' if lab[0] == 'U' else 'pnl5',
            'cutoff': cutoff, 'train_rows': n, 'train_first': str(pd.Timestamp(d[0]).date()), 'train_last': str(pd.Timestamp(d[n - 1]).date()), 'trained_at': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    open(f'{out}/{name}.json', 'w').write(json.dumps(meta, indent=1) + '\n'); return name, n, A.shape, meta['train_last']
if __name__ == '__main__':
    L = json.load(open(r4 + '/sets.json'))['L']
    with ProcessPoolExecutor(NP) as ex:
        for r in ex.map(job, [(f'mover_u5_s{s}', 'U5', s, L) for s in (0, 1, 2)] + [(f'mover_r5_s{s}', 'R5', s, []) for s in (1, 2)]): print(*r, flush=True)
