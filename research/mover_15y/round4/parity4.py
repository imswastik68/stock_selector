# Live chance-model inputs (src/mover_live.py, 600 days of raw files) vs the research arrays, then the scores and the daily picks if MODEL_DIR is given.
# usage: parity4.py REPO R3 R4 NSEI.csv FROM TO [MODEL_DIR]
import sys, os, glob, json, numpy as np, pandas as pd, warnings
from pathlib import Path
warnings.simplefilter('ignore'); repo, r3, r4, nsei, a, b = sys.argv[1:7]; sys.path.insert(0, repo)
from src import mover_live as ml
end = pd.Timestamp(b); start = end - pd.Timedelta(days=600); day = lambda f: pd.Timestamp(os.path.basename(f)[:8])
fs = [f for f in sorted(glob.glob(f'{repo}/cache/bse_bhav_hist/*.csv.gz')) + sorted(glob.glob(f'{repo}/cache/bse_bhav/*.csv')) if start <= day(f) <= end]
q = [f for f in sorted(glob.glob(f'{repo}/cache/bse_deliv_hist/*.zip')) if end - pd.Timedelta(days=130 + (end - pd.Timestamp(a)).days) <= day(f) <= end]
N = pd.read_csv(nsei, skiprows=[1, 2], index_col=0); N.index = pd.to_datetime(N.index)
B = ml.build(ml.load_bhav(fs), N.Close); B['Ex'] = ml.extras(B, pd.concat(ml.read_deliv(f) for f in q)); print('bars', len(B['cal']), 'delivery files', len(q))
P = pd.read_pickle(r3 + '/panel/bpanel.pkl')[['date', 'ticker']]; m = (P.date >= a).values & (P.date <= b).values; w = np.flatnonzero(m); P = P[m].reset_index(drop=True); P['ticker'] = P.ticker.astype(str); P['w'] = w
names = json.load(open(r4 + '/sets.json'))['L']; dates = sorted(set(P.date) & set(B['cal'])); L = []
for dt in dates:
    ids = B['OK'].loc[dt]; ids = ids.index[ids.values]; x = ml.extra_cols(B, dt, ids, names); x.insert(0, 'ticker', np.asarray(ids).astype(str)); x.insert(0, 'date', dt); L.append(x)
L = pd.concat(L, ignore_index=True); J = L.merge(P, on=['date', 'ticker']); print(f'dates {len(dates)}, live rows {len(L)}, research rows {len(P)}, matched {len(J)}'); bad = []
for n in names:
    x, y = J[n].values.astype(float), np.load(f'{r4}/f_{n}.npy', mmap_mode='r')[J.w.values].astype(float); y[~np.isfinite(y)] = np.nan; nm = (np.isnan(x) != np.isnan(y)).mean(); d = np.abs(x - y); s = np.nanstd(y) or 1; q99, mx = np.nanquantile(d, .99) / s, np.nanmax(d) / s
    if nm > .002 or q99 > .02: bad.append(n)
    if nm > 0 or mx > .02: print(f'  {n:12s} missing-mismatch {nm:.3%}  diff / spread: p99 {q99:.1e}  max {mx:.1e}')
print('INPUTS', 'PASS' if not bad else 'FAIL', bad)
if len(sys.argv) > 7:
    import lightgbm as lgb
    ml.MODELS = Path(sys.argv[7]); ms = ['mover_r5', 'mover_r5_s1', 'mover_r5_s2'] + [f'mover_u5_s{s}' for s in (0, 1, 2)]; S = [ml.score(B, dates, *ml.load_model(k)) for k in ms]; X = np.column_stack([np.load(r3 + '/panel/X.npy', mmap_mode='r')[w]] + [np.load(f'{r4}/f_{n}.npy', mmap_mode='r')[w] for n in names]); R = [P[['date']].assign(id=P.ticker, p=ml.load_model(k)[0].predict(X[:, :32] if k.startswith('mover_r5') else X)) for k in ms]
    K = S[3].assign(id=S[3].id.astype(str)).merge(R[3], on=['date', 'id']); print(f'chance, live vs research inputs: rank corr {K.p_x.corr(K.p_y, method="spearman"):.6f}, biggest gap {(K.p_x - K.p_y).abs().max():.4f}')
    top = lambda T: {d: [str(i) for i in g.sort_values('p', ascending=False, kind='stable').head(3).id] for d, g in ml.likely(T).groupby('date')}
    x, y = top(S), top(R); al = set(x) | set(y); print(f'days with a pick: live {len(x)}, research {len(y)} | same picks on {sum(x.get(d) == y.get(d) for d in al)} of {len(al)}'); [print('  ', d.date(), x.get(d), y.get(d)) for d in sorted(al) if x.get(d) != y.get(d)]
