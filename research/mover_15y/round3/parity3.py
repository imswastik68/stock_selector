# Live code vs research for the round-3 lists: same models, features from src/mover_live.py (600 days of raw bhavcopy) vs the research panel -> same top 5 every day?
# usage: parity3.py REPO PANEL_DIR NSEI.csv MODEL_DIR
import sys, os, glob, json, numpy as np, pandas as pd
from pathlib import Path
repo, pdir, nsei, mdir = sys.argv[1:5]; sys.path.insert(0, repo)
from src import mover_live as ml
import lightgbm as lgb
ml.MODELS = Path(mdir); end = pd.Timestamp('2026-12-22'); start = end - pd.Timedelta(days=600)
files = [f for f in sorted(glob.glob(f'{repo}/cache/bse_bhav_hist/*.csv.gz')) + sorted(glob.glob(f'{repo}/cache/bse_bhav/*.csv')) if start <= pd.Timestamp(os.path.basename(f)[:8]) <= end]
N = pd.read_csv(nsei, skiprows=[1, 2], index_col=0); N.index = pd.to_datetime(N.index)
B = ml.build(ml.load_bhav(files), N.Close); T = pd.read_pickle(pdir + '/tail.pkl'); T['ticker'] = T.ticker.astype(str)
dates = [d for d in B['cal'] if d >= pd.Timestamp('2026-10-01')]; print('files', len(files), 'bars', len(B['cal']), '| dates compared', len(dates), dates[0].date(), dates[-1].date())
f = list(json.load(open(pdir + '/feats.json')).values()); X = np.column_stack([T[c].values if c in ml.MKT else (T.date.dt.month.values if c == 'month' else T.groupby('date')[c].rank(pct=True).values) for c in f]).astype('float32')
for nm, ms in {'M1': ['mover_h21', 'mover_r2'], 'W1': ['mover_h5', 'mover_r5'], 'R2': ['mover_r2']}.items():
    L = ml.combine([ml.score(B, dates, *ml.load_model(m)) for m in ms])
    p = [pd.Series(lgb.Booster(model_file=f'{mdir}/{m}.txt').predict(X), index=T.index) for m in ms]
    T['s'] = p[0] if len(p) == 1 else sum(q.groupby(T.date).rank(pct=True) for q in p)
    a = {d: list(g.sort_values('p', ascending=False, kind='stable').head(5).id) for d, g in L.groupby('date')}; b = {d: list(g.sort_values('s', ascending=False, kind='stable').head(5).ticker) for d, g in T.groupby('date')}
    J = L.merge(T[['date', 'ticker', 's']], left_on=['date', 'id'], right_on=['date', 'ticker'])
    print(nm, f'live rows {len(L)}, research rows {len(T)}, matched {len(J)} | rank corr {J.p.corr(J.s, method="spearman"):.6f} | days with the same 5 names', sum(set(a[d]) == set(b[d]) for d in dates), 'of', len(dates), '| same order', sum(a[d] == b[d] for d in dates))
    ties = sum(len(g.p.nlargest(6).unique()) < 6 for _, g in L.groupby('date')); print('   days with a tie inside the top 6:', ties)
