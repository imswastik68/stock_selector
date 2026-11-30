# Parity check: src/mover_live.py (live port, trailing window of raw bhavcopies) must reproduce
# bpanel.py's features and wf15.py's walk-forward scores for one past month.
# usage: python -I parity.py REPO PANEL_DIR NSEI.csv WF_PRED.pkl MONTH(YYYY-MM) MODEL_STEM
#   MODEL_STEM = scripts/mover_train.py output trained with cutoff = first day of MONTH
import glob, os, sys, json, numpy as np, pandas as pd
repo, pdir, nsei, pred, month, stem = sys.argv[1:7]
sys.path.insert(0, repo)
from src import mover_live as ml
import lightgbm as lgb

m = pd.Period(month, 'M'); end = m.end_time.normalize(); start = end - pd.Timedelta(days=600)
files = [f for f in sorted(glob.glob(f'{repo}/cache/bse_bhav_hist/*.csv.gz')) + sorted(glob.glob(f'{repo}/cache/bse_bhav/*.csv'))
         if start <= pd.Timestamp(os.path.basename(f)[:8]) <= end]
D = ml.load_bhav(files)
N = pd.read_csv(nsei, skiprows=[1, 2], index_col=0); N.index = pd.to_datetime(N.index)
B = ml.build(D, N.Close)
print('files', len(files), 'bars', len(B['cal']), B['cal'][0].date(), '..', B['cal'][-1].date())
meta = json.load(open(stem + '.json')); bst = lgb.Booster(model_file=stem + '.txt')
W = pd.read_pickle(pred); W = W[(W.date >= m.start_time) & (W.date <= end)]
dates = sorted(set(W.date) & set(B['cal']))
S = ml.score(B, dates, bst, meta).rename(columns={'id': 'ticker'})
P = pd.read_pickle(pdir + '/bpanel.pkl'); P = P[P.date.isin(dates)]
# 1) raw features, same stock-days
raw = []
for dt in dates:
    ids = B['OK'].loc[dt]; ids = ids.index[ids.values]
    x = pd.DataFrame({'date': dt, 'ticker': ids})
    for k in meta['features']:
        x[k] = (B['Fe'][k].loc[dt, ids].values if k in B['Fe'] else B['mkt'].loc[dt, k])
    raw.append(x)
raw = pd.concat(raw).merge(P[['date', 'ticker'] + meta['features']], on=['date', 'ticker'], suffixes=('', '_p'))
print(f'stock-days: live {len(S)}, panel {len(P)}, matched {len(raw)}')
bad = []
for k in meta['features']:
    a, b = raw[k].astype(float), raw[k + '_p'].astype(float)
    both = a.notna() & b.notna(); nan_mis = (a.isna() != b.isna()).mean()
    rel = ((a - b).abs() / (b.abs() + 1e-9))[both]
    q = rel.quantile(0.99) if both.any() else np.nan
    if nan_mis > 0.01 or q > 1e-3: bad.append(k)
    print(f'  {k:<14} nan-mismatch {nan_mis:6.2%}  rel-diff p99 {q:.2e}  max {rel.max():.2e}')
# 2) scores
J = S.merge(W, on=['date', 'ticker'], suffixes=('_live', '_wf'))
c = J.groupby('date').apply(lambda g: g.p_live.corr(g.p_wf, method='spearman'), include_groups=False)
top = lambda df, col: df.sort_values(col, ascending=False).groupby('date').head(5).groupby('date').ticker.apply(set)
tl, tw = top(S, 'p'), top(W, 'p'); ov = pd.Series({d: len(tl[d] & tw[d]) / 5 for d in dates})
print(f'score rank corr per day: median {c.median():.4f} min {c.min():.4f}; |p diff| median {(J.p_live - J.p_wf).abs().median():.2e}')
print(f'top-5 overlap: mean {ov.mean():.0%}, days with all 5 same {(ov == 1).mean():.0%}, worst {ov.min():.0%}')
print('PARITY', 'PASS' if not bad and c.median() > 0.99 and ov.mean() >= 0.8 else 'FAIL', 'features off:', bad or '-')
