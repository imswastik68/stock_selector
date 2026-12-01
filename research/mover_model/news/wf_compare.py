# PRE-REGISTERED (written before any result was seen, 2026-11-29):
#   Question: does adding research-ranked news/results/insider/sector features to the existing
#   LightGBM mover model improve its picks?  Same rows, same params, same seed, quarterly walk-forward.
#   Test signals 2023-01 .. 2026-06 (filings cache ends 2026-07-05). Train rows from 2021-10-11.
#   Picks: top 5 per day by model prob among stocks with prior-20d turnover >= Rs 5 cr.
#   ADOPT news features for a horizon only if ALL hold:
#     (1) per-day paired P&L diff (news - base) > 0 with Newey-West t >= 2.0 (lag = horizon)
#     (2) touch-hit rate news >= base
#     (3) paired P&L diff > 0 in >= 3 of 4 years (2023, 2024, 2025, 2026H1)
#   Otherwise NO-ADOPT. No re-tuning of features/params after seeing results.
import sys, time, numpy as np, pandas as pd, lightgbm as lgb
M = '/tmp/claude-1000/-home-swastik-Downloads-Projects/df22b15e-c342-40dc-9f41-34bc3d2710cf/scratchpad/mdl/'
H = int(sys.argv[1])                                  # 21 or 5
LAB, PNL, GAP = f'up{H}', f'pnl{H}', {21: 37, 5: 12}[H]
P = pd.read_pickle(M + 'panel.pkl'); NF = pd.read_pickle(M + 'newsfeat.pkl')
assert (P.date.values == NF.date.values).all() and (P.ticker.values == NF.ticker.values).all()
P = P[P.date >= '2021-10-11'].reset_index(drop=True); NF = NF.loc[NF.date >= '2021-10-11'].reset_index(drop=True)
base_f = [c for c in P.columns if c not in ('date', 'ticker') and c[:2] not in ('up', 'dn') and not c.startswith(('end', 'pnl', 'mae'))]
mkt = ['nifty_r20', 'breadth50', 'univ_r5']
X = P[base_f].copy()
for f in base_f:
    if f not in mkt: X[f] = P.groupby('date')[f].rank(pct=True)
X['month'] = P.date.dt.month
news_f = [c for c in NF.columns if c not in ('date', 'ticker')]
rank_news = ['peer_r5', 'peer_r20', 'peer_r60', 'own_minus_peer20', 'res_since', 'res_react', 'res_gap', 'insider_net20']
XN = X.copy()
for f in news_f: XN[f] = NF.groupby('date')[f].rank(pct=True) if f in rank_news else NF[f]
X, XN = X.astype('float32'), XN.astype('float32')
y = P[LAB].astype(int).values
prm = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.8, verbose=-1, random_state=0)
out, imp = [], []
for q in pd.period_range('2023Q1', '2026Q2', freq='Q'):
    t0 = time.time(); s = q.start_time; e = (q + 1).start_time
    tr = (P.date < s - pd.Timedelta(days=GAP)).values; te = ((P.date >= s) & (P.date < e)).values
    pr = {}
    for name, XX in (('base', X), ('news', XN)):
        m = lgb.LGBMClassifier(**prm).fit(XX[tr], y[tr]); pr[name] = m.predict_proba(XX[te])[:, 1]
        if name == 'news': imp.append(pd.Series(m.booster_.feature_importance('gain'), index=XX.columns, name=str(q)))
    out.append(pd.DataFrame({'date': P.date[te].values, 'ticker': P.ticker[te].values, 'p_base': pr['base'], 'p_news': pr['news']}))
    print(q, int(tr.sum()), int(te.sum()), f'{time.time() - t0:.0f}s', flush=True)
pd.concat(out).to_pickle(M + f'pred_{H}.pkl'); pd.concat(imp, axis=1).to_pickle(M + f'imp_{H}.pkl')
print('done')
