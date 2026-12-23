# Chance-model inputs that are not ranks (x_ = raw level, m_ = market number), all labels, and the input sets. Run after feat4.py deliv|trades|price.
# usage: raw_u.py R3 R4
import sys, numpy as np, pandas as pd
r3, r4 = sys.argv[1:3]; P = pd.read_pickle(r3 + '/panel/bpanel.pkl'); g = P.groupby('date')
for c in ('atr14', 'vol20', 'max_ret_20', 'r20', 'r60', 'r250', 'dist_52wh', 'dist_52wl', 'price', 'to20'): np.save(f'{r4}/f_x_{c}.npy', P[c].values.astype('float32'))
for c in ('uc20', 'ivol60', 'beta250', 'max5', 'dp5', 'lats'): np.save(f'{r4}/f_x_{c}.npy', np.load(f'{r4}/raw_{c}.npy'))
M = pd.DataFrame({'m_atr': g.atr14.median(), 'm_disp': g.r20.std(), 'm_disp5': g.r5.std(), 'm_up21': g.up21.mean().shift(21), 'm_up5': g.up5.mean().shift(5), 'm_up1': g.up1.mean().shift(1)})   # shifts: known at the close of t
M['m_atr_tr'] = M.m_atr / M.m_atr.rolling(60, min_periods=20).mean()
for c in M: np.save(f'{r4}/f_{c}.npy', P.date.map(M[c]).values.astype('float32'))
print(M.describe().round(3).to_string())
Y = pd.read_pickle(r3 + '/panel/Y.pkl'); HI = pd.read_pickle(r3 + '/panel/hi.pkl'); c = pd.factorize(P.date, sort=True)[0]
for k in (1, 5, 21): q = P[f'pnl{k}'].groupby(c); Y[f'Z{k}'] = ((P[f'pnl{k}'] - q.transform('mean')) / q.transform('std')).clip(-4, 4).astype('float32')
Y['H1'] = (HI['hi1'].groupby(c).rank(pct=True) > 0.93).astype('int8'); Y['R1'] = P.pnl1.groupby(c).rank(pct=True).astype('float32')
for k in (1, 5, 21): Y[f'U{k}'] = P[f'up{k}'].astype('int8').values
Y.to_pickle(r4 + '/Y4u.pkl')
import json; DEL = ['dp1', 'dp5', 'dp20', 'dz', 'dvr1', 'dvr5', 'dpacc']; TRD = ['ats1', 'ats5', 'lats', 'ntr5']; PRI = ['on20', 'in20', 'on120', 'in120', 'disc250', 'amih20', 'beta250', 'ivol60', 'skew60', 'ltr', 'seas1', 'uc20', 'pvcorr', 'max5', 'totr']
U = DEL + TRD + PRI + ['x_' + c for c in ('atr14', 'vol20', 'max_ret_20', 'r20', 'r60', 'r250', 'dist_52wh', 'dist_52wl', 'price', 'to20', 'uc20', 'ivol60', 'beta250', 'max5', 'dp5', 'lats')] + list(M); json.dump({'U': U, 'L': [f for f in U if f != 'ltr']}, open(r4 + '/sets.json', 'w'))
