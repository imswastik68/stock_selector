# V8: same alerts, add a close-based stop. Each day: target limit fills first if high >= +27.54%;
# else if close <= entry*(1-STOP) exit at next open; else at bar 21 close. 0.30% cost.
# usage: python stop15.py PANEL_DIR ALERTS.pkl STOP%
import sys, numpy as np, pandas as pd
pdir, al, ST = sys.argv[1], sys.argv[2], float(sys.argv[3]) / 100
T = pd.read_pickle(al); W = pd.read_pickle(pdir + '/bwide.pkl')
Ov, Hv, Cf = W['O'].values, W['H'].values, W['C'].ffill().values; n = len(Ov)
def run(i, j):
    e = Ov[i + 1, j]; tgt = e * 1.2754
    for d in range(i + 1, i + 22):
        if np.isfinite(Hv[d, j]) and Hv[d, j] >= tgt: return 27.54 - 0.30, d - i, 0
        if d < i + 21 and Cf[d, j] <= e * (1 - ST): x = Ov[d + 1, j] if np.isfinite(Ov[d + 1, j]) else Cf[d, j]; return (x / e - 1) * 100 - 0.30, d - i, 1
    return (Cf[i + 21, j] / e - 1) * 100 - 0.30, 21, 0
r = np.array([run(a.i, a.j) for a in T.itertuples()])
T['pnl_s'] = r[:, 0]; T['days'] = r[:, 1]; T['yr'] = T.date.dt.year
t = T.groupby('yr').agg(alerts=('pnl', 'size'), pnl_nostop=('pnl', 'mean'), pnl_stop=('pnl_s', 'mean'), rand=('r_pnl', 'mean'))
t.loc['ALL'] = [len(T), T.pnl.mean(), T.pnl_s.mean(), T.r_pnl.mean()]
print(f'stop -{ST:.0%}: stopped out {r[:, 2].mean():.0%} of alerts, avg days held {T.days.mean():.1f}')
print(t.round(2).to_string())
