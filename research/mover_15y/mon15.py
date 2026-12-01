# P&L and excess (vs same-day universe mean pnl21) of top-5 alerts by calendar month. Diagnostic only.
# usage: python mon15.py PANEL_DIR ALERTS.pkl [ALERTS2.pkl ...]
import sys, numpy as np, pandas as pd
P = pd.read_pickle(sys.argv[1] + '/bpanel.pkl')[['date', 'pnl21']]
U = P.groupby('date').pnl21.mean().rename('u')   # same-day universe mean (%, net of 0.30% cost, as rep15)
for a in sys.argv[2:]:
    A = pd.read_pickle(a)
    if 'locked' in A: A = A[~A.locked.astype(bool)]
    A = A[['date', 'pnl']].merge(U, left_on='date', right_index=True)
    A['ex'] = A.pnl - A.u   # both % net of 0.30% cost, as rep15
    A['m'] = A.date.dt.month; A['y'] = A.date.dt.year
    sc = 1
    g = A.groupby('m').agg(n=('pnl', 'size'), pnl=('pnl', 'mean'), ex=('ex', 'mean'))
    g[['pnl', 'ex']] *= sc
    # t of excess clustered by year (one mean per year), Jan-Feb vs rest
    jf = A.m.isin([1, 2])
    def t(s): s = s.groupby(A.y[s.index]).mean() * sc; return s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))
    print(a.split('/')[-1], 'units: %/trade')
    print(g.round(2).T.to_string())
    print('Jan-Feb: n %d pnl %.2f ex %.2f t_year %.2f | Mar-Dec: n %d pnl %.2f ex %.2f t_year %.2f' % (
        jf.sum(), A.pnl[jf].mean() * sc, A.ex[jf].mean() * sc, t(A.ex[jf]),
        (~jf).sum(), A.pnl[~jf].mean() * sc, A.ex[~jf].mean() * sc, t(A.ex[~jf])))
    print()
