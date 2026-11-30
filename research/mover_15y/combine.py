# R1 updn: p = p_up - p_dn + 1 (shift keeps rank, rep15 needs p >= 0)
# R3 lowdn: p = p_up where p_dn <= that day's median p_dn, else 0
# usage: python combine.py UP.pkl DN.pkl OUTDIR
import sys, pandas as pd
up, dn, out = sys.argv[1:4]
U = pd.read_pickle(up).merge(pd.read_pickle(dn).rename(columns={'p': 'pd'}), on=['date', 'ticker'])
print('rows', len(U), 'corr(p_up,p_dn) by-date-rank', round(U.groupby('date')[['p', 'pd']].rank().corr().iloc[0, 1], 3))
U.assign(p=U.p - U.pd + 1)[['date', 'ticker', 'p']].to_pickle(out + '/wf_updn.pkl')
med = U.groupby('date').pd.transform('median')
U.assign(p=U.p.where(U.pd <= med, 0.0))[['date', 'ticker', 'p']].to_pickle(out + '/wf_lowdn.pkl')
