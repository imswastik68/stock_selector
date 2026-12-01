# Trailing CAGR / max DD of a rep15 book vs EW universe basket and NIFTY (price), windows ending END.
# usage: python trail.py PANEL_DIR BOOK.pkl END
import sys, numpy as np, pandas as pd
pdir, bk, END = sys.argv[1], sys.argv[2], pd.Timestamp(sys.argv[3])
K = pd.read_pickle(bk).equity
Wd = pd.read_pickle(pdir + '/bwide.pkl'); C, OK = Wd['C'], Wd['OK']
ew = C.pct_change(fill_method=None).where(OK.shift(1, fill_value=False)).mean(axis=1).loc[K.index].iloc[1:]
U = pd.concat([pd.Series([1.0], index=[K.index[0]]), (1 + ew.clip(-0.2, 0.2)).cumprod()])
N = pd.read_csv(pdir + '/../nifty/nsei.csv', skiprows=[1, 2], index_col=0); N.index = pd.to_datetime(N.index)
n = pd.to_numeric(N.Close, errors='coerce').reindex(K.index).ffill()
S = {'R2 book': K, 'EW basket': U, 'NIFTY (price)': n}
def at(s, d): return s.loc[:d].iloc[-1]
rows = {}
for nm, s in S.items():
    r = {}
    for y in (1, 3, 5, 10):
        a = END - pd.DateOffset(years=y)
        r[f'{y}y CAGR%'] = 100 * ((at(s, END) / at(s, a)) ** (1 / y) - 1)
    w = s.loc[END - pd.DateOffset(years=10):END]; r['10y maxDD%'] = 100 * (w / w.cummax() - 1).min()
    # after-tax: 20% on each positive calendar year (no loss carry-forward = conservative), last 10 calendar years
    yr = s.resample('YE').last().pct_change().loc['2016':'2025']
    r['2016-25 pre-tax%'] = 100 * ((1 + yr).prod() ** (1 / len(yr)) - 1)
    r['2016-25 STCG20%'] = 100 * ((1 + yr.where(yr <= 0, yr * 0.8)).prod() ** (1 / len(yr)) - 1)
    rows[nm] = r
print('window end', at(K, END), K.loc[:END].index[-1].date())
print(pd.DataFrame(rows).T.round(1).to_string())
