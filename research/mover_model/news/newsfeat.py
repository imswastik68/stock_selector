# Research-ranked news / event / sector features, known at close of day t (EOD signal, entry next open).
# Filings after 15:30 count from the next trading day. Output: newsfeat.pkl keyed (date, ticker).
import numpy as np, pandas as pd, warnings
warnings.simplefilter("ignore")
M = '/tmp/claude-1000/-home-swastik-Downloads-Projects/df22b15e-c342-40dc-9f41-34bc3d2710cf/scratchpad/mdl/'
CZ = M + '../cause/'
P = pd.read_pickle(M + 'panel.pkl')[['date', 'ticker']]
# wide price matrices on the panel calendar (same cache + holiday-row drop as panel.py)
import glob
Cw, Ow, Vw = {}, {}, {}
for f in glob.glob('/home/swastik/Downloads/Projects/stock_selector/cache/backtest_ohlcv/*.csv'):
    d = pd.read_csv(f, index_col=0, parse_dates=True); t = f.split('/')[-1][:-4]
    Cw[t] = pd.to_numeric(d['Close'], errors='coerce'); Ow[t] = pd.to_numeric(d['Open'], errors='coerce'); Vw[t] = pd.to_numeric(d['Volume'], errors='coerce')
C, O, V = (pd.DataFrame(x).sort_index().loc['2019-06-01':] for x in (Cw, Ow, Vw))
V = V.where(V > 0); good = V.notna().sum(axis=1) >= 0.5 * V.notna().sum(axis=1).median()
C, O, V = C[good], O[good], V[good]
cal = C.index; T, N = C.shape; tick = list(C.columns); sym = [t.rsplit('_', 1)[0] for t in tick]; col = {s: i for i, s in enumerate(sym)}
def dayidx(ts):  # trading-day index at which an event is known by the close (after 15:30 -> next day)
    d = ts.dt.normalize() + pd.to_timedelta(((ts.dt.hour * 60 + ts.dt.minute) >= 15 * 60 + 30).astype(int), unit='D')
    return np.searchsorted(cal.values, d.values, 'left')
F = {}
def roll(M_, w): return pd.DataFrame(M_, index=cal).rolling(w, min_periods=1).sum().values
# ---- filings ----
A = pd.read_pickle(CZ + 'ann_cls.pkl'); A = A[A.sym.isin(col)].copy()
A.loc[A.desc.str.contains('Takeover Regulations|SAST', na=False), 'cls'] = 'stake disclosure'
A['i'] = dayidx(A.ts); A['j'] = A.sym.map(col); A = A[A.i < T]
ANN_START = cal[np.searchsorted(cal.values, np.datetime64(A.ts.min().normalize()))]
ANN_END = A.ts.max().normalize()
def count_mat(mask):
    M_ = np.zeros((T, N), np.float32); g = A[mask].groupby(['i', 'j']).size()
    M_[g.index.get_level_values(0), g.index.get_level_values(1)] = g.values; return M_
nonr = ~A.cls.isin(['routine', 'movequery'])
allc = count_mat(nonr)
F['news_1d'] = allc; F['news_5d'] = roll(allc, 5); F['news_20d'] = roll(allc, 20)
F['news_ratio'] = F['news_5d'] / (roll(allc, 60) / 12 + 0.5)          # news burst vs own normal
short = {'results': 'res', 'order/contract/business': 'order', 'deal/fund-raise/M&A': 'deal', 'legal/default/rating': 'legal',
         'bonus/split/buyback/dividend': 'corp', 'management change': 'mgmt', 'press/investor update': 'press',
         'stake disclosure': 'stake', 'media report': 'media', 'movequery': 'query'}
for c, s in short.items():
    m = count_mat(A.cls == c); F[f'{s}_5d'] = roll(m, 5); F[f'{s}_20d'] = roll(m, 20)
# ---- results timing + reaction (pre-results premium / post-results drift / earnings-announcement return) ----
R = A[A.cls == 'results'].drop_duplicates(['i', 'j'])
last = np.full((T, N), np.nan); last[R.i.values, R.j.values] = R.i.values
last = pd.DataFrame(last).ffill().values                                  # index of latest results day <= t
ii = np.arange(T)[:, None]
F['days_since_res'] = np.where(np.isnan(last), 200, np.minimum(ii - last, 200)).astype(np.float32)
Cv, Ov = C.values, O.values; prevC = np.vstack([np.full((1, N), np.nan), Cv[:-1]])
li = np.nan_to_num(last, nan=0).astype(int); jj = np.arange(N)[None, :]
ok = ~np.isnan(last)
react = Cv[li, jj] / prevC[li, jj] - 1                                    # results-day close vs prior close
gapr = Ov[li, jj] / prevC[li, jj] - 1
since = Cv / Cv[li, jj] - 1                                               # drift since results-day close
win = ok & (F['days_since_res'] <= 63)
F['res_react'] = np.where(win, react, np.nan); F['res_gap'] = np.where(win, gapr, np.nan); F['res_since'] = np.where(win, since, np.nan)
# ---- insider / promoter market trades (PIT) ----
I = pd.read_pickle(CZ + 'pit.pkl'); I = I[I.sym.isin(col)].copy(); I['i'] = dayidx(I.bts); I['j'] = I.sym.map(col); I = I[I.i < T]
I['sv'] = np.where(I['mode'].str.contains('Purchase', na=False), 1, np.where(I['mode'].str.contains('Sale', na=False), -1, 0)) * I.val
g = I.groupby(['i', 'j']).sv.sum(); ins = np.zeros((T, N), np.float32); ins[g.index.get_level_values(0), g.index.get_level_values(1)] = g.values
to20 = (C * V).rolling(20, min_periods=10).mean().values
F['insider_net20'] = roll(ins, 20) / np.where(to20 > 0, to20, np.nan)     # net insider buying in days of turnover
# ---- sector / peer momentum: 20 most-correlated stocks, peers re-picked every Jan 1 from the prior 250 days ----
ret = C.pct_change(fill_method=None)
peer_r5, peer_r20, peer_r60, peer_up = (np.full((T, N), np.nan, np.float32) for _ in range(4))
r5, r20, r60 = (C / C.shift(5) - 1).values, (C / C.shift(20) - 1).values, (C / C.shift(60) - 1).values
abv = (C > C.rolling(50).mean()).astype(np.float32).where(C.notna()).values
for y in range(2020, 2027):
    s = np.searchsorted(cal.values, np.datetime64(f'{y}-01-01')); e = np.searchsorted(cal.values, np.datetime64(f'{y + 1}-01-01'))
    if s < 250 or s >= T: continue
    W = ret.iloc[s - 250:s]; keep = W.notna().sum() >= 200
    cm = W.loc[:, keep].fillna(0).corr().to_numpy(copy=True); cm = np.nan_to_num(cm, nan=-9); np.fill_diagonal(cm, -9)
    idx = np.where(keep.values)[0]; top = idx[np.argsort(-cm, 1)[:, :20]]
    for a, b in zip(idx, top):
        peer_r5[s:e, a] = np.nanmean(r5[s:e][:, b], 1); peer_r20[s:e, a] = np.nanmean(r20[s:e][:, b], 1)
        peer_r60[s:e, a] = np.nanmean(r60[s:e][:, b], 1); peer_up[s:e, a] = np.nanmean(abv[s:e][:, b], 1)
F['peer_r5'], F['peer_r20'], F['peer_r60'], F['peer_ma50'] = peer_r5, peer_r20, peer_r60, peer_up
F['own_minus_peer20'] = r20 - peer_r20
# ---- assemble on the panel rows ----
ri = np.searchsorted(cal.values, P.date.values); rj = P.ticker.map({t: i for i, t in enumerate(tick)}).values
out = P.copy()
for k, X in F.items(): out[k] = np.asarray(X, np.float32)[ri, rj]
out.attrs['ann_start'], out.attrs['ann_end'] = str(ANN_START.date()), str(ANN_END.date())
out.to_pickle(M + 'newsfeat.pkl')
print(out.shape, 'filings window', ANN_START.date(), '->', ANN_END.date())
print(out.drop(columns=['date', 'ticker']).describe().T[['mean', '50%', 'max']].round(3).to_string())
