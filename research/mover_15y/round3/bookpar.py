# src/mover_book.py fed the walk-forward top 5 of every day must reproduce the rep3.py book. usage: bookpar.py REPO PANEL_DIR OUTDIR LIST
import sys, glob, numpy as np, pandas as pd
repo, pdir, out, nm = sys.argv[1:5]; sys.path.insert(0, repo)
from src import mover_book as mb
rules = {'M1': mb.M1, 'W1': mb.W1, 'R2': mb.R2}[nm]; rules = mb.Rules(hold=rules.hold, bar_pct=rules.bar_pct, kill_dd=-9, kill_excess=-9, warn_excess=-9)   # stops off: compare the whole path
labs = {'M1': ('H21', 'R21'), 'W1': ('H5', 'R5'), 'R2': ('R21',)}[nm]
P = pd.read_pickle(pdir + '/bpanel.pkl')[['date', 'ticker']]
for l in labs:
    s = np.full(len(P), np.nan, 'float32')
    for f in glob.glob(f'{pdir}/p_{l}_*.npz'): z = np.load(f); s[z['te']] = z['p']
    P[l] = s
P = P[(P.date >= '2014-01-01') & (P.date < '2026-11-01')]; g = P.groupby('date'); P['s'] = P[labs[0]] if len(labs) == 1 else sum(g[l].rank(pct=True) for l in labs)
top = P.sort_values(['date', 's'], ascending=[True, False], kind='stable').groupby('date').head(5); top = {d: list(zip(x.ticker.astype(str), x.s)) for d, x in top.groupby('date')}
Z = np.load(pdir + '/wide.npz'); cal = pd.DatetimeIndex(Z['cal']); ids = Z['ids'].astype(str); col = {t: j for j, t in enumerate(ids)}; S = 1000.0; O, H, C = (Z[k].astype(float) * S for k in 'OHC')   # x1000: the book rounds a pick's close to 2 decimals, harmless on raw BSE prices but not on split-adjusted ones
E = pd.read_pickle(f'{out}/book_{nm}.pkl')['eq']; bk = mb.new_book(); K = rules.hold; last_sig = len(cal) - K; n = 0; got = []; sk = []
for i in np.flatnonzero(cal >= '2014-01-01'):
    held = {p['id'] for p in bk['positions']} | {p['id'] for p in bk['pending']}
    bars = {t: {'open': O[i, col[t]], 'high': H[i, col[t]], 'close': C[i, col[t]], 'f': 1.0, 'sym': t} for t in held if np.isfinite(C[i, col[t]])}
    picks = [{'id': t, 'sym': t, 'p': s, 'close': C[i, col[t]]} for t, s in top.get(cal[i], [])] if i < last_sig else []
    ev = mb.step(bk, str(cal[i].date()), bars, 0.0, picks, rules); n += len(ev['entries'])
    got += [(i - 1, e['id']) for e in ev['entries']]; sk += [(i - 1, x['id'], x['why']) for x in ev['skipped']]
    if cal[i] >= E.index[-1]: break
c = pd.Series({pd.Timestamp(x['date']): x['equity'] for x in bk['curve']}).reindex(E.index); r = (c / E - 1).abs()
print(f'{nm}: live book Rs {c.iloc[-1] / 1e5:.2f}L vs research Rs {E.iloc[-1] / 1e5:.2f}L | bought {n} | max relative gap on any day {r.max():.1e} | days compared {r.notna().sum()} of {len(E)}')

T = pd.read_pickle(f'{out}/alerts_{nm}.pkl'); al = set(zip(T.i, T.ticker.astype(str))); gs = set(got); nc = {(a, b) for a, b, w in sk if w == 'no cash'}
print('  bought live, not in research alerts:', len(gs - al), '| research alerts neither bought nor short of cash live:', len(al - gs - nc))
for a, b in sorted((gs - al) | (al - gs - nc))[:6]:
    j = col[b]; o, h, c, pv = (Z[k][q, j] for k, q in (('O', a + 1), ('H', a + 1), ('C', a + 1), ('C', a)))
    o6, h6, c6, p6 = map(float, (o, h, c, pv)); print('   ', cal[a].date(), b, f'open {o6:.6f} high {h6:.6f} close {c6:.6f} prev {p6:.6f} | open/prev-1 = {o6 / p6 - 1:.9f} (float32 {float(o / pv - 1):.9f}, rule >= 0.019) | o>=.999h {o6 >= h6 * .999}/{bool(o >= h * 0.999)} c>=.999h {c6 >= h6 * .999}/{bool(c >= h * 0.999)}')
