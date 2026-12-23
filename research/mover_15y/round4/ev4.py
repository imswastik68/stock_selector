# Scores -> picks -> stats. Same trade rules as round3/rep3.py (first signal only, skip circuit locks). Import or run:
# ev4.py R3DIR R4DIR FROM TO SEEDS KS HORIZONS SPEC [SPEC ...]   SPEC = TAG-SETTING[/mix]  mix = HR (default) | HRZ | Z ; first SPEC is the reference
import sys, os, numpy as np, pandas as pd
def nw(x, lag):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; m = len(x); u = x - x.mean(); s = u @ u / m
    for l in range(1, min(lag, m - 1) + 1): s += 2 * (1 - l / (lag + 1)) * (u[l:] @ u[:-l]) / m
    return x.mean() / np.sqrt(s / m)
class Ev:
    def __init__(s, r3, r4, a, b):
        s.r3, s.r4 = r3, r4; P = pd.read_pickle(r3 + '/panel/bpanel.pkl')[['date', 'ticker', 'up1', 'up5', 'up21', 'pnl1', 'pnl5', 'pnl21']]; lk = f'{r4}/lock.npy'
        if not os.path.exists(lk):
            Z = np.load(r3 + '/panel/wide.npz'); cal = pd.DatetimeIndex(Z['cal']); O, H, C = Z['O'], Z['H'], Z['C']; i = cal.get_indexer(P.date); j = pd.Index(Z['ids'].astype(str)).get_indexer(P.ticker.astype(str))
            o, h, c, pv = O[i + 1, j], H[i + 1, j], C[i + 1, j], C[i, j]; np.save(lk, (o >= h * .999) & (c >= h * .999) & (o / pv - 1 >= .019)); np.save(f'{r4}/bar.npy', i.astype('int32'))
        d = P.date.values; s.m = slice(*np.searchsorted(d, [np.datetime64(a), np.datetime64(b)])); s.P = P[s.m].reset_index(drop=True); s.lock = np.load(lk)[s.m]; s.i = np.load(f'{r4}/bar.npy')[s.m]
        s.dc, s.days = pd.factorize(s.P.date); s.tk = s.P.ticker.cat.codes.values; s.st = np.searchsorted(s.dc, np.arange(len(s.days) + 1)); s.yr = pd.DatetimeIndex(s.days).year.values; s.d_all = d; s.c = {}
        s.rnd = {k: (s.P[f'up{k}'].groupby(s.dc).mean().values, s.P[f'pnl{k}'].groupby(s.dc).mean().values) for k in (1, 5, 21)}
    def rk(s, x): return pd.Series(x).groupby(s.dc).rank(pct=True).values
    def pred(s, spec, l, sd):
        key = (spec, l, sd)
        if key not in s.c:
            v = np.full(len(s.d_all), np.nan, 'float32')
            for y in np.unique(s.yr):
                a, b = np.searchsorted(s.d_all, [np.datetime64(f'{y}-01-01'), np.datetime64(f'{y + 1}-01-01')]); f = f'{s.r4}/p/{spec}_{l}_s{sd}_{y}.npy'
                if os.path.exists(f): v[a:b] = np.load(f)
                elif spec == 'B-now' and l[0] != 'Z': z = np.load(f"{s.r3}/panel/{'.' if sd == 0 else 's%d' % sd}/p_{l}_{y}.npz"); v[z['te']] = z['p']
                else: raise FileNotFoundError(f)
            s.c[key] = s.rk(v[s.m]).astype('float32')
        return s.c[key]
    def score(s, spec, K, seeds):   # seeds = one int or a tuple (mean of the seeds' ranks)
        t, mix = (spec.split('/') + ['HR'])[:2]; sd = seeds if isinstance(seeds, tuple) else (seeds,); return sum(s.rk(sum(s.pred(t, f'{l}{K}', x) for x in sd)) if len(sd) > 1 else s.pred(t, f'{l}{K}', sd[0]) for l in mix)
    def top(s, sc, k):              # row numbers of the k best per day, best first
        o = np.lexsort((-sc, s.dc)); r = np.arange(len(o)) - s.st[s.dc[o]]; return o[r < k]
    def days_stat(s, idx, K):       # per-day mean hit and P&L of all pick-days
        g = s.dc[idx]; n = np.bincount(g, minlength=len(s.days)).astype(float); n[n == 0] = np.nan
        return np.bincount(g, s.P[f'up{K}'].values[idx], len(s.days)) / n, np.bincount(g, s.P[f'pnl{K}'].values[idx], len(s.days)) / n
    def trades(s, idx, K):          # first signal only, locks skipped
        last, keep = {}, []
        for j in idx:
            t, i = s.tk[j], s.i[j]
            if t in last and i - last[t] <= K: continue
            last[t] = i
            if not s.lock[j]: keep.append(j)
        return np.array(keep)
    def summ(s, tr, K, w=None):
        if w is not None: tr = tr[w[s.dc[tr]]]
        h, p = s.P[f'up{K}'].values[tr].mean(), s.P[f'pnl{K}'].values[tr]; rh, rp = (x[s.dc[tr]] for x in s.rnd[K]); e = pd.Series(p - rp).groupby(s.dc[tr]).mean().values; q = pd.Series(p).groupby(s.dc[tr]).mean().values
        return dict(n=len(tr), hit=100 * h, x=h / rh.mean(), pnl=p.mean(), ex=(p - rp).mean(), t_ex=nw(e, K), t_pnl=nw(q, K))
if __name__ == '__main__':
    r3, r4, a, b = sys.argv[1:5]; seeds = [int(x) for x in sys.argv[5].split(',')]; ks = [int(x) for x in sys.argv[6].split(',')]; hz = [int(x) for x in sys.argv[7].split(',')]; sp = sys.argv[8:]; E = Ev(r3, r4, a, b)
    for K in hz:
        print(f"\n== {K}-day bar, {a}..{b}: random {100 * np.nanmean(E.rnd[K][0]):.1f}% hit, P&L {np.nanmean(E.rnd[K][1]):+.2f}")
        for k in ks:
            ref = None
            for q in sp:
                D, T = [], []
                for sd in seeds: idx = E.top(E.score(q, K, sd), k); D.append(E.days_stat(idx, K)); T.append(E.summ(E.trades(idx, K), K))
                if ref is None: ref = D
                dh = np.mean([x[0] - y[0] for x, y in zip(D, ref)], axis=0); dp = np.mean([x[1] - y[1] for x, y in zip(D, ref)], axis=0); f = lambda c: np.mean([t[c] for t in T]); w = [np.nanmean(x[1] - y[1]) for x, y in zip(D, ref)]
                line = f"top {k} {q:12s} trades {f('n'):5.0f} hit {f('hit'):.1f}% ({f('x'):.2f}x) P&L {f('pnl'):+.2f} ex {f('ex'):+.2f} (t {f('t_ex'):.1f})"
                if q != sp[0]: yy = pd.Series(dp).groupby(E.yr).mean().round(1).tolist(); line += f" | vs ref per pick-day: P&L {np.nanmean(dp):+.2f} (t {nw(dp, K):.2f}) hits {100 * np.nanmean(dh):+.1f} (t {nw(dh, K):.2f}) by seed {[round(float(v), 2) for v in w]} by year {yy}"
                print(line, flush=True)
