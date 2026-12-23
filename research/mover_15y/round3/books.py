# Rs 10L book for each variant at different costs and slot counts (sizing sensitivity, not a gate). usage: books.py PANEL_DIR OUTDIR [PREFIX]
import sys, numpy as np, pandas as pd
pdir, out = sys.argv[1:3]; BARS = {5: 12.63, 21: 27.54}
Z = np.load(pdir + '/wide.npz'); cal = pd.DatetimeIndex(Z['cal']); O, H, C, OK = Z['O'], Z['H'], Z['C'], Z['OK']; Cf = pd.DataFrame(C).ffill().values
def book(T, K, S, COST):
    B = 1 + BARS[K] / 100; s = COST / 200; cash = eq = 1e6; op, cur, skip = [], [], 0; by = {i: x.j.values for i, x in T.groupby('i')}
    for d in range(T.i.min() + 1, min(T.i.max() + K + 1, len(cal))):
        keep = []
        for j, e, sh, e0 in op:
            if np.isfinite(H[d, j]) and H[d, j] >= e * B: cash += sh * e * B * (1 - s)
            elif d - e0 >= K - 1: cash += sh * Cf[d, j] * (1 - s)
            else: keep.append((j, e, sh, e0))
        op = keep
        for j in by.get(d - 1, ()):
            z, o = eq / S, O[d, j]
            if cash < z: skip += 1; continue
            if not np.isfinite(o) or o <= 0: continue
            sh = z * (1 - s) / o; cash -= z
            if np.isfinite(H[d, j]) and H[d, j] >= o * B: cash += sh * o * B * (1 - s)
            else: op.append((j, o, sh, d))
        eq = cash + sum(sh * Cf[d, j] for j, _, sh, _ in op); cur.append((cal[d], eq, len(op)))
    E = pd.DataFrame(cur, columns=['date', 'v', 'n']).set_index('date'); y = (E.index[-1] - E.index[0]).days / 365.25
    yr = E.v.resample('YE').last(); yr = (yr / yr.shift().fillna(1e6) - 1) * 100
    return (E.v.iloc[-1] / 1e6) ** (1 / y) * 100 - 100, (E.v / E.v.cummax() - 1).min() * 100, E.n.mean(), skip, yr
print('CAGR% / worst fall% / avg positions / tips skipped for lack of cash')
for nm in ('R2', 'M1', 'M2', 'W1'):
    T = pd.read_pickle(f'{out}/alerts_{nm}.pkl'); K = 5 if nm[0] == 'W' else 21
    for c in (0.30, 0.60, 0.90): print(nm, f'cost {c:.2f}', ' | '.join('%d slots %+.1f / %.0f / %.0f / %d' % (S, *book(T, K, S, c)[:4]) for S in ((10, 15, 30) if K == 5 else (15, 20, 30))), flush=True)
for nm, S in (('R2', 30), ('M1', 30), ('W1', 10)):
    T = pd.read_pickle(f'{out}/alerts_{nm}.pkl'); K = 5 if nm[0] == 'W' else 21; print(nm, S, 'slots, cost 0.60, by year:', {k.year: round(v) for k, v in book(T, K, S, 0.60)[4].items()})
