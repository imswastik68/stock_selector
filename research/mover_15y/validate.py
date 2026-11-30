# Cross-check the 15y BSE panel against the earlier NSE panel (research/mover_model/panel.py) on their overlap:
# label agreement, feature correlation, NSE-vs-BSE turnover filter equivalence.
# usage: python3 -I validate.py ROOT   (expects ROOT/p15/bpanel.pkl, ROOT/p15/bsym.pkl, ROOT/re2/panel.pkl)
import sys, numpy as np, pandas as pd
S = sys.argv[1]
B = pd.read_pickle(S + '/p15/bpanel.pkl'); sym = pd.read_pickle(S + '/p15/bsym.pkl')
N = pd.read_pickle(S + '/re2/panel.pkl')
B['nt'] = B.ticker.map(sym).astype(str) + '_NS'
m = B.merge(N, left_on=['date', 'nt'], right_on=['date', 'ticker'], suffixes=('_b', '_n'))
ov = B[(B.date >= N.date.min()) & (B.date <= N.date.max())]
print(f'BSE rows in overlap {len(ov)}, matched to NSE {len(m)} ({len(m)/len(ov):.1%}); NSE rows {len(N)}')
for c in ('up1', 'up5', 'up21', 'dn21'):
    print(f'{c}: label agreement {(m[c+"_b"] == m[c+"_n"]).mean():.2%}  base BSE {m[c+"_b"].mean():.2%} NSE {m[c+"_n"].mean():.2%}')
for c in ('end21', 'r20', 'r250', 'atr14', 'dist_52wh', 'vr1', 'to20', 'price'):
    a, b = m[c + '_b'], m[c + '_n']; ok = a.notna() & b.notna() & np.isfinite(a) & np.isfinite(b)
    print(f'{c}: corr {np.corrcoef(a[ok], b[ok])[0,1]:.3f}  median |diff| {(a[ok]-b[ok]).abs().median():.4f}  share |diff|>2%: {((a[ok]-b[ok]).abs()>0.02*(1 if c!="end21" else 100)).mean():.1%}  NaN BSE {a.isna().mean():.1%} NSE {b.isna().mean():.1%}')
for c in ('r20', 'atr14', 'to20', 'dist_52wh', 'r250'):
    rb = m.groupby('date')[c + '_b'].rank(pct=True); rn = m.groupby('date')[c + '_n'].rank(pct=True)
    print(f'rank corr {c}: {rb.corr(rn):.3f}')
bad = m[m.up21_b != m.up21_n]
print('disagree examples:'); print(bad.sample(8, random_state=0)[['date', 'nt', 'up21_b', 'up21_n', 'end21_b', 'end21_n', 'mae21_b', 'mae21_n']].to_string())
m['ratio'] = 10 ** (m.to20_n - m.to20_b)
print('NSE/BSE turnover ratio quantiles:', m.ratio.quantile([.1, .25, .5, .75, .9]).round(1).to_dict())
nse_ok = 10 ** m.to20_n / 1e7 >= 5
for b in (0.5, 0.75, 1, 1.5, 2):
    bse_ok = 10 ** m.to20_b / 1e7 >= b
    print(f'NSE>=5cr vs BSE>={b}cr: NSE-set {nse_ok.mean():.1%} BSE-set {bse_ok.mean():.1%} agree {(nse_ok == bse_ok).mean():.1%}')
