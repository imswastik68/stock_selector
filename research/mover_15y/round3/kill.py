# Kill-switch calibration numbers per list, same definitions as src/mover_book.py. usage: kill.py PANEL_DIR OUTDIR...
import sys, numpy as np, pandas as pd
W = pd.read_pickle(sys.argv[1] + '/bwide.pkl'); C, OK = W['C'], W['OK']
ew = C.pct_change(fill_method=None).where(OK.shift(1, fill_value=False)).mean(axis=1).clip(-0.2, 0.2)
for o in sys.argv[2:]:
    for nm in ('R2', 'M1', 'M2', 'W1'):
        E = pd.read_pickle(f'{o}/book_{nm}.pkl'); b = (1 + ew.loc[E.index].iloc[1:]).cumprod().reindex(E.index).fillna(1.0); e = E['eq']
        x = (e / e.shift(126) - b / b.shift(126)).dropna()
        print(o.split('/')[-1], nm, f'worst DD {(e / e.cummax() - 1).min():.1%} | 126-bar excess worst {x.min():.1%}, 5th pct {x.quantile(.05):.1%}, median {x.median():+.1%}, share < 0 {(x < 0).mean():.0%} | longest under water {int(max((e < e.cummax()).astype(int).groupby((e >= e.cummax()).cumsum()).sum()))} bars')
