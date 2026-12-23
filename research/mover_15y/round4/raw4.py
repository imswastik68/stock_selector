# Wide trade-count and delivery arrays on the round-3 calendar/ids. usage: raw4.py REPO R3DIR OUTDIR
import sys, glob, os, zipfile, datetime as dt, numpy as np, pandas as pd
from multiprocessing import Pool
repo, r3, out = sys.argv[1:4]; Z = np.load(r3 + '/panel/wide.npz'); cal = pd.DatetimeIndex(Z['cal']); ids = pd.Index(Z['ids'].astype(str))
def trades(f):
    b = os.path.basename(f)
    if b.startswith('EQ'):
        z = zipfile.ZipFile(f); d = pd.read_csv(z.open(z.namelist()[0]), dtype=str, on_bad_lines='skip'); d.columns = [c.strip() for c in d.columns]
        d = d[d.SC_TYPE.str.strip() == 'Q']; day = dt.datetime.strptime(b[2:8], '%d%m%y'); i, v = d.SC_CODE.str.strip(), d.NO_TRADES
    else:
        d = pd.read_csv(f, usecols=['TradDt', 'FinInstrmId', 'FinInstrmTp', 'TtlNbOfTxsExctd'], dtype=str); d = d[d.FinInstrmTp.str.strip() == 'STK']
        day = pd.to_datetime(d.TradDt.iloc[0]); i, v = d.FinInstrmId.str.strip(), d.TtlNbOfTxsExctd
    s = pd.Series(pd.to_numeric(v, errors='coerce').values, index=i.values); return pd.Timestamp(day), s[~s.index.duplicated(keep='last')].reindex(ids).values.astype('float32'), None
def deliv(f):
    day = pd.Timestamp(os.path.basename(f)[:8]); z = zipfile.ZipFile(f)
    d = pd.read_csv(z.open(z.namelist()[0]), sep='|', dtype=str, on_bad_lines='skip', encoding='latin1'); d.columns = [c.strip().upper().replace('`', "'") for c in d.columns]
    chk = d['DATE'].str.strip().iloc[0]; ok = chk == day.strftime('%d%m%Y'); d.index = d['SCRIP CODE'].str.strip().str.lstrip('0'); d = d[~d.index.duplicated(keep='last')]
    n = lambda c: pd.to_numeric(d[c].str.strip(), errors='coerce').reindex(ids).values.astype('float32')
    q, v = n('DELIVERY QTY'), n("DAY'S VOLUME"); return day, np.stack([q, n('DELIVERY VAL'), v, n("DAY'S TURNOVER")]), ok
if __name__ == '__main__':
    what = sys.argv[4]; h, l, q = (repo + x for x in ('/cache/bse_bhav_hist', '/cache/bse_bhav', '/cache/bse_deliv_hist'))
    fs = (glob.glob(h + '/EQ*_CSV.ZIP') + glob.glob(h + '/*.csv.gz') + glob.glob(l + '/*.csv')) if what == 'trades' else glob.glob(q + '/*.zip')
    with Pool(10) as p: R = p.map(trades if what == 'trades' else deliv, sorted(fs), chunksize=20)
    pos = {d: i for i, d in enumerate(cal)}; A = np.full(((1 if what == 'trades' else 4), len(cal), len(ids)), np.nan, 'float32'); bad = []
    for d, a, ok in R:
        if ok is False: bad.append(d.date()); continue
        if d in pos: A[:, pos[d]] = a
    np.save(f'{out}/{what}.npy', A); print(what, A.shape, 'files', len(fs), 'days filled', int(np.isfinite(A[0]).any(1).sum()), 'of', len(cal), 'wrong date inside:', len(bad), bad[:5])
