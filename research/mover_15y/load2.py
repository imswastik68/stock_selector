# Load BSE equity bhavcopies into one long OHLCV frame (equity rows only).
# old EQddmmyy_CSV.ZIP (<= 2024-07-05) has no symbol/ISIN; new UDiFF csv(.gz) has both.
# usage: python3 -I load2.py HIST_DIR LIVE_DIR OUT.pkl
import glob, sys, zipfile, os, datetime as dt, numpy as np, pandas as pd
from multiprocessing import Pool
hist, live, out = sys.argv[1:4]
NUM = ['open', 'high', 'low', 'close', 'prev', 'vol', 'tov']

def old(f):
    z = zipfile.ZipFile(f); d = pd.read_csv(z.open(z.namelist()[0]), dtype=str, on_bad_lines='skip')  # 1 merged line in EQ291221
    d.columns = [c.strip() for c in d.columns]
    d = d[d.SC_TYPE.str.strip() == 'Q']
    o = pd.DataFrame({'date': dt.datetime.strptime(os.path.basename(f)[2:8], '%d%m%y'), 'id': d.SC_CODE.str.strip(),
                      'grp': d.SC_GROUP.str.strip(), 'sym': '', 'open': d.OPEN, 'high': d.HIGH, 'low': d.LOW,
                      'close': d.CLOSE, 'prev': d.PREVCLOSE, 'vol': d.NO_OF_SHRS, 'tov': d.NET_TURNOV})
    for c in NUM: o[c] = pd.to_numeric(o[c], errors='coerce')
    return o

def new(f):
    d = pd.read_csv(f, usecols=['TradDt', 'FinInstrmId', 'FinInstrmTp', 'TckrSymb', 'SctySrs', 'OpnPric', 'HghPric', 'LwPric',
                                'ClsPric', 'PrvsClsgPric', 'TtlTradgVol', 'TtlTrfVal'], dtype={'FinInstrmId': str})
    d = d[d.FinInstrmTp.astype(str).str.strip() == 'STK']
    o = pd.DataFrame({'date': pd.to_datetime(d.TradDt), 'id': d.FinInstrmId.str.strip(), 'grp': d.SctySrs.astype(str).str.strip(),
                      'sym': d.TckrSymb.astype(str).str.strip(), 'open': d.OpnPric, 'high': d.HghPric, 'low': d.LwPric,
                      'close': d.ClsPric, 'prev': d.PrvsClsgPric, 'vol': d.TtlTradgVol, 'tov': d.TtlTrfVal})
    for c in NUM: o[c] = pd.to_numeric(o[c], errors='coerce')
    return o

if __name__ == '__main__':
    olds = sorted(glob.glob(os.path.join(hist, 'EQ*_CSV.ZIP')))
    news = sorted(glob.glob(os.path.join(hist, '*.csv.gz'))) + sorted(glob.glob(os.path.join(live, '*.csv')))
    with Pool(12) as p: fr = p.map(old, olds, chunksize=20) + p.map(new, news, chunksize=10)
    D = pd.concat(fr, ignore_index=True).drop_duplicates(['date', 'id'], keep='last')
    for c in NUM: D[c] = D[c].astype('float32')
    D['grp'] = D.grp.astype('category'); D = D.sort_values(['id', 'date']).reset_index(drop=True)
    D.to_pickle(out)
    print(D.shape, D.date.min().date(), D.date.max().date(), 'days', D.date.nunique(), 'ids', D.id.nunique())
