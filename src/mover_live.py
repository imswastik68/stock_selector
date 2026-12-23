"""Mover models -- live feature build + scoring (paper only).

Research: research/mover_15y/ (README.md has the numbers). R2 is a
LightGBM regressor on the per-date percentile rank of the 21-bar trade P&L,
trained on a 15-year survivor-free BSE panel; live it ranks today's tradable
BSE stocks and the top 5 are bought at the next open. The 1-month and 1-week
lists (round 3) add up the ranks of two such models: one trained on "will be a
top mover", one on "will make money". The likely-movers list (round 4) adds a
model that states the chance of touching +12.63% within 5 bars; it also reads
BSE delivery files and trade counts.

The feature code below is a port of research/mover_15y/bpanel.py with the
label block removed. Keep the two in step: research/mover_15y/parity.py
checks that this module reproduces the panel's features and the walk-forward
scores for a past month (round4/parity4.py does the same for the chance model).
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

ELIG = {"A", "B", "X", "XC", "XD"}        # BSE groups of the bar's universe
MKT = ["nifty_r20", "breadth50", "univ_r5"]  # market-wide features, not ranked
_UDIFF = {"TradDt": "date", "FinInstrmId": "id", "SctySrs": "grp", "TckrSymb": "sym",
          "OpnPric": "open", "HghPric": "high", "LwPric": "low", "ClsPric": "close",
          "PrvsClsgPric": "prev", "TtlTradgVol": "vol", "TtlTrfVal": "tov", "TtlNbOfTxsExctd": "ntx"}
_NUM = ["open", "high", "low", "close", "prev", "vol", "tov", "ntx"]


def read_bhav(path) -> pd.DataFrame:
    """One BSE UDiFF equity bhavcopy -> long rows (equity shares only)."""
    d = pd.read_csv(path, usecols=list(_UDIFF) + ["FinInstrmTp"], dtype={"FinInstrmId": str})
    d = d[d.FinInstrmTp.astype(str).str.strip() == "STK"].rename(columns=_UDIFF)
    d = d[list(_UDIFF.values())].copy()
    d["date"] = pd.to_datetime(d.date)
    for c in ("id", "grp", "sym"):
        d[c] = d[c].astype(str).str.strip()
    for c in _NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype("float32")
    return d


def load_bhav(files) -> pd.DataFrame:
    D = pd.concat([read_bhav(f) for f in files], ignore_index=True)
    return D.drop_duplicates(["date", "id"], keep="last").sort_values(["id", "date"]).reset_index(drop=True)


def build(D: pd.DataFrame, nifty_close: pd.Series) -> dict:
    """Split-adjusted wide prices, features and per-bar data from long bhav rows.

    nifty_close: NIFTY 50 closes indexed by date (any calendar; reindexed here).
    """
    D = D[(D.close > 0) & (D.open > 0) & (D.high > 0) & (D.low > 0)].copy()
    g = D.groupby("id", sort=False)
    pc, nc = g.close.shift(), g.close.shift(-1)
    spike = (np.log(D.close / pc).abs() > 0.3) & (np.log(nc / pc).abs() < 0.1)  # one-day bad print
    D = D[~spike].copy()
    pc = D.groupby("id", sort=False).close.shift()
    f0 = np.where((D.prev > 0) & ((D.prev / pc - 1).abs() >= 0.005), D.prev / pc, 1.0)
    gap = D.open / (f0 * pc)
    isA = D.grp.eq("A")
    ca = np.where(isA, (gap < 0.70) | (gap > 1.43), (gap < 0.79) | (gap > 1.27)) & pc.notna()
    f = np.where(ca, f0 * gap, f0)
    f = np.where(np.isfinite(f) & (f > 0), f, 1.0)
    D["f"] = f
    D["lf"] = np.log(f)
    tot = D.groupby("id", sort=False).lf.transform("sum")
    cum = D.groupby("id", sort=False).lf.cumsum()
    F = np.exp(tot - cum)                      # product of factors strictly after each row
    for c in ("open", "high", "low", "close"):
        D["a" + c] = (D[c] * F).astype("float32")
    D["avol"] = (D.vol / F).astype("float32")
    D["liq"] = D.groupby("id", sort=False).tov.transform(lambda s: s.shift(1).rolling(20, min_periods=10).mean())
    D["ok"] = D.grp.isin(ELIG) & (D.close >= 20) & (D.liq >= 1e7)
    D = D[D.id.isin(D.loc[D.ok, "id"].unique())]

    def W(col):
        return D.pivot(index="date", columns="id", values=col).sort_index()

    O, H, L, C, V, TO, CR = (W(c).astype("float32") for c in ("aopen", "ahigh", "alow", "aclose", "avol", "tov", "close"))
    OK = W("ok").fillna(False).astype(bool)
    cal = C.index
    nC = pd.to_numeric(nifty_close, errors="coerce")
    nC.index = pd.to_datetime(nC.index).tz_localize(None).normalize()
    nC = nC[~nC.index.duplicated(keep="last")].reindex(cal).ffill()
    ret = C.pct_change(fill_method=None)

    Fe = {}
    for k in (1, 5, 20, 60, 120, 250):
        Fe[f"r{k}"] = C / C.shift(k) - 1
    hh250 = H.rolling(250, min_periods=120).max()
    ll250 = L.rolling(250, min_periods=120).min()
    Fe["dist_52wh"] = C / hh250 - 1
    Fe["dist_52wl"] = C / ll250 - 1
    tr = np.maximum(H - L, np.maximum((H - C.shift()).abs(), (L - C.shift()).abs()))
    Fe["atr14"] = tr.rolling(14).mean() / C
    Fe["atr_ratio"] = tr.rolling(5).mean() / tr.rolling(50).mean()
    Fe["vol20"] = ret.rolling(20).std()
    Fe["vr1"] = V / V.rolling(20).mean().shift(1)
    Fe["vr5"] = V.rolling(5).mean() / V.rolling(60).mean().shift(5)
    Fe["to20"] = np.log10(TO.rolling(20).mean())
    Fe["price"] = np.log10(CR)                  # raw close: the adjusted level would leak future splits
    Fe["clv"] = ((C - L) / (H - L)).where(H > L)
    Fe["gap"] = O / C.shift() - 1
    Fe["day_ret"] = ret
    for w in (20, 50, 200):
        Fe[f"ma{w}"] = C / C.rolling(w).mean() - 1
    d = C.diff()
    gg = d.clip(lower=0).ewm(alpha=1 / 14).mean()
    ll = (-d.clip(upper=0)).ewm(alpha=1 / 14).mean()
    Fe["rsi"] = 100 - 100 / (1 + gg / ll)
    bbw = C.rolling(20).std() / C.rolling(20).mean()
    Fe["bbw_rank"] = bbw.rolling(120, min_periods=60).rank(pct=True)
    Fe["brk20"] = (C >= H.rolling(20).max().shift(1)).astype("float32")
    Fe["brk250"] = (C >= hh250.shift(1)).astype("float32")
    Hv = H.values
    ds = np.full(Hv.shape, np.nan, dtype="float32")
    from numpy.lib.stride_tricks import sliding_window_view
    for j0 in range(0, Hv.shape[1], 200):
        blk = Hv[:, j0:j0 + 200]
        pad = np.vstack([np.full((249, blk.shape[1]), np.nan, "float32"), blk])
        win = sliding_window_view(pad, 250, axis=0)
        cnt = np.isfinite(win).sum(-1)
        am = np.argmax(np.where(np.isfinite(win), win, -np.inf), -1)
        ds[:, j0:j0 + 200] = np.where(cnt >= 120, 249 - am, np.nan)
    Fe["days_since_hh"] = pd.DataFrame(ds, index=cal, columns=C.columns)
    Fe["max_ret_20"] = ret.rolling(20).max()
    Fe["rel_r20"] = Fe["r20"].sub(nC / nC.shift(20) - 1, axis=0)
    breadth = (C > C.rolling(50).mean()).where(OK).mean(axis=1)
    mkt = pd.DataFrame({"nifty_r20": nC / nC.shift(20) - 1, "breadth50": breadth,
                        "univ_r5": ret.rolling(5).sum().where(OK).median(axis=1)})
    basket = ret.where(OK.shift(1, fill_value=False)).mean(axis=1).clip(-0.2, 0.2)
    bars = D[["date", "id", "sym", "open", "high", "low", "close", "f"]]
    wide = {"O": O, "H": H, "C": C, "V": V, "TO": TO}
    if "ntx" in D:
        wide["NT"] = W("ntx").astype("float32")
    return {"Fe": Fe, "mkt": mkt, "OK": OK, "cal": cal, "basket": basket, "bars": bars, "wide": wide}


# ── extra inputs of the chance model (port of research/mover_15y/round4/{raw4,feat4,raw_u}.py) ──

UP_BAR = {1: 5.71, 5: 12.63, 21: 27.54}


def read_deliv(path) -> pd.DataFrame:
    """One BSE delivery file (SCBSEALLDDMM.zip) named YYYYMMDD.zip -> date, id, delivered qty and value, volume."""
    day = pd.Timestamp(Path(path).stem)
    with zipfile.ZipFile(path) as z:
        d = pd.read_csv(z.open(z.namelist()[0]), sep="|", dtype=str, on_bad_lines="skip", encoding="latin1")
    d.columns = [c.strip().upper().replace("`", "'") for c in d.columns]
    if d["DATE"].str.strip().iloc[0] != day.strftime("%d%m%Y"):
        raise ValueError(f"{path}: file is for {d['DATE'].iloc[0]}")
    out = pd.DataFrame({"date": day, "id": d["SCRIP CODE"].str.strip().str.lstrip("0")})
    for c, k in (("DELIVERY QTY", "dq"), ("DELIVERY VAL", "dv"), ("DAY'S VOLUME", "vol")):
        out[k] = pd.to_numeric(d[c].str.strip(), errors="coerce").astype("float32")
    return out.drop_duplicates("id", keep="last")


def extras(B: dict, Q: pd.DataFrame) -> dict:
    """Per-stock and market inputs the chance model needs on top of `build`. Q: read_deliv rows of ~70+ bars."""
    O, H, C, V, TO, NT = (B["wide"][k] for k in ("O", "H", "C", "V", "TO", "NT"))
    OK, Fe = B["OK"], B["Fe"]

    def D(col):
        return Q.pivot(index="date", columns="id", values=col).reindex(index=C.index, columns=C.columns).astype("float32")

    def rm(x, w, mp=None):
        return x.rolling(w, min_periods=mp or int(w * .6)).mean()

    lr = np.log(C / C.shift(1))
    E = {}
    vol, val = D("vol"), D("dv")
    dp = (100 * D("dq") / vol.where(vol > 0)).clip(0, 100)
    E["dp1"], E["dp5"], E["dp20"] = dp, rm(dp, 5, 3), rm(dp, 20, 12)
    E["dz"] = E["dp5"] - rm(dp, 60, 40)
    E["dvr1"] = val / rm(val, 20, 12).shift(1)
    E["dvr5"] = rm(val, 5, 3) / rm(val, 60, 36).shift(5)
    E["dpacc"] = dp.where(lr > 0).rolling(20, min_periods=4).mean() - dp.where(lr < 0).rolling(20, min_periods=4).mean()
    ts = TO / NT.where(NT > 0)
    E["ats1"] = ts / rm(ts, 20, 12).shift(1)
    E["ats5"] = rm(ts, 5, 3) / rm(ts, 60, 36).shift(5)
    E["lats"] = rm(ts, 20, 12)
    E["ntr5"] = rm(NT, 5, 3) / rm(NT, 60, 36).shift(5)
    on, intra = np.log(O / C.shift(1)), np.log(C / O)
    for w in (20, 120):
        E[f"on{w}"], E[f"in{w}"] = rm(on, w), rm(intra, w)
    neg, pos = ((lr < 0).where(lr.notna()), (lr > 0).where(lr.notna()))
    E["disc250"] = np.sign(C / C.shift(250) - 1) * (neg.astype("float64").rolling(250, min_periods=150).mean()
                                                    - pos.astype("float64").rolling(250, min_periods=150).mean())
    E["amih20"] = rm(lr.abs() / TO.where(TO > 0), 20)
    m = lr.where(OK).mean(axis=1)
    mm, mv = m.rolling(250, min_periods=150).mean(), m.rolling(250, min_periods=150).var(ddof=0)
    E["beta250"] = (lr.mul(m, axis=0).rolling(250, min_periods=150).mean()
                    - lr.rolling(250, min_periods=150).mean().mul(mm, axis=0)).div(mv, axis=0)
    E["ivol60"] = lr.sub(m, axis=0).rolling(60, min_periods=36).std()
    E["skew60"] = lr.rolling(60, min_periods=36).skew()
    E["seas1"] = C.shift(229) / C.shift(250) - 1
    E["uc20"] = ((C >= H * .999) & (C / C.shift(1) - 1 >= .019)).astype("float32").rolling(20, min_periods=12).sum()
    E["pvcorr"] = lr.rolling(60, min_periods=36).corr(np.log(V.where(V > 0)).diff())
    E["max5"] = sum(lr.rolling(20, min_periods=12).quantile(q) for q in (.8, .85, .9, .95, 1.0))
    E["totr"] = rm(TO, 20) / rm(TO, 250)

    M = pd.DataFrame({"m_atr": Fe["atr14"].where(OK).median(axis=1), "m_disp": Fe["r20"].where(OK).std(axis=1),
                      "m_disp5": Fe["r5"].where(OK).std(axis=1)})
    buy = O.shift(-1)
    for k, bar in UP_BAR.items():                 # share of stocks that touched the bar, known k bars later
        hi = np.fmax.reduce([H.shift(-j).values for j in range(1, k + 1)]) / buy.values * 100 - 100
        M[f"m_up{k}"] = pd.DataFrame(hi >= bar, C.index, C.columns).where(OK & buy.notna()).astype("float64").mean(axis=1).shift(k)
    M["m_atr_tr"] = M.m_atr / M.m_atr.rolling(60, min_periods=20).mean()
    return {"X": E, "M": M}


def extra_cols(B: dict, dt, ids, names: list[str]) -> pd.DataFrame:
    """Chance-model inputs on one date: per-date rank by default, x_ = the raw value, m_ = one market number."""
    out = {}
    for n in names:
        if n.startswith("m_"):
            out[n] = np.full(len(ids), B["Ex"]["M"].at[dt, n], "float32")
            continue
        k = n[2:] if n.startswith("x_") else n
        x = B["Ex"]["X"].get(k)
        v = (B["Fe"][k] if x is None else x).loc[dt, ids].astype("float32").replace([np.inf, -np.inf], np.nan)
        out[n] = (v if n.startswith("x_") else v.rank(pct=True)).values
    return pd.DataFrame(out).astype("float32")


def rows(B: dict, dates, features: list[str]) -> pd.DataFrame:
    """Model input for every eligible stock on `dates`, ranked per date like the research."""
    out = []
    for dt in dates:
        ok = B["OK"].loc[dt]
        ids = ok.index[ok.values]
        R = pd.DataFrame({"date": dt, "id": ids})
        for k, X in B["Fe"].items():
            R[k] = X.loc[dt, ids].values.astype("float32")
        for k in MKT:
            R[k] = B["mkt"].loc[dt, k]
        out.append(R)
    R = pd.concat(out, ignore_index=True)
    X = R[features].copy()
    for c in features:
        if c not in MKT:
            X[c] = R.groupby("date")[c].rank(pct=True)
    X["month"] = R.date.dt.month
    return R[["date", "id"]].join(X.astype("float32"))


def load_model(name: str = "mover_r2"):
    import lightgbm as lgb
    meta = json.loads((MODELS / f"{name}.json").read_text())
    return lgb.Booster(model_file=str(MODELS / f"{name}.txt")), meta


def score(B: dict, dates, booster, meta) -> pd.DataFrame:
    """date, id, p for every eligible stock on `dates` (higher p = better expected 21-bar P&L rank)."""
    R = rows(B, dates, meta["features"])
    X = R[meta["features"] + ["month"]].values
    if meta.get("extra"):
        X = np.column_stack([X, pd.concat([extra_cols(B, dt, g.id.values, meta["extra"])
                                           for dt, g in R.groupby("date", sort=False)]).values])
    R["p"] = booster.predict(X)
    return R[["date", "id", "p"]]


def combine(scores: list[pd.DataFrame]) -> pd.DataFrame:
    """One list's score from its models' `score` outputs (same rows): a single model as is,
    several = the sum of their per-date percentile ranks (research/mover_15y/round3/rep3.py)."""
    if len(scores) == 1:
        return scores[0]
    out = scores[0][["date", "id"]].copy()
    out["p"] = sum(s.groupby("date").p.rank(pct=True) for s in scores)
    return out


def likely(scores: list[pd.DataFrame], within: float = 0.8, least: float = 0.25) -> pd.DataFrame:
    """Likely movers (round 4). scores: the profit models first, then as many chance models, same rows.
    p = mean chance of touching the bar, kept only when it is >= 25% and the stock is in the day's
    best 20% by profit rank (mean rank of the profit models)."""
    k = len(scores) // 2
    out = scores[k][["date", "id"]].copy()
    out["p"] = np.mean([s.p.values for s in scores[k:]], axis=0)
    ok = combine(scores[:k]).groupby("date").p.rank(pct=True) > within
    return out[ok.values & (out.p >= least).values]
