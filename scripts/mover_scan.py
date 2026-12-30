"""Daily mover paper run: BSE bhavcopy -> features -> models -> paper books -> Telegram.

Runs after the close (19:00 IST, 08:00 IST backup). For each list in LISTS it processes every
BSE bar since that list's last run through its own paper book (src/mover_book.py), then sends
the picks from the latest close: buy at the next open (or by limit order), paper only.
State: outputs/mover_book*.json.

usage: python scripts/mover_scan.py [--no-telegram]
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import mover_book as mb  # noqa: E402
from src import mover_live as ml  # noqa: E402
from top50_scorecard import _UA, BHAV_DIR, ensure_bhav  # noqa: E402

OUT = ROOT / "outputs"
DELIV_DIR = BHAV_DIR / "deliv"      # inside the bhavcopy folder so the same Actions cache keeps it
DELIV_URL = "https://www.bseindia.com/BSEDATA/gross/{d:%Y}/SCBSEALL{d:%d%m}.zip"
# One paper book and one message per list. Evidence: research/mover_15y/README.md
# (r2; "Round 3" for m1 and w1; "Round 4" for likely and dip).
LISTS = [
    {"key": "m1", "title": "1-month movers", "models": ["mover_h21", "mover_r2"], "rules": mb.M1,
     "book": "mover_book_m1.json",
     "note": "Backtest 2014–26, out of sample: ~18% of picks hit +27.5% (a random stock: 7%), +2.5%/trade after "
             "costs, worst drawdown −42%, once 3 years below its old peak."},
    {"key": "w1", "title": "1-week movers", "models": ["mover_h5", "mover_r5"], "rules": mb.W1,
     "book": "mover_book_w1.json",
     "note": "Backtest 2014–26, out of sample: ~18% of picks hit +12.6% (a random stock: 7%), +0.8%/trade after "
             "0.30% costs. Thin: at 0.90% costs almost nothing is left."},
    {"key": "r2", "title": "Mover model", "models": ["mover_r2"], "rules": mb.R2, "book": "mover_book.json",
     "note": "Backtest 2014–26, out of sample: +2.4%/trade after costs, ₹10L → ₹174L, worst drawdown −38%. "
             "Only ~11% of picks hit +27.5%; the money is in the average, so expect long losing stretches."},
    {"key": "likely", "title": "1-week likely movers", "rules": mb.LIKELY, "book": "mover_book_likely.json",
     "models": ["mover_r5", "mover_r5_s1", "mover_r5_s2", "mover_u5_s0", "mover_u5_s1", "mover_u5_s2"],
     "score": ml.likely, "deliv": True, "chance": 25, "strong": 40,
     "note": "Backtest 2014–26, out of sample: ~33% of picks hit +12.6% (a random stock: 7%), +1.8%/trade after "
             "costs. About 75 picks a year, so most days have none. 2 of 3 picks miss the target. "
             "⭐ STRONG = chance 40% or more, about 16 a year: 48% hit, +3.5%/trade (the other picks: 30%, +1.3%)."},
    {"key": "dip", "title": "1-week dip orders", "models": ["mover_h5", "mover_r5"], "rules": mb.DIP,
     "book": "mover_book_dip.json",
     "note": "Backtest 2014–26, out of sample: ~32% of filled orders gained +12.6% (the same order on any stock: ~26%), "
             "+2.3%/trade after costs. About 75 fills a year, bunched on falling days; worst drawdown −32%."},
]
WINDOW_DAYS = 600      # ~406 bars: enough for 250-bar features (research/mover_15y/parity.py)
KEEP_DAYS = 700        # CI only: drop older bhavcopies so the Actions cache stays small
STALE_DAYS = 400       # model cutoff older than this -> retrain warning (retrain each January)
MAX_MISSING = 5        # NIFTY trading days with no BSE file before the run aborts
DELIV_DAYS = 130       # ~88 bars of delivery files: the longest delivery input looks back 65


def nifty_close(start: date) -> pd.Series:
    import yfinance as yf
    df = None
    for _ in range(3):
        df = yf.download("^NSEI", start=start.isoformat(), auto_adjust=False, progress=False)
        if df is not None and len(df):
            break
    if df is None or not len(df):
        raise SystemExit("[mover] NIFTY download failed")
    c = df["Close"]
    if isinstance(c, pd.DataFrame):
        c = c.iloc[:, 0]
    c.index = pd.to_datetime(c.index).tz_localize(None).normalize()
    return c.dropna()


def fetch(today: date) -> tuple[list[Path], pd.Series, list[str]]:
    """Bhavcopies for the window, NIFTY closes, and NIFTY trading days with no BSE file."""
    start = today - timedelta(days=WINDOW_DAYS)
    nC = nifty_close(start)
    trading = {d.strftime("%Y%m%d") for d in nC.index if d.date() < today}
    hol = BHAV_DIR / ".holidays"
    if hol.exists():  # a failed download is recorded as a holiday; retry any day NIFTY traded
        h = set(hol.read_text().split())
        hol.write_text("\n".join(sorted(h - trading)))
    ensure_bhav(start, today)
    if os.environ.get("GITHUB_ACTIONS"):
        old = (today - timedelta(days=KEEP_DAYS)).strftime("%Y%m%d")
        for f in BHAV_DIR.glob("*.csv"):
            if f.stem < old:
                f.unlink()
    lo = start.strftime("%Y%m%d")
    files = sorted(f for f in BHAV_DIR.glob("*.csv") if f.stem >= lo)
    missing = sorted(trading - {f.stem for f in files})
    return files, nC, missing


def fetch_deliv(cal: pd.DatetimeIndex) -> dict:
    """Delivery rows per recent bar, downloading missing files: {bar: rows}. BSE posts them ~18:15-18:45 IST."""
    DELIV_DIR.mkdir(parents=True, exist_ok=True)
    lo = cal[-1] - pd.Timedelta(days=DELIV_DAYS)
    if os.environ.get("GITHUB_ACTIONS"):
        for f in DELIV_DIR.glob("*.zip"):
            if f.stem < f"{lo:%Y%m%d}":
                f.unlink()
    have, down = {}, 0
    for d in cal[cal >= lo]:
        f = DELIV_DIR / f"{d:%Y%m%d}.zip"
        if not f.exists() and down < 3:  # 3 network failures in a row: stop asking, a hung server must not stall the other lists
            try:
                r = requests.get(DELIV_URL.format(d=d), headers={**_UA, "Referer": "https://www.bseindia.com/"}, timeout=30)
                if r.ok and r.content[:2] == b"PK":
                    f.write_bytes(r.content)
                down = 0
            except requests.RequestException as exc:
                down += 1
                print(f"[mover] delivery file {d.date()} failed: {exc}")
            time.sleep(0.3)
        if f.exists():
            try:
                have[d] = ml.read_deliv(f)
            except Exception as exc:  # truncated download or another day's file: fetch it again next run
                print(f"[mover] delivery file {d.date()} unreadable: {exc}")
                f.unlink()
    return have


def _bars(g: pd.DataFrame) -> dict:
    return {r.id: {"open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close),
                   "f": float(r.f), "sym": r.sym} for r in g.itertuples()}


def run(today: date) -> list[dict]:
    """Advance every list's book to the latest bar; one message payload per list that had a new bar."""
    files, nC, missing = fetch(today)
    if len(missing) > MAX_MISSING:
        raise SystemExit(f"[mover] {len(missing)} BSE bhavcopies missing ({missing[:5]}...); not scoring on a gappy panel")
    B = ml.build(ml.load_bhav(files), nC)
    todo = []
    for ls in LISTS:
        path = OUT / ls["book"]
        book = json.loads(path.read_text()) if path.exists() else mb.new_book()
        last = pd.Timestamp(book["last_bar"]) if book["last_bar"] else None
        new = [d for d in B["cal"] if last is None or d > last]
        if last is None:
            new = new[-1:]                  # a fresh book starts at the latest bar
        if new:
            todo.append((ls, path, book, new))
        else:
            print(f"[mover] {ls['key']}: no new BSE bar since {book['last_bar']}")
    if not todo:
        return []
    nok = B["OK"].sum(axis=1)
    if nok.iloc[-1] < 0.5 * nok.iloc[-21:-1].median():
        raise SystemExit(f"[mover] only {nok.iloc[-1]} eligible stocks on {B['cal'][-1].date()} (usual "
                         f"{nok.iloc[-21:-1].median():.0f}); bhavcopy looks partial")
    have = {}
    if any(ls.get("deliv") for ls, *_ in todo):
        have = fetch_deliv(B["cal"])
        if not have:                     # say so in the other lists' messages instead of going silent
            missing = [*missing, "every delivery file (the likely-movers list did not run)"]
            todo = [t for t in todo if not t[0].get("deliv")]
        elif B["cal"][-1] not in have:   # not published yet: these lists take the newest bar in the next run
            print(f"[mover] no delivery file for {B['cal'][-1].date()} yet; the lists that need it wait")
            todo = [(ls, path, book, [d for d in new if d < B["cal"][-1]] if ls.get("deliv") else new)
                    for ls, path, book, new in todo]
            todo = [t for t in todo if t[3]]
        if any(ls.get("deliv") for ls, *_ in todo):
            B["Ex"] = ml.extras(B, pd.concat(have.values(), ignore_index=True))
    models = {m: ml.load_model(m) for ls, *_ in todo for m in ls["models"]}
    out = []
    for ls, path, book, new in todo:
        S = ls.get("score", ml.combine)([ml.score(B, new, *models[m]) for m in ls["models"]])
        bars = B["bars"][B["bars"].date.isin(new)]
        evs = []
        for d in new:
            bd = _bars(bars[bars.date == d])
            top = S[S.date == d].sort_values("p", ascending=False, kind="stable").head(ls["rules"].top)  # rank sums can tie
            picks = [{"id": r.id, "sym": bd[r.id]["sym"], "p": r.p, "close": bd[r.id]["close"]} for r in top.itertuples()]
            basket = 0.0 if book["bars"] == 0 else B["basket"].get(d)
            evs.append(mb.step(book, str(d.date()), bd, basket, picks, ls["rules"]))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(book, indent=1) + "\n")
        meta = min((models[m][1] for m in ls["models"]), key=lambda x: x["cutoff"])
        gaps = [str(d.date()) for d in new if d not in have] if ls.get("deliv") else []
        out.append(payload(ls, book, evs, meta, missing + [f"{d} (delivery)" for d in gaps], today))
    return out


def payload(ls: dict, book: dict, evs: list[dict], meta: dict, missing: list[str], today: date) -> dict:
    ev = evs[-1]
    closed = book["closed"]
    pos = [{"sym": p["sym"], "id": p["id"], "entry_date": p["entry_date"],
            "pnl_pct": round((p["last"] / p["entry"] - 1) * 100, 1)} for p in book["positions"]]
    age = (today - date.fromisoformat(meta["cutoff"])).days
    return {
        "list": {"key": ls["key"], "title": ls["title"], "note": ls["note"], "chance": ls.get("chance"),
                 "strong": ls.get("strong"), **asdict(ls["rules"])},
        "run_date": today.isoformat(), "bar_date": ev["date"], "bars_processed": len(evs),
        "alerts": ev["alerts"], "repeat": [p["sym"] for p in ev["repeat"]],
        "entries": [e for x in evs for e in x["entries"]], "exits": [e for x in evs for e in x["exits"]],
        "skipped": [{"sym": s["sym"], "why": s["why"]} for x in evs for s in x["skipped"]],
        "unfilled": sum(len(x["unfilled"]) for x in evs),
        "book": {"start": book["start"], "equity": book["equity"], "basket": book["basket"], "cash": book["cash"],
                 "positions": pos, "dd": ev["dd"], "excess_6m": ev["excess_6m"], "warn": ev["warn"],
                 "killed": book["killed"], "slots": ls["rules"].slots,
                 "closed": len(closed), "closed_avg": (sum(t["pnl_pct"] for t in closed) / len(closed)) if closed else None,
                 "closed_hit": (sum(t["why"] == "target" for t in closed) / len(closed)) if closed else None},
        "model": {"train_last": meta["train_last"], "cutoff": meta["cutoff"], "stale": age > STALE_DAYS},
        "missing": missing,
    }


def main(argv: list[str]) -> None:
    for data in run(date.today()):
        print(data["list"]["key"], json.dumps({k: data[k] for k in ("bar_date", "alerts", "entries", "exits")},
                                              indent=1, default=str))
        if "--no-telegram" not in argv:
            from src.telegram_alert import send_telegram_alert
            send_telegram_alert(data, mode="mover")


if __name__ == "__main__":
    main(sys.argv[1:])
