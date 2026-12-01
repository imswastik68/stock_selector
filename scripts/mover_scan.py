"""Daily R2 mover paper run: BSE bhavcopy -> features -> model -> paper book -> Telegram.

Runs after the close (19:00 IST, 08:00 IST backup). Processes every BSE bar since the last run
through the paper book (src/mover_book.py), then sends the top-5 picks from the
latest close: buy at the next open, paper only. State: outputs/mover_book.json.

usage: python scripts/mover_scan.py [--no-telegram]
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import mover_book as mb  # noqa: E402
from src import mover_live as ml  # noqa: E402
from top50_scorecard import BHAV_DIR, ensure_bhav  # noqa: E402

BOOK_PATH = ROOT / "outputs" / "mover_book.json"
WINDOW_DAYS = 600      # ~406 bars: enough for 250-bar features (research/mover_15y/parity.py)
KEEP_DAYS = 700        # CI only: drop older bhavcopies so the Actions cache stays small
STALE_DAYS = 400       # model cutoff older than this -> retrain warning (retrain each January)
MAX_MISSING = 5        # NIFTY trading days with no BSE file before the run aborts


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


def _bars(g: pd.DataFrame) -> dict:
    return {r.id: {"open": float(r.open), "high": float(r.high), "close": float(r.close), "f": float(r.f),
                   "sym": r.sym} for r in g.itertuples()}


def run(today: date) -> dict | None:
    files, nC, missing = fetch(today)
    if len(missing) > MAX_MISSING:
        raise SystemExit(f"[mover] {len(missing)} BSE bhavcopies missing ({missing[:5]}...); not scoring on a gappy panel")
    B = ml.build(ml.load_bhav(files), nC)
    booster, meta = ml.load_model()
    book = json.loads(BOOK_PATH.read_text()) if BOOK_PATH.exists() else mb.new_book()
    last = pd.Timestamp(book["last_bar"]) if book["last_bar"] else None
    new = [d for d in B["cal"] if last is None or d > last]
    if last is None:
        new = new[-1:]                      # a fresh book starts at the latest bar
    if not new:
        print(f"[mover] no new BSE bar since {book['last_bar']}")
        return None
    nok = B["OK"].sum(axis=1)
    if nok.iloc[-1] < 0.5 * nok.iloc[-21:-1].median():
        raise SystemExit(f"[mover] only {nok.iloc[-1]} eligible stocks on {B['cal'][-1].date()} (usual "
                         f"{nok.iloc[-21:-1].median():.0f}); bhavcopy looks partial")
    S = ml.score(B, new, booster, meta)
    bars = B["bars"][B["bars"].date.isin(new)]
    evs = []
    for d in new:
        bd = _bars(bars[bars.date == d])
        top = S[S.date == d].sort_values("p", ascending=False).head(mb.TOP)
        picks = [{"id": r.id, "sym": bd[r.id]["sym"], "p": r.p, "close": bd[r.id]["close"]} for r in top.itertuples()]
        basket = 0.0 if book["bars"] == 0 else B["basket"].get(d)
        evs.append(mb.step(book, str(d.date()), bd, basket, picks))
    BOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    BOOK_PATH.write_text(json.dumps(book, indent=1) + "\n")
    return payload(book, evs, meta, missing, today)


def payload(book: dict, evs: list[dict], meta: dict, missing: list[str], today: date) -> dict:
    ev = evs[-1]
    closed = book["closed"]
    pos = [{"sym": p["sym"], "id": p["id"], "entry_date": p["entry_date"],
            "pnl_pct": round((p["last"] / p["entry"] - 1) * 100, 1)} for p in book["positions"]]
    age = (today - date.fromisoformat(meta["cutoff"])).days
    return {
        "run_date": today.isoformat(), "bar_date": ev["date"], "bars_processed": len(evs),
        "alerts": ev["alerts"], "repeat": [p["sym"] for p in ev["repeat"]],
        "entries": [e for x in evs for e in x["entries"]], "exits": [e for x in evs for e in x["exits"]],
        "skipped": [{"sym": s["sym"], "why": s["why"]} for x in evs for s in x["skipped"]],
        "book": {"start": book["start"], "equity": book["equity"], "basket": book["basket"], "cash": book["cash"],
                 "positions": pos, "dd": ev["dd"], "excess_6m": ev["excess_6m"], "warn": ev["warn"],
                 "killed": book["killed"], "slots": mb.SLOTS,
                 "closed": len(closed), "closed_avg": (sum(t["pnl_pct"] for t in closed) / len(closed)) if closed else None,
                 "closed_hit": (sum(t["why"] == "target" for t in closed) / len(closed)) if closed else None},
        "model": {"train_last": meta["train_last"], "cutoff": meta["cutoff"], "stale": age > STALE_DAYS},
        "missing": missing,
    }


def main(argv: list[str]) -> None:
    data = run(date.today())
    if data is None:
        return
    print(json.dumps({k: data[k] for k in ("bar_date", "alerts", "entries", "exits")}, indent=1, default=str))
    if "--no-telegram" not in argv:
        from src.telegram_alert import send_telegram_alert
        send_telegram_alert(data, mode="mover")


if __name__ == "__main__":
    main(sys.argv[1:])
