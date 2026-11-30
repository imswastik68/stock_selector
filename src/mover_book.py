"""R2 mover paper book: the research replay rules (research/mover_15y/rep15.py), one bar at a time.

Per trading bar d, in this order:
  1. open positions: apply the bar's split factor, exit at the +27.54% limit if
     the high reaches it, else at the close on the 21st bar counting the entry bar;
  2. yesterday's picks enter at d's open (size = previous equity / 30 slots;
     skipped if cash is short, the stock did not trade, or it opened locked at
     upper circuit); an entry bar whose high reaches the limit exits the same day;
  3. mark to market, advance the EW-universe basket, check the kill switch;
  4. today's top-5 by model score become tomorrow's picks, except a stock already
     alerted within the last 21 bars (first signal only).
Costs 0.15% per side. Prices are raw rupees; split factors keep positions continuous.
"""

from __future__ import annotations

import math

SLOTS, HOLD, BAR_PCT, COST_PCT, TOP = 30, 21, 27.54, 0.30, 5
START_CASH = 1_000_000.0
SIDE = COST_PCT / 200                     # cost per side as a fraction
# Kill switch, calibrated on the 2014-2026 walk-forward book (not a guess):
KILL_DD = -0.38          # worst backtest drawdown was -37.7%
KILL_EXCESS = -0.34      # worst 126-bar (6-month) book-minus-basket return was -34.0%
WARN_EXCESS = -0.16      # 5th percentile of that window was -15.8%
WINDOW = 126


def new_book() -> dict:
    return {"start": None, "bars": 0, "last_bar": None, "cash": START_CASH, "equity": START_CASH,
            "peak": START_CASH, "basket": START_CASH, "positions": [], "pending": [], "last_alert": {},
            "closed": [], "curve": [], "killed": None}


def _fin(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _close(book: dict, pos: dict, date: str, px: float, why: str) -> dict:
    book["cash"] += pos["shares"] * px * (1 - SIDE)
    t = {"id": pos["id"], "sym": pos["sym"], "signal_date": pos["signal_date"], "entry_date": pos["entry_date"],
         "exit_date": date, "entry": round(pos["entry"], 4), "exit": round(px, 4), "why": why,
         "pnl_pct": round((px / pos["entry"] - 1) * 100 - COST_PCT, 2)}
    book["closed"].append(t)
    return t


def step(book: dict, date: str, bars: dict, basket_ret: float, picks: list[dict]) -> dict:
    """Advance the book by one bar. Mutates and returns events.

    bars:  {id: {"open","high","close","f","sym"}} raw prices of `date`
    picks: today's model ranking, best first, at least the top 5:
           [{"id","sym","p","close"}]
    """
    book["bars"] += 1
    n = book["bars"]
    if book["start"] is None:
        book["start"] = date
    ev = {"date": date, "exits": [], "entries": [], "skipped": [], "alerts": [], "repeat": []}

    # 1. exits
    keep = []
    for pos in book["positions"]:
        b = bars.get(pos["id"])
        if b is not None:
            f = b["f"]
            if _fin(f) and f != 1.0:
                pos["entry"] *= f
                pos["shares"] /= f
                pos["last"] *= f
            if _fin(b["close"]):
                pos["last"] = b["close"]
            tgt = pos["entry"] * (1 + BAR_PCT / 100)
            if _fin(b["high"]) and b["high"] >= tgt:
                ev["exits"].append(_close(book, pos, date, tgt, "target"))
                continue
        if n - pos["entry_bar"] >= HOLD - 1:
            ev["exits"].append(_close(book, pos, date, pos["last"], "time"))
            continue
        keep.append(pos)
    book["positions"] = keep

    # 2. entries from yesterday's picks
    for pk in book["pending"]:
        b = bars.get(pk["id"])
        o = b["open"] if b is not None else None
        if not _fin(o) or o <= 0:
            ev["skipped"].append({**pk, "why": "no trade"})
            continue
        prev = pk["close"] * (b["f"] if _fin(b["f"]) else 1.0)
        if o >= b["high"] * 0.999 and b["close"] >= b["high"] * 0.999 and o / prev - 1 >= 0.019:
            ev["skipped"].append({**pk, "why": "upper circuit"})
            continue
        size = book["equity"] / SLOTS
        if book["cash"] < size:
            ev["skipped"].append({**pk, "why": "no cash"})
            continue
        sh = size * (1 - SIDE) / o
        book["cash"] -= size
        pos = {"id": pk["id"], "sym": pk["sym"], "signal_date": pk["signal_date"], "entry_date": date,
               "entry_bar": n, "entry": o, "shares": sh, "last": b["close"] if _fin(b["close"]) else o}
        ev["entries"].append({"id": pk["id"], "sym": pk["sym"], "entry": o, "size": round(size, 2)})
        if _fin(b["high"]) and b["high"] >= o * (1 + BAR_PCT / 100):
            ev["exits"].append(_close(book, pos, date, o * (1 + BAR_PCT / 100), "target"))
        else:
            book["positions"].append(pos)
    book["pending"] = []

    # 3. mark to market, basket, kill switch
    book["equity"] = book["cash"] + sum(p["shares"] * p["last"] for p in book["positions"])
    book["basket"] *= 1 + (float(basket_ret) if _fin(basket_ret) else 0.0)
    book["peak"] = max(book["peak"], book["equity"])
    book["curve"].append({"date": date, "equity": round(book["equity"], 2), "basket": round(book["basket"], 2),
                          "pos": len(book["positions"])})
    dd = book["equity"] / book["peak"] - 1
    ex = None
    if len(book["curve"]) > WINDOW:
        a, z = book["curve"][-WINDOW - 1], book["curve"][-1]
        ex = (z["equity"] / a["equity"]) - (z["basket"] / a["basket"])
    ev["dd"], ev["excess_6m"] = dd, ex
    if book["killed"] is None:
        if dd <= KILL_DD:
            book["killed"] = {"date": date, "reason": f"drawdown {dd:.1%} <= {KILL_DD:.0%}"}
        elif ex is not None and ex <= KILL_EXCESS:
            book["killed"] = {"date": date, "reason": f"6-month return vs basket {ex:+.1%} <= {KILL_EXCESS:.0%}"}
    ev["warn"] = ex is not None and ex <= WARN_EXCESS

    # 4. today's alerts -> tomorrow's entries
    for pk in picks[:TOP]:
        last = book["last_alert"].get(pk["id"])
        if last is not None and n - last <= HOLD:
            ev["repeat"].append(pk)
            continue
        book["last_alert"][pk["id"]] = n
        a = {"id": pk["id"], "sym": pk["sym"], "p": round(float(pk["p"]), 5), "close": round(float(pk["close"]), 2),
             "signal_date": date}
        ev["alerts"].append(a)
        if book["killed"] is None:
            book["pending"].append(a)
    book["last_alert"] = {k: v for k, v in book["last_alert"].items() if n - v <= HOLD}
    book["last_bar"] = date
    return ev
