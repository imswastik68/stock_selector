"""Mover paper books: the research replay rules (research/mover_15y/rep15.py), one bar at a time.

Per trading bar d, in this order:
  1. open positions: apply the bar's split factor, exit at the +27.54% limit if
     the high reaches it, else at the close on the 21st bar counting the entry bar
     (R2 and the 1-month list; the 1-week list uses +12.63% and 5 bars);
  2. yesterday's picks enter at d's open (size = previous equity / 30 slots;
     skipped if cash is short, the stock did not trade, or it opened locked at
     upper circuit); an entry bar whose high reaches the limit exits the same day;
  3. mark to market, advance the EW-universe basket, check the kill switch;
  4. today's top-5 by model score become tomorrow's picks, except a stock already
     alerted within the last 21 (or 5) bars (first signal only).
Costs 0.15% per side. Prices are raw rupees; split factors keep positions continuous.

The two round-4 lists change step 2 (research/mover_15y/round4/):
  - LIKELY skips a pick that opens more than `max_gap`% above the signal close;
  - DIP places a buy limit `dip`% below the signal close, good for one bar. It fills at the open
    if that is at or below the limit, else at the limit once the low is 0.3% under it. Every
    order blocks its cash, filled or not. An order that did not fill can be placed again.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SLOTS, HOLD, BAR_PCT, COST_PCT, TOP = 30, 21, 27.54, 0.30, 5
START_CASH = 1_000_000.0
SIDE = COST_PCT / 200                     # cost per side as a fraction
# Kill switch, calibrated on the 2014-2026 walk-forward book (not a guess):
KILL_DD = -0.38          # worst backtest drawdown was -37.7%
KILL_EXCESS = -0.34      # worst 126-bar (6-month) book-minus-basket return was -34.0%
WARN_EXCESS = -0.16      # 5th percentile of that window was -15.8%
WINDOW = 126


@dataclass(frozen=True)
class Rules:
    """Numbers that differ between the paper lists; the defaults are R2's."""
    hold: int = HOLD
    bar_pct: float = BAR_PCT
    kill_dd: float = KILL_DD
    kill_excess: float = KILL_EXCESS
    warn_excess: float = WARN_EXCESS
    slots: int = SLOTS
    top: int = TOP                        # picks a day
    max_gap: float | None = None          # skip a pick that opens more than this % up
    dip: float | None = None              # buy limit this % below the signal close, next bar only


R2 = Rules()
# Round 3 lists; same calibration (worst drawdown, worst and 5th-percentile 126-bar excess), worst of 3 training seeds:
M1 = Rules(kill_dd=-0.43, kill_excess=-0.36, warn_excess=-0.16)                          # -42.1% / -35.8% / -15.5%
W1 = Rules(hold=5, bar_pct=12.63, kill_dd=-0.17, kill_excess=-0.40, warn_excess=-0.24)   # -16.3% / -39.6% / -23.7%


# Round 4 lists, 10 slots each; same calibration (round4/book4.py), worst of the seeds. They hold ~1 position on average, so
# they trail a rising basket for months: that is what the wide excess limits say.
LIKELY = Rules(hold=5, bar_pct=12.63, kill_dd=-0.21, kill_excess=-0.50, warn_excess=-0.35,   # -20.3% / -49.3% / -34.3%
               slots=10, top=3, max_gap=3.0)
DIP = Rules(hold=5, bar_pct=12.63, kill_dd=-0.33, kill_excess=-0.44, warn_excess=-0.27,      # -32.0% / -43.3% / -26.2%
            slots=10, top=10, dip=7.0)


THRU = 0.003              # a limit order counts as filled only if the price trades this far below it


def limit_price(close: float, dip: float) -> float:
    """Buy limit `dip`% under `close`, rounded down to a price every exchange tick size accepts."""
    x = close * (1 - dip / 100)
    tick = 0.05 if x < 1000 else 1.0 if x < 20000 else 5.0
    return round(math.floor(x / tick + 1e-6) * tick, 2)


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
         "pnl_pct": round((px / pos["entry"] - 1) * 100 - COST_PCT, 2), "p": pos.get("p")}
    book["closed"].append(t)
    return t


def _buy(book: dict, ev: dict, pk: dict, b: dict, date: str, size: float, px: float, rules: Rules,
         at_open: bool = True) -> None:
    """Buy `size` rupees at px. The entry bar's high can hit the target only if the buy was at the open."""
    book["cash"] -= size
    pos = {"id": pk["id"], "sym": pk["sym"], "signal_date": pk["signal_date"], "entry_date": date,
           "entry_bar": book["bars"], "entry": px, "shares": size * (1 - SIDE) / px,
           "last": b["close"] if _fin(b["close"]) else px, "p": pk["p"]}
    ev["entries"].append({"id": pk["id"], "sym": pk["sym"], "entry": px, "size": round(size, 2)})
    tgt = px * (1 + rules.bar_pct / 100)
    if at_open and _fin(b["high"]) and b["high"] >= tgt:
        ev["exits"].append(_close(book, pos, date, tgt, "target"))
    else:
        book["positions"].append(pos)


def step(book: dict, date: str, bars: dict, basket_ret: float, picks: list[dict], rules: Rules = R2) -> dict:
    """Advance the book by one bar. Mutates and returns events.

    bars:  {id: {"open","high","close","f","sym"}} raw prices of `date` (and "low" for a dip list)
    picks: today's model ranking, best first, at least the top `rules.top`:
           [{"id","sym","p","close"}]
    """
    book["bars"] += 1
    n = book["bars"]
    if book["start"] is None:
        book["start"] = date
    ev = {"date": date, "exits": [], "entries": [], "skipped": [], "alerts": [], "repeat": [], "unfilled": []}
    size = book["equity"] / rules.slots
    orders = int(book["cash"] / size + 1e-9)  # limit orders the cash can cover this morning, before today's sales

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
            tgt = pos["entry"] * (1 + rules.bar_pct / 100)
            if _fin(b["high"]) and b["high"] >= tgt:
                ev["exits"].append(_close(book, pos, date, tgt, "target"))
                continue
        if n - pos["entry_bar"] >= rules.hold - 1:
            ev["exits"].append(_close(book, pos, date, pos["last"], "time"))
            continue
        keep.append(pos)
    book["positions"] = keep

    # 2. entries from yesterday's picks
    for k, pk in enumerate(book["pending"]):
        b = bars.get(pk["id"])
        o = b["open"] if b is not None else None
        if rules.dip is not None:
            if k >= orders:
                ev["skipped"].append({**pk, "why": "no cash"})
                continue
            lim = pk["limit"] * (b["f"] if b is not None and _fin(b["f"]) else 1.0)
            if not _fin(o) or o <= 0 or not (o <= lim or (_fin(b["low"]) and b["low"] <= lim * (1 - THRU))):
                ev["unfilled"].append(pk)
                continue
            _buy(book, ev, pk, b, date, size, min(o, lim), rules, at_open=o <= lim)
            book["last_alert"][pk["id"]] = n - 1   # only a filled order starts the no-repeat window
            continue
        if not _fin(o) or o <= 0:
            ev["skipped"].append({**pk, "why": "no trade"})
            continue
        prev = pk["close"] * (b["f"] if _fin(b["f"]) else 1.0)
        if o >= b["high"] * 0.999 and b["close"] >= b["high"] * 0.999 and o / prev - 1 >= 0.019:
            ev["skipped"].append({**pk, "why": "upper circuit"})
            continue
        if rules.max_gap is not None and o / prev - 1 > rules.max_gap / 100:
            ev["skipped"].append({**pk, "why": f"opened more than {rules.max_gap:g}% up"})
            continue
        if book["cash"] < size:
            ev["skipped"].append({**pk, "why": "no cash"})
            continue
        _buy(book, ev, pk, b, date, size, o, rules)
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
        if dd <= rules.kill_dd:
            book["killed"] = {"date": date, "reason": f"drawdown {dd:.1%} <= {rules.kill_dd:.0%}"}
        elif ex is not None and ex <= rules.kill_excess:
            book["killed"] = {"date": date, "reason": f"6-month return vs basket {ex:+.1%} <= {rules.kill_excess:.0%}"}
    ev["warn"] = ex is not None and ex <= rules.warn_excess

    # 4. today's alerts -> tomorrow's entries
    for pk in picks[:rules.top]:
        last = book["last_alert"].get(pk["id"])
        if last is not None and n - last <= rules.hold:
            ev["repeat"].append(pk)
            continue
        if rules.dip is None:
            book["last_alert"][pk["id"]] = n
        a = {"id": pk["id"], "sym": pk["sym"], "p": round(float(pk["p"]), 5), "close": round(float(pk["close"]), 2),
             "signal_date": date}
        if rules.dip is not None:
            a["limit"] = limit_price(float(pk["close"]), rules.dip)
        ev["alerts"].append(a)
        if book["killed"] is None:
            book["pending"].append(a)
    book["last_alert"] = {k: v for k, v in book["last_alert"].items() if n - v <= rules.hold}
    book["last_bar"] = date
    return ev
