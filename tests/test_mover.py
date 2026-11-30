"""R2 mover paper book rules, live feature build, and Telegram message."""

import numpy as np
import pandas as pd
import pytest

from src import mover_book as mb
from src import mover_live as ml
from src.telegram_alert import _build_message, _build_midday_message, _build_mover_message


def bar(o, h, c, f=1.0, sym="AAA"):
    return {"open": o, "high": h, "close": c, "f": f, "sym": sym}


def pick(i="A", close=100.0, p=0.9):
    return {"id": i, "sym": i, "p": p, "close": close}


def enter_a(book):
    """Signal A on bar 1, buy at 100 on bar 2."""
    mb.step(book, "d1", {}, 0.0, [pick()])
    return mb.step(book, "d2", {"A": bar(100, 105, 104)}, 0.0, [])


def test_entry_size_and_cost():
    book = mb.new_book()
    ev = enter_a(book)
    assert [e["id"] for e in ev["entries"]] == ["A"]
    pos = book["positions"][0]
    size = mb.START_CASH / mb.SLOTS
    assert pos["shares"] == pytest.approx(size * (1 - 0.0015) / 100)
    assert book["cash"] == pytest.approx(mb.START_CASH - size)
    assert book["equity"] == pytest.approx(book["cash"] + pos["shares"] * 104)


def test_target_exit_at_limit():
    book = mb.new_book()
    enter_a(book)
    sh = book["positions"][0]["shares"]
    ev = mb.step(book, "d3", {"A": bar(110, 130, 120)}, 0.0, [])
    size = mb.START_CASH / mb.SLOTS
    assert book["cash"] == pytest.approx(mb.START_CASH - size + sh * 127.54 * (1 - 0.0015))
    assert ev["exits"][0]["why"] == "target"
    assert ev["exits"][0]["exit"] == pytest.approx(127.54)
    assert ev["exits"][0]["pnl_pct"] == pytest.approx(27.24)
    assert book["positions"] == []


def test_same_bar_target_on_entry_day():
    book = mb.new_book()
    mb.step(book, "d1", {}, 0.0, [pick()])
    ev = mb.step(book, "d2", {"A": bar(100, 130, 110)}, 0.0, [])
    assert ev["exits"][0]["why"] == "target" and book["positions"] == []


def test_time_exit_on_21st_bar_including_entry():
    book = mb.new_book()
    enter_a(book)                                   # entry on bar 2
    for k in range(3, 22):                          # bars 3..21: still held
        ev = mb.step(book, f"d{k}", {"A": bar(100, 101, 99 + k / 100)}, 0.0, [])
        assert ev["exits"] == []
    ev = mb.step(book, "d22", {"A": bar(100, 101, 97)}, 0.0, [])   # 21st bar counting the entry bar
    assert ev["exits"][0]["why"] == "time" and ev["exits"][0]["exit"] == 97


def test_time_exit_uses_last_close_when_no_trade():
    book = mb.new_book()
    enter_a(book)
    for k in range(3, 22):
        mb.step(book, f"d{k}", {"A": bar(100, 101, 102)} if k < 10 else {}, 0.0, [])
    ev = mb.step(book, "d22", {}, 0.0, [])
    assert ev["exits"][0]["exit"] == 102


def test_reverse_split_is_not_a_fake_target():
    book = mb.new_book()
    enter_a(book)
    eq = book["equity"]
    ev = mb.step(book, "d3", {"A": bar(208, 210, 208, f=2.0)}, 0.0, [])   # 1:2 consolidation, price x2
    assert ev["exits"] == []
    assert book["positions"][0]["entry"] == pytest.approx(200)
    assert book["equity"] == pytest.approx(eq)


def test_first_signal_only_within_21_bars():
    book = mb.new_book()
    ev = mb.step(book, "d1", {}, 0.0, [pick()])
    assert len(ev["alerts"]) == 1
    for k in range(2, 23):                          # bars 2..22: within 21 bars of bar 1
        ev = mb.step(book, f"d{k}", {}, 0.0, [pick()])
        assert ev["alerts"] == [] and len(ev["repeat"]) == 1
    ev = mb.step(book, "d23", {}, 0.0, [pick()])
    assert len(ev["alerts"]) == 1


def test_only_top5_considered():
    book = mb.new_book()
    ev = mb.step(book, "d1", {}, 0.0, [pick(str(i)) for i in range(8)])
    assert [a["id"] for a in ev["alerts"]] == ["0", "1", "2", "3", "4"]


def test_upper_circuit_open_is_skipped():
    book = mb.new_book()
    mb.step(book, "d1", {}, 0.0, [pick()])
    ev = mb.step(book, "d2", {"A": bar(110, 110, 110)}, 0.0, [])
    assert ev["entries"] == [] and ev["skipped"][0]["why"] == "upper circuit"


def test_no_cash_skips_entry():
    book = mb.new_book()
    mb.step(book, "d1", {}, 0.0, [pick()])
    book["cash"] = 100.0
    ev = mb.step(book, "d2", {"A": bar(100, 105, 104)}, 0.0, [])
    assert ev["entries"] == [] and ev["skipped"][0]["why"] == "no cash"


def test_kill_on_drawdown_stops_new_buys():
    book = mb.new_book()
    book["peak"] = 2 * mb.START_CASH                # equity 10L vs peak 20L = -50%
    ev = mb.step(book, "d1", {}, 0.0, [pick()])
    assert book["killed"] and "drawdown" in book["killed"]["reason"]
    assert len(ev["alerts"]) == 1 and book["pending"] == []


def test_kill_on_6m_excess_vs_basket():
    book = mb.new_book()
    book["curve"] = [{"date": "d0", "equity": mb.START_CASH, "basket": mb.START_CASH / 2, "pos": 0}] + \
        [{"date": "x", "equity": mb.START_CASH, "basket": mb.START_CASH, "pos": 0}] * (mb.WINDOW - 1)
    mb.step(book, "d1", {}, 0.0, [])                 # book flat, basket doubled over 126 bars
    assert book["killed"] and "basket" in book["killed"]["reason"]


def test_no_kill_on_normal_day():
    book = mb.new_book()
    enter_a(book)
    assert book["killed"] is None


def test_basket_accepts_numpy_float32():
    book = mb.new_book()
    mb.step(book, "d1", {}, np.float32(0.01), [])
    assert book["basket"] == pytest.approx(mb.START_CASH * 1.01)


# ── live feature build ──────────────────────────────────────────────────────

def _synthetic_bhav(days=300, split_at=200):
    cal = pd.bdate_range("2025-01-01", periods=days)
    rng = np.random.default_rng(0)
    rows = []
    for k, sid in enumerate(["100", "200", "300"]):
        px = 100 * np.cumprod(1 + rng.normal(0, 0.01, days))
        if sid == "100":
            px[split_at:] /= 2                          # 2:1 split, prev close NOT adjusted by the exchange
        prev = np.r_[px[0], px[:-1]]
        for t, d in enumerate(cal):
            rows.append({"date": d, "id": sid, "grp": "A", "sym": f"S{sid}", "open": px[t], "high": px[t] * 1.01,
                         "low": px[t] * 0.99, "close": px[t], "prev": prev[t], "vol": 1e5, "tov": 5e7})
    D = pd.DataFrame(rows)
    nifty = pd.Series(np.linspace(20000, 22000, days), index=cal)
    return D.sort_values(["id", "date"]).reset_index(drop=True), nifty, cal


def test_build_adjusts_split_and_ranks_per_date():
    D, nifty, cal = _synthetic_bhav()
    B = ml.build(D, nifty)
    r1 = B["Fe"]["r1"]["100"]
    assert abs(r1.iloc[200]) < 0.05                   # the split day is not a -50% return
    assert B["bars"].query("id == '100'").f.iloc[200] == pytest.approx(0.5, rel=0.05)
    feats = list(B["Fe"]) + ml.MKT
    R = ml.rows(B, [cal[-1]], feats)
    assert len(R) == 3 and R.r1.between(0, 1).all() and (R.month == cal[-1].month).all()
    assert R.nifty_r20.iloc[0] == pytest.approx(nifty.iloc[-1] / nifty.iloc[-21] - 1, rel=1e-4)


# ── Telegram ────────────────────────────────────────────────────────────────

def _payload():
    return {"run_date": "2026-12-01", "bar_date": "2026-11-30", "bars_processed": 1,
            "alerts": [{"id": "500325", "sym": "R&D<X>", "p": 0.6, "close": 1234.5, "signal_date": "2026-11-30"}],
            "repeat": [], "entries": [{"sym": "AAA", "entry": 100.0, "size": 33333.0}],
            "exits": [{"sym": "BBB", "pnl_pct": 27.24, "why": "target"}], "skipped": [],
            "book": {"start": "2026-11-28", "equity": 1.01e6, "basket": 1.0e6, "cash": 5e5, "positions": [],
                     "dd": -0.01, "excess_6m": None, "warn": False, "killed": None, "slots": 30,
                     "closed": 1, "closed_avg": 27.24, "closed_hit": 1.0},
            "model": {"train_last": "2026-10-23", "cutoff": "2026-11-30", "stale": False}, "missing": []}


def test_mover_message_renders_and_escapes():
    m = _build_mover_message(_payload())
    assert "PAPER" in m and "R&amp;D&lt;X&gt;" in m and "500325" in m
    assert "BBB +27.2% (target)" in m and "Kill switch: OK" in m


def test_mover_message_killed():
    p = _payload()
    p["book"]["killed"] = {"date": "2027-03-01", "reason": "drawdown -39% <= -38%"}
    assert "BOOK STOPPED" in _build_mover_message(p)


def test_old_scanner_messages_tagged_unproven():
    assert "UNPROVEN" in _build_message({"scan_date": "2026-11-30", "buy_watchlist": []})
    assert "UNPROVEN" in _build_message({"scan_date": "2026-11-30", "watchlist": []})
    assert "UNPROVEN" in _build_midday_message({"scan_date": "2026-11-30"})
