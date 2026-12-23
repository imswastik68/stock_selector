"""Mover paper book rules, live feature build, list scores, and Telegram messages."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import mover_book as mb
from src import mover_live as ml
from src.telegram_alert import _build_message, _build_midday_message, _build_mover_message

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import mover_scan as scan  # noqa: E402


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


def test_one_week_rules():
    """W1: +12.63% limit, out on the 5th bar counting the buy day, no repeat within 5 bars."""
    book = mb.new_book()
    mb.step(book, "d1", {}, 0.0, [pick("A"), pick("B")], mb.W1)
    flat = {"A": bar(100, 105, 100), "B": bar(100, 105, 100)}
    mb.step(book, "d2", flat, 0.0, [], mb.W1)
    ev = mb.step(book, "d3", {"A": bar(100, 113, 110), "B": bar(100, 112, 110)}, 0.0, [pick("A")], mb.W1)
    assert [(t["id"], t["why"], t["exit"]) for t in ev["exits"]] == [("A", "target", 112.63)]
    assert ev["alerts"] == []                       # alerted 2 bars ago
    for d in ("d4", "d5"):
        assert mb.step(book, d, flat, 0.0, [], mb.W1)["exits"] == []
    ev = mb.step(book, "d6", {"B": bar(100, 101, 97)}, 0.0, [pick("A")], mb.W1)
    assert [(t["id"], t["why"], t["exit"]) for t in ev["exits"]] == [("B", "time", 97)]
    assert ev["alerts"] == []                       # exactly 5 bars later: still blocked
    assert len(mb.step(book, "d7", {}, 0.0, [pick("A")], mb.W1)["alerts"]) == 1


def test_each_list_has_its_own_stop():
    for rules, dead in ((mb.W1, True), (mb.M1, False)):       # 20% below the peak: W1 stops, M1 does not
        book = mb.new_book()
        book["peak"] = mb.START_CASH / 0.8
        mb.step(book, "d1", {}, 0.0, [], rules)
        assert bool(book["killed"]) is dead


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


# ── lists ───────────────────────────────────────────────────────────────────

def _scores(p):
    return pd.DataFrame({"date": ["d1"] * 3 + ["d2"] * 3, "id": list("abcabc"), "p": p})


def test_combine_adds_per_date_ranks():
    a, b = _scores([1, 2, 3, 30, 20, 10]), _scores([.1, .3, .2, .1, .2, .3])
    out = ml.combine([a, b])
    assert out.p.tolist() == pytest.approx([2 / 3, 5 / 3, 5 / 3, 4 / 3, 4 / 3, 4 / 3])   # ranks within a day, scales ignored
    assert ml.combine([a]) is a                     # R2 keeps its raw score


def test_every_list_can_run():
    assert len({ls["book"] for ls in scan.LISTS}) == len({ls["key"] for ls in scan.LISTS}) == len(scan.LISTS)
    r2 = json.loads((ml.MODELS / "mover_r2.json").read_text())
    want = {"mover_r2": "pnl21", "mover_h21": "hi21", "mover_r5": "pnl5", "mover_h5": "hi5"}
    for m in {m for ls in scan.LISTS for m in ls["models"]}:
        meta = json.loads((ml.MODELS / f"{m}.json").read_text())
        assert (ml.MODELS / f"{m}.txt").exists() and meta["label"] == want[m]
        assert (meta["features"], meta["cutoff"]) == (r2["features"], r2["cutoff"])
    assert [(ls["key"], ls["rules"].hold, ls["rules"].bar_pct) for ls in scan.LISTS] == [
        ("m1", 21, 27.54), ("w1", 5, 12.63), ("r2", 21, 27.54)]


def test_run_end_to_end(tmp_path, monkeypatch):
    """Each list: own file, both of its models, own rules; a second run on the same bar does nothing."""
    D, nifty, cal = _synthetic_bhav()
    days = [D[D.date <= cal[-7]], D, D, D]           # first run stops 6 bars early, later runs see all bars
    monkeypatch.setattr(scan, "OUT", tmp_path)
    monkeypatch.setattr(scan, "fetch", lambda today: ([], nifty, []))
    monkeypatch.setattr(ml, "load_bhav", lambda files: days.pop(0))
    monkeypatch.setattr(ml, "load_model", lambda name: (name, {"cutoff": "2026-11-30", "train_last": "2026-10-23"}))
    raw = {"mover_h21": [3, 2, 1], "mover_r2": [1, 3, 2], "mover_h5": [1, 3, 2], "mover_r5": [3, 2, 1]}
    monkeypatch.setattr(ml, "score", lambda B, dates, name, meta: pd.concat(
        [pd.DataFrame({"date": d, "id": ["100", "200", "300"], "p": raw[name]}) for d in dates], ignore_index=True))
    out = scan.run(cal[-1].date())
    assert [o["list"]["key"] for o in out] == ["m1", "w1", "r2"]
    assert [[a["id"] for a in o["alerts"]] for o in out] == [   # neither model alone gives the m1 or w1 order
        ["200", "100", "300"], ["200", "100", "300"], ["200", "300", "100"]]
    assert sorted(f.name for f in tmp_path.iterdir()) == ["mover_book.json", "mover_book_m1.json", "mover_book_w1.json"]
    out = scan.run(cal[-1].date())
    assert [(o["bars_processed"], len(o["entries"]), [t["why"] for t in o["exits"]], len(o["alerts"])) for o in out] == [
        (6, 3, [], 0), (6, 3, ["time"] * 3, 3), (6, 3, [], 0)]  # only the 1-week list is out after 5 bars and signals again
    assert scan.run(cal[-1].date()) == []
    (tmp_path / "mover_book_w1.json").unlink()                  # a list added later starts alone
    assert [o["list"]["key"] for o in scan.run(cal[-1].date())] == ["w1"]


# ── Telegram ────────────────────────────────────────────────────────────────

def _payload():
    return {"list": {"key": "r2", "title": "Mover model", "note": "+2.4%/trade", **asdict(mb.R2)},
            "run_date": "2026-12-01", "bar_date": "2026-11-30", "bars_processed": 1,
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
    assert "+27.54%" in m and "trading day 21" in m and "drawdown −38%" in m and "basket −34%" in m


def test_mover_message_follows_the_list():
    p = _payload()
    p["list"] = {"key": "w1", "title": "1-week movers", "note": "thin & small", **asdict(mb.W1)}
    p["alerts"], p["repeat"], p["exits"] = [], ["AAA"], [{"sym": "BBB", "pnl_pct": -1.0, "why": "time"}]
    m = _build_mover_message(p)
    assert "1-week movers" in m and "+12.63%" in m and "trading day 5" in m and "thin &amp; small" in m
    assert "last 5 trading days" in m and "5-day window" in m and "BBB -1.0% (5 days)" in m
    assert "drawdown −17%" in m and "basket −40%" in m and "27.54" not in m and "21" not in m
    p["book"].update(warn=True, excess_6m=-0.25)
    m = _build_mover_message(p)
    assert "WATCH" in m and "-25.0%" in m and "below −24%" in m and "stop at −40% or drawdown −17%" in m


def test_mover_message_killed():
    p = _payload()
    p["book"]["killed"] = {"date": "2027-03-01", "reason": "drawdown -39% <= -38%"}
    assert "BOOK STOPPED" in _build_mover_message(p)


def test_old_scanner_messages_tagged_unproven():
    assert "UNPROVEN" in _build_message({"scan_date": "2026-11-30", "buy_watchlist": []})
    assert "UNPROVEN" in _build_message({"scan_date": "2026-11-30", "watchlist": []})
    assert "UNPROVEN" in _build_midday_message({"scan_date": "2026-11-30"})
