"""Mover paper book rules, live feature build, list scores, and Telegram messages."""

import io
import json
import sys
import zipfile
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


# ── dip orders and the opening-gap skip (round 4) ───────────────────────────

def lbar(o, h, lo, c, f=1.0):
    return {**bar(o, h, c, f), "low": lo}


def dip_day2(b, book=None):
    """Order A on bar 1 (close 100 -> limit 93), then bar 2."""
    book = book or mb.new_book()
    ev = mb.step(book, "d1", {}, 0.0, [pick()], mb.DIP)
    assert ev["alerts"][0]["limit"] == 93.0 and book["last_alert"] == {}
    return book, mb.step(book, "d2", {"A": b} if b else {}, 0.0, [pick()], mb.DIP)


def test_dip_fills_at_the_limit_during_the_day():
    book, ev = dip_day2(lbar(99, 120, 92, 95))          # the high may have come before the fill: no exit today
    assert ev["entries"][0]["entry"] == 93.0 and ev["exits"] == [] and ev["unfilled"] == []
    assert book["cash"] == pytest.approx(mb.START_CASH * 0.9)
    assert ev["alerts"] == [] and [x["id"] for x in ev["repeat"]] == ["A"]      # bought, so not ordered again
    ev = mb.step(book, "d3", {"A": lbar(95, 105, 94, 100)}, 0.0, [], mb.DIP)
    assert ev["exits"][0]["why"] == "target" and ev["exits"][0]["exit"] == pytest.approx(93 * 1.1263, abs=1e-3)


def test_dip_fills_at_a_lower_open_and_can_hit_the_same_day():
    _, ev = dip_day2(lbar(90, 102, 89, 100))
    assert ev["entries"][0]["entry"] == 90 and ev["exits"][0]["why"] == "target"


def test_dip_near_miss_is_not_a_fill_and_is_ordered_again():
    for b in (lbar(99, 101, 92.9, 98), None):           # touched, but not 0.3% below the limit; or did not trade
        book, ev = dip_day2(b)
        assert ev["entries"] == [] and [x["id"] for x in ev["unfilled"]] == ["A"] and ev["skipped"] == []
        assert book["cash"] == mb.START_CASH and [x["id"] for x in ev["alerts"]] == ["A"]


def test_dip_no_repeat_for_5_bars_after_a_fill():
    book, _ = dip_day2(lbar(99, 100, 92, 95))
    seen = [bool(mb.step(book, f"d{k}", {"A": lbar(95, 96, 94, 95)}, 0.0, [pick(close=95)], mb.DIP)["alerts"])
            for k in range(3, 9)]
    assert seen == [False] * 4 + [True] * 2             # signal bar 1 filled: bars 2-6 blocked, free again on bar 7


def test_dip_orders_block_cash_even_unfilled():
    book, _ = dip_day2(lbar(99, 100, 92, 95))           # one slot used, cash for 9 more orders
    names = [str(i) for i in range(12)]
    ev = mb.step(book, "d3", {"A": lbar(95, 96, 91, 92)}, 0.0, [pick(i) for i in names], mb.DIP)
    assert [a["id"] for a in ev["alerts"]] == names[:10]
    ev = mb.step(book, "d4", {"A": lbar(110, 110, 100, 105), **{i: lbar(99, 99, 90, 95) for i in names}}, 0.0, [], mb.DIP)
    assert len(ev["entries"]) == 9 and ev["exits"][0]["why"] == "target"        # today's sale cannot fund this morning's order
    assert [(x["id"], x["why"]) for x in ev["skipped"]] == [("9", "no cash")]


def test_dip_limit_follows_a_split():
    _, ev = dip_day2(lbar(49, 50, 48, 49, f=0.5))       # 1:2 split: limit 93 -> 46.5, not touched
    assert ev["entries"] == [] and len(ev["unfilled"]) == 1
    _, ev = dip_day2(lbar(49, 50, 46, 47, f=0.5))
    assert ev["entries"][0]["entry"] == pytest.approx(46.5)


def test_limit_price_is_a_valid_tick_and_never_above():
    assert [mb.limit_price(c, 7) for c in (100, 33.33, 999.9, 1500, 30000)] == [93.0, 30.95, 929.9, 1395.0, 27900.0]
    for c in np.random.default_rng(0).uniform(20, 40000, 500):
        assert 0 <= c * 0.93 - mb.limit_price(c, 7) < 5.01


def test_gap_skip_only_for_the_likely_list():
    for rules, bought in ((mb.LIKELY, False), (mb.W1, True)):
        book = mb.new_book()
        mb.step(book, "d1", {}, 0.0, [pick()], rules)
        ev = mb.step(book, "d2", {"A": bar(103.5, 106, 104)}, 0.0, [pick()], rules)
        assert bool(ev["entries"]) is bought and len(ev["repeat"]) == 1         # skipped, and still not re-alerted
        assert [x["why"] for x in ev["skipped"]] == ([] if bought else ["opened more than 3% up"])
    book = mb.new_book()
    mb.step(book, "d1", {}, 0.0, [pick()], mb.LIKELY)
    ev = mb.step(book, "d2", {"A": bar(102.9, 106, 104)}, 0.0, [], mb.LIKELY)
    assert ev["entries"][0]["size"] == mb.START_CASH / 10


def test_each_trade_keeps_its_score():
    book = mb.new_book()
    enter_a(book)
    assert book["positions"][0]["p"] == 0.9
    book["positions"].append({k: v for k, v in book["positions"][0].items() if k != "p"} | {"id": "B"})   # bought before this field existed
    mb.step(book, "d3", {i: bar(110, 130, 120) for i in "AB"}, 0.0, [])
    assert [(t["id"], t["p"]) for t in book["closed"]] == [("A", 0.9), ("B", None)]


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


def _deliv(D):
    rng = np.random.default_rng(1)
    return pd.DataFrame({"date": D.date, "id": D.id, "dq": D.vol * rng.uniform(.2, .8, len(D)), "dv": D.tov * .5, "vol": D.vol})


def test_extras_use_no_future_data():
    D, nifty, cal = _synthetic_bhav(330)
    D["ntx"] = np.random.default_rng(2).integers(100, 900, len(D)).astype(float)
    D["vol"] *= np.random.default_rng(3).uniform(.5, 2, len(D))
    Q, t = _deliv(D), cal[300]
    names = ["dp1", "dz", "dvr5", "dpacc", "ats5", "ntr5", "on120", "disc250", "beta250", "ivol60", "skew60", "seas1", "uc20",
             "pvcorr", "max5", "totr", "x_r20", "x_beta250", "m_atr", "m_disp5", "m_up1", "m_up5", "m_up21", "m_atr_tr"]
    got = []
    for last in (cal[-1], t):                       # with and without the 29 bars after t
        B = ml.build(D[D.date <= last], nifty[:last])
        B["Ex"] = ml.extras(B, Q[Q.date <= last])
        got.append(ml.extra_cols(B, t, ["100", "200", "300"], names))
    assert got[1].notna().all().all() and list(got[0]) == names
    np.testing.assert_allclose(got[0].values, got[1].values, rtol=2e-3, atol=1e-5)


def _deliv_zip(day="23122026", vol="100"):
    f = io.BytesIO()
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("SCBSEALL2312.TXT", "DATE|SCRIP CODE|DELIVERY QTY|DELIVERY VAL|DAY`S VOLUME|DAY`S TURNOVER|DELV. PER.\n"
                                       f"{day}|500002|40|4000|{vol}|10000|40.00\n")
    return f.getvalue()


def test_fetch_deliv_keeps_only_the_right_days_file(tmp_path, monkeypatch):
    cal = pd.DatetimeIndex(["2026-12-21", "2026-12-22", "2026-12-23"])
    body = {"2112": b"<html>not found</html>", "2212": _deliv_zip("21122026"), "2312": _deliv_zip()}
    asked = []

    class R:
        ok = True

        def __init__(self, url):
            asked.append(url[-8:-4])
            self.content = body[url[-8:-4]]
    monkeypatch.setattr(scan, "DELIV_DIR", tmp_path / "deliv")
    monkeypatch.setattr(scan.time, "sleep", lambda s: None)
    monkeypatch.setattr(scan.requests, "get", lambda url, **k: R(url))
    have = scan.fetch_deliv(cal)
    assert list(have) == [cal[2]] and [f.name for f in (tmp_path / "deliv").iterdir()] == ["20261223.zip"]
    q = have[cal[2]].iloc[0]
    assert (q.id, q.dq, q.dv, q.vol) == ("500002", 40, 4000, 100)
    asked.clear()
    scan.fetch_deliv(cal)
    assert asked == ["2112", "2212"]                # only what is still missing


def test_fetch_deliv_gives_up_on_a_hung_server(tmp_path, monkeypatch):
    asked = []

    def hang(url, **k):
        asked.append(url)
        raise scan.requests.Timeout("no answer")
    monkeypatch.setattr(scan, "DELIV_DIR", tmp_path / "deliv")
    monkeypatch.setattr(scan.time, "sleep", lambda s: None)
    monkeypatch.setattr(scan.requests, "get", hang)
    assert scan.fetch_deliv(pd.bdate_range("2026-09-01", "2026-12-23")) == {} and len(asked) == 3


# ── lists ───────────────────────────────────────────────────────────────────

def _scores(p):
    return pd.DataFrame({"date": ["d1"] * 3 + ["d2"] * 3, "id": list("abcabc"), "p": p})


def test_combine_adds_per_date_ranks():
    a, b = _scores([1, 2, 3, 30, 20, 10]), _scores([.1, .3, .2, .1, .2, .3])
    out = ml.combine([a, b])
    assert out.p.tolist() == pytest.approx([2 / 3, 5 / 3, 5 / 3, 4 / 3, 4 / 3, 4 / 3])   # ranks within a day, scales ignored
    assert ml.combine([a]) is a                     # R2 keeps its raw score


def test_likely_needs_profit_rank_and_chance():
    ids = [f"s{i}" for i in range(10)]
    t = lambda p: pd.DataFrame({"date": "d1", "id": ids, "p": p})     # noqa: E731
    up = list(range(10))
    a, b = [0.9] * 8 + [0.30, 0.20], [0.9] * 8 + [0.24, 0.28]          # s8 and s9 are the best 20% by profit
    out = ml.likely([t(up), t(up), t(a), t(b)])
    assert out.id.tolist() == ["s8"] and out.p.iloc[0] == pytest.approx(0.27)   # s9: mean chance 24%


def test_every_list_can_run():
    assert len({ls["book"] for ls in scan.LISTS}) == len({ls["key"] for ls in scan.LISTS}) == len(scan.LISTS)
    r2 = json.loads((ml.MODELS / "mover_r2.json").read_text())
    want = {"mover_r2": "pnl21", "mover_h21": "hi21", "mover_r5": "pnl5", "mover_h5": "hi5",
            "mover_r5_s1": "pnl5", "mover_r5_s2": "pnl5", **{f"mover_u5_s{k}": "up5" for k in range(3)}}
    for m in {m for ls in scan.LISTS for m in ls["models"]}:
        meta = json.loads((ml.MODELS / f"{m}.json").read_text())
        assert (ml.MODELS / f"{m}.txt").exists() and meta["label"] == want[m]
        assert (meta["features"], meta["cutoff"]) == (r2["features"], r2["cutoff"])
        assert meta["params"]["random_state"] == int(m[-1] if "_s" in m else 0)
        assert ml.load_model(m)[0].num_feature() == 32 + len(meta.get("extra", []))
    assert [(ls["key"], ls["rules"].hold, ls["rules"].bar_pct) for ls in scan.LISTS] == [
        ("m1", 21, 27.54), ("w1", 5, 12.63), ("r2", 21, 27.54), ("likely", 5, 12.63), ("dip", 5, 12.63)]


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    """scan.run on synthetic bars with fake model scores. days: bars each run sees; late: newest delivery file missing."""
    D, nifty, cal = _synthetic_bhav()
    st = {"days": [], "late": False, "D": D, "cal": cal, "out": tmp_path}
    raw = {"mover_h21": [3, 2, 1], "mover_r2": [1, 3, 2], "mover_h5": [1, 3, 2], "mover_r5": [3, 2, 1],
           "mover_r5_s1": [3, 2, 1], "mover_r5_s2": [1, 2, 3],
           "mover_u5_s0": [.2, .9, .9], "mover_u5_s1": [.3, .9, .9], "mover_u5_s2": [.4, .9, .9]}
    monkeypatch.setattr(scan, "OUT", tmp_path)
    monkeypatch.setattr(scan, "fetch", lambda today: ([], nifty, []))
    monkeypatch.setattr(scan, "fetch_deliv", lambda c: {d: pd.DataFrame() for d in (c[:-1] if st["late"] else c)})
    monkeypatch.setattr(ml, "extras", lambda B, Q: {})
    monkeypatch.setattr(ml, "load_bhav", lambda files: st["days"].pop(0))
    monkeypatch.setattr(ml, "load_model", lambda name: (name, {"cutoff": "2026-11-30", "train_last": "2026-10-23"}))
    monkeypatch.setattr(ml, "score", lambda B, dates, name, meta: pd.concat(
        [pd.DataFrame({"date": d, "id": ["100", "200", "300"], "p": raw[name]}) for d in dates], ignore_index=True))
    return st


def test_run_end_to_end(fake_run):
    """Each list: own file, all of its models, own rules; a second run on the same bar does nothing."""
    D, cal, out_dir = fake_run["D"], fake_run["cal"], fake_run["out"]
    fake_run["days"] = [D[D.date <= cal[-7]], D, D, D]   # first run stops 6 bars early, later runs see all bars
    out = scan.run(cal[-1].date())
    assert [o["list"]["key"] for o in out] == ["m1", "w1", "r2", "likely", "dip"]
    assert [[a["id"] for a in o["alerts"]] for o in out] == [   # neither model alone gives the m1 or w1 order
        ["200", "100", "300"], ["200", "100", "300"], ["200", "300", "100"], ["100"], ["200", "100", "300"]]
    assert out[3]["alerts"][0]["p"] == pytest.approx(0.3) and "limit" not in out[3]["alerts"][0]
    a = out[4]["alerts"][0]
    assert a["limit"] == mb.limit_price(a["close"], 7) and [o["book"]["slots"] for o in out] == [30, 30, 30, 10, 10]
    assert sorted(f.name for f in out_dir.iterdir()) == [
        "mover_book.json", "mover_book_dip.json", "mover_book_likely.json", "mover_book_m1.json", "mover_book_w1.json"]
    out = scan.run(cal[-1].date())
    assert [(o["bars_processed"], len(o["entries"]), [t["why"] for t in o["exits"]], len(o["alerts"]), o["unfilled"])
            for o in out] == [(6, 3, [], 0, 0), (6, 3, ["time"] * 3, 3, 0), (6, 3, [], 0, 0),   # only the 1-week lists are out
                              (6, 1, ["time"], 1, 0), (6, 0, [], 3, 18)]                        # after 5 bars and signal again
    assert scan.run(cal[-1].date()) == []
    (out_dir / "mover_book_w1.json").unlink()                   # a list added later starts alone
    assert [o["list"]["key"] for o in scan.run(cal[-1].date())] == ["w1"]


def test_run_waits_for_the_delivery_file(fake_run, monkeypatch):
    D, cal = fake_run["D"], fake_run["cal"]
    fake_run["days"] = [D[D.date <= cal[-3]], D[D.date <= cal[-2]], D, D]
    assert len(scan.run(cal[-1].date())) == 5
    fake_run["late"] = True
    assert [o["list"]["key"] for o in scan.run(cal[-1].date())] == ["m1", "w1", "r2", "dip"]   # file not out yet
    monkeypatch.setattr(scan, "fetch_deliv", lambda c: {d: pd.DataFrame() for d in c[:-2]})  # it never came, nor did the next one
    out = {o["list"]["key"]: o for o in scan.run(cal[-1].date())}
    assert len(out) == 5 and out["likely"]["bar_date"] == str(cal[-2].date())   # the older bar goes ahead, with a warning
    assert out["likely"]["missing"] == [f"{cal[-2].date()} (delivery)"] and out["dip"]["missing"] == []
    monkeypatch.setattr(scan, "fetch_deliv", lambda c: {d: pd.DataFrame() for d in c})
    assert [(o["list"]["key"], o["bar_date"], o["missing"]) for o in scan.run(cal[-1].date())] == [
        ("likely", str(cal[-1].date()), [])]
    fake_run["days"] = [D]
    for f in fake_run["out"].iterdir():
        f.unlink()
    monkeypatch.setattr(scan, "fetch_deliv", lambda c: {})      # BSE blocks them all: the other lists say so
    out = scan.run(cal[-1].date())
    assert [o["list"]["key"] for o in out] == ["m1", "w1", "r2", "dip"] and "did not run" in out[0]["missing"][0]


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


def _list_payload(key, **kw):
    ls = next(x for x in scan.LISTS if x["key"] == key)
    p = _payload()
    p["list"] = {"key": key, "title": ls["title"], "note": ls["note"], "chance": ls.get("chance"),
                 "strong": ls.get("strong"), **asdict(ls["rules"])}
    p.update(kw)
    return p


def test_dip_message_gives_the_limit_price():
    a = {"id": "500325", "sym": "AAA", "p": 1.9, "close": 100.0, "limit": 93.0, "signal_date": "2026-12-23"}
    m = _build_mover_message(_list_payload("dip", alerts=[a], unfilled=9, repeat=["CCC"]))
    assert "Orders for the next day (1)" in m and "last close <code>₹100.00</code> → buy limit <b>₹93.00</b>" in m
    assert "7% below the last close" in m and "+12.63% from your buy price" in m and "did not fill: 9" in m
    assert "not re-ordered" in m and "chance" not in m.split("Kill switch")[0]


def test_likely_message_shows_the_chance_and_the_skip_rule():
    a = {"id": "500325", "sym": "AAA", "p": 0.314, "close": 100.0, "signal_date": "2026-12-23"}
    m = _build_mover_message(_list_payload("likely", alerts=[a]))
    assert "chance 31%" in m and "skip one that opens more than 3% above" in m and "limit <b>" not in m
    assert "no stock reached a 25% chance" in _build_mover_message(_list_payload("likely", alerts=[]))
    assert "already alerted" in _build_mover_message(_list_payload("likely", alerts=[], repeat=["AAA"]))


def test_only_picks_with_a_40_percent_chance_are_marked_strong():
    a = [{"id": "500325", "sym": s, "p": p, "close": 100.0, "signal_date": "2026-12-23"} for s, p in (("AAA", 0.4), ("BBB", 0.3999))]
    row = {s: next(r for r in _build_mover_message(_list_payload("likely", alerts=a)).split("\n") if s in r) for s in ("AAA", "BBB")}
    assert "chance 40% ⭐ <b>STRONG</b>" in row["AAA"] and row["BBB"].endswith("chance 39%")
    for key in ("m1", "w1", "r2", "dip"):                       # their score is a rank, not a chance
        assert "STRONG" not in _build_mover_message(_list_payload(key, alerts=[{**a[0], "p": 1.9, "limit": 93.0}]))


def test_mover_message_killed():
    p = _payload()
    p["book"]["killed"] = {"date": "2027-03-01", "reason": "drawdown -39% <= -38%"}
    assert "BOOK STOPPED" in _build_mover_message(p)


def test_old_scanner_messages_tagged_unproven():
    assert "UNPROVEN" in _build_message({"scan_date": "2026-11-30", "buy_watchlist": []})
    assert "UNPROVEN" in _build_message({"scan_date": "2026-11-30", "watchlist": []})
    assert "UNPROVEN" in _build_midday_message({"scan_date": "2026-11-30"})
