"""
Offline tests for scripts/backtest_events.py -- the historical event-signal
backtest (delivery/SAST/bulk-deal). No network calls: the delivery-surge
formula, cache loader, resumability, baseline sampler, and verdict/weight
logic are all exercised directly against synthetic/fixture data.
"""

from __future__ import annotations

import gzip
import json
from datetime import date, timedelta
from unittest import mock

import pandas as pd

import backtest_events as be


# ── delivery surge formula (must match src.data.delivery's live semantics) ──

def test_delivery_surge_formula_matches_live_constants():
    """Replicates collect_delivery_events' per-ticker surge check inline,
    against the SAME imported constants the live scorer/delivery.py use --
    a signal fires iff today >= 50% AND spike vs prior-4-avg >= 10pp."""
    today_pct = 55.0
    prior = [40.0, 42.0, 41.0, 43.0]  # avg = 41.5
    spike = today_pct - sum(prior) / len(prior)
    fires = today_pct >= be._MIN_DELIVERY_PCT and spike >= be._MIN_DELIVERY_SPIKE
    assert fires is True

    # Below the absolute floor -- must not fire even with a huge spike
    today_pct2 = 49.0
    prior2 = [5.0, 5.0, 5.0, 5.0]
    spike2 = today_pct2 - sum(prior2) / len(prior2)
    fires2 = today_pct2 >= be._MIN_DELIVERY_PCT and spike2 >= be._MIN_DELIVERY_SPIKE
    assert fires2 is False  # spike is huge but today_pct < 50 floor


def test_collect_delivery_events_missing_ticker_day_treated_as_zero(tmp_path, monkeypatch):
    """A ticker absent from a given day's bhavcopy must count as 0.0 delivery%
    for that day (delivery.py:127 semantics), not be skipped from the
    trailing-average calculation entirely."""
    bhav_dir = tmp_path / "bhavcopy"
    bhav_dir.mkdir()
    monkeypatch.setattr(be, "BHAV_CACHE", bhav_dir)
    monkeypatch.setattr(be, "MIN_BHAV_DAYS", 6)  # fixture only has 6 days

    days = [date(2026, 1, i) for i in range(1, 7)]
    # FOO.NS present every day at low%, absent on day 5 (should count as 0.0
    # there), then present again on day 6 with a spike -- since day 6's prior-4
    # window (days 2-5) includes the 0.0 for day 5, the average is pulled down,
    # which would make the spike condition easier to satisfy incorrectly if
    # the missing day were instead excluded from the average.
    data_by_day = {
        days[0]: {"FOO": 20.0}, days[1]: {"FOO": 20.0}, days[2]: {"FOO": 20.0},
        days[3]: {"FOO": 20.0}, days[4]: {},  # FOO absent -> 0.0
        days[5]: {"FOO": 55.0},
    }
    for d, tickers in data_by_day.items():
        with gzip.open(be._bhav_path(d), "wt") as f:
            f.write("SYMBOL,DELIV_PER\n")
            for sym, pct in tickers.items():
                f.write(f"{sym},{pct}\n")

    with mock.patch.object(be, "trading_days", return_value=days):
        events, reason = be.collect_delivery_events(weeks=1, skip_download=True)

    assert reason is None
    # prior-4 avg for day 6 = (20+20+20+0)/4 = 15.0; spike = 55-15 = 40 >= 10
    assert (days[5], "FOO.NS") in events


def test_load_bhavcopy_skips_dash_values_and_strips_symbol_whitespace(tmp_path, monkeypatch):
    bhav_dir = tmp_path / "bhavcopy"
    bhav_dir.mkdir()
    monkeypatch.setattr(be, "BHAV_CACHE", bhav_dir)

    d = date(2026, 1, 1)
    with gzip.open(be._bhav_path(d), "wt") as f:
        f.write("SYMBOL,DELIV_PER\n")
        f.write(" FOO ,60.5\n")   # stray whitespace around symbol
        f.write("BAR,-\n")        # "-" placeholder for missing data -- must be skipped

    result = be._load_bhavcopy(d)
    assert result == {"FOO.NS": 60.5}  # BAR excluded, FOO's symbol stripped


# ── resumability: cached/miss dates must never trigger a network call ──────

def test_download_bhavcopy_skips_dates_already_cached_or_missed(tmp_path, monkeypatch):
    bhav_dir = tmp_path / "bhavcopy"
    bhav_dir.mkdir()
    monkeypatch.setattr(be, "BHAV_CACHE", bhav_dir)

    d1, d2 = date(2026, 1, 1), date(2026, 1, 2)
    with gzip.open(be._bhav_path(d1), "wt") as f:
        f.write("SYMBOL,DELIV_PER\nFOO,60.0\n")
    be._bhav_miss_path(d2).touch()  # d2 = known holiday, no bhavcopy

    def _boom(*args, **kwargs):
        raise AssertionError("should not make a network call for already-resolved dates")

    fake_session = mock.MagicMock()
    fake_session.get.side_effect = _boom
    with mock.patch.object(be, "_delivery_session", return_value=fake_session):
        be._download_bhavcopy([d1, d2])  # must not raise


# ── SAST event collection ─────────────────────────────────────────────────────

def test_collect_sast_events_records_a_hit_without_crashing(tmp_path, monkeypatch):
    """Regression: a real SAST hit crashed collect_sast_events with
    AttributeError ('datetime.date' object has no attribute 'date') --
    chunk_start/chunk_end are already `date` objects (from date.today()
    arithmetic), so their midpoint is also a `date`, not a `datetime`; calling
    .date() on it fails. Found by actually running this against the real
    pnsea API, not caught by any test beforehand."""
    sast_cache = tmp_path / "sast_events"
    monkeypatch.setattr(be, "SAST_CACHE", sast_cache)
    monkeypatch.setattr(be, "_pnsea_available", lambda: True)
    monkeypatch.setattr(be, "_sast_one", lambda symbol, from_dt, to_dt: (symbol, True))

    events, reason = be.collect_sast_events(weeks=4, universe=["FOO.NS"])

    assert reason is None
    assert len(events) >= 1
    d, ticker = events[0]
    assert ticker == "FOO.NS"
    assert isinstance(d, date)

    cache_file = sast_cache / "FOO.json"
    assert cache_file.exists()
    cached = json.loads(cache_file.read_text())
    assert len(cached["records"]) >= 1


def test_sast_runs_only_when_asked_for(tmp_path, monkeypatch):
    """In "all" it cost 1.5h of failing calls and timed out every monthly run."""
    called = []
    monkeypatch.setattr(be, "OUTPUTS", tmp_path)
    monkeypatch.setattr(be, "OUT_FILE", tmp_path / "event_backtest.json")
    monkeypatch.setattr(be, "_load_universe", lambda _: ["FOO.NS"])
    monkeypatch.setattr(be, "_load_ohlcv_cache", lambda _: {})
    for name in ("delivery", "reversal", "reversal_diag", "promoter", "pit", "sast", "bulk"):
        monkeypatch.setattr(be, f"collect_{name}_events", lambda *a, _n=name, **k: (called.append(_n), ([], "stub"))[1])
    for name in ("options", "announcement", "pead"):
        monkeypatch.setattr(be, f"collect_{name}_events", lambda *a, _n=name, **k: (called.append(_n), ({}, "stub"))[1])
    monkeypatch.setattr(be, "collect_rebalance_events", lambda: ([], [], "stub"))
    monkeypatch.setattr(be, "_eval_multi", lambda *a, **k: None)

    be.main("all", 4, False)
    assert "sast" not in called and {"delivery", "pit", "bulk"} <= set(called)
    be.main("sast", 4, False)
    assert called[-1] == "sast"


# ── baseline sampler ─────────────────────────────────────────────────────────

def test_sample_baseline_excludes_signal_tickers_and_is_deterministic():
    import pandas as pd
    import numpy as np

    dates = pd.bdate_range("2024-01-01", periods=100)
    df = pd.DataFrame({
        "Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 5_000_000.0,
    }, index=dates)
    ohlcv = {f"T{i}.NS": df for i in range(10)}
    universe = list(ohlcv.keys())

    events = [(dates[70].date(), "T0.NS"), (dates[70].date(), "T1.NS")]
    baseline1 = be._sample_baseline(events, ohlcv, universe, cap_per_date=3, seed=42)
    baseline2 = be._sample_baseline(events, ohlcv, universe, cap_per_date=3, seed=42)

    assert baseline1 == baseline2  # deterministic under a fixed seed
    signal_tickers = {t for _, t in events}
    assert all(t not in signal_tickers for _, t in baseline1)


# ── suggested_weight clamp ───────────────────────────────────────────────────

def test_suggested_weight_clamps_to_0_5_range():
    assert be.suggested_weight(None) == 0
    assert be.suggested_weight(-2.0) == 0     # negative lift -> floor at 0
    assert be.suggested_weight(0.5) == 2       # round(3*0.5) = round(1.5) = 2
    assert be.suggested_weight(3.0) == 5       # round(3*3.0) = 9, clamped to 5


# ── verdict truth table ──────────────────────────────────────────────────────

def _result(as_of: str, win: bool, ret: float) -> dict:
    return {"ticker": "X.NS", "as_of": date.fromisoformat(as_of), "outcome": "t1_hit" if win else "sl_hit",
            "return_pct": ret, "win": win}


def test_verdict_insufficient_sample_below_min_n():
    signal = [_result(f"2024-01-{i%28+1:02d}", True, 5.0) for i in range(499)]
    baseline = [_result(f"2024-01-{i%28+1:02d}", False, 1.0) for i in range(499)]
    stats = be.verdict_for(signal, baseline)
    assert stats["verdict"] == "INSUFFICIENT_SAMPLE"
    assert stats["suggested_weight"] == 0


def test_verdict_ships_when_lifts_positive_and_holdout_consistent():
    # 600 signal events, all wins with a positive lift over baseline, evenly
    # spread across dates so both the 70% train and 30% holdout halves are
    # sign-consistent.
    signal = [_result(f"2024-{(i % 12) + 1:02d}-01", True, 8.0) for i in range(600)]
    baseline = [_result(f"2024-{(i % 12) + 1:02d}-01", False, 1.0) for i in range(600)]
    stats = be.verdict_for(signal, baseline)
    assert stats["n"] == 600
    assert stats["holdout_consistent"] is True
    assert stats["verdict"] == "SHIP"
    assert stats["suggested_weight"] > 0


def test_verdict_no_ship_when_holdout_inconsistent():
    # Train half (first 70%) all wins with a big lift; holdout half (last 30%)
    # all losses with a negative lift -- pooled average could still look
    # positive-ish, but the holdout split must catch the sign flip.
    signal = ([_result(f"2024-01-{i+1:02d}", True, 10.0) for i in range(28)] * 15)[:420]
    signal += [_result(f"2024-06-{(i % 28)+1:02d}", False, -10.0) for i in range(180)]
    baseline = [_result(f"2024-01-{(i % 28)+1:02d}", False, 1.0) for i in range(420)]
    baseline += [_result(f"2024-06-{(i % 28)+1:02d}", True, 5.0) for i in range(180)]
    stats = be.verdict_for(signal, baseline)
    assert stats["n"] == 600
    assert stats["holdout_consistent"] is False
    assert stats["verdict"] == "NO-SHIP"
    assert stats["suggested_weight"] == 0


# ── options (F&O bhavcopy) reconstruction ────────────────────────────────────

def _write_fo_slim(monkeypatch, tmp_path, day_rows: dict):
    """day_rows: {date: [{symbol, call_oi, put_oi, net_oi_chg, ul_price}, ...]}"""
    import pandas as pd
    fo_dir = tmp_path / "fo_bhavcopy"
    fo_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(be, "FO_CACHE", fo_dir)
    for d, rows in day_rows.items():
        with gzip.open(be._fo_path(d), "wt") as f:
            pd.DataFrame(rows).to_csv(f, index=False)


def test_options_pcr_fear_fires_above_1_5_and_respects_liquidity_gate(tmp_path, monkeypatch):
    d0, d1 = date(2026, 1, 1), date(2026, 1, 2)
    _write_fo_slim(monkeypatch, tmp_path, {
        d0: [{"symbol": "FEAR", "call_oi": 100000, "put_oi": 200000, "net_oi_chg": 0, "ul_price": 100.0},
             {"symbol": "ILLIQ", "call_oi": 100, "put_oi": 500, "net_oi_chg": 0, "ul_price": 50.0}],
        d1: [{"symbol": "FEAR", "call_oi": 100000, "put_oi": 200000, "net_oi_chg": 0, "ul_price": 100.0},
             {"symbol": "ILLIQ", "call_oi": 100, "put_oi": 500, "net_oi_chg": 0, "ul_price": 50.0}],
    })
    monkeypatch.setattr(be, "MIN_BHAV_DAYS", 2)
    with mock.patch.object(be, "trading_days", return_value=[d0, d1]):
        out, reason = be.collect_options_events(weeks=1, skip_download=True)
    assert reason is None
    fear = set(out["options_pcr_fear"])
    # FEAR: pcr=2.0>1.5 AND call_oi 100000 >= _MIN_CALL_OI(5000) -> fires on d1
    assert (d1, "FEAR.NS") in fear
    # ILLIQ: pcr=5.0 but call_oi 100 < gate -> never fires
    assert not any(t == "ILLIQ.NS" for _, t in fear)


def test_options_long_buildup_needs_price_up_and_oi_up(tmp_path, monkeypatch):
    d0, d1 = date(2026, 1, 1), date(2026, 1, 2)
    _write_fo_slim(monkeypatch, tmp_path, {
        d0: [{"symbol": "BULL", "call_oi": 100000, "put_oi": 50000, "net_oi_chg": 0, "ul_price": 100.0}],
        # d1: price up (110>100) AND net OI up (+5000) -> long_buildup
        d1: [{"symbol": "BULL", "call_oi": 100000, "put_oi": 50000, "net_oi_chg": 5000, "ul_price": 110.0}],
    })
    monkeypatch.setattr(be, "MIN_BHAV_DAYS", 2)
    with mock.patch.object(be, "trading_days", return_value=[d0, d1]):
        out, reason = be.collect_options_events(weeks=1, skip_download=True)
    assert (d1, "BULL.NS") in set(out["options_long_buildup"])
    # not short_covering (that needs OI DOWN)
    assert (d1, "BULL.NS") not in set(out["options_short_covering"])


# ── announcements classification (uses the live _ann_match_signal) ───────────

def test_announcement_classification_matches_live_keyword_map():
    # buyback keyword -> buyback_announced (live map, imported)
    assert be._ann_match_signal("Buy-back of equity shares", "") == "buyback_announced"
    assert be._ann_match_signal("Financial Results for Q1", "") == "results_beat_announced"
    assert be._ann_match_signal("Receipt of order worth 500cr", "") == "contract_win"
    assert be._ann_match_signal("Board meeting intimation", "") is None


# ── promoter quarter-over-quarter increase ───────────────────────────────────

def test_promoter_event_only_on_qoq_increase(tmp_path, monkeypatch):
    import pandas as pd
    shp_dir = tmp_path / "shareholding_hist"
    shp_dir.mkdir()
    monkeypatch.setattr(be, "SHP_CACHE", shp_dir)
    # FOO: promoter rises 50 -> 52 (increase, event) then 52 -> 51 (decrease, no event)
    (shp_dir / "FOO.json").write_text(json.dumps([
        {"date": "31-Mar-2025", "pr_and_prgrp": "50.0"},
        {"date": "30-Jun-2025", "pr_and_prgrp": "52.0"},
        {"date": "30-Sep-2025", "pr_and_prgrp": "51.0"},
    ]))
    with mock.patch.object(be, "_make_www_session", return_value=None):
        events, reason = be.collect_promoter_events(weeks=520, universe=["FOO.NS"])
    assert reason is None
    dates = {d for d, t in events}
    assert date(2025, 6, 30) in dates       # the increase quarter
    assert date(2025, 9, 30) not in dates   # the decrease quarter


# ── merge: running one source must not wipe another's verdict ────────────────

def test_results_merge_does_not_clobber_prior_verdicts(tmp_path, monkeypatch):
    out_file = tmp_path / "event_backtest.json"
    out_file.write_text(json.dumps({"signals": {
        "delivery_surge": {"verdict": "SHIP", "suggested_weight": 1, "n": 38279, "ret_lift": 0.316},
    }}))
    monkeypatch.setattr(be, "OUT_FILE", out_file)
    existing = be._load_existing_results()
    assert existing["delivery_surge"]["verdict"] == "SHIP"


# ── reversal (mean reversion): opposite bet to the momentum cluster ──────────

def _make_ohlcv_df(closes, start="2025-01-01", vol=300000):
    import pandas as pd
    idx = pd.bdate_range(start=start, periods=len(closes))
    return pd.DataFrame({
        "Open": closes, "High": [c * 1.01 for c in closes], "Low": [c * 0.99 for c in closes],
        "Close": closes, "Volume": [vol] * len(closes),
    }, index=idx)


def _dip_fixture():
    """205 mildly-uptrending bars, then a forced -8% 3-day dip on the last bar
    that stays above the 200DMA and drives RSI(2) well under 10 -- verified
    numerically: close=107.56 > sma200=106.23, ret3=-0.08, rsi2=1.7."""
    import numpy as np
    rng = np.random.default_rng(7)
    base = 100 + np.cumsum(rng.normal(0.15, 0.5, 205))
    base = np.clip(base, 50, None)
    base[-3] = base[-4]
    base[-2] = base[-4] * 0.95
    base[-1] = base[-4] * 0.92
    return list(base)


def test_reversal_fires_on_qualifying_oversold_dip_inside_uptrend():
    df = _make_ohlcv_df(_dip_fixture())
    events, reason = be.collect_reversal_events(weeks=9999, ohlcv={"DIP.NS": df})
    assert reason is None
    assert (df.index[-1].date(), "DIP.NS") in events


def test_reversal_excludes_dip_below_200dma_falling_knife():
    """Same -7%+ dip and oversold RSI(2), but the whole series is flat/declining
    so close never clears its 200DMA -- must NOT fire in the primary signal."""
    closes = [100.0] * 205
    closes[-4] = 100.0
    closes[-3] = 100.0
    closes[-2] = 95.0
    closes[-1] = 92.0
    df = _make_ohlcv_df(closes)
    events, reason = be.collect_reversal_events(weeks=9999, ohlcv={"KNIFE.NS": df})
    assert reason is None
    assert (df.index[-1].date(), "KNIFE.NS") not in events

    # the diagnostic (no-200DMA-filter) variant DOES fire on it
    diag_events, diag_reason = be.collect_reversal_diag_events(weeks=9999, ohlcv={"KNIFE.NS": df})
    assert diag_reason is None
    assert (df.index[-1].date(), "KNIFE.NS") in diag_events


def test_reversal_excludes_mild_dip_that_is_not_oversold_enough():
    """A -7%+ 3-day move that ISN'T preceded by RSI(2)<10 exhaustion must not
    fire -- here a sharp drop is followed by a bounce day before today, which
    keeps RSI(2) elevated even though the cumulative 3-day return still clears
    the -7% bar (verified numerically: ret3=-10.0%, rsi2=18.6)."""
    import numpy as np
    rng = np.random.default_rng(3)
    base = 100 + np.cumsum(rng.normal(0.15, 0.5, 205))
    base = np.clip(base, 50, None)
    base[-3] = base[-4] * 0.90
    base[-2] = base[-3] * 1.02
    base[-1] = base[-2] * 0.98
    df = _make_ohlcv_df(list(base))
    from src.technicals import _rsi_series
    rsi2_last = float(_rsi_series(df["Close"], period=2).iloc[-1])
    assert rsi2_last >= 10  # confirms the fixture actually tests the RSI gate
    events, reason = be.collect_reversal_events(weeks=9999, ohlcv={"GRIND.NS": df})
    assert (df.index[-1].date(), "GRIND.NS") not in events


def test_reversal_respects_weeks_cutoff():
    df = _make_ohlcv_df(_dip_fixture())
    events, reason = be.collect_reversal_events(weeks=0, ohlcv={"DIP.NS": df})
    assert reason is None
    assert events == []  # the qualifying bar is older than a 0-week cutoff


# ── PEAD v2: surprise-proxied post-earnings drift ────────────────────────────

def _ohlcv_at(date_close: dict) -> "pd.DataFrame":
    import pandas as pd
    days = sorted(date_close.keys())
    closes = [date_close[d] for d in days]
    idx = pd.to_datetime(days)
    return pd.DataFrame({
        "Open": closes, "High": [c * 1.01 for c in closes], "Low": [c * 0.99 for c in closes],
        "Close": closes, "Volume": [300000] * len(closes),
    }, index=idx)


_PEAD_DAY_SET = [date(2026, 1, 2), date(2026, 1, 5), date(2026, 1, 6),
                 date(2026, 1, 7), date(2026, 1, 8)]


def _run_pead(monkeypatch, items, ohlcv):
    monkeypatch.setattr(be, "_fetch_announcement_items", lambda weeks, universe: (items, None))
    monkeypatch.setattr(be, "trading_days", lambda weeks: _PEAD_DAY_SET)
    return be.collect_pead_events(weeks=156, universe=list(ohlcv.keys()), ohlcv=ohlcv)


def test_pead_positive_surprise_pre_cutoff(monkeypatch):
    """Filed before 15:30 IST -> reaction day R = the filing day itself."""
    items = [{"symbol": "POS", "desc": "Financial Results for Q3", "attchmntText": "",
              "an_dt": "05-Jan-2026 10:00:00"}]
    ohlcv = {"POS.NS": _ohlcv_at({date(2026, 1, 2): 100.0, date(2026, 1, 5): 104.0})}
    out, reason = _run_pead(monkeypatch, items, ohlcv)
    assert reason is None
    assert (date(2026, 1, 5), "POS.NS") in out["pead_positive_surprise"]
    assert out["pead_negative_surprise"] == []


def test_pead_after_cutoff_filing_reacts_next_trading_day(monkeypatch):
    """Filed after 15:30 IST -> reaction day R = the NEXT trading day, and the
    reaction is measured off that day's move, not the filing day's."""
    items = [{"symbol": "NEG", "desc": "Financial Results for Q4", "attchmntText": "",
              "an_dt": "05-Jan-2026 16:00:00"}]
    ohlcv = {"NEG.NS": _ohlcv_at({date(2026, 1, 5): 100.0, date(2026, 1, 6): 94.0})}
    out, reason = _run_pead(monkeypatch, items, ohlcv)
    assert reason is None
    assert (date(2026, 1, 6), "NEG.NS") in out["pead_negative_surprise"]
    assert out["pead_positive_surprise"] == []


def test_pead_middle_band_reaction_is_no_event(monkeypatch):
    """A +1% reaction clears neither the +3%/-3% surprise threshold."""
    items = [{"symbol": "MID", "desc": "Financial Results for Q1", "attchmntText": "",
              "an_dt": "05-Jan-2026 10:00:00"}]
    ohlcv = {"MID.NS": _ohlcv_at({date(2026, 1, 2): 100.0, date(2026, 1, 5): 101.0})}
    out, reason = _run_pead(monkeypatch, items, ohlcv)
    assert reason is None
    assert out["pead_positive_surprise"] == []
    assert out["pead_negative_surprise"] == []


def test_pead_skips_non_results_announcements(monkeypatch):
    """A buyback filing must not be classified as PEAD, even with a big
    same-day price move -- only results_beat_announced feeds PEAD."""
    items = [{"symbol": "BB", "desc": "Buy-back of equity shares", "attchmntText": "",
              "an_dt": "05-Jan-2026 10:00:00"}]
    ohlcv = {"BB.NS": _ohlcv_at({date(2026, 1, 2): 100.0, date(2026, 1, 5): 110.0})}
    out, reason = _run_pead(monkeypatch, items, ohlcv)
    assert reason is None
    assert out["pead_positive_surprise"] == []
    assert out["pead_negative_surprise"] == []


# ── PIT: promoter open-market purchases ──────────────────────────────────────

def _pit_row(symbol="FOO", personCategory="Promoters", tdpTransactionType="Buy",
             acqMode="Market Purchase", secVal="20000000", d="10-Jan-2026 18:00"):
    return {"symbol": symbol, "personCategory": personCategory,
            "tdpTransactionType": tdpTransactionType, "acqMode": acqMode,
            "secVal": secVal, "date": d, "acqfromDt": "01-Jan-2026", "acqtoDt": "05-Jan-2026"}


def _run_pit(monkeypatch, rows, universe=("FOO.NS",)):
    monkeypatch.setattr(be, "_fetch_pit_items", lambda weeks: (rows, None))
    return be.collect_pit_events(weeks=156, universe=list(universe))


def test_pit_fires_on_genuine_promoter_market_purchase(monkeypatch):
    events, reason = _run_pit(monkeypatch, [_pit_row()])
    assert reason is None
    assert (date(2026, 1, 10), "FOO.NS") in events


def test_pit_excludes_promoter_sell(monkeypatch):
    events, reason = _run_pit(monkeypatch, [_pit_row(tdpTransactionType="Sell")])
    assert events == []


def test_pit_excludes_non_promoter_buyer(monkeypatch):
    events, reason = _run_pit(monkeypatch, [_pit_row(personCategory="Employees/Designated Employees")])
    assert events == []


def test_pit_excludes_off_market_and_esop_and_pledge(monkeypatch):
    """acqMode must be the EXACT string 'Market Purchase' -- 'Off Market' also
    contains the substring 'Market', so a naive substring filter would
    wrongly admit it. Also excludes ESOP and Pledge Creation."""
    for mode in ("Off Market", "ESOP", "Pledge Creation", "Preferential Offer", "-"):
        events, reason = _run_pit(monkeypatch, [_pit_row(acqMode=mode)])
        assert events == [], f"acqMode={mode!r} must not fire"


def test_pit_excludes_below_value_floor(monkeypatch):
    events, reason = _run_pit(monkeypatch, [_pit_row(secVal="5000000")])  # Rs 0.5cr
    assert events == []


def test_pit_uses_intimation_date_not_acquisition_date(monkeypatch):
    """Event date must be the `date` (intimation) field, not acqfromDt/acqtoDt
    -- using the acquisition window would be look-ahead (the market only knows
    once it's intimated)."""
    row = _pit_row(d="15-Feb-2026 12:00")
    row["acqfromDt"], row["acqtoDt"] = "01-Jan-2026", "05-Jan-2026"
    events, reason = _run_pit(monkeypatch, [row])
    assert (date(2026, 2, 15), "FOO.NS") in events
    assert (date(2026, 1, 1), "FOO.NS") not in events


def test_pit_dedupes_same_day_same_symbol(monkeypatch):
    events, reason = _run_pit(monkeypatch, [_pit_row(), _pit_row()])
    assert events.count((date(2026, 1, 10), "FOO.NS")) == 1


def test_pit_excludes_symbol_outside_universe(monkeypatch):
    events, reason = _run_pit(monkeypatch, [_pit_row(symbol="BAR")], universe=("FOO.NS",))
    assert events == []


# ── index rebalance: event-study (data/index_changes.csv) ───────────────────

def test_load_index_changes_rejects_bad_rows(tmp_path, monkeypatch):
    csv_path = tmp_path / "index_changes.csv"
    csv_path.write_text(
        "announce_date,effective_date,index,symbol,action,source_url\n"
        "2024-01-01,2024-01-31,NIFTY50,GOOD,ADD,http://x\n"        # valid
        "2024-01-01,2024-01-31,NIFTY50,BADACTION,MERGE,http://x\n"  # bad action
        "not-a-date,2024-01-31,NIFTY50,BADDATE,ADD,http://x\n"      # unparseable date
        "2024-02-01,2024-01-31,NIFTY50,BADORDER,ADD,http://x\n"     # effective before announce
    )
    monkeypatch.setattr(be, "INDEX_CHANGES_CSV", csv_path)
    rows = be._load_index_changes()
    assert {r["symbol"] for r in rows} == {"GOOD"}


def test_collect_rebalance_events_dedupes_same_cycle_multi_index(tmp_path, monkeypatch):
    csv_path = tmp_path / "index_changes.csv"
    csv_path.write_text(
        "announce_date,effective_date,index,symbol,action,source_url\n"
        "2024-01-01,2024-01-31,NIFTY500,DUP,ADD,http://a\n"
        "2024-01-01,2024-01-31,NIFTYNEXT50,DUP,ADD,http://b\n"
        "2024-01-01,2024-01-31,NIFTY500,ONE,DELETE,http://c\n"
    )
    monkeypatch.setattr(be, "INDEX_CHANGES_CSV", csv_path)
    adds, dels, reason = be.collect_rebalance_events()
    assert reason is None
    assert len(adds) == 1 and adds[0]["symbol"] == "DUP"
    assert len(dels) == 1 and dels[0]["symbol"] == "ONE"


def test_collect_rebalance_events_missing_csv_is_untestable(tmp_path, monkeypatch):
    monkeypatch.setattr(be, "INDEX_CHANGES_CSV", tmp_path / "nope.csv")
    adds, dels, reason = be.collect_rebalance_events()
    assert adds == [] and dels == []
    assert reason is not None


def test_rebalance_window_buys_a_plus_1_sells_e_minus_1():
    day_set = [date(2024, 1, i) for i in range(1, 15)]
    window = be._rebalance_window(day_set, date(2024, 1, 5), date(2024, 1, 10))
    assert window == (date(2024, 1, 6), date(2024, 1, 9))


def test_rebalance_window_returns_none_when_inverted():
    day_set = [date(2024, 1, i) for i in range(1, 5)]
    window = be._rebalance_window(day_set, date(2024, 1, 3), date(2024, 1, 4))
    assert window is None  # no room between A+1 and E-1


def test_rebalance_verdict_insufficient_sample_below_100():
    results = [{"as_of": date(2024, 1, 1), "abnormal_pct": 5.0}] * 50
    stats = be._rebalance_verdict(results)
    assert stats["verdict"] == "INSUFFICIENT_SAMPLE"
    assert stats["n"] == 50
    assert stats["suggested_weight"] == 0
    # the point estimate is still reported (matches every other collector's
    # convention of surfacing lift/abnormal-return stats even below the ship
    # bar) -- a future re-look shouldn't need to recompute from scratch.
    assert stats["mean_abnormal_pct"] == 5.0


def test_rebalance_verdict_empty_results_is_insufficient_sample():
    stats = be._rebalance_verdict([])
    assert stats["verdict"] == "INSUFFICIENT_SAMPLE"
    assert stats["n"] == 0


def test_rebalance_verdict_ships_on_strong_consistent_abnormal_return():
    """n=150, mean abnormal +2.8pp, t=19.7, both chronological halves positive
    (train +2.90, holdout +2.70) -- verified numerically before writing this
    fixture (seed=1)."""
    import numpy as np
    rng = np.random.default_rng(1)
    vals = rng.normal(3.0, 2.0, 150)
    results = [{"as_of": date(2024, 1, 1) + timedelta(days=i), "abnormal_pct": float(v)}
               for i, v in enumerate(vals)]
    stats = be._rebalance_verdict(results)
    assert stats["verdict"] == "SHIP"
    assert stats["t_stat"] >= 2.0
    assert stats["holdout_consistent"] is True
    assert stats["suggested_weight"] is None  # deliberately not auto-derived


def test_rebalance_verdict_holdout_inconsistent_is_no_ship():
    """Pooled mean is positive (+2.69pp) but the back 30% of the window is
    strongly negative -- the edge decayed, so it must NOT ship even though the
    naive pooled average looks fine."""
    results = ([{"as_of": date(2024, 1, 1) + timedelta(days=i), "abnormal_pct": 5.0} for i in range(100)]
               + [{"as_of": date(2024, 1, 1) + timedelta(days=100 + i), "abnormal_pct": -5.0} for i in range(30)])
    stats = be._rebalance_verdict(results)
    assert stats["verdict"] == "NO-SHIP"
    assert stats["holdout_consistent"] is False


# ── reversal v2: pre-declared stricter gate (SOTA Round Phase 2) ─────────────

def _time_exit_df(future_closes: list[float], prior_bars: int = 15) -> "pd.DataFrame":
    """`prior_bars` bars of stable ₹100 history (so _turnover_ok's >=10-bar,
    >=₹2cr-median-turnover gate passes) ending at as_of, followed by
    `future_closes` (the bars _evaluate_one_time_exit will look at)."""
    closes = [100.0] * prior_bars + future_closes
    idx = pd.bdate_range(start="2025-01-01", periods=len(closes))
    return pd.DataFrame({
        "Open": closes, "High": [c * 1.01 for c in closes], "Low": [c * 0.99 for c in closes],
        "Close": closes, "Volume": [300000] * len(closes),
    }, index=idx)


def test_evaluate_one_time_exit_computes_hold_days_return():
    """Entry = close of first bar after as_of, exit = close hold_days bars
    later; cost deducted per the same round_trip_cost_pct convention."""
    prior_bars = 15
    future_closes = [101.0, 102.0, 103.0, 104.0, 110.0, 108.0]  # 6 bars: hold_days=5 -> exit=iloc[5]=108
    df = _time_exit_df(future_closes, prior_bars=prior_bars)
    as_of = df.index[prior_bars - 1].date()  # last prior bar = as_of
    r = be._evaluate_one_time_exit("FOO.NS", as_of, {"FOO.NS": df}, hold_days=5)
    assert r is not None
    expected_entry, expected_exit = future_closes[0], future_closes[5]
    expected_ret = (expected_exit / expected_entry - 1) * 100 - be.round_trip_cost_pct("buy")
    assert abs(r["return_pct"] - expected_ret) < 0.01


def test_evaluate_one_time_exit_none_when_insufficient_future_bars():
    df = _time_exit_df([101.0])  # only 1 bar after as_of, need hold_days+1=6
    as_of = df.index[14].date()
    r = be._evaluate_one_time_exit("FOO.NS", as_of, {"FOO.NS": df}, hold_days=5)
    assert r is None


def test_multi_split_stats_splits_by_calendar_time_into_5_buckets():
    start = date(2020, 1, 1)
    # 500 days, one event per day, uniform +2.0 return -- baseline flat 0
    sig = [{"as_of": start + timedelta(days=i), "return_pct": 2.0, "win": True} for i in range(500)]
    base = [{"as_of": start + timedelta(days=i), "return_pct": 0.0, "win": False} for i in range(500)]
    splits = be._multi_split_stats(sig, base, n_splits=5)
    assert len(splits) == 5
    for s in splits:
        assert s["ret_lift"] == 2.0  # every bucket sees the same uniform lift
    # buckets are chronologically ordered and cover the whole range with no gaps
    assert splits[0]["split_start"] == start.isoformat()
    assert splits[-1]["split_end"] == (start + timedelta(days=499)).isoformat()


def test_multi_split_stats_empty_input_returns_empty_list():
    assert be._multi_split_stats([], []) == []


# ── reversal_v2_verdict: gate orchestration (mocked seams -- the financial
# math of _evaluate_one/_lift_stats is already covered elsewhere; this tests
# the AND-combination of the 4 pre-declared checks) ──────────────────────────

def _mock_reversal_v2(monkeypatch, signal_ret_1x_fn, signal_ret_2x_fn, baseline_ret_fn,
                       time_exit_ret_lift, n=520, start=date(2020, 1, 1)):
    events = [(start + timedelta(days=i), f"SIG{i}.NS") for i in range(n)]
    baseline_events = [(start + timedelta(days=i), f"BASE{i}.NS") for i in range(n)]

    def fake_evaluate_one(t, d, ohlcv, cost_multiplier=1.0):
        if t.startswith("SIG"):
            ret = signal_ret_1x_fn(d) if cost_multiplier == 1.0 else signal_ret_2x_fn(d)
        else:
            ret = baseline_ret_fn(d)
        return {"ticker": t, "as_of": d, "return_pct": ret, "win": ret > 0}

    monkeypatch.setattr(be, "_evaluate_one", fake_evaluate_one)
    monkeypatch.setattr(be, "_sample_baseline", lambda events, ohlcv, universe, **k: baseline_events)
    monkeypatch.setattr(be, "_evaluate_events_time_exit",
                         lambda events, ohlcv, universe, **k: {"n": n, "ret_lift": time_exit_ret_lift, "wr_lift_pp": 5.0})
    return events


def test_reversal_v2_ships_when_all_four_checks_pass(monkeypatch):
    events = _mock_reversal_v2(
        monkeypatch,
        signal_ret_1x_fn=lambda d: 2.0, signal_ret_2x_fn=lambda d: 1.5,
        baseline_ret_fn=lambda d: 0.0, time_exit_ret_lift=0.8,
    )
    stats = be.reversal_v2_verdict(events, {}, [])
    assert stats["verdict"] == "SHIP"
    gd = stats["gate_detail"]
    assert gd["splits_pass"] is True
    assert gd["wr_pass"] is True
    assert gd["cost_2x_pass"] is True
    assert gd["time_exit_pass"] is True
    assert stats["suggested_weight"] is not None and stats["suggested_weight"] <= 3


def test_reversal_v2_no_ship_when_too_few_splits_positive(monkeypatch):
    """First 40% of the date range (splits 0-1) is a large negative lift,
    rest positive -- only 3/5 splits positive, below the >=4/5 bar."""
    def sig_ret(d):
        day_idx = (d - date(2020, 1, 1)).days
        return -5.0 if day_idx < 520 * 0.4 else 2.0
    events = _mock_reversal_v2(
        monkeypatch, signal_ret_1x_fn=sig_ret, signal_ret_2x_fn=sig_ret,
        baseline_ret_fn=lambda d: 0.0, time_exit_ret_lift=0.8,
    )
    stats = be.reversal_v2_verdict(events, {}, [])
    assert stats["verdict"] == "NO-SHIP"
    assert stats["gate_detail"]["splits_pass"] is False


def test_reversal_v2_no_ship_when_most_recent_split_negative(monkeypatch):
    """4/5 splits positive but the LAST (most recent) split is negative --
    must fail even though a naive majority vote would pass."""
    def sig_ret(d):
        day_idx = (d - date(2020, 1, 1)).days
        return -5.0 if day_idx >= 520 * 0.8 else 2.0
    events = _mock_reversal_v2(
        monkeypatch, signal_ret_1x_fn=sig_ret, signal_ret_2x_fn=sig_ret,
        baseline_ret_fn=lambda d: 0.0, time_exit_ret_lift=0.8,
    )
    stats = be.reversal_v2_verdict(events, {}, [])
    assert stats["verdict"] == "NO-SHIP"
    gd = stats["gate_detail"]
    assert gd["n_positive_splits"] == 4
    assert gd["most_recent_split_positive"] is False
    assert gd["splits_pass"] is False


def test_reversal_v2_no_ship_when_2x_costs_flip_negative(monkeypatch):
    """Pooled 1x-cost ret_lift is comfortably positive, but doubling costs
    flips it negative -- the edge doesn't survive a modest cost-stress test."""
    events = _mock_reversal_v2(
        monkeypatch,
        signal_ret_1x_fn=lambda d: 0.5, signal_ret_2x_fn=lambda d: -0.5,
        baseline_ret_fn=lambda d: 0.0, time_exit_ret_lift=0.8,
    )
    stats = be.reversal_v2_verdict(events, {}, [])
    assert stats["verdict"] == "NO-SHIP"
    assert stats["gate_detail"]["cost_2x_pass"] is False


def test_reversal_v2_no_ship_when_time_exit_model_negative(monkeypatch):
    """ATR-template lift is positive but the 5-day time-exit model is
    negative -- both exit models must agree, not just one."""
    events = _mock_reversal_v2(
        monkeypatch,
        signal_ret_1x_fn=lambda d: 2.0, signal_ret_2x_fn=lambda d: 1.5,
        baseline_ret_fn=lambda d: 0.0, time_exit_ret_lift=-0.3,
    )
    stats = be.reversal_v2_verdict(events, {}, [])
    assert stats["verdict"] == "NO-SHIP"
    gd = stats["gate_detail"]
    assert gd["atr_template_pass"] is True
    assert gd["time_exit_pass"] is False
    assert gd["both_exits_pass"] is False


def test_reversal_v2_insufficient_sample_below_500(monkeypatch):
    events = _mock_reversal_v2(
        monkeypatch, signal_ret_1x_fn=lambda d: 2.0, signal_ret_2x_fn=lambda d: 1.5,
        baseline_ret_fn=lambda d: 0.0, time_exit_ret_lift=0.8, n=200,
    )
    stats = be.reversal_v2_verdict(events, {}, [])
    assert stats["verdict"] == "INSUFFICIENT_SAMPLE"
    assert stats["suggested_weight"] == 0


def test_reversal_v2_no_events_is_insufficient_sample():
    stats = be.reversal_v2_verdict([], {}, [])
    assert stats["verdict"] == "INSUFFICIENT_SAMPLE"
    assert stats["n"] == 0
