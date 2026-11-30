# Mover model on 15 years of BSE data (2026-11-29/30)

This folder holds the research behind the R2 paper model (`scripts/mover_scan.py`).
Scripts were run from a scratchpad. Paths are arguments, and the outputs are not in git.
Raw data: `cache/bse_bhav_hist/` (2011-12 to 2025-11) plus `cache/bse_bhav/` (recent), both gitignored.

## Why
The earlier NSE result (+2.73%/trade, 2021-26) used only stocks still in today's NSE cache.
That is survivor bias plus a bull market.
These scripts rebuild the panel from BSE bhavcopies, which include delisted stocks, and test 2014-2026 out of sample.

## Pipeline
| step | script | output |
|---|---|---|
| download | `fetch.sh YYYYMMDD DIR` | one BSE bhavcopy (old zip up to 2024-07-05, UDiFF csv after) |
| load | `load2.py HIST_DIR LIVE_DIR OUT.pkl` | long OHLCV frame, equity rows only |
| panel | `bpanel.py` | features and labels, split-adjusted, universe = group A/B/X, ≥ ₹20, prior-20-day turnover ≥ ₹1 cr |
| check | `validate.py` | vs the NSE panel: labels agree ≥ 98.1%; BSE ≥ ₹1 cr ≈ NSE ≥ ₹5 cr |
| walk-forward | `wf15.py PANEL OUT LABEL 2014-01 2026-10 [variant]` | monthly retrain (or `yearly`), 37-day purge |
| replay | `rep15.py PANEL PRED [top=5] [mult=x] [book]` | live rules, gate, ₹10L book |
| stop test | `stop15.py PANEL ALERTS 15` | V8 −15% stop |
| combine | `combine.py UP DN OUTDIR` | R1 / R3 scores |
| live parity | `parity.py REPO PANEL NSEI.csv PRED MONTH MODEL` | `src/mover_live.py` vs research |
| movers bar | `topn.py`, `hit.py` | the top-50 mover thresholds over 15 years |

Rules (rep15 = `src/mover_book.py`):
- signal at close, buy at the next open, top 5 per day, first signal only (no repeat within 21 bars);
- skip entries locked at upper circuit;
- sell at a +27.54% limit, else at the close of bar 21; cost 0.30% round trip.

Gate and variants were written before results: `PREREG.md`.

## Round 1 (pre-registered): all FAIL
Pooled 2014-01 to 2026-10. Random = the same-day universe.

| variant | alerts | hit 21d | × random | P&L/trade | random P&L | t(excess) |
|---|---|---|---|---|---|---|
| V1 base top 5 | 3,518 | 20.3% | 2.76 | −0.30% | +0.63% | −2.57 |
| V2 top 3 | 2,394 | 21.0% | 2.89 | −0.40% | +0.54% | −2.14 |
| V3 top 1 | 1,038 | 22.8% | 3.16 | −0.99% | +0.47% | −2.00 |
| V4 mult 2 | 3,518 | 20.3% | 2.76 | −0.30% | +0.63% | −2.57 (throttle never binds) |
| V5 mult 3 | 3,366 | 20.9% | 2.82 | −0.19% | +0.66% | −2.29 |
| V7 rank label | 3,232 | 21.4% | 2.95 | −0.13% | +0.64% | −1.75 |
| V8 −15% stop | 3,518 | – | – | −0.09% | +0.63% | – |
| V6 3-seed ens | (walk-forward still running at first commit) | | | | | |

The model sorts by volatility. Its top 5 reach +27.5% up 23% of the time, but fall 27.5% down 29% of the time.
P&L is flat (~0.5%) across every score decile.
Alerts on stocks that later delisted lose −3.6%/trade.

## Round 2 (post-hoc, direction-aware, t ≥ 3 gate)
| variant | alerts | hit | × random | P&L/trade | excess | t(excess) |
|---|---|---|---|---|---|---|
| R1 p_up − p_dn | 5,134 | 13.5% | 1.83 | +1.74% | +1.07% | 4.60 |
| **R2 regression on pnl21 rank** | 4,534 | 11.1% | 1.51 | **+2.39%** | **+1.60%** | **6.36** |
| R3 base, low p_dn only | 5,832 | 9.9% | 1.34 | +1.69% | +0.92% | 4.51 |

No variant passes the full gate: picking direction lowers the hit rate.
R2 passes every money test: P&L > 0 at 0.60% cost, t(P&L) 5.99, t(excess) 6.36, and design years 2014-20 alone t_ex 4.14.
It fails the movers bar: 1.51× random, with 2014, 2017, 2019 and 2023 below 1×.

R2 ₹10L book, 2014-01 to 2026-11, 30 slots:
- model ₹173.8L, CAGR +24.8%, max DD −37.7%;
- EW basket ₹55.5L, CAGR +14.2%, max DD −58.1%;
- NIFTY ₹41.2L, CAGR +11.6%.
It lags the basket in strong small-cap rallies (2014, 2017, 2023).

Robustness checks:
- NSE prices reproduce it (+2.53% vs +2.54%).
- 1,557 different names; the top 10 names make only 10% of the P&L.
- It picks 12-month momentum near the 52-week high with quiet volatility.

## Shipped as paper: yearly retrain
| R2 retrain | P&L/trade | t(excess) | ₹10L book | CAGR | max DD |
|---|---|---|---|---|---|
| monthly | +2.39% | 6.36 | ₹173.8L | +24.8% | −37.7% |
| yearly (January) | +2.44% | 5.77 | ₹196.2L | +26.0% | −33.7% |

Yearly is as good and simpler.
Retrain each January:
1. `load2.py cache/bse_bhav_hist cache/bse_bhav OUT.pkl`
2. `bpanel.py` with a NIFTY close csv
3. `python scripts/mover_train.py PANEL_DIR` (writes `models/mover_r2.txt` and `.json`)
4. run `parity.py` on the latest month before committing.

The scan warns when the model cutoff is more than 400 days old.

## Kill switch (calibrated on the monthly R2 book, not guessed)
| rule | threshold | backtest |
|---|---|---|
| stop: drawdown | ≤ −38% | worst −37.7% |
| stop: 126-bar return minus basket | ≤ −34% | worst −34.0% |
| warn: same | ≤ −16% | 5th percentile −15.8% |

The first idea, "stop if it trails the basket over 6 months", would have fired in 26% of 126-bar windows of a book that ended 3× the basket.

## Live parity (2026-10)
`src/mover_live.py` rebuilds features from 406 bars of raw bhavcopy.
Against the research panel, 16,257 stock-days matched:
- every feature has p99 relative difference ≤ 1.5e-7;
- score rank correlation 1.0000;
- top-5 overlap 100%.

`src/mover_book.py` fed the walk-forward picks reproduces the rep15 book (₹173.8L, 4,106 trades, max relative difference 2.5e-6).

## Known quirks
- ETFs in groups A/B (for example ITBEES, PSUBNKBEES) can be picked.
  0.7% of backtest alerts were ETF-like (+0.38%/trade, ~0 excess).
  They are kept so the live rules match the validated ones.
- Picks cluster by sector (for example PSU banks in Nov 2026). The backtest had the same behaviour.
- Expect a verdict only after 6-12 months of paper: about 25 trades a month, with yearly excess ranging from −0.8% to +3.0%.
