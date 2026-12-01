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
| factor ablation | `abl15.py PANEL` | R2 refit yearly with one factor family dropped, plus a fixed-weight 3-factor rule |
| factor weights | `shap15.py PANEL MODEL.txt ALERTS [n_dates]` | TreeSHAP weight and direction per factor |
| by month | `mon15.py PANEL ALERTS...` | P&L and excess by calendar month |
| trailing | `trail.py PANEL BOOK.pkl END` | 1/3/5/10-year CAGR vs basket and NIFTY, after-tax estimate |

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
| V6 3-seed ens | 3,402 | 21.1% | 2.85 | +0.08% | +0.72% | −1.80 |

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

## Factor diagnostics (2026-12-01, nothing changed in the shipped model)
Weights (`shap15.py`, shipped model, 150 random dates): the share of the within-date spread of the score.
Only this spread can change which 5 stocks rank top.

| factor | weight | prefers |
|---|---|---|
| dist_52wh | 11.5% | near the 52-week high |
| atr14 | 9.8% | low |
| r250 | 6.5% | high |
| month | 5.9% | mostly acts in Jan-Feb |
| vol20 | 5.6% | low |
| price | 5.2% | high |
| r1, r5 | 3.4% each | low (short-term reversal) |

Weight by family: trend 35%, volatility 22%, short-term 17%, regime 13%, volume 8%, price 5%.

In Jan-Feb the picks turn defensive: atr14 at the 12th percentile, price at the 84th.
They lose −0.90%/trade, but the same-day universe loses about −3%, so excess is +2.06% (t 2.8 by year).
Without the month feature, Jan-Feb excess is +1.80%. Most of the switch comes from the market features.

Ablation (`abl15.py`, yearly refit, 2014-01 to 2026-10, `rep15 top=5 book`).
Δ = change in yearly excess vs shipped; t is paired over 13 years.

| model | P&L/trade | excess | Δ (t) | ₹10L book | CAGR | max DD |
|---|---|---|---|---|---|---|
| shipped R2 | +2.44% | +1.61% | – | ₹196.2L | +26.0% | −33.7% |
| − trend (13) | +2.13% | +1.28% | −0.36 (−1.8) | ₹138.9L | +22.6% | −34.7% |
| − short-term (6) | +2.10% | +1.32% | −0.30 (−2.0) | ₹120.4L | +21.3% | −32.2% |
| − month | +2.22% | +1.45% | −0.15 (−1.2) | ₹149.5L | +23.3% | −38.7% |
| − volume (3) | +2.22% | +1.52% | −0.12 (−1.0) | ₹123.5L | +21.5% | −43.6% |
| − regime (4) | +2.19% | +1.50% | −0.11 (−0.6) | ₹131.6L | +22.1% | −37.0% |
| − volatility (5) | +2.58% | +1.71% | +0.11 (+0.8) | ₹216.1L | +26.9% | −32.9% |
| − price | +2.37% | +1.68% | +0.05 (+0.3) | ₹204.6L | +26.4% | −37.1% |
| rule: rank 52wh + r250 − atr14 | +1.18% | +0.37% | −1.26 (−3.2) | ₹22.9L | +6.6% | −30.6% |
| r250 only | +1.64% | +0.96% | | ₹19.9L | +5.5% | −17.6% |
| dist_52wh only | +1.05% | +0.46% | | ₹30.9L | +9.1% | −50.4% |

Trend and short-term carry the model.
Removing volatility or price makes no difference beyond noise; their information is also present in other factors.
No ablation beats the shipped model beyond noise, so it stays.
The fixed-weight rules lose, so the edge comes from interactions, as with the 2026-11 distilled rule.
The single-factor books are under-invested: top-5 stays the same stocks and the no-repeat rule blocks them, averaging 8-14 positions of 30.

Against real funds (`trail.py`, 10 years to 2026-10-30):
- R2 book: 24.4% CAGR, max DD −33.7%. After 20% STCG on each up year (2016-25) it is ≈19.6%.
- Nippon India Small Cap Direct: 21.3% (Advisorkhoj, 30 Oct 2026). After 12.5% LTCG at exit it is ≈19.9%.
- Small-cap category average: 18.4%.
- Nifty200 Momentum 30 TRI: 15.4%.
- Same-stock EW basket: 11.5%.
- NIFTY price: 10.3%.

Before tax R2 leads, but it is a backtest. After tax it is about even with the best small-cap fund.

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
