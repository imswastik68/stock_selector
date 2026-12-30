# Mover model on 15 years of BSE data (2026-11-29/30)

This folder holds the research behind the paper lists of `scripts/mover_scan.py`: R2, the 1-month and 1-week lists (Round 3, below), and the 1-week likely movers and dip orders (Round 4).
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
Retrain each January, all four models with the same cutoff:
1. `load2.py cache/bse_bhav_hist cache/bse_bhav PANEL_DIR/ohlc.pkl`
2. `round3/st1.py PANEL_DIR/ohlc.pkl PANEL_DIR`, then `round3/st2.py NSEI.csv PANEL_DIR` (a NIFTY close csv).
   Same output as `bpanel.py` plus `hi.pkl`, with 2.4 GB peak memory (`bpanel.py` was killed at a 7.5 GB cap).
3. `python scripts/mover_train.py PANEL_DIR CUTOFF - LABEL` for LABEL = pnl21, hi21, pnl5, hi5 (needs scikit-learn)
4. run `round3/parity3.py` before committing.
5. the likely-movers list (Round 4), same cutoff: `round4/fetch_deliv.sh` for new days into `cache/bse_deliv_hist`, `round3/prep.py`, then
   `round4/raw4.py` (trades, deliv), `feat4.py` (deliv, trades, price), `raw_u.py`, `fit_live.py`; check with `round4/parity4.py`.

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

## Round 3 (2026-12-23): one score that asks for both a mover and a profit
Rounds 1 and 2 optimised either the hit rate (20%, loses money) or the profit (R2: 11% hit). Round 3 adds two models up.
- **H**, the mover model: probability of ending in the day's top 7% by highest price over the window (V7 recipe).
- **R**, the profit model: per-date rank of the trade's own P&L (R2 recipe).
- Score = percentile rank of H + percentile rank of R, per day. Top 5, trade rules unchanged.

Rules, variants and gates were fixed before any result: `round3/PREREG.md`. Yearly walk-forward, 2014-01 to 2026-10, 0.30% cost.
Random = all tradable stocks on the same days: it hits ~7.3%. Books are ₹10L with 30 slots; the basket made +14.3% a year, max DD −58%.

| variant | trades | hit | × random | P&L/trade | excess (t) | book CAGR | max DD | gate |
|---|---|---|---|---|---|---|---|---|
| R2 rebuilt | 4,412 | 11.4% | 1.56 | +2.39% | +1.59 (5.5) | +24.4% | −36% | fails ≥2× |
| **M1** H+R, 1 month | 3,668 | 17.8% | 2.45 | +2.49% | +1.89 (5.1) | +23.3% | −42% | **pass** |
| M2 top H within the best 20% by R, 1 month | 3,668 | 17.9% | 2.48 | +2.23% | +1.66 (5.3) | +20.5% | −35% | pass |
| M3 12-month return, 1 month | 1,350 | 19.1% | 2.69 | +1.63% | +0.94 (2.1) | +5.4% | −18% | fails t and basket |
| M4 12-month return within the best 20% by R | 2,614 | 16.0% | 2.19 | +2.54% | +1.90 (4.7) | +16.9% | −26% | fails ≥2× in 2/3 of years |
| **W1** H+R, 1 week (+12.63%, 5 bars) | 7,893 | 17.7% | 2.42 | +0.78% | +1.04 (11.6) | +16.5% | −15% | **pass** |
| W2 as M2, 1 week | 8,300 | 17.5% | 2.41 | +0.64% | +0.92 (9.4) | +13.9% | −18% | fails basket |
| D1 H+R, 1 day (+5.71%), added later with its own entry in PREREG.md | 13,100 | 20.4% | 3.54 | +0.05% | +0.58 (16.7) | +6.4% | −84% | fails profit at 0.60% cost, t(P&L) and basket |

D1 (`d1.py`) buys at the open and sells the same day, with 5 slots a day. It finds movers, but costs eat the whole profit, so there is no 1-day list.

The pre-registered pick (highest t on 2014–20) is W1, and it passes 2021–26. M1 passes the same gates and survives costs better.
Both miss the 30% line of the goal: about 1 pick in 5 or 6 hits.

Three training seeds, same gates:

| | hit | × random | P&L/trade | book CAGR | max DD |
|---|---|---|---|---|---|
| M1 seed 0 / 1 / 2 | 17.8 / 17.2 / 17.5% | 2.45 / 2.36 / 2.39 | +2.49 / +2.52 / +2.67% | +23.3 / +24.0 / +24.3% | −42 / −33 / −33% |
| W1 seed 0 / 1 / 2 | 17.7 / 17.7 / 17.7% | 2.42 / 2.41 / 2.39 | +0.78 / +0.74 / +0.76% | +16.5 / +15.3 / +15.8% | −15 / −15 / −16% |

Attempts to break it (P&L per trade):

| check | script | M1 | W1 |
|---|---|---|---|
| as tested | `rep3.py` | +2.49% | +0.78% |
| cost 0.60% / 0.90% / 1.20% | `stress.py` | +2.19 / +1.89 / +1.59% | +0.48 / +0.18 / −0.12% |
| buy at the day's average price | `stress.py` | +2.40% | +0.53% |
| buy one day late | `stress.py` | +2.43% | +0.52% |
| Yahoo NSE prices, matched trades only (BSE → NSE) | `nsechk.py` | +2.72 → +2.79% | +0.79 → +0.81% |
| every guessed split was a real crash (worst case) | `gapchk.py` | +1.81% | +0.57% |
| exits with no buyer that day, sold later | `exitchk.py` | +2.40% | +0.71% |

Fresh weeks no round had used (signals 2026-11-02 to 12-21, models trained to 2025-11, `fresh.py`; open trades marked at 12-22):
- M1: 39 trades, 17 still open. 12.8% hit vs 3.8% random, +1.71% vs −0.42%.
- W1: 95 trades, 8 still open. 12.6% hit vs 5.7% random, +0.84% vs +0.03%.
- Seven weeks can warn but not prove.

What to expect:
- Single picks are noisy. Two training seeds share 3.3 (R2), 3.7 (M1) or 3.5 (W1) of the daily 5 names (`overlap.py`), with the same average result.
  Retraining R2 on the rebuilt panel shares 4.0 of 5 with the shipped model, so a retrain changes picks without being an error.
- M1 makes about the same money as R2, with 1.5× as many hits. It lost in 2018 and 2019, and its book once stayed below its old peak for 735 trading days.
- W1 has little room for costs. With 0.60% costs its 30-slot book (+9.5% a year) is below the basket; 10 slots give +25% a year with a −50% drawdown.
- The idea came after seeing rounds 1 and 2 on the same data, and 20+ variants were tried in total. Paper has to confirm it.

Live: `mover_h21` + `mover_r2` (M1) and `mover_h5` + `mover_r5` (W1), trained to the same cutoff as R2.
- `parity3.py`: the live code picks the same 5 stocks in the same order as the research on 56 of 56 days (2026-10-01 to 12-22).
- `bookpar.py`: `src/mover_book.py` reproduces the three research books to within 1e-5 on every day.

Pipeline, after `load2.py`: `st1.py`, `st2.py`, `prep.py`, `wf3.py` per label and year, `rep3.py`, then the checks above.
`seeds.py` retrains with another seed. `tail.py` and `fresh_fit.py` feed `fresh.py`. `books.py` covers slots and costs.

## Round 4 (2026-12-23): reaching the 30% line on the 1-week target
Rounds 1-3 rank stocks within a day and buy at the open; about 18% hit. Round 4 kept the round-3 models and trade costs and tried new inputs,
model settings, buy limits below the market, and a model that states a chance. Every choice was made on 2014-20 and written down with a
timestamp (`round4/PREREG.md`); 2021-01 to 2026-10 was read once. (The round-3 models themselves had already been seen on 2021-26.)

**Two lists reach ≥30% hits, ≥2× random and a profit in both periods.** P&L is per trade after 0.30%.

| 1-week list (+12.63%, 5 bars) | 2014-20 hit | 2014-20 P&L | 2021-26 hit | 2021-26 P&L | trades a year |
|---|---|---|---|---|---|
| W1 (round 3), buy at the open | 17.4% | +0.65% | 17.9% | +0.87% | 580-655 |
| **LIKELY**: chance ≥ 25%, best 3 of the top 20% by R, open, skip opens > 3% up | 33.5% | +1.63% | 33.6% | +2.00% | 75 |
| **DIP**: W1 top 10, buy limit 7% below the close, next bar only | 35.3% | +2.04% | 33.4% | +3.32% | 77-92 |
| DIP as `src/mover_book.py` runs it (10 slots, orders block cash) | 34.0% | +1.82% | 30.9% | +2.95% | 75 |

LIKELY: a plain probability model of touching +12.63% (3 seeds averaged). Inputs: the 32 of round 3, BSE delivery %, trade counts, 14 classic
price inputs, raw volatility levels and market levels (set L in `raw_u.py`). Stated chances are honest up to about 40%.
- Without the 3% skip: 32.7% / +1.17% on 2014-20 and 32.8% / +1.13% on 2021-26, excess over the average stock t 3.1 and 2.1. That is a thin pass.
- The skip was found on W1 in 2014-20 and held there in 2021-26 (opens > 3% up do 1.7% worse than the same day's other picks, t -3.1);
  putting it on LIKELY came after seeing both.
- It fails the 1-month target: no cut-off gets above 22% hits.
- STRONG mark (2026-12-30, `book4.py`): the message marks picks with a chance of 40% or more. 205 trades, about 16 a year: 47.8% hit, +3.55% a trade
  (47.1% / +2.46% on 2014-20, 48.5% / +4.63% on 2021-26); the other 756 trades 29.6%, +1.32%. A label only, chosen after seeing both periods;
  paper trades now keep their score (`p`), so the mark can be judged on fresh trades.

DIP: the order rests from the morning. A fill needs an open at or below the limit, or a low 0.3% under it; the fill bar's high does not count.
- 2021-26: t 4.2, still +3.02% at 0.60% cost, 6 of 6 years up. The same order on every stock on the same days hits 25.6%; the list adds +1.22% a trade (t 2.7).
- NSE prices: 32.7%, +3.55%. Without the 10 best days: 29.3%, +2.36%. A fill 2% under the limit instead of 0.3%: 34.3%, +2.91%.
- Only 11% of the fills are stocks that rose 12.63% above the signal close. Much of the profit is the rebound on the fill day
  (buying at that day's close instead gives −0.25% on 2014-20 and +2.22% on 2021-26). It is cheap buying of a good list, not mover spotting.

One ₹10L account with both, 10 slots, before tax: +24% a year with a −35% drawdown (2014-20), +32% and −17% (2021-26), every calendar year up.

What failed (2014-20, against round 3 at top 5): delivery %, trade counts and classic inputs added to M1/W1 (the 2-year delivery pilot did not
hold up); calmer trees, faster forgetting, a tail-sensitive label; market timing on recent movers. In 2021-26: the 1-month dip order (18.7% hits,
though +3.66%) and the 1-day dip order (worse than the same order on any stock).

Three main tests and dozens of 2014-20 looks were made, so expect less live. Paper has to confirm it: 100 trades on both lists take about 8 months.

Live checks: `parity4.py` (live inputs, chances and picks against the research), `book4.py` (`src/mover_book.py` over 2014-26: LIKELY with all
three profit and chance models gives the table's trades; one profit model instead of three drops 2014-20 to 30.3%).
`parity4.py` on 2026-09-01..11-20 (56 days): same picks on 31 of the 32 days with a pick, one extra borderline stock on the other; chances rank-correlate
0.9999. It prints INPUTS FAIL for two known, harmless gaps: `skew60` (research leaves it blank for ~4% of rows, live fills it) and `m_disp` on 2 days
(research drops a stock that did not trade the next day; live cannot know that).

Pipeline: `fetch_deliv.sh`, `raw4.py`, `feat4.py`, `raw_u.py`, `wf4u.py`, `ev4.py` (inputs and settings), `grid.py` (dip grid), `strong.py` (chance
cut-offs), `exam.py` (dip verdict), then `stress.py`, `stress_strong.py`, `limit_nse.py`, `bookdip.py`, `combo.py`.

## Kill switch (calibrated on the monthly R2 book, not guessed)
| rule | threshold | backtest |
|---|---|---|
| stop: drawdown | ≤ −38% | worst −37.7% |
| stop: 126-bar return minus basket | ≤ −34% | worst −34.0% |
| warn: same | ≤ −16% | 5th percentile −15.8% |

The 1-month and 1-week lists use the same three rules, set at the worst of their three training seeds (`round3/kill.py`):

| list | stop: drawdown | stop: 126-bar excess | warn |
|---|---|---|---|
| 1 month | ≤ −43% (worst −42.1%) | ≤ −36% (−35.8%) | ≤ −16% (−15.5%) |
| 1 week | ≤ −17% (worst −16.3%) | ≤ −40% (−39.6%) | ≤ −24% (−23.7%) |
| 1 week likely | ≤ −21% (worst −20.3%) | ≤ −50% (−49.3%) | ≤ −35% (−34.3%) |
| 1 week dip | ≤ −33% (worst −32.0%) | ≤ −44% (−43.3%) | ≤ −27% (−26.2%) |

The first idea, "stop if it trails the basket over 6 months", would have fired in 26% of 126-bar windows of a book that ended 3× the basket.

## Live parity (2026-10)
`src/mover_live.py` rebuilds features from 406 bars of raw bhavcopy.
Against the research panel, 16,257 stock-days matched:
- every feature has p99 relative difference ≤ 1.5e-7;
- score rank correlation 1.0000;
- top-5 overlap 100%.

`src/mover_book.py` fed the walk-forward picks reproduces the rep15 book (₹173.8L, 4,106 trades, max relative difference 2.5e-6).

## Known quirks
- Dip orders ignore ex-dates: a real order placed the evening before a split or bonus would fill at the lower ex-price, which is no bargain.
- ETFs in groups A/B (for example ITBEES, PSUBNKBEES) can be picked.
  0.7% of backtest alerts were ETF-like (+0.38%/trade, ~0 excess).
  They are kept so the live rules match the validated ones.
- Picks cluster by sector (for example PSU banks in Nov 2026). The backtest had the same behaviour.
- Expect a verdict only after 6-12 months of paper: about 25 trades a month, with yearly excess ranging from −0.8% to +3.0%.
