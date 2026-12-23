# Round 4 pre-registration, written 2026-12-23 21:34:10 before any round-4 result on delivery/trade-count inputs
Why: the user wants "the absolute best which will complete my goal". Rounds 1-3 only used price and volume. The pilot (2024-07..2026-06, NSE
delivery %) was promising. Look so far on 2014-2020 with the round-3 models: fewer picks a day = more hits (top 1 22%, top 5 17%);
averaging 3 seeds helps a little; market timing on trailing movers does not work (autocorr 0.11).
Data: same survivor-free BSE panel + BSE delivery files (SCBSEALL, 2011-11..2026-12) + number of trades (BSE bhavcopy).
Trade rules unchanged: buy next open, limit at +27.54% / +12.63% / +5.71%, else close of bar 21 / 5 / 1, 0.30% cost, first signal only, skip circuit locks.
DESIGN = 2014-2020: every choice below is made here only. CONFIRM = 2021-2026-10: looked at once, for the chosen version and the round-3 baseline.
(The pilot already used 2024-07..2026-06 for delivery, so 2021-01..2024-06 is reported separately as the clean part.)
Input sets (nested): B = the 32 inputs now live. D = B + delivery (7: dp1 dp5 dp20 dz dvr1 dvr5 dpacc). T = D + trade count/size (4).
 A = T + classic price inputs with published priors (15: overnight/intraday split, steadiness of the trend, illiquidity, beta, own risk, skew,
 long-term reversal, same-month-last-year, circuit closes, ...).
Models: H (mover) + R (profit rank) as now; Z = regression on the per-date standardised trade P&L (tails count), used as H+R+Z or Z alone.
Settings: "now" (400 trees, 31 leaves) or "calm" (800 trees, lr 0.02, 15 leaves, min leaf 2000, 40% of inputs per tree).
Averaging: 1 model or the mean rank of 3 seeds. Picks a day: 1, 2, 3, 5.
Choice rule on DESIGN: input set/model/settings by the paired per-day P&L difference vs round 3 at top 5 (mean of seeds), must be > 0 with t >= 1.5 and
 hits not lower; ties go to the simpler one. Then picks a day by the highest hit rate with P&L not below top 5 and >= 60 trades a year.
Pass on CONFIRM: beats round 3 on P&L/trade AND hits, >= 2x random, P&L > 0 at 0.60% cost, t(excess) >= 2. The 30% hit line is reported as is.
Everything run is reported, including what fails. Nothing goes live without the user's yes.

# Added 2026-12-23 21:39:45, before any round-4 model result: a "chance of hitting" model
All models so far rank stocks within a day, so they cannot say "today's best pick has a 35% chance" vs "10% chance". The goal line (30% hits) needs that.
 U = plain probability that the stock touches the bar (label up21 / up5), inputs = set A + raw levels (own ATR, 20-day vol, returns, distance to high,
 circuit count, own risk, beta) + market levels (median ATR, spread of 20-day returns, share of recent movers). Yearly walk-forward, same recipe.
 "Strong pick" rule: among the day's top 20% by R (profit rank), at most 3 a day, alert only if U >= X. X is chosen on DESIGN as the lowest of
 20/25/30/35/40% whose realised hit rate is >= 30% with P&L > 0 and >= 100 alerts; confirmed once on 2021-2026-10. If no X works on DESIGN: report that.

# Added 2026-12-23 21:41:43, still before any round-4 model result
 Third setting "fade": as "now", but older days count less (weight halves every 3 years). Tested on the chosen input set only, like "calm" and Z.
 Live limit: the daily run keeps ~406 bars, so ltr (750 bars) is dropped from the final set unless leaving it out costs profit on DESIGN.

# Added 2026-12-23 21:42:04: entry gap (trade rule, no training). Buckets of open(t+1)/close(t)-1 for round-3 picks on DESIGN only; a skip rule is kept only if
 the skipped bucket loses money in M1 AND W1 with t <= -2 against the other picks, then confirmed once on 2021-2026.
 Result: W1 gap > 3% loses (t -5.2), M1 does not (t -0.5) -> by the rule above no joint skip rule. W1-only skip > 3% becomes a lead for CONFIRM.

# Added 2026-12-23 21:42:45, after seeing that picks opening lower do better on DESIGN, before any limit-order result
 Entry by limit order: buy only if the price falls to (1 - L%) x the signal day's close on the next day, else no trade. L = 0,1,2,3,4,5,7.
 Conservative fills: price must trade at least 0.3% below the limit (or open below it, then fill at the open). On the fill day the high does not count
 as a target hit unless the fill was at the open. Hold window and target % unchanged, measured from the fill price. Same 0.30% cost.
 Choice on DESIGN: the L with the best hit rate among those with P&L/trade above the open entry, >= 60 trades a year, and total profit (n x P&L) >= 60% of the open entry's.
 Result (DESIGN): by the rule above only M1 L=1% qualifies (hit 18.1 vs 17.0%, P&L 2.45 vs 2.20, 66% of the total profit). W1: no L keeps 60% of the total profit.
 Second, goal-first rule, written 2026-12-23 21:43:31 after seeing DESIGN, not CONFIRM: smallest L with hits >= 30%, P&L above the open entry and >= 50 trades a year.
 It gives W1 L=5% (30.9%, +1.95%, 58 a year). To be judged once on 2021-2026, also against random stocks bought with the same order.
 More DESIGN results with the round-3 models (3 seeds): W1, 10 orders a day at -7%: 92 fills a year, hit 35.3%, +2.04%/trade; 5 at -5%: 89, 29.7%, +1.71%; 20 at -7%: 163, 31.6%, +1.84%.
 M1, 10 at -7%: 79, 25.2%, +2.93%. Same orders on NSE prices: W1 -7% 35.6%, +2.30% (BSE 34.9%, +2.16%), 90% of BSE fills also fill on NSE.
 Most of the W1 profit is the rebound inside the fill day: waiting and buying at 3:25 PM after a 7% fall loses (-0.25%). So the order must already be resting.

# Dip list: final choice rule, written 2026-12-23 21:46:14 before any D/T/A/U result
 Grid on DESIGN with the chosen model: orders a day 5/10/20, L 3/5/7%, lists W1 and M1, unfilled orders may be placed again next day.
 Pick per list the cell with the highest total profit among those with hit rate >= 33% (3 points above the goal line, for luck) and >= 60 fills a year;
 if M1 has none: >= 25% instead, reported as failing the 30% line. Judge once on 2021-2026-10: pass = hits >= 30%, P&L > 0 at 0.60% cost, t(P&L) >= 2,
 more than random stocks bought with the same order (t >= 2), at least 5 of 6 years positive.

# Added 2026-12-23 21:47:15, before any 1-day dip result: 1-day list with a dip order
 Order as above (L = 3/5/7/10%, 10 orders a day), sell the same day: at +5.71% or the close. Daily bars do not show whether the high came before or after the fill,
 so a hit counts ONLY if the close itself is >= +5.71% above the fill (a lower bound; if hit, profit is capped at +5.71%). Score lists: D1 (H1+R1), W1, M1.

# Results on DESIGN, written 2026-12-23 22:08:46 (CONFIRM still untouched)
 Input sets vs round 3 at top 5, paired per pick-day P&L: D M1 -0.01 (t -0.0), W1 -0.01 (t -0.2); T M1 -0.09, W1 +0.08 (t 1.2); A M1 -0.29 (hits -2.4 pts, t -3.0), W1 +0.03.
 -> none reaches t >= 1.5: the round-3 inputs (B) stay. The 2-year delivery pilot did not hold up on 2014-2020.
 Dip grid with B: W1 -> 10 orders at -7% (35.3% hit, +2.04%, 92 a year, only cell with >= 33% and >= 60 fills). M1 -> no cell >= 33%; highest total among >= 25% and >= 60 fills = 5 orders at -5% (25.2%, +3.39%, 73 a year).
 Lead only (chosen after seeing it): set A dips on W1, 10 at -7%: 36.7%, +2.56% (t 5.4).
 1-day dip, D1 list, 10 at -7%: at least 26.5% hit, at least +0.51% (t 5.5), but only +0.13% over the same order on all stocks (t 1.2). Lead only.

# "Chance of hitting" results on DESIGN, written 2026-12-23 22:13:25 (CONFIRM still untouched)
 W1 (5 days): X = 25% by the pre-set rule (lowest X with hits >= 30%, P&L > 0, >= 100 alerts): 579 alerts (83 a year), 33.7% hit (3.4x), +1.34% (t 1.6), excess +1.65 (t 3.0), 7/7 years up.
  Lead only: X = 35%: 219 alerts, 44.3%, +2.58% (t 2.6). X = 30%: 339, 37.2%, +1.84%.
 M1 (21 days): no X reaches 30% hits with >= 100 alerts (best 22.0%). The rule fails for M1 and is dropped there.
 To be judged once on 2021-2026-10: W1, best 3 a day of the top 20% by R, U5 >= 25%. Pass = hits >= 30%, P&L > 0 at 0.60% cost, t(excess) >= 2, >= 2x random, >= 5 of 6 years up.

# FINAL CHOICE, written 2026-12-23 22:33:02, before any look at 2021-2026 with round-4 rules
 Settings on DESIGN vs round 3 (needs P&L diff > 0, t >= 1.5, hits not lower): calm M1 -0.07 / W1 -0.01; fade M1 +0.06 (t 0.35) / W1 -0.02; H+R+Z M1 +0.24 (t 1.43, hits -0.4) / W1 +0.03 (t 0.70, hits -0.5);
 Z alone worse. None passes -> the round-3 models (B-now: 32 inputs, H + R, 400 trees) stay.
 To be judged once on 2021-01-01..2026-10-31, 3 seeds:
  1. DIP W1: 10 orders at -7%, 5-day bar. 2. DIP M1: 5 orders at -5%, 21-day bar. 3. STRONG W1: U5 >= 25%, best 3 a day of the top 20% by R, bought at the open.
 Pass rules for each as written above. Leads, reported but unable to pass: D1 dip 10 at -7%, W1 5 at -5%, STRONG at 30/35%, W1 skip of gaps > 3%.
 Three main tests: with that many tries one t = 2 by luck is more likely; t >= 2.4 on all counts = strong, 2.0-2.4 = pass but thin.

# CONFIRM 2021-01..2026-10, dip orders and baseline, read once 2026-12-23 22:33:37
 DIP W1 10 at -7%: 77 fills a year, hit 33.4%, +3.32% (t 4.2), +3.02 at 0.60% cost, vs same order on all stocks +1.22 (t 2.7), 6/6 years up -> PASS (hits >= 30% in 3 of 6 years: 21, 24, 25).
 DIP M1 5 at -5%: 73 a year, hit 18.7%, +3.66% (t 3.2), vs same order +1.83 (t 2.1), 6/6 years up -> FAILS the 30% line, profit side holds.
 D1 dip: worse than the same order on all stocks (-0.28, t -2.1) -> dead. W1 5 at -5%: 25.7%, +2.05% (lead fails the 30% line).
 Baseline at the open: M1 18.0%, +2.90; W1 17.9%, +0.87.

# Stress checks on the W1 dip, 2021-01..2026-10, 2026-12-23 22:34:46
 NSE prices: 32.7% hit, +3.55% (BSE same stocks 33.0%, +3.48%), 88% of fills also fill on NSE. Without 10 busiest days 31.2%, +2.59 (t 3.9); without 10 best days 29.3%, +2.36 (t 3.8);
 without 10 best stocks 31.2%, +2.92. Must trade 2% below the price to fill: 34.3%, +2.91 (t 2.1). Lower-circuit exits sold later: +3.17 (t 3.5). 2021-23 +3.87, 2024-26 +2.86.
 Winners 68%, 1 in 20 trades loses 14% or more, worst -50%. Rs 10L book, 10 slots: +22.2% a year, worst fall -9%, 69 trades a year, all years up (worst +14%); about 1 position open on average.
 Honest limit: only 11.2% of fills had the stock itself reach +12.63% above the signal close. It is "buy a good list cheap", not "spot the mover".

# CONFIRM 2021-01..2026-10, STRONG W1 (U5 >= 25%), read once 2026-12-23 22:39:48
 603 alerts on 421 days (103 a year), said 35% came 32.7% (3.95x random), +1.23% (t 1.6), +0.93 at 0.60% cost, excess +1.27 (t 2.3), 6/6 years up -> PASS, but thin (t 2.0-2.4 band; plain P&L t only 1.6).
 Leads: X 30%: 432, 36.8%, +1.39; X 35%: 279, 41.6%, +1.86 (t ex 2.2).

# STRONG stress checks and combined account, 2026-12-23 22:41:17 (after the exam: description, not new tests to pass)
 Without 10 best days: 30.7%, +0.71 (t 1.2; ex t 1.9). Without 10 best stocks: 30.6%, +0.76 (t 0.9). Each single seed: 31.4-34.5%, +1.20 to +1.40.
 Counting: an alerted stock that opens locked at upper circuit cannot be bought and is not re-alerted for 5 days (same as the live book). Re-alerting it next day (675 alerts) drops P&L to +0.77.
 A first version of the "locked" check also dropped stocks that opened at their high and fell all day (look-ahead, gave +2.41): discarded.
 Lead confirmed: W1 opens > 3% up are worse than the other picks of the same day, 2021-26 -1.74 (t -3.1), 2014-20 -2.89 (t -5.2). STRONG with that skip: 2021-26 438 alerts, 33.3%, +2.03 (t 3.6);
 2014-20 493 alerts, 33.3%, +1.63 (t 1.8). The combination was put together after seeing both parts.
 One Rs 10L account, 10 slots, STRONG + skip + DIP: 2021-26 +32.1%/yr, worst fall -17%, 128 trades/yr, 31.1% hit, +2.29/trade; 2014-20 +24.1%/yr, -35%, 135/yr, 33.6%, +1.79. At 0.60% cost +27.2 / +19.4.
 Every calendar year positive in both (lowest +4% in 2016). Before tax.

# Going live (user said yes), written 2026-12-23 22:51:27 before the retrain without ltr
 Set L = U without ltr (needs 750 bars; the daily run keeps ~406). Kept if on DESIGN the 25% rule still gives >= 30% hits, P&L > 0 and P&L not lower than U's by more than 0.3. 2021-26 is then a re-check, not a choice.
 Live version to be replayed: chance = mean of 3 seeds of L, profit rank = the live mover_r5 recipe (seed 0), best 3 a day of the top 20%, >= 25%, skip opens > 3% up.
