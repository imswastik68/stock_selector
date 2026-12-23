# Round 3 pre-registration, written 2026-12-23 20:06:27 before any round-3 result
Why: rounds 1-2 optimised EITHER hitting +27.54% (hits 20%, loses money) OR profit (R2: makes money, hits 11%).
Nobody tested a score that asks for both. The user's goal needs both.
Goal rule (30% was Claude's number and is only a stretch line): hits >= 2x a random tradable stock on the same days,
AND profit per trade > 0 after cost, AND the Rs 10L book beats the all-stock basket.
Data/rules: unchanged. BSE survivor-free panel, yearly walk-forward (37-day purge), OOS 2014-01..2026-10, top 5/day,
first signal only, skip upper-circuit locks, buy next open, sell at bar else window close, 0.30% cost.
Models: H = mover model, V7 recipe (label = top 7% of the day by max-high over the window). R = profit model, R2 recipe.
Variants (6, all reported, none added later):
 M1 sum    1 month: pct-rank(H) + pct-rank(R), equal weight
 M2 gate   1 month: highest H among the day's top 20% by R
 M3 mom    1 month: highest 12-month return (known pooled result: 2.70x, +1.64%; never judged by year)
 M4 momR   1 month: highest 12-month return among the day's top 20% by R
 W1 sum    1 week (+12.63%, 5 bars): as M1 with 1-week labels
 W2 gate   1 week: as M2 with 1-week labels
Selection uses 2014-2020 only: among variants with >= 2x random and P&L > 0 there, take the highest t(excess).
Confirm on 2021-2026 (looked at once): >= 2x random, P&L > 0, excess > 0 with t >= 2.
Overall gate (17+ variants tried so far): pooled t(excess) >= 3, P&L > 0 at 0.60% cost, >= 2x in >= 2/3 of years,
no year < 1x, book beats basket. Anything short of this is a lead for paper, not a proven system.
Sanity: rebuilt R2 yearly must reproduce about +2.44%/trade, excess +1.61%, t 5.8, Rs 196L.

# Added 2026-12-23 20:23:00, after the main results and stress tests, before looking at any Nov-Dec 2026 result
Fresh check: signals 2026-11-02 .. 2026-12-21 (never used by any earlier round). Models = the 2026 walk-forward fit (data to 2025-11-24).
Report M1, M2, W1, W2 and R2 whatever comes out. Finished trades scored by the usual rules; open trades marked at the 12-22 close.
The sample is about 7 weeks, so it can only warn, not prove.

# Added 2026-12-23 20:52:33, before any 1-day result: the third line of the goal (+5.71% in 1 day) had no variant
 D1 sum    1 day: pct-rank(H1) + pct-rank(R1), same recipe with 1-day labels, top 5/day, buy at the open, sell at +5.71% or that day's close,
           not repeated the next day, 0.30% cost. Book: each day's equity split equally over 5 slots.
Same gate as the others. One variant, no tuning, reported whatever comes out. Variants tried in total: 24+.
