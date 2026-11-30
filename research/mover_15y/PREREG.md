# Pre-registration, written 2026-11-29 21:39:02 before any 15y result was seen
Data: BSE bhavcopy panel 2012-07..2026-10 (bpanel.py), survivor-free, universe = bar universe.
Walk-forward: monthly expanding-window retrain, 37-day purge, OOS 2014-01..2026-10.
Design years: 2014-2020 (never seen by any earlier research). Confirm years: 2021-2026 (seen on NSE data, so not clean).
Rules (rep15.py): top-N/day, first signal only, skip UC-locked entry, limit +27.54% else bar-21 close, 0.30% cost.
Variants (max 10, all reported, none added later):
 V1 base      unchanged recipe, top 5
 V2 top3      replay only
 V3 top1      replay only
 V4 mult2     regime throttle: alert only if p >= 2x day's mean p (replay only)
 V5 mult3     same, 3x
 V6 ens       3-seed average model, top 5
 V7 ranklab   label = top-7% of the day by 21d max-high return (relative target), evaluated on fixed bar, top 5
 V8 stop15    V1 alerts with a -15% stop (close-based, next-open exit) - exit test only
Selection: pick by design years only (x_random, then P&L); report confirm years once.
Gate (all must hold, pooled 2014-2026): >=2x random; >=2x in >=2/3 of years; no year <1x; P&L>0 at 0.60% cost;
 NW t(P&L)>=2 and t(P&L - same-day random)>=2 by date (t>=3 for the chosen variant since 8 were tried). 30% hit = stretch only.

# Round 2 (POST-HOC), written 2026-11-29 22:18:54 after round 1 failed, before any round-2 result
Why: round 1 = volatility sorter. Top-5 up21 23% but dn21 29%; P&L flat (~0.5%) across all score deciles; non-survivor
alerts lose -3.6%/trade. Round 2 adds direction. Same data, WF, rules, design/confirm split.
 R1 updn    two models (up21, dn21), score = p_up - p_dn, top 5
 R2 reg     LGBMRegressor (same params) on per-date pct-rank of pnl21 (the trade's own P&L), top 5
 R3 lowdn   V1 score, but only stocks with p_dn <= that day's median p_dn, top 5
No other round-2 variants. Gate unchanged except t(P&L)>=3 AND t(excess)>=3 (11 variants tried in total),
plus model book must beat the EW universe basket over design years 2014-2020.
