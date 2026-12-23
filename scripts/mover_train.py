"""Train a mover model from the 15-year research panel and write models/<name>.{txt,json}.

LABEL (default pnl21) picks the model:
  pnl21 -> mover_r2, pnl5 -> mover_r5    will it make money: per-date rank of the trade P&L
  hi21 -> mover_h21, hi5 -> mover_h5     will it be a mover: day's top 7% by highest price in the window
The 1-month list uses mover_h21 + mover_r2, the 1-week list mover_h5 + mover_r5.

R2: same recipe as research/mover_15y/wf15.py with the `reg` variant: per-date
percentile-rank features (market features left raw) + month, LightGBM
regressor on the per-date percentile rank of pnl21, rows dated before
cutoff - 37 days (the purge keeps every training label fully known).

Walk-forward evidence: one refit per year scores the same as monthly
(research/mover_15y/README.md), so retrain once a year, in January.

usage: python scripts/mover_train.py PANEL_DIR [CUTOFF=YYYY-MM-DD] [OUT_STEM or -] [LABEL]
  PANEL_DIR holds bpanel.pkl (and hi.pkl for the hi labels) from research/mover_15y/round3/st1.py + st2.py
"""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.mover_live import MKT, MODELS  # noqa: E402

LABELS = {"pnl21": "mover_r2", "pnl5": "mover_r5", "hi21": "mover_h21", "hi5": "mover_h5"}
PURGE_DAYS = 37
PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=500,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)


def features(P: pd.DataFrame) -> list[str]:
    return [c for c in P.columns if c not in ("date", "ticker", "up_streak") and c[:2] not in ("up", "dn")
            and not c.startswith(("end", "pnl", "mae"))]


def design(P: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    X = P[feats].copy()
    for f in feats:
        if f not in MKT:
            X[f] = P.groupby("date")[f].rank(pct=True)
    X["month"] = P.date.dt.month
    return X.apply(pd.to_numeric, errors="coerce").astype("float32")


def target(P: pd.DataFrame, label: str, panel_dir: str) -> pd.Series:
    if label.startswith("hi"):
        hi = pd.read_pickle(Path(panel_dir) / "hi.pkl")[label]
        return (hi.groupby(P.date).rank(pct=True) > 0.93).astype("int8")
    return P.groupby("date")[label].rank(pct=True).astype("float32")


def main(panel_dir: str, cutoff: str | None = None, out_stem: str | None = None, label: str = "pnl21") -> None:
    import lightgbm as lgb
    cut = pd.Timestamp(cutoff or date.today().isoformat())
    P = pd.read_pickle(Path(panel_dir) / "bpanel.pkl")
    feats = features(P)
    tr = (P.date < cut - pd.Timedelta(days=PURGE_DAYS)).values
    X = design(P, feats)
    y = target(P, label, panel_dir)
    mdl = (lgb.LGBMClassifier if label.startswith("hi") else lgb.LGBMRegressor)(**PARAMS).fit(X[tr], y[tr])
    stem = out_stem if out_stem not in (None, "-") else str(MODELS / LABELS[label])
    model_path, meta_path = Path(stem + ".txt"), Path(stem + ".json")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    mdl.booster_.save_model(str(model_path))
    meta = {"features": feats, "params": PARAMS, "label": label, "cutoff": str(cut.date()),
            "train_rows": int(tr.sum()), "train_first": str(P.date[tr].min().date()),
            "train_last": str(P.date[tr].max().date()),
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    meta_path.write_text(json.dumps(meta, indent=1) + "\n")
    print(f"trained on {meta['train_rows']} rows {meta['train_first']}..{meta['train_last']} -> {model_path}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(*a[:4])
