"""XGBoost forecasting of daily net sales per category, 7 days ahead, with two baselines.

Evaluation is a rolling-origin backtest: the last 8 weeks are predicted one 7-day block at a time, each by a model
trained only on the days before that block (an expanding window). Features use data at least 7 days old, so every
prediction in a block is one that could have been made at the block's origin. Hyperparameters are chosen once, on
the 4 weeks before the backtest, never on the backtest weeks themselves.

Baselines
- seasonal naive: the same weekday one week earlier (lag7);
- weekday average: the mean of the same weekday over the previous 4 weeks (wk4_mean).

No prediction intervals are produced: with 181 days of data they would not be statistically supported. The
backtest error is reported next to the forecast instead.
"""

import math

import numpy as np
import pandas as pd

from ml.features import TARGET, training_rows

BLOCK_DAYS = 7
TEST_BLOCKS = 8
TUNE_BLOCKS = 4
BASE_PARAMS = {"objective": "reg:squarederror", "tree_method": "hist", "subsample": 1.0, "colsample_bytree": 1.0,
               "min_child_weight": 1.0, "lambda": 1.0, "seed": 0, "nthread": 1}
GRID = [{"max_depth": d, "eta": e, "num_boost_round": n} for d in (2, 3, 4) for e in (0.05, 0.1) for n in (150, 300)]


class XGBForecaster:
    """A thin wrapper over the native XGBoost API (Booster + DMatrix), saved as XGBoost's own JSON model format."""

    def __init__(self, params: dict, features: list):
        self.params = {**BASE_PARAMS, **{k: v for k, v in params.items() if k != "num_boost_round"}}
        self.rounds = int(params.get("num_boost_round", 300))
        self.features = list(features)
        self.booster = None

    def fit(self, X: pd.DataFrame, y) -> "XGBForecaster":
        import xgboost as xgb
        dtrain = xgb.DMatrix(X[self.features].to_numpy(dtype=float), label=np.asarray(y, dtype=float),
                             feature_names=self.features)
        self.booster = xgb.train(self.params, dtrain, num_boost_round=self.rounds)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        import xgboost as xgb
        return self.booster.predict(xgb.DMatrix(X[self.features].to_numpy(dtype=float), feature_names=self.features))

    def save(self, path) -> None:
        self.booster.save_model(str(path))

    @classmethod
    def load(cls, path, params: dict, features: list) -> "XGBForecaster":
        import xgboost as xgb
        model = cls(params, features)
        model.booster = xgb.Booster()
        model.booster.load_model(str(path))
        return model


def xgb_factory(params: dict, features: list) -> XGBForecaster:
    return XGBForecaster(params, features)


# ------------------------------------------------------------ metrics

def metrics(actual, predicted) -> dict:
    """MAE, RMSE, R² (None when the actuals have no variance) and WAPE (Σ|error| / Σ|actual|)."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    mask = np.isfinite(a) & np.isfinite(p)
    a, p = a[mask], p[mask]
    if not len(a):
        return {"n": 0, "mae": None, "rmse": None, "r2": None, "wape": None}
    err = a - p
    ss_tot = float(((a - a.mean()) ** 2).sum())
    denom = float(np.abs(a).sum())
    return {"n": len(a), "mae": float(np.abs(err).mean()), "rmse": float(math.sqrt((err ** 2).mean())),
            "r2": (1.0 - float((err ** 2).sum()) / ss_tot) if ss_tot > 0 else None,
            "wape": float(np.abs(err).sum() / denom) if denom > 0 else None}


METHODS = {"xgboost": "xgboost", "seasonal_naive": "lag7", "weekday_average": "wk4_mean"}


def evaluate(predictions: pd.DataFrame) -> dict:
    """Metrics per method at three levels: all category-days, each category, and the business total per day."""
    out = {"category_day": {}, "business_total": {}, "by_category": {}}
    total = predictions.groupby("date")[["actual", *METHODS]].sum(min_count=1)
    for method in METHODS:
        out["category_day"][method] = metrics(predictions["actual"], predictions[method])
        out["business_total"][method] = metrics(total["actual"], total[method])
    for category, rows in predictions.groupby("category"):
        out["by_category"][str(category)] = {m: metrics(rows["actual"], rows[m]) for m in METHODS}
    return out


# ------------------------------------------------------------ backtest

def blocks(cutoff: pd.Timestamp, count: int, end_offset_blocks: int = 0) -> list:
    """`count` consecutive 7-day blocks ending `end_offset_blocks` blocks before the cutoff (oldest first)."""
    out = []
    last_end = cutoff - pd.Timedelta(days=BLOCK_DAYS * end_offset_blocks)
    for i in range(count, 0, -1):
        end = last_end - pd.Timedelta(days=BLOCK_DAYS * (i - 1))
        out.append((end - pd.Timedelta(days=BLOCK_DAYS - 1), end))
    return out


def rolling_predictions(frame: pd.DataFrame, features: list, factory, params: dict, block_list: list) -> pd.DataFrame:
    """Predict each block with a model trained only on rows dated before the block's first day."""
    rows = training_rows(frame, features)
    pieces = []
    for fold, (start, end) in enumerate(block_list):
        train = rows[rows["date"] < start]
        test = rows[(rows["date"] >= start) & (rows["date"] <= end)]
        if train.empty or test.empty:
            continue
        model = factory(params, features).fit(train, train[TARGET])
        pieces.append(pd.DataFrame({
            "fold": fold, "origin": (start - pd.Timedelta(days=1)).date().isoformat(),
            "date": test["date"].to_numpy(), "category": test["category"].astype(str).to_numpy(),
            "actual": test[TARGET].to_numpy(dtype=float), "xgboost": model.predict(test),
            "lag7": test["lag7"].to_numpy(dtype=float), "wk4_mean": test["wk4_mean"].to_numpy(dtype=float),
            "train_rows": len(train), "train_end": train["date"].max().date().isoformat()}))
    if not pieces:
        return pd.DataFrame(columns=["fold", "origin", "date", "category", "actual", "xgboost", "lag7", "wk4_mean"])
    out = pd.concat(pieces, ignore_index=True)
    return out.rename(columns={"lag7": "seasonal_naive", "wk4_mean": "weekday_average"})


def tune(frame: pd.DataFrame, features: list, factory, grid=GRID) -> tuple[dict, list]:
    """Pick hyperparameters by mean MAE over the 4 blocks before the backtest (ties: first in grid order)."""
    cutoff = frame.loc[~frame["is_future"], "date"].max()
    tune_blocks = blocks(cutoff, TUNE_BLOCKS, end_offset_blocks=TEST_BLOCKS)
    results = []
    for params in grid:
        preds = rolling_predictions(frame, features, factory, params, tune_blocks)
        mae = metrics(preds["actual"], preds["xgboost"])["mae"] if len(preds) else None
        results.append({"params": params, "mae": mae})
    scored = [r for r in results if r["mae"] is not None]
    if not scored:
        raise RuntimeError("no tuning fold had training data")
    best = min(scored, key=lambda r: r["mae"])
    return best["params"], results


def backtest(frame: pd.DataFrame, features: list, factory, params: dict) -> tuple[pd.DataFrame, dict, list]:
    """Predictions and metrics for the last 8 weeks (8 rolling-origin folds)."""
    cutoff = frame.loc[~frame["is_future"], "date"].max()
    test_blocks = blocks(cutoff, TEST_BLOCKS)
    preds = rolling_predictions(frame, features, factory, params, test_blocks)
    return preds, evaluate(preds), [(s.date().isoformat(), e.date().isoformat()) for s, e in test_blocks]


def fit_final(frame: pd.DataFrame, features: list, factory, params: dict):
    """The model for the forecast: trained on every usable row up to the data cutoff."""
    rows = training_rows(frame, features)
    return factory(params, features).fit(rows, rows[TARGET]), rows


def forecast(model, frame: pd.DataFrame, features: list) -> pd.DataFrame:
    """Predictions for the future rows (the days after the cutoff), never negative."""
    future = frame[frame["is_future"]]
    if future[features].isna().any().any():
        raise RuntimeError("future feature rows are incomplete")
    return pd.DataFrame({"date": future["date"].to_numpy(), "category": future["category"].astype(str).to_numpy(),
                         "predicted": np.clip(model.predict(future), 0, None)})


def feature_importance(model) -> dict:
    """Total-gain importance per feature from the XGBoost booster (empty for other regressors)."""
    booster = getattr(model, "booster", None)
    if booster is None:
        return {}
    scores = booster.get_score(importance_type="total_gain")
    total = sum(scores.values()) or 1.0
    return {k: v / total for k, v in sorted(scores.items(), key=lambda kv: -kv[1])}
