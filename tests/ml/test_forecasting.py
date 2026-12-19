"""Forecasting: temporal splits, baselines, metrics, tuning, forecast output and XGBoost persistence."""

from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from ml import forecasting as fc
from ml.features import HORIZON, forecast_frame
from tests.ml.synthetic import SMALL_GRID


@pytest.fixture(scope="module")
def frame_features(inputs):
    return forecast_frame(inputs.category_day)


def test_backtest_blocks_are_contiguous_weeks_ending_at_the_cutoff(inputs):
    cutoff = pd.Timestamp(inputs.window[1])
    test = fc.blocks(cutoff, fc.TEST_BLOCKS)
    assert len(test) == 8 and test[-1][1] == cutoff
    for (s1, e1), (s2, _) in pairwise(test):
        assert (e1 - s1).days == 6 and s2 == e1 + pd.Timedelta(days=1)
    tune = fc.blocks(cutoff, fc.TUNE_BLOCKS, end_offset_blocks=fc.TEST_BLOCKS)
    assert tune[-1][1] == test[0][0] - pd.Timedelta(days=1)


def test_every_fold_trains_only_on_earlier_days(frame_features, sk_factory):
    frame, features = frame_features
    preds, evaluation, test_blocks = fc.backtest(frame, features, sk_factory, SMALL_GRID[0])
    assert preds["fold"].nunique() == 8
    for fold, rows in preds.groupby("fold"):
        start = pd.Timestamp(test_blocks[fold][0])
        assert pd.Timestamp(rows["train_end"].iloc[0]) < start
        assert (rows["date"] >= start).all()
        assert rows["origin"].iloc[0] == (start - pd.Timedelta(days=1)).date().isoformat()
    assert evaluation["business_total"]["xgboost"]["n"] == 56


def test_baselines_are_lag7_and_the_four_week_weekday_mean(frame_features, sk_factory):
    frame, features = frame_features
    preds, _, _ = fc.backtest(frame, features, sk_factory, SMALL_GRID[0])
    row = preds.iloc[10]
    src = frame[(frame["date"] == row["date"]) & (frame["category"] == row["category"])].iloc[0]
    assert row["seasonal_naive"] == src["lag7"]
    assert row["weekday_average"] == pytest.approx(np.mean([src[f"lag{k}"] for k in (7, 14, 21, 28)]))


def test_metrics_values():
    m = fc.metrics([10, 20, 30], [12, 18, 30])
    assert m["mae"] == pytest.approx(4 / 3)
    assert m["rmse"] == pytest.approx(np.sqrt(8 / 3))
    assert m["wape"] == pytest.approx(4 / 60)
    assert m["r2"] == pytest.approx(1 - 8 / 200)
    assert fc.metrics([5, 5], [4, 6])["r2"] is None
    assert fc.metrics([], [])["n"] == 0


def test_tuning_uses_only_weeks_before_the_backtest(frame_features, sk_factory):
    frame, features = frame_features
    seen = []

    class Spy:
        def __init__(self, params, feats):
            self.inner = sk_factory(params, feats)

        def fit(self, X, y):
            seen.append(X["date"].max())
            self.inner.fit(X, y)
            return self

        def predict(self, X):
            return self.inner.predict(X)

    best, results = fc.tune(frame, features, lambda p, f: Spy(p, f), SMALL_GRID)
    cutoff = frame.loc[~frame["is_future"], "date"].max()
    first_test_day = fc.blocks(cutoff, fc.TEST_BLOCKS)[0][0]
    assert max(seen) < first_test_day - pd.Timedelta(days=7)
    assert best in SMALL_GRID and len(results) == len(SMALL_GRID)
    assert best == min(results, key=lambda r: r["mae"])["params"]


def test_forecast_covers_seven_days_per_category_and_is_not_negative(frame_features, sk_factory):
    frame, features = frame_features
    model, rows = fc.fit_final(frame, features, sk_factory, SMALL_GRID[0])
    out = fc.forecast(model, frame, features)
    assert len(out) == HORIZON * frame["category"].nunique()
    assert (out["predicted"] >= 0).all()
    assert out["date"].min() > rows["date"].max()


def test_xgboost_fit_save_and_reload(frame_features, tmp_path):
    pytest.importorskip("xgboost")
    frame, features = frame_features
    params = {"max_depth": 2, "eta": 0.1, "num_boost_round": 30}
    model, rows = fc.fit_final(frame, features, fc.xgb_factory, params)
    path = tmp_path / "model.json"
    model.save(path)
    again = fc.XGBForecaster.load(path, params, features)
    np.testing.assert_allclose(model.predict(rows.head(20)), again.predict(rows.head(20)), rtol=1e-6)
    assert fc.feature_importance(model)


def test_xgboost_is_deterministic(frame_features):
    pytest.importorskip("xgboost")
    frame, features = frame_features
    params = {"max_depth": 3, "eta": 0.1, "num_boost_round": 30}
    a, rows = fc.fit_final(frame, features, fc.xgb_factory, params)
    b, _ = fc.fit_final(frame, features, fc.xgb_factory, params)
    np.testing.assert_array_equal(a.predict(rows), b.predict(rows))
