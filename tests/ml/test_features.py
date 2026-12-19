"""Feature generation: leakage prevention, future rows, warm-up and the robust z-score rules."""

import numpy as np
import pandas as pd
import pytest

from ml.features import (
    HORIZON,
    TARGET,
    WARMUP_DAYS,
    business_day_features,
    category_day_features,
    forecast_frame,
    model_matrix,
    product_day_features,
    robust_z,
    training_rows,
)


def test_forecast_features_never_use_the_last_seven_days(inputs):
    frame, features = forecast_frame(inputs.category_day)
    day = pd.Timestamp(inputs.window[0]) + pd.Timedelta(days=80)
    changed = inputs.category_day.copy()
    recent = (changed["date"] > day - pd.Timedelta(days=HORIZON)) & (changed["date"] <= day)
    changed.loc[recent, [TARGET, "avg_unit_price", "discounts", "gross_sales"]] *= 50
    frame2, _ = forecast_frame(changed)
    a = frame[frame["date"] == day][features].reset_index(drop=True)
    b = frame2[frame2["date"] == day][features].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_a_change_seven_days_earlier_does_reach_the_features(inputs):
    frame, _ = forecast_frame(inputs.category_day)
    day = pd.Timestamp(inputs.window[0]) + pd.Timedelta(days=80)
    changed = inputs.category_day.copy()
    changed.loc[changed["date"] == day - pd.Timedelta(days=HORIZON), TARGET] *= 50
    frame2, _ = forecast_frame(changed)
    assert not frame[frame["date"] == day]["lag7"].equals(frame2[frame2["date"] == day]["lag7"])


def test_future_rows_cover_the_horizon_and_are_complete(inputs):
    frame, features = forecast_frame(inputs.category_day)
    future = frame[frame["is_future"]]
    cutoff = pd.Timestamp(inputs.window[1])
    assert future["date"].min() == cutoff + pd.Timedelta(days=1)
    assert future["date"].max() == cutoff + pd.Timedelta(days=HORIZON)
    assert len(future) == HORIZON * inputs.category_day["category"].nunique()
    assert future[TARGET].isna().all()
    assert future[features].notna().all().all()


def test_no_same_day_columns_are_features(inputs):
    _, features = forecast_frame(inputs.category_day)
    assert not {TARGET, "orders", "units", "avg_unit_price", "discounts", "gross_sales"} & set(features)
    assert "month" not in features


def test_training_rows_exclude_warmup_and_future(inputs):
    frame, features = forecast_frame(inputs.category_day)
    rows = training_rows(frame, features)
    assert not rows["is_future"].any()
    assert rows[features].notna().all().all()
    assert rows["date"].min() >= pd.Timestamp(inputs.window[0]) + pd.Timedelta(days=34)


def test_horizon_is_validated(inputs):
    with pytest.raises(ValueError):
        forecast_frame(inputs.category_day, horizon=8)
    with pytest.raises(ValueError):
        forecast_frame(inputs.category_day, horizon=0)


def test_robust_z_uses_the_floor_when_history_is_flat():
    z = robust_z(np.array([12.0]), np.array([10.0]), np.array([0.0]), np.array([1.0]))
    assert z[0] == pytest.approx(2.0)
    assert np.isnan(robust_z(np.array([1.0]), np.array([np.nan]), np.array([1.0]), np.array([1.0]))[0])


def test_zero_sales_on_a_low_volume_product_is_not_extreme(inputs):
    frame, _, _ = product_day_features(inputs.product_day, use_gap=False)
    low = frame[(frame["product_id"] == "P0005") & frame["scorable"] & (frame["units"] == 0)]
    assert len(low) and low["z_units"].abs().max() < 3


def test_stockout_days_are_not_demand_evidence():
    days = pd.date_range("2026-01-01", periods=60, freq="D")
    pdays = pd.DataFrame({"date": days, "product_id": "P1", "category": "Tops", "units": 20.0, "units_sold": 20,
                          "units_received": 0, "units_returned": 0, "closing_stock": 100, "reorder_point": 10,
                          "is_stockout": False})
    pdays.loc[50, ["units", "units_sold", "closing_stock", "is_stockout"]] = [0.0, 0, 0, True]
    frame, _, inputs_cols = product_day_features(pdays, use_gap=False)
    row = frame.iloc[50]
    assert row["z_units"] == 0.0 and row["stockout_flag"] == 1.0
    assert "stockout_flag" in inputs_cols


def test_missing_inventory_rows_are_neutral(inputs):
    pdays = inputs.product_day.copy()
    pdays.loc[pdays.index[500:510], ["closing_stock", "units_sold", "units_received", "units_returned"]] = pd.NA
    frame, _, cols = product_day_features(pdays, use_gap=False)
    matrix = model_matrix(frame, cols)
    assert np.isfinite(matrix).all()


def test_warmup_rows_are_not_scored(inputs):
    for frame, _, _ in (business_day_features(inputs.business_day, inputs.variable_expenses),
                        category_day_features(inputs.category_day, inputs.product_day)):
        first = frame.loc[frame["scorable"], "date"].min()
        assert first == pd.Timestamp(inputs.window[0]) + pd.Timedelta(days=WARMUP_DAYS)


def test_weekday_baseline_is_not_shifted_by_one_earlier_spike(inputs):
    frame, _, _ = category_day_features(inputs.category_day, inputs.product_day)
    spike_day = pd.Timestamp(inputs.window[0]) + pd.Timedelta(days=100)
    week_later = frame[(frame["category"] == "Dresses") & (frame["date"] == spike_day + pd.Timedelta(days=7))]
    assert abs(float(week_later["z_net_sales"].iloc[0])) < 3


def test_model_matrix_clips_and_fills():
    f = pd.DataFrame({"z_a": [50.0, np.nan, -50.0]})
    m = model_matrix(f, ["z_a"])
    assert m.tolist() == [[10.0], [0.0], [-10.0]]
