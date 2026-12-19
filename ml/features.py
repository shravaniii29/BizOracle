"""Feature engineering for both models. Pure pandas/numpy, no model code.

Forecasting (category-day net sales, 7-day direct horizon)
    Every feature for date d uses only data from d-7 or earlier (shifts of at least 7 days), so a forecast made
    at the end of day d-7 has all of it. Calendar features are known in advance. No same-day value is used.

Anomaly detection (business-day, category-day, product-day)
    Each metric is compared with the entity's OWN history before day d (never with other entities), as a robust
    z-score: (value - baseline) / spread. The baseline is a trailing median, a trailing mean (counts) or the
    same-weekday median of the previous 4 weeks (sales); the spread is the median absolute deviation from the
    trailing baseline (x 1.4826), with a floor so a flat history cannot make every change look infinite.
    The z-scores are the Isolation Forest's inputs and the evidence for explanations and severity.
"""

import numpy as np
import pandas as pd

HORIZON = 7                        # days ahead; every forecast feature is shifted by at least this much
TARGET = "net_sales"
LAGS = (7, 14, 21, 28)
WARMUP_DAYS = 28                   # anomaly scoring starts once 28 days of history exist
MAD_SCALE = 1.4826                 # MAD → standard deviation for normally distributed data
Z_CLIP = 10.0                      # z-scores are clipped for the Isolation Forest input

CALENDAR_FEATURES = ["dow", "is_weekend", "dom"]
LAG_FEATURES = [f"lag{k}" for k in LAGS] + ["wk4_mean", "roll7_mean", "roll7_std", "roll28_mean", "roll28_std",
                                            "price_lag7", "discount_rate_lag7"]


# ============================================================ forecasting

def forecast_frame(category_day: pd.DataFrame, horizon: int = HORIZON) -> tuple[pd.DataFrame, list]:
    """One row per (category, date) for the data window plus `horizon` future days after the cutoff.

    Returns (frame, feature_columns). Future rows have target NaN and fully computed features.
    """
    if horizon < 1 or horizon > HORIZON:
        raise ValueError(f"horizon must be between 1 and {HORIZON}")
    data = category_day[["date", "category", TARGET, "avg_unit_price", "discounts", "gross_sales"]].copy()
    data["date"] = pd.to_datetime(data["date"]).dt.normalize()
    data["category"] = data["category"].astype("string")
    categories = sorted(data["category"].dropna().unique().tolist())
    start, cutoff = data["date"].min(), data["date"].max()
    dates = pd.date_range(start, cutoff + pd.Timedelta(days=horizon), freq="D")
    grid = pd.MultiIndex.from_product([categories, dates], names=["category", "date"]).to_frame(index=False)
    grid["category"] = grid["category"].astype("string")
    frame = grid.merge(data, on=["category", "date"], how="left").sort_values(["category", "date"])
    frame = frame.reset_index(drop=True)
    frame["is_future"] = frame["date"] > cutoff

    g = frame.groupby("category", sort=False)
    y = g[TARGET]
    for k in LAGS:
        frame[f"lag{k}"] = y.shift(k)
    frame["wk4_mean"] = frame[[f"lag{k}" for k in LAGS]].mean(axis=1, skipna=False)
    shifted = y.shift(HORIZON)
    sg = shifted.groupby(frame["category"], sort=False)
    frame["roll7_mean"] = sg.transform(lambda s: s.rolling(7, min_periods=7).mean())
    frame["roll7_std"] = sg.transform(lambda s: s.rolling(7, min_periods=7).std())
    frame["roll28_mean"] = sg.transform(lambda s: s.rolling(28, min_periods=28).mean())
    frame["roll28_std"] = sg.transform(lambda s: s.rolling(28, min_periods=28).std())
    frame["price_lag7"] = g["avg_unit_price"].shift(HORIZON)
    rate = frame["discounts"] / frame["gross_sales"].where(frame["gross_sales"] > 0)
    frame["discount_rate_lag7"] = rate.groupby(frame["category"], sort=False).shift(HORIZON)

    frame["dow"] = frame["date"].dt.day_of_week
    frame["is_weekend"] = (frame["dow"] >= 5).astype(int)
    frame["dom"] = frame["date"].dt.day
    cat_columns = []
    for name in categories:
        column = "cat_" + "".join(ch if ch.isalnum() else "_" for ch in name.lower())
        frame[column] = (frame["category"] == name).astype(int)
        cat_columns.append(column)
    features = CALENDAR_FEATURES + LAG_FEATURES + cat_columns
    return frame, features


def training_rows(frame: pd.DataFrame, features: list) -> pd.DataFrame:
    """Rows with a known target and every feature present (drops the warm-up and the future)."""
    mask = ~frame["is_future"] & frame[TARGET].notna() & frame[features].notna().all(axis=1)
    return frame[mask]


# ============================================================ anomaly features

def _trailing(series: pd.Series, groups, window: int, how: str) -> pd.Series:
    """A per-entity statistic of the PREVIOUS `window` days (the current day is excluded)."""
    prev = series.groupby(groups, sort=False).shift(1)
    roll = prev.groupby(groups, sort=False)
    if how == "median":
        return roll.transform(lambda s: s.rolling(window, min_periods=window).median())
    if how == "mean":
        return roll.transform(lambda s: s.rolling(window, min_periods=window).mean())
    raise ValueError(how)


def _spread(series: pd.Series, baseline: pd.Series, groups, window: int) -> pd.Series:
    """Robust spread: 1.4826 x the trailing median of |value - its own trailing baseline| (previous days only)."""
    deviation = (series - baseline).abs()
    return MAD_SCALE * _trailing(deviation, groups, window, "median")


def robust_z(value, baseline, spread, floor) -> pd.Series:
    """(value - baseline) / max(spread, floor). NaN when the value or baseline is missing."""
    scale = np.maximum(np.asarray(spread, dtype=float), np.asarray(floor, dtype=float))
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, np.nan)
    return (np.asarray(value, dtype=float) - np.asarray(baseline, dtype=float)) / scale


def _median_metric(frame, column, groups, window, rel_floor=0.0, abs_floor=0.0):
    """Trailing-median baseline with a relative and absolute floor on the spread."""
    value = frame[column].astype(float)
    base = _trailing(value, groups, window, "median")
    spread = _spread(value, base, groups, window)
    floor = np.maximum(rel_floor * base.abs().fillna(0), abs_floor)
    return base, robust_z(value, base, spread, floor)


def _weekday_metric(frame, column, groups, rel_floor=0.05):
    """Same-weekday MEDIAN of the previous 4 weeks as baseline (one earlier spike does not shift it); spread of the
    daily residuals over the previous 56 days."""
    value = frame[column].astype(float)
    g = value.groupby(groups, sort=False)
    base = pd.concat([g.shift(k) for k in LAGS], axis=1).median(axis=1, skipna=False)
    residual = value - base
    spread = MAD_SCALE * _trailing(residual.abs(), groups, 56, "median")
    spread = spread.fillna(MAD_SCALE * _trailing(residual.abs(), groups, 28, "median"))
    floor = np.maximum(rel_floor * base.abs().fillna(0), 1.0)
    return base, robust_z(value, base, spread, floor)


def _count_metric(frame, column, groups, window=28):
    """Counts: trailing mean baseline; spread floored at sqrt(mean + 1) (the natural spread of a count)."""
    value = frame[column].astype(float)
    base = _trailing(value, groups, window, "mean")
    spread = _spread(value, base, groups, window)
    floor = np.sqrt(base.clip(lower=0).fillna(0) + 1.0)
    return base, robust_z(value, base, spread, floor)


def _expected_count_metric(frame, num_col, den_col, groups, window=28):
    """Sparse event counts (returns): expected = the entity's trailing rate (sum of events / sum of base over the
    previous `window` days) x today's base; spread floored at sqrt(expected + 1). One return on a product that
    rarely has returns is therefore not an anomaly; a burst well beyond the usual rate is."""
    num = frame[num_col].astype(float)
    den = frame[den_col].astype(float)
    prev_num = num.groupby(groups, sort=False).shift(1)
    prev_den = den.groupby(groups, sort=False).shift(1)
    sum_num = prev_num.groupby(groups, sort=False).transform(lambda s: s.rolling(window, min_periods=window).sum())
    sum_den = prev_den.groupby(groups, sort=False).transform(lambda s: s.rolling(window, min_periods=window).sum())
    rate = sum_num / sum_den.where(sum_den > 0)
    expected = rate * den
    spread = _spread(num, expected, groups, window)
    floor = np.sqrt(expected.clip(lower=0).fillna(0) + 1.0)
    return expected, robust_z(num, expected, spread, floor)


# Metric metadata used by explanations: label, unit ("₹", "count", "fraction", "ratio"), reference wording.
METRICS = {
    # business-day
    "variable_cost_per_order": ("Logistics + packaging cost per order", "₹", "trailing 28-day median"),
    "marketing_spend": ("Marketing spend", "₹", "trailing 28-day median"),
    "refund_rate": ("Refunds as a share of net sales", "fraction", "trailing 28-day median"),
    # category-day
    "net_sales": ("Net sales", "₹", "same-weekday median of the previous 4 weeks"),
    "orders": ("Orders", "count", "same-weekday median of the previous 4 weeks"),
    "avg_unit_price": ("Average unit price", "₹", "trailing 28-day median"),
    "discount_rate": ("Discount rate", "fraction", "trailing 28-day median"),
    "returned_units": ("Returned units", "count", "expected from the trailing 28-day return rate"),
    "stockout_share": ("Share of the category's products out of stock", "fraction", "trailing 28-day median"),
    # product-day
    "units": ("Units sold", "count", "trailing 28-day average"),
    "inventory_sales_gap": ("Inventory units sold minus units in sales records", "count", "trailing 28-day median"),
    "units_received": ("Units received", "count", "median of this product's receipts in the previous 56 days"),
    "cover_vs_reorder": ("Closing stock relative to the reorder point", "ratio", "trailing 28-day median"),
    "units_returned": ("Restocked returns", "count", "expected from the trailing 28-day return rate"),
}


def _finish(frame, entity_type, entity_col, metrics, extra_inputs=()):
    """Common output: keys, observed values, baselines, z-scores and the scoring mask."""
    start = frame["date"].min()
    frame["entity_type"] = entity_type
    frame["entity_id"] = frame[entity_col].astype("string") if entity_col else "business"
    frame["scorable"] = frame["date"] >= start + pd.Timedelta(days=WARMUP_DAYS)
    z_cols = [f"z_{m}" for m in metrics]
    inputs = z_cols + list(extra_inputs)
    return frame, z_cols, inputs


def business_day_features(business_day: pd.DataFrame, variable_expenses: pd.DataFrame):
    """Expenses and spend, one entity (the whole business)."""
    f = business_day[["date", "orders", "net_sales", "refunds", "marketing_spend"]].merge(
        variable_expenses, on="date", how="left").sort_values("date").reset_index(drop=True)
    f["variable_cost_per_order"] = f["variable_expense"] / f["orders"].where(f["orders"] > 0)
    f["refund_rate"] = f["refunds"] / f["net_sales"].where(f["net_sales"] > 0)
    groups = pd.Series("business", index=f.index)
    for metric, rel, absolute in (("variable_cost_per_order", 0.05, 1.0), ("marketing_spend", 0.05, 100.0),
                                  ("refund_rate", 0.0, 0.005)):
        f[f"ref_{metric}"], f[f"z_{metric}"] = _median_metric(f, metric, groups, 28, rel, absolute)
    return _finish(f, "business", None, ["variable_cost_per_order", "marketing_spend", "refund_rate"])


def category_day_features(category_day: pd.DataFrame, product_day: pd.DataFrame):
    """Sales behaviour per category, against the category's own history."""
    f = category_day[["date", "category", "net_sales", "orders", "units", "avg_unit_price", "discounts",
                      "gross_sales", "returned_units", "stockout_days"]].copy()
    f["category"] = f["category"].astype("string")
    f = f.sort_values(["category", "date"]).reset_index(drop=True)
    products = product_day.dropna(subset=["category"]).groupby("category")["product_id"].nunique()
    products.index = products.index.astype("string")
    f["discount_rate"] = f["discounts"] / f["gross_sales"].where(f["gross_sales"] > 0)
    f["stockout_share"] = f["stockout_days"] / f["category"].map(products).astype(float)
    groups = f["category"]
    for metric in ("net_sales", "orders"):
        f[f"ref_{metric}"], f[f"z_{metric}"] = _weekday_metric(f, metric, groups)
    for metric, rel, absolute in (("avg_unit_price", 0.02, 1.0), ("discount_rate", 0.0, 0.01),
                                  ("stockout_share", 0.0, 0.01)):
        f[f"ref_{metric}"], f[f"z_{metric}"] = _median_metric(f, metric, groups, 28, rel, absolute)
    f["ref_returned_units"], f["z_returned_units"] = _expected_count_metric(f, "returned_units", "units", groups)
    return _finish(f, "category", "category",
                   ["net_sales", "orders", "avg_unit_price", "discount_rate", "returned_units", "stockout_share"])


def product_day_features(product_day: pd.DataFrame, use_gap: bool = True):
    """Demand and inventory per product, against the product's own history.

    - Zero sales while out of stock are not a demand signal: the units z-score is neutral (0) on stockout days.
    - Missing inventory rows give NaN inventory features (neutral for the model, never evidence).
    - Receipts are compared only on days with a receipt, against the product's earlier receipts.
    - The stockout flag is a model input, not evidence (a single stockout is an inventory state, not a deviation).
    """
    cols = ["date", "product_id", "category", "units", "units_sold", "units_received", "units_returned",
            "closing_stock", "reorder_point", "is_stockout"]
    f = product_day[cols].copy()
    f["product_id"] = f["product_id"].astype("string")
    f = f.sort_values(["product_id", "date"]).reset_index(drop=True)
    for c in ("units_sold", "units_received", "units_returned", "closing_stock", "reorder_point"):
        f[c] = pd.to_numeric(f[c], errors="coerce").astype(float)
    f["units"] = f["units"].astype(float)
    stockout = f["is_stockout"].astype("boolean").fillna(False).astype(bool)
    f["stockout_flag"] = stockout.astype(float)
    groups = f["product_id"]

    f["ref_units"], z_units = _count_metric(f, "units", groups)
    f["z_units"] = np.where(stockout, 0.0, z_units)

    metrics = ["units"]
    if use_gap:
        f["inventory_sales_gap"] = f["units_sold"] - f["units"]
        f["ref_inventory_sales_gap"], f["z_inventory_sales_gap"] = _median_metric(
            f, "inventory_sales_gap", groups, 28, 0.0, 1.0)
        metrics.append("inventory_sales_gap")

    received = f["units_received"].where(f["units_received"] > 0)
    prev_rec = received.groupby(groups, sort=False).shift(1)
    rec_base = prev_rec.groupby(groups, sort=False).transform(lambda s: s.rolling(56, min_periods=1).median())
    rec_dev = (received - rec_base).abs()
    rec_spread = MAD_SCALE * rec_dev.groupby(groups, sort=False).shift(1).groupby(groups, sort=False).transform(
        lambda s: s.rolling(56, min_periods=1).median())
    f["ref_units_received"] = rec_base
    z_rec = robust_z(received, rec_base, rec_spread, np.sqrt(rec_base.fillna(0) + 1.0))
    f["z_units_received"] = np.where(received.notna(), z_rec, 0.0)
    metrics.append("units_received")

    f["cover_vs_reorder"] = (f["closing_stock"] + 1.0) / (f["reorder_point"] + 1.0)
    f["ref_cover_vs_reorder"], f["z_cover_vs_reorder"] = _median_metric(f, "cover_vs_reorder", groups, 28, 0.05, 0.1)
    f["ref_units_returned"], f["z_units_returned"] = _expected_count_metric(f, "units_returned", "units_sold", groups)
    metrics += ["cover_vs_reorder", "units_returned"]
    return _finish(f, "product", "product_id", metrics, extra_inputs=("stockout_flag",))


def model_matrix(frame: pd.DataFrame, inputs: list) -> np.ndarray:
    """Isolation Forest input: z-scores clipped to ±10, missing = 0 (neutral), plus any 0/1 inputs."""
    return frame[inputs].astype(float).clip(-Z_CLIP, Z_CLIP).fillna(0.0).to_numpy()
