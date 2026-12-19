"""Synthetic marts for the ML tests (no real data, no parquet, no network).

Shapes and columns follow the real mart manifest. Values are generated: a weekly pattern, mild noise, and a few
planted irregularities so detection can be checked. xgboost may be missing in some environments; the pipeline
tests then use a scikit-learn regressor through the same factory interface.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from ml.data import MLInputs

DAYS = 140
START = pd.Timestamp("2026-01-01")
CATEGORIES = ["Denim", "Dresses", "Tops"]
SPIKE = {"category": "Dresses", "day": 100, "factor": 4.0}       # planted category-day sales spike
RECEIPT = {"product": "P0003", "day": 90, "units": 900}           # planted unusual receipt


def make_inputs(days=DAYS, seed=0) -> MLInputs:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, periods=days, freq="D")
    weekly = np.array([1.0, 0.9, 0.95, 0.95, 1.15, 1.3, 1.3])
    products = pd.DataFrame({"product_id": [f"P{i:04d}" for i in range(1, 10)],
                             "category": [CATEGORIES[i % 3] for i in range(9)],
                             "subcategory": "x", "price": [999.0 + 100 * i for i in range(9)],
                             "base": [6, 1, 12, 3, 0.4, 8, 2, 5, 20]})
    pd_rows = []
    for p in products.itertuples(index=False):
        stock = 200
        for i, d in enumerate(dates):
            lam = p.base * weekly[d.day_of_week]
            units = int(rng.poisson(lam))
            if p.category == SPIKE["category"] and i == SPIKE["day"]:
                units = round(units * SPIKE["factor"]) + 10
            received = 0
            if stock < 40:
                received = 150
            if p.product_id == RECEIPT["product"] and i == RECEIPT["day"]:
                received = RECEIPT["units"]
            units = min(units, stock + received)
            returned = int(rng.binomial(units, 0.05)) if units else 0
            opening = stock
            stock = opening + received + returned - units
            gross = units * p.price
            disc = round(gross * 0.1, 2)
            pd_rows.append({"date": d, "product_id": p.product_id, "category": p.category, "subcategory": "x",
                            "units": units, "orders": units, "gross_sales": gross, "discounts": disc,
                            "net_sales": gross - disc, "refunds": returned * p.price * 0.9,
                            "net_realised_revenue": gross - disc - returned * p.price * 0.9,
                            "returned_units": returned, "opening_stock": opening, "units_received": received,
                            "units_returned": returned, "units_sold": units, "closing_stock": stock,
                            "reorder_point": 40, "is_stockout": stock == 0, "below_reorder": stock <= 40})
    product_day = pd.DataFrame(pd_rows)
    for c in ("opening_stock", "units_received", "units_returned", "units_sold", "closing_stock", "reorder_point"):
        product_day[c] = product_day[c].astype("Int64")
    product_day["is_stockout"] = product_day["is_stockout"].astype("boolean")
    product_day["category"] = product_day["category"].astype("string")
    product_day["product_id"] = product_day["product_id"].astype("string")

    agg = {c: "sum" for c in ("units", "orders", "gross_sales", "discounts", "net_sales", "refunds",
                              "net_realised_revenue", "returned_units")}
    category_day = product_day.groupby(["date", "category"], as_index=False).agg(agg)
    category_day["avg_unit_price"] = category_day["gross_sales"] / category_day["units"].where(category_day["units"] > 0)
    category_day["restockable_returned_units"] = category_day["returned_units"]
    stockouts = product_day.assign(s=product_day["closing_stock"].eq(0).astype(int)).groupby(
        ["date", "category"], as_index=False)["s"].sum()
    category_day = category_day.merge(stockouts.rename(columns={"s": "stockout_days"}), on=["date", "category"])
    category_day["category"] = category_day["category"].astype("string")

    business_day = category_day.groupby("date", as_index=False)[list(agg)].sum()
    business_day["marketing_spend"] = 20000 + rng.normal(0, 800, len(business_day))
    business_day.loc[110, "marketing_spend"] = 90000                      # planted spend spike
    business_day["opex"] = 50000.0
    expenses = pd.DataFrame({"date": dates, "variable_expense": business_day["orders"].to_numpy() * 45.0})
    return MLInputs(business_id="synthetic", window=(dates[0].date().isoformat(), dates[-1].date().isoformat()),
                    data_fingerprint="f" * 64, business_day=business_day, category_day=category_day,
                    product_day=product_day, variable_expenses=expenses)


class SklearnForecaster:
    """Stand-in regressor with the XGBForecaster interface (fit / predict), for environments without xgboost."""

    def __init__(self, params, features):
        self.features = list(features)
        self.model = GradientBoostingRegressor(n_estimators=int(params.get("num_boost_round", 100)) // 3,
                                               max_depth=int(params.get("max_depth", 3)),
                                               learning_rate=float(params.get("eta", 0.1)), random_state=0)

    def fit(self, X, y):
        self.model.fit(X[self.features].to_numpy(dtype=float), np.asarray(y, dtype=float))
        return self

    def predict(self, X):
        return self.model.predict(X[self.features].to_numpy(dtype=float))


SMALL_GRID = [{"max_depth": 2, "eta": 0.1, "num_boost_round": 60}, {"max_depth": 3, "eta": 0.1, "num_boost_round": 60}]


