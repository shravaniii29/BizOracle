"""Returns, restocking, refunds, stockouts and lost sales reconcile exactly."""

import numpy as np
import pandas as pd


def _returns_with_sales(clean):
    return clean["returns"].merge(
        clean["sales"][["business_id", "sale_id", "product_id", "order_date", "quantity", "net_amount",
                        "channel"]],
        on=["business_id", "sale_id"], suffixes=("", "_sale"))


# ---------- Returns and refunds ----------

def test_returns_reference_existing_sales_consistently(clean):
    r = _returns_with_sales(clean)
    assert len(r) == len(clean["returns"])
    assert (r["return_date"] > r["order_date"]).all()
    assert ((r["quantity"] >= 1) & (r["quantity"] <= r["quantity_sale"])).all()
    assert (r["return_date"] <= "2026-06-30").all()


def test_online_only_reasons_never_apply_to_store_purchases(clean, config):
    r = _returns_with_sales(clean)
    online_only = r["reason"].isin(config.online_only_return_reasons)
    assert online_only.any()
    assert (r.loc[online_only, "channel"] == "online").all()


def test_each_sale_is_returned_at_most_once(clean):
    assert clean["returns"]["sale_id"].is_unique


def test_refunds_reconcile_with_returned_quantity_and_sale_amount(clean):
    r = _returns_with_sales(clean)
    expected = (r["net_amount"] * r["quantity"] / r["quantity_sale"]).round(2)
    assert np.allclose(r["refund_amount"], expected, atol=0.005)
    assert (r["refund_amount"] <= r["net_amount"] + 0.005).all()
    assert (r["refund_amount"] > 0).all()
    # Both full and partial returns occur.
    assert (r["quantity"] < r["quantity_sale"]).any()
    assert (r["quantity"] == r["quantity_sale"]).any()


# ---------- Restocking ----------

def test_restockable_returns_increase_inventory_exactly(clean, config):
    r = _returns_with_sales(clean)
    restockable = r[~r["reason"].isin(config.non_restockable_reasons)]
    expected = restockable.groupby(["business_id", "return_date", "product_id"])["quantity"].sum()
    inv = clean["inventory"].set_index(["business_id", "snapshot_date", "product_id"])["units_returned"]
    inv = inv[inv > 0]
    expected.index.names = inv.index.names
    pd.testing.assert_series_equal(expected.sort_index(), inv.sort_index(), check_names=False, check_dtype=False)


def test_non_restockable_returns_do_not_increase_inventory(clean, config):
    r = _returns_with_sales(clean)
    blocked = r["reason"].isin(config.non_restockable_reasons)
    assert blocked.any(), "test data must contain non-restockable returns"
    inv = clean["inventory"].set_index(["snapshot_date", "product_id"])["units_returned"]

    # Product-days whose only returns were non-restockable show no returned units.
    only_blocked = (set(map(tuple, r.loc[blocked, ["return_date", "product_id"]].to_numpy()))
                    - set(map(tuple, r.loc[~blocked, ["return_date", "product_id"]].to_numpy())))
    assert only_blocked
    assert all(inv.loc[key] == 0 for key in only_blocked)
    # In total, inventory received exactly the restockable units and none of the others.
    assert inv.sum() == r.loc[~blocked, "quantity"].sum() < r["quantity"].sum()


# ---------- Stockouts and lost sales ----------

def test_lost_sales_only_happen_when_stock_ran_out(generated, clean, config):
    lost = generated.simulation.lost_lines
    assert len(lost) > 0 and (lost["lost_lines"] > 0).all()
    inv = clean["inventory"].set_index(["snapshot_date", "product_id"])
    closing = inv.loc[list(zip(lost["date"], lost["product_id"])), "closing_stock"]
    # A line is lost only if what was left could not cover it (at most max quantity - 1 units).
    assert (closing.to_numpy() < max(config.quantity_probabilities)).all()


def test_stockout_and_lost_sales_measurements_are_accurate(generated, clean, truth, anomalies):
    a2 = anomalies["A2"]
    delayed = a2["affected"]["product_ids"]
    inv = clean["inventory"][clean["inventory"]["product_id"].isin(delayed)]
    lost = generated.simulation.lost_lines
    lost = lost[lost["product_id"].isin(delayed)]
    for label in ("baseline", "comparison"):
        start, end = truth["measurement_periods"][label]
        period_inv = inv[inv["snapshot_date"].between(start, end)]
        share = round(float((period_inv["closing_stock"] == 0).mean()), 3)
        lines = int(lost[lost["date"].between(start, end)]["lost_lines"].sum())
        assert a2["measured"][label]["delayed_products_stockout_day_share"] == share
        assert a2["measured"][label]["delayed_products_lost_sales_lines"] == lines
    assert truth["definitions"]["stockout_day"] == "a product-day whose closing_stock is 0"
