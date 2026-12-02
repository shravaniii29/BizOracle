"""Integrity of the clean simulated data: business_id, keys, references, arithmetic and inventory."""

import numpy as np
import pandas as pd

B = "fashion_retail"


# ---------- business_id ----------

def test_every_table_starts_with_the_same_business_id(clean, raw):
    for source in (clean, raw):
        for name, df in source.items():
            assert df.columns[0] == "business_id", name
            assert (df["business_id"] == B).all(), name


def test_primary_keys_are_unique_within_the_business(clean, keys):
    for table, key in keys.items():
        assert not clean[table].duplicated(["business_id", key]).any(), table
    assert not clean["inventory"].duplicated(["business_id", "snapshot_date", "product_id"]).any()


def _all_found(child, parent, columns):
    merged = child[columns].merge(parent[columns].drop_duplicates(), on=columns, how="left", indicator=True)
    return (merged["_merge"] == "both").all()


def test_references_hold_on_business_id_and_key(clean):
    assert _all_found(clean["sales"], clean["customers"], ["business_id", "customer_id"])
    assert _all_found(clean["sales"], clean["products"], ["business_id", "product_id"])
    assert _all_found(clean["returns"], clean["sales"], ["business_id", "sale_id"])
    assert _all_found(clean["inventory"], clean["products"], ["business_id", "product_id"])


# ---------- Customers and sales ----------

def test_customers_only_order_after_signing_up(clean):
    keys = ["business_id", "customer_id"]
    first_order = clean["sales"].groupby(keys)["order_date"].min().rename("first_order")
    joined = clean["customers"].set_index(keys).join(first_order, how="inner")
    assert len(joined) == len(first_order)
    assert (joined["first_order"] >= joined["signup_date"]).all()


def test_sales_arithmetic(clean):
    sales = clean["sales"]
    expected = sales["quantity"] * sales["unit_price"] - sales["discount_amount"]
    assert np.allclose(sales["net_amount"], expected, atol=0.01)
    assert (sales["quantity"] > 0).all()
    assert (sales["discount_amount"] >= 0).all()
    assert (sales["unit_price"] > 0).all()


# ---------- Inventory ----------

def test_inventory_balances_every_day(clean):
    inv = clean["inventory"]
    balance = inv["opening_stock"] + inv["units_received"] + inv["units_returned"] - inv["units_sold"]
    assert (balance == inv["closing_stock"]).all()
    assert (inv["closing_stock"] >= 0).all()
    assert (inv["is_stockout"] == (inv["closing_stock"] == 0)).all()
    # Each day's closing stock is the next day's opening stock.
    ordered = inv.sort_values(["product_id", "snapshot_date"])
    same_product = ordered["product_id"].eq(ordered["product_id"].shift(-1))
    nxt = ordered["opening_stock"].shift(-1)
    assert (ordered["closing_stock"][same_product] == nxt[same_product]).all()


def test_inventory_sold_units_match_daily_sales(clean):
    sold = clean["sales"].groupby(["business_id", "order_date", "product_id"])["quantity"].sum()
    inv = clean["inventory"].set_index(["business_id", "snapshot_date", "product_id"])["units_sold"]
    inv = inv[inv > 0]
    sold.index.names = inv.index.names
    pd.testing.assert_series_equal(sold.sort_index(), inv.sort_index(), check_names=False, check_dtype=False)


# ---------- Costs ----------

def test_costs_are_positive_and_consistent(clean):
    assert (clean["expenses"]["amount"] > 0).all()
    marketing = clean["marketing"]
    assert (marketing["spend"] > 0).all()
    assert (marketing["clicks"] <= marketing["impressions"]).all()
    products = clean["products"]
    assert (products["unit_cost"] < products["list_price"]).all()


def test_expenses_support_profit_calculation(clean):
    """Net realised revenue, product cost and expenses together give a plausible margin."""
    sales = clean["sales"].merge(clean["products"][["business_id", "product_id", "unit_cost"]],
                                 on=["business_id", "product_id"])
    revenue = sales["net_amount"].sum() - clean["returns"]["refund_amount"].sum()
    cogs = (sales["quantity"] * sales["unit_cost"]).sum()
    costs = clean["expenses"]["amount"].sum() + clean["marketing"]["spend"].sum()
    net_margin = (revenue - cogs - costs) / revenue
    assert 0.0 < net_margin < 0.35
