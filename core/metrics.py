"""BizOracle's single definition of revenue.

Every component that reports revenue must use these definitions: the answer
key, the Stage 3 analytics package (which wraps these functions and has parity
tests against them), the agent's tools (which call the analytics package) and,
in the later serving stage, the PostgreSQL queries behind the dashboard, which
get a parity test against ``revenue_metrics`` below on the same clean data.

Reporting convention
--------------------
Sales are counted in the period of their order_date.
Refunds are counted in the period of their return_date: the date the refund
was processed. A period's refunds therefore include refunds for sales made in
EARLIER periods, and exclude refunds that will be processed after the period
ends. This is how a shop's books record refunds, and it means:

    net_realised_revenue(period) = net_sales(sales dated in period)
                                   - refunds(returns dated in period)

so it can even be negative for a short period with many returns.

Refunds are attributed to the category, product and channel of the sale they
reverse, so category and channel figures follow the same convention.
"""

from datetime import date

import pandas as pd

PRIMARY_REVENUE_METRIC = "net_realised_revenue"

REVENUE_DEFINITIONS = {
    "gross_sales": "sum of unit_price x quantity for sales whose order_date is in the period",
    "discounts": "sum of discount_amount for sales whose order_date is in the period",
    "net_sales": "gross_sales - discounts (= sum of net_amount) for sales whose order_date is in the period",
    "refunds": ("sum of refund_amount for returns whose return_date is in the period, "
                "including refunds for sales from earlier periods"),
    "net_realised_revenue": "net_sales - refunds",
}

OTHER_DEFINITIONS = {
    "orders": "number of distinct order_id values among sales in the period",
    "units": "sum of quantity among sales in the period (returns not subtracted)",
    "avg_unit_price": "gross_sales / units: average price per unit before discounts",
}


def _in_period(dates: pd.Series, period: tuple[date, date]) -> pd.Series:
    return (dates >= pd.Timestamp(period[0])) & (dates <= pd.Timestamp(period[1]))


def revenue_metrics(sales: pd.DataFrame, returns: pd.DataFrame, products: pd.DataFrame,
                    business_id: str, period: tuple[date, date],
                    category: str | None = None, channel: str | None = None) -> dict:
    """Reference implementation of the definitions above, for clean tables.

    Only rows of ``business_id`` are used, and joins match on business_id
    plus the id, so tables holding several businesses give correct results.
    """
    sales = sales[sales["business_id"] == business_id]
    returns = returns[returns["business_id"] == business_id]
    products = products[products["business_id"] == business_id]

    product_keys = ["business_id", "product_id"]
    s = sales.merge(products[product_keys + ["category"]], on=product_keys, how="left")
    s = s[_in_period(pd.to_datetime(s["order_date"]), period)]
    r = returns.merge(sales[["business_id", "sale_id", "product_id", "channel"]],
                      on=["business_id", "sale_id"], how="inner")
    r = r.merge(products[product_keys + ["category"]], on=product_keys, how="left")
    r = r[_in_period(pd.to_datetime(r["return_date"]), period)]
    if category is not None:
        s, r = s[s["category"] == category], r[r["category"] == category]
    if channel is not None:
        s, r = s[s["channel"] == channel], r[r["channel"] == channel]

    gross = float((s["unit_price"] * s["quantity"]).sum())
    net_sales = float(s["net_amount"].sum())
    refunds = float(r["refund_amount"].sum())
    units = int(s["quantity"].sum())
    return {
        "gross_sales": round(gross, 2),
        "discounts": round(float(s["discount_amount"].sum()), 2),
        "net_sales": round(net_sales, 2),
        "refunds": round(refunds, 2),
        "net_realised_revenue": round(net_sales - refunds, 2),
        "orders": int(s["order_id"].nunique()),
        "units": units,
        "avg_unit_price": round(gross / units, 2) if units else None,
    }
