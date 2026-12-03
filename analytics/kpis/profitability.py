"""Profitability KPIs (docs/stage-3-kpi-catalogue.md §6, D-4, V6, change log C-12).

- cogs: Σ quantity × current unit cost of the processed sales in scope (order_date in the period; the same rows and
  filters core.metrics uses, so COGS units equal core units). Returns never reduce COGS.
- gross_profit = core net_sales − cogs; gross_margin = gross_profit / core net_sales.
- restocked_cost: Σ restockable returned quantity × the original sale's product's current unit cost, by return_date.
  Restockable = reason not in the validation settings' non-restockable reasons (V6: defective). Defective returns
  never get a cost add-back.
- realised_gross_profit = core net_realised_revenue − cogs + restocked_cost (D-4). Refunds enter only through core
  net_realised_revenue; nothing deducts them again. realised_gross_margin is undefined when its denominator is ≤ 0.
- opex: Σ expenses.amount by expense_date, all seven categories, flagged records included (and reported).
- marketing_spend: Σ marketing.spend by spend_date. Marketing is never part of opex (separate tables).
- operating_profit = realised_gross_profit − opex − marketing_spend, for one calendar month only (other periods:
  undefined, month_granularity_required, decided in analytics.catalogue).
Filters (C-12): category and product_id for the six sales-side KPIs; none for opex, marketing_spend,
operating_profit. Unit cost is the current cost for every date (there is no cost history); results say so.
"""

from analytics.data import returns_in_scope, sales_in_scope, spend_rows_in_scope
from analytics.kpis import core_values, kpi_result
from analytics.kpis.expenses import ds_flag_mask
from analytics.results import OK, UNDEFINED
from pipeline.quality import validate_rules as V

CURRENT_COST_LABEL = "Assumes the current unit cost applies all period (there is no cost history)"
OPEX_LABEL = "Outliers included (flagged)"


def _unit_cost(ds):
    return ds.table("products").drop_duplicates("product_id").set_index("product_id")["unit_cost"]


def cogs_of(ds, period, filters) -> tuple[float, int]:
    """(COGS, units) for the processed sales in scope."""
    sales = sales_in_scope(ds, period, filters)
    cost = sales["product_id"].map(_unit_cost(ds)).astype("float64")
    return round(float((sales["quantity"].astype("float64") * cost).sum()), 2), int(sales["quantity"].sum())


def restocked_of(ds, period, filters) -> tuple[float, int, int]:
    """(restocked cost, restockable units, defective units excluded) for returns dated in the period."""
    returns = returns_in_scope(ds, period, filters)
    non_restockable = tuple(V.SETTINGS[ds.business_id].non_restockable_reasons)
    restockable = returns[~returns["reason"].isin(non_restockable)]
    cost = restockable["product_id"].map(_unit_cost(ds)).astype("float64")
    value = round(float((restockable["quantity"].astype("float64") * cost).sum()), 2)
    excluded = int(returns.loc[returns["reason"].isin(non_restockable), "quantity"].sum())
    return value, int(restockable["quantity"].sum()), excluded


def components(ds, period, filters) -> dict:
    core = core_values(ds, period, filters)
    cogs, units = cogs_of(ds, period, filters)
    restocked, restock_units, defective_units = restocked_of(ds, period, filters)
    return {"net_sales": core["net_sales"], "refunds": core["refunds"],
            "net_realised_revenue": core["net_realised_revenue"], "core_units": core["units"], "cogs": cogs,
            "cogs_units": units, "restocked_cost": restocked, "restockable_units": restock_units,
            "defective_units_no_add_back": defective_units,
            "gross_profit": round(core["net_sales"] - cogs, 2),
            "realised_gross_profit": round(core["net_realised_revenue"] - cogs + restocked, 2)}


def sales_side_kpi(ds, definition, period, filters):
    c = components(ds, period, filters)
    kpi = definition.kpi_id
    status, reason = OK, None
    if kpi in ("cogs", "gross_profit", "restocked_cost", "realised_gross_profit"):
        value = c[kpi]
    elif kpi == "gross_margin":
        value = c["gross_profit"] / c["net_sales"] if c["net_sales"] else None
        if value is None:
            status, reason = UNDEFINED, "net_sales_zero"
    else:                                                        # realised_gross_margin
        if c["net_realised_revenue"] <= 0:
            value, status, reason = None, UNDEFINED, "net_realised_revenue_not_positive"
        else:
            value = c["realised_gross_profit"] / c["net_realised_revenue"]
    counts = {"units_sold": c["cogs_units"], "restockable_units": c["restockable_units"]}
    return kpi_result(ds, definition, period, filters, value, status, reason, counts, details=c,
                      labels=(CURRENT_COST_LABEL,))


def opex_of(ds, period) -> dict:
    rows = spend_rows_in_scope(ds, "expenses", period, {})
    flagged = rows[ds_flag_mask(rows)]
    return {"opex": round(float(rows["amount"].sum()), 2), "records": len(rows),
            "flagged_records": len(flagged), "flagged_amount": round(float(flagged["amount"].sum()), 2),
            "by_category": {c: round(float(g["amount"].sum()), 2) for c, g in rows.groupby("category")}}


def opex(ds, definition, period, filters):
    o = opex_of(ds, period)
    return kpi_result(ds, definition, period, filters, o["opex"], OK, None,
                      {"records": o["records"], "flagged_records": o["flagged_records"]}, details=o,
                      labels=(OPEX_LABEL,))


def marketing_spend_of(ds, period) -> float:
    return round(float(spend_rows_in_scope(ds, "marketing", period, {})["spend"].sum()), 2)


def marketing_spend(ds, definition, period, filters):
    rows = spend_rows_in_scope(ds, "marketing", period, {})
    return kpi_result(ds, definition, period, filters, marketing_spend_of(ds, period), OK, None, {"rows": len(rows)})


def operating_profit(ds, definition, period, filters):
    c = components(ds, period, {})
    o = opex_of(ds, period)
    marketing = marketing_spend_of(ds, period)
    value = round(c["realised_gross_profit"] - o["opex"] - marketing, 2)
    details = {"realised_gross_profit": c["realised_gross_profit"], "opex": o["opex"], "marketing_spend": marketing,
               "flagged_expense_amount": o["flagged_amount"], "components": c}
    return kpi_result(ds, definition, period, filters, value, OK, None, {"expense_records": o["records"]},
                      details=details, labels=(CURRENT_COST_LABEL, OPEX_LABEL))
