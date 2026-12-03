"""Inventory KPIs (docs/stage-3-kpi-catalogue.md §7, with change log C-9 and C-10).

All six accept the dimensions category and product (filter keys ``category``, ``product_id``; C-9).
- stockout_days, stockout_rate: product-days with closing_stock = 0 in the period (by snapshot_date), and their share
  of the product-days in scope.
- below_reorder, days_of_cover, shortage_list, inventory_value: as of one date (the KPI's single-day period).
- days_of_cover (C-10): for one product, that product's cover; for any wider scope, the AGGREGATE cover:
  total closing stock / (total units_sold over the 28 days ending on as_of / 28). The result's details say which.
- shortage_list: products meeting any of: below the reorder point; their own (product) days of cover below 7 days
  (R-8); a stockout in the 7 days ending on as_of. Every condition a product meets is listed (overlaps kept).
Inventory figures never feed revenue (catalogue §1). Unit cost is the current cost (no cost history).
"""

import pandas as pd

from analytics.kpis import common_fields, kpi_result
from analytics.results import OK, UNDEFINED, RankingResult

DEMAND_WINDOW_DAYS = 28
COVER_THRESHOLD_DAYS = 7                     # T, approved default (R-8)
STOCKOUT_LOOKBACK_DAYS = 7
REASONS = ("below_reorder", "days_of_cover_below_7", "stockout_last_7_days")
CURRENT_COST_LABEL = "Uses the current unit cost for every date (there is no cost history)"


def _inventory(ds, filters: dict) -> pd.DataFrame:
    """Processed inventory with each product's category and current unit cost, filtered by category/product."""
    products = ds.table("products").drop_duplicates("product_id")[["product_id", "category", "unit_cost"]]
    inv = ds.table("inventory")[["snapshot_date", "product_id", "units_sold", "closing_stock", "reorder_point"]]
    inv = inv.merge(products, on="product_id", how="left")
    inv["snapshot_date"] = pd.to_datetime(inv["snapshot_date"])
    for key in ("category", "product_id"):
        if key in filters:
            inv = inv[inv[key] == filters[key]]
    return inv


def _between(dates: pd.Series, start, end) -> pd.Series:
    return (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))


def stockout_kpi(ds, definition, period, filters):
    inv = _inventory(ds, filters)
    scope = inv[_between(inv["snapshot_date"], period.start, period.end)]
    product_days = len(scope)
    stockout_days = int((scope["closing_stock"] == 0).sum())
    counts = {"product_days": product_days, "products": int(scope["product_id"].nunique()),
              "stockout_days": stockout_days}
    if definition.kpi_id == "stockout_days":
        return kpi_result(ds, definition, period, filters, stockout_days, OK, None, counts)
    if product_days == 0:
        return kpi_result(ds, definition, period, filters, None, UNDEFINED, "no_product_days", counts)
    return kpi_result(ds, definition, period, filters, stockout_days / product_days, OK, None, counts)


def _on(inv, as_of) -> pd.DataFrame:
    return inv[inv["snapshot_date"] == pd.Timestamp(as_of)]


def _demand_window(as_of):
    return as_of - pd.Timedelta(days=DEMAND_WINDOW_DAYS - 1).to_pytimedelta(), as_of


def _per_product(inv, as_of) -> pd.DataFrame:
    """Per product on as_of: closing stock, reorder point, 28-day demand, own cover, recent stockout."""
    day = _on(inv, as_of).drop_duplicates("product_id").set_index("product_id")
    start, end = _demand_window(as_of)
    demand = inv[_between(inv["snapshot_date"], start, end)].groupby("product_id")["units_sold"].sum()
    lookback = as_of - pd.Timedelta(days=STOCKOUT_LOOKBACK_DAYS - 1).to_pytimedelta()
    recent = inv[_between(inv["snapshot_date"], lookback, as_of)]
    stocked_out = set(recent.loc[recent["closing_stock"] == 0, "product_id"])
    out = day[["category", "closing_stock", "reorder_point", "unit_cost"]].copy()
    out["units_sold_28d"] = demand.reindex(out.index).fillna(0).astype("int64")
    mean = out["units_sold_28d"].astype("float64") / DEMAND_WINDOW_DAYS
    cover = out["closing_stock"].astype("float64") / mean.where(mean > 0)      # NaN (never "< 7") without demand
    out["days_of_cover"] = cover.astype("float64")
    out["stockout_last_7_days"] = out.index.isin(stocked_out)
    return out


def below_reorder(ds, definition, period, filters, top_n=50):
    as_of = period.start
    day = _on(_inventory(ds, filters), as_of).drop_duplicates("product_id")
    below = day[day["closing_stock"] <= day["reorder_point"]].copy()
    below["shortfall"] = below["reorder_point"] - below["closing_stock"]
    below = below.sort_values(["shortfall", "product_id"], ascending=[False, True], kind="stable")
    rows = [{"rank": rank, "member": r.product_id, "value": int(r.closing_stock), "share": None,
             "reorder_point": int(r.reorder_point), "shortfall": int(r.shortfall), "category": r.category}
            for rank, r in enumerate(below.head(top_n).itertuples(index=False), start=1)]
    params = {"top_n": top_n}
    fields = common_fields(ds, definition, period, filters, params)
    return RankingResult(**fields, status=OK, reason=None,
                         counts={"below_reorder": len(below), "products_on_as_of": len(day)},
                         details={"as_of": as_of.isoformat(), "rule": "closing_stock <= reorder_point"},
                         dimension="product_id", metric="shortfall", order="desc", top_n=top_n,
                         members_total=len(below), rows=tuple(rows))


def days_of_cover(ds, definition, period, filters):
    as_of = period.start
    inv = _inventory(ds, filters)
    day = _on(inv, as_of)
    start, end = _demand_window(as_of)
    units = int(inv.loc[_between(inv["snapshot_date"], start, end), "units_sold"].sum())
    closing = int(day["closing_stock"].sum())
    mean = units / DEMAND_WINDOW_DAYS
    cover_type = "product" if "product_id" in filters else "aggregate"
    details = {"cover_type": cover_type, "as_of": as_of.isoformat(), "closing_stock": closing,
               "units_sold_28d": units, "mean_daily_units_sold": mean,
               "demand_window": {"start": start.isoformat(), "end": end.isoformat()},
               "note": ("the product's own cover" if cover_type == "product" else
                        "aggregate cover: total closing stock / total mean daily demand of the products in scope, "
                        "not an average of individual covers (C-10)")}
    counts = {"products_on_as_of": int(day["product_id"].nunique())}
    if len(day) == 0:
        return kpi_result(ds, definition, period, filters, None, UNDEFINED, "no_inventory_on_as_of", counts,
                          details=details)
    if mean == 0:
        return kpi_result(ds, definition, period, filters, None, UNDEFINED, "no_recent_demand", counts,
                          details=details)
    return kpi_result(ds, definition, period, filters, closing / mean, OK, None, counts, details=details)


def shortage_list(ds, definition, period, filters, top_n=50):
    as_of = period.start
    products = _per_product(_inventory(ds, filters), as_of)
    flags = pd.DataFrame({
        "below_reorder": products["closing_stock"] <= products["reorder_point"],
        "days_of_cover_below_7": products["days_of_cover"] < COVER_THRESHOLD_DAYS,
        "stockout_last_7_days": products["stockout_last_7_days"],
    }, index=products.index)
    short = products[flags.any(axis=1)].copy()
    short["reasons"] = [[r for r in REASONS if flags.at[pid, r]] for pid in short.index]
    short["cover_missing"] = short["days_of_cover"].isna()
    short = short.reset_index().sort_values(["cover_missing", "days_of_cover", "product_id"], kind="stable")
    rows = []
    for rank, r in enumerate(short.head(top_n).itertuples(index=False), start=1):
        cover = None if pd.isna(r.days_of_cover) else float(r.days_of_cover)
        rows.append({"rank": rank, "member": r.product_id, "value": cover, "share": None, "reasons": list(r.reasons),
                     "closing_stock": int(r.closing_stock), "reorder_point": int(r.reorder_point),
                     "units_sold_28d": int(r.units_sold_28d), "category": r.category})
    params = {"top_n": top_n}
    fields = common_fields(ds, definition, period, filters, params)
    reason_counts = {r: int(flags.loc[short["product_id"], r].sum()) if len(short) else 0 for r in REASONS}
    return RankingResult(**fields, status=OK, reason=None,
                         counts={"shortage_products": len(short), "products_on_as_of": len(products),
                                 **{f"reason_{r}": n for r, n in reason_counts.items()}},
                         details={"as_of": as_of.isoformat(), "cover_threshold_days": COVER_THRESHOLD_DAYS,
                                  "cover_type": "product", "stockout_lookback_days": STOCKOUT_LOOKBACK_DAYS,
                                  "demand_window_days": DEMAND_WINDOW_DAYS},
                         dimension="product_id", metric="days_of_cover", order="asc", top_n=top_n,
                         members_total=len(short), rows=tuple(rows))


def inventory_value(ds, definition, period, filters):
    as_of = period.start
    day = _on(_inventory(ds, filters), as_of)
    value = round(float((day["closing_stock"] * day["unit_cost"]).sum()), 2)
    counts = {"products_on_as_of": int(day["product_id"].nunique()), "units_in_stock": int(day["closing_stock"].sum())}
    status, reason = (OK, None) if len(day) else (UNDEFINED, "no_inventory_on_as_of")
    return kpi_result(ds, definition, period, filters, value if len(day) else None, status, reason, counts,
                      details={"as_of": as_of.isoformat()}, labels=(CURRENT_COST_LABEL,))
