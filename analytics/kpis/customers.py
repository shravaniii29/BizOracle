"""Customer KPIs (docs/stage-3-kpi-catalogue.md §9).

Identified customers only: processed sales lines with an empty customer_id are excluded from every customer KPI,
and each result's coverage reports how many there are.
- active_customers, repeat_rate, revenue_per_customer: by order_date in the period.
- new_customers: by signup_date in the period; the only customer KPI with a filter (acquisition_channel).
- recency_days: one customer (customer_id) as of a date; undefined no_order_by_as_of without an order.
- customer_status (D-2, R-6) over every processed customer with signup_date <= as_of:
  active_recent (recency < 60), inactive (recency >= 60: no order in the 60 days as_of-59..as_of),
  no_purchase_in_window (no order in the window up to as_of). The three statuses partition the population.
- inactive_customers: the inactive customers, by recency descending then customer_id (list capped, total given).
- revenue_per_customer: core.metrics net_realised_revenue of the identified customers' sales (refunds follow the
  sale's customer through core's join) / active_customers.
"""

import pandas as pd

from analytics.kpis import common_fields, kpi_result
from analytics.results import OK, UNDEFINED, RankingResult
from core.metrics import revenue_metrics

INACTIVE_DAYS = 60                         # D-2
STATUSES = ("active_recent", "inactive", "no_purchase_in_window")
IDENTIFIED_LABEL = "Identified customers only: sales lines with an empty customer_id are excluded"


def _identified(ds) -> pd.DataFrame:
    a = ds.sale_attributes
    return a[a["customer_id"].notna()]


def _in(dates: pd.Series, start, end) -> pd.Series:
    return (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))


def _orders_in(ds, period) -> pd.DataFrame:
    a = _identified(ds)
    return a[_in(a["order_date"], period.start, period.end)]


def active_customers(ds, definition, period, filters):
    scope = _orders_in(ds, period)
    counts = {"sales_lines": len(scope), "orders": int(scope["order_id"].nunique())}
    return kpi_result(ds, definition, period, filters, int(scope["customer_id"].nunique()), OK, None, counts,
                      labels=(IDENTIFIED_LABEL,))


def new_customers(ds, definition, period, filters):
    customers = ds.table("customers")
    signup = pd.to_datetime(customers["signup_date"])
    scope = customers[_in(signup, period.start, period.end)]
    if "acquisition_channel" in filters:
        scope = scope[scope["acquisition_channel"] == filters["acquisition_channel"]]
    return kpi_result(ds, definition, period, filters, int(scope["customer_id"].nunique()), OK, None,
                      {"customers": len(scope)})


def repeat_rate(ds, definition, period, filters):
    scope = _orders_in(ds, period)
    orders = scope.groupby("customer_id")["order_id"].nunique()
    active, repeat = int(len(orders)), int((orders >= 2).sum())
    counts = {"active_customers": active, "repeat_customers": repeat}
    if active == 0:
        return kpi_result(ds, definition, period, filters, None, UNDEFINED, "no_active_customers", counts,
                          labels=(IDENTIFIED_LABEL,))
    return kpi_result(ds, definition, period, filters, repeat / active, OK, None, counts, labels=(IDENTIFIED_LABEL,))


def _last_orders(ds, as_of) -> pd.Series:
    """customer_id -> date of the last order on or before as_of (identified customers, inside the window)."""
    a = _identified(ds)
    a = a[a["order_date"] <= pd.Timestamp(as_of)]
    return a.groupby("customer_id")["order_date"].max()


def recency_days(ds, definition, period, filters, customer_id=None):
    as_of = period.start
    last = _last_orders(ds, as_of).get(customer_id)
    params = {"customer_id": customer_id}
    if last is None or pd.isna(last):
        return kpi_result(ds, definition, period, filters, None, UNDEFINED, "no_order_by_as_of", {}, params,
                          details={"as_of": as_of.isoformat(), "last_order_date": None})
    value = int((pd.Timestamp(as_of) - pd.Timestamp(last)).days)
    return kpi_result(ds, definition, period, filters, value, OK, None, {}, params,
                      details={"as_of": as_of.isoformat(), "last_order_date": pd.Timestamp(last).date().isoformat()})


def statuses(ds, as_of) -> pd.DataFrame:
    """Population (signup_date <= as_of) with last order, recency and status."""
    customers = ds.table("customers")
    population = customers[pd.to_datetime(customers["signup_date"]) <= pd.Timestamp(as_of)]
    population = population.drop_duplicates("customer_id")[["customer_id"]].copy()
    last = _last_orders(ds, as_of)
    population["last_order_date"] = population["customer_id"].map(last)
    population["recency_days"] = (pd.Timestamp(as_of) - population["last_order_date"]).dt.days
    population["status"] = "no_purchase_in_window"
    has_order = population["last_order_date"].notna()
    population.loc[has_order & (population["recency_days"] < INACTIVE_DAYS), "status"] = "active_recent"
    population.loc[has_order & (population["recency_days"] >= INACTIVE_DAYS), "status"] = "inactive"
    return population.reset_index(drop=True)


def _lookback(as_of) -> dict:
    start = (pd.Timestamp(as_of) - pd.Timedelta(days=INACTIVE_DAYS - 1)).date()
    return {"start": start.isoformat(), "end": as_of.isoformat()}


def customer_status(ds, definition, period, filters):
    as_of = period.start
    population = statuses(ds, as_of)
    total = len(population)
    counts = population["status"].value_counts()
    rows = [{"rank": rank, "member": status, "value": int(counts.get(status, 0)),
             "share": (int(counts.get(status, 0)) / total) if total else None}
            for rank, status in enumerate(STATUSES, start=1)]
    fields = common_fields(ds, definition, period, filters, {})
    fields["labels"] = tuple(fields["labels"]) + (IDENTIFIED_LABEL,)
    return RankingResult(**fields, status=OK if total else UNDEFINED, reason=None if total else "no_customers",
                         counts={"population": total, **{s: int(counts.get(s, 0)) for s in STATUSES}},
                         details={"as_of": as_of.isoformat(), "inactive_after_days": INACTIVE_DAYS,
                                  "lookback_window": _lookback(as_of),
                                  "population_rule": "processed customers with signup_date <= as_of"},
                         dimension="status", metric="customers", order="catalogue", top_n=None,
                         members_total=len(STATUSES), rows=tuple(rows))


def inactive_customers(ds, definition, period, filters, top_n=100):
    as_of = period.start
    population = statuses(ds, as_of)
    inactive = population[population["status"] == "inactive"].sort_values(
        ["recency_days", "customer_id"], ascending=[False, True], kind="stable")
    rows = [{"rank": rank, "member": r.customer_id, "value": int(r.recency_days), "share": None,
             "last_order_date": pd.Timestamp(r.last_order_date).date().isoformat()}
            for rank, r in enumerate(inactive.head(top_n).itertuples(index=False), start=1)]
    params = {"top_n": top_n}
    fields = common_fields(ds, definition, period, filters, params)
    fields["labels"] = tuple(fields["labels"]) + (IDENTIFIED_LABEL,)
    return RankingResult(**fields, status=OK, reason=None,
                         counts={"inactive": len(inactive), "population": len(population)},
                         details={"as_of": as_of.isoformat(), "lookback_window": _lookback(as_of)},
                         dimension="customer_id", metric="recency_days", order="desc", top_n=top_n,
                         members_total=len(inactive), rows=tuple(rows))


def revenue_per_customer(ds, definition, period, filters):
    sales = ds.table("sales")
    identified_sales = sales[sales["customer_id"].notna()]
    core = revenue_metrics(identified_sales, ds.table("returns"), ds.table("products"), ds.business_id,
                           (period.start, period.end))
    active = int(_orders_in(ds, period)["customer_id"].nunique())
    counts = {"active_customers": active, "orders": core["orders"]}
    details = {"net_realised_revenue_identified": core["net_realised_revenue"], "core_metrics": core}
    labels = (IDENTIFIED_LABEL, "Refunds attributed to the sale's customer")
    if active == 0:
        return kpi_result(ds, definition, period, filters, None, UNDEFINED, "no_active_customers", counts,
                          details=details, labels=labels)
    return kpi_result(ds, definition, period, filters, core["net_realised_revenue"] / active, OK, None, counts,
                      details=details, labels=labels)
