"""Marketing KPIs (docs/stage-3-kpi-catalogue.md §10, D-3, R-7, change log C-11).

Acquisition-channel attribution only. The one link between marketing and customers is the D-3 mapping from a paid
marketing channel to the acquisition_channel recorded on the customer at signup. No sale is ever linked to a
campaign, a click or a spend row, and campaign names are not used. There is no ROAS, no return on spend, no CPM and
no cohort revenue per acquired customer (catalogue C-2, C-5, C-6).

- spend, impressions, clicks: sums by spend_date. ctr and cpc: ratios of the sums (not means of daily rates).
- attributed_new_customers: customers with signup_date in the period whose acquisition_channel is the mapped one.
- attributed_cac: spend(channel, period) / attributed_new_customers(channel, period), same period, no lag.
  Unfiltered: blended across the paid channels (total paid spend / total attributed new customers), never an average
  of channel CACs (C-11).
- cohort_revenue_30d: for customers acquired via the channel with signup in the period and signup on or before
  window end - 29 days (2026-06-01, R-7): net sales of THEIR orders dated signup day to signup + 29, minus refunds of
  THOSE orders with return_date in the same 30 days. Computed with core.metrics: one call per signup day, on that
  day's cohort's sales lines inside the window, with the window as the period, so core's own join keeps only refunds
  of those orders dated in the window.
- marketing_channel filter: the four paid channels only. Organic channels (store_walk_in, referral) are reported
  separately in unfiltered attributed_new_customers and cohort_revenue_30d, and have no CAC.
"""

from datetime import timedelta

import pandas as pd

from analytics.data import spend_rows_in_scope
from analytics.kpis import kpi_result, ratio
from analytics.results import OK, UNDEFINED
from core.metrics import revenue_metrics

CHANNEL_MAP = {"paid_social": "instagram", "search_ads": "google_search", "email": "email",
               "influencer": "influencer"}                                            # D-3
ORGANIC = ("store_walk_in", "referral")
ATTRIBUTION_LABEL = ("acquisition-channel attribution, not ROAS (no campaign-to-sale or click-to-sale linkage)")
SAME_PERIOD_NOTE = ("spend and signups are compared in the same period with no lag; spend late in a period may "
                    "acquire customers in the next")
COHORT_DAYS = 30


def _channels(filters: dict) -> tuple:
    return (filters["marketing_channel"],) if "marketing_channel" in filters else tuple(CHANNEL_MAP)


def totals_kpi(ds, definition, period, filters):
    """spend, impressions or clicks."""
    rows = spend_rows_in_scope(ds, "marketing", period, filters)
    column = definition.kpi_id
    total = rows[column].sum()
    value = round(float(total), 2) if column == "spend" else int(total)
    by_channel = {c: (round(float(g[column].sum()), 2) if column == "spend" else int(g[column].sum()))
                  for c, g in rows.groupby("channel")}
    return kpi_result(ds, definition, period, filters, value, OK, None,
                      {"rows": len(rows), "days": int(pd.to_datetime(rows["spend_date"]).nunique())},
                      details={"by_channel": dict(sorted(by_channel.items()))})


def efficiency_kpi(ds, definition, period, filters):
    """ctr = clicks / impressions; cpc = spend / clicks (ratios of sums)."""
    rows = spend_rows_in_scope(ds, "marketing", period, filters)
    spend, impressions, clicks = round(float(rows["spend"].sum()), 2), int(rows["impressions"].sum()), int(rows["clicks"].sum())
    if definition.kpi_id == "ctr":
        value, status, reason = ratio(clicks, impressions, "no_impressions")
    else:
        value, status, reason = ratio(spend, clicks, "no_clicks")
    return kpi_result(ds, definition, period, filters, value, status, reason, {"rows": len(rows)},
                      details={"spend": spend, "impressions": impressions, "clicks": clicks})


def _signups(ds, period) -> pd.DataFrame:
    customers = ds.table("customers")[["customer_id", "signup_date", "acquisition_channel"]].drop_duplicates("customer_id")
    customers = customers.assign(signup_date=pd.to_datetime(customers["signup_date"]))
    start, end = pd.Timestamp(period.start), pd.Timestamp(period.end)
    return customers[(customers["signup_date"] >= start) & (customers["signup_date"] <= end)]


def _counts_by_acquisition(signups: pd.DataFrame) -> dict:
    counts = signups["acquisition_channel"].value_counts()
    return {channel: int(counts.get(channel, 0)) for channel in tuple(CHANNEL_MAP.values()) + ORGANIC}


def attributed_new_customers(ds, definition, period, filters):
    counts = _counts_by_acquisition(_signups(ds, period))
    channels = _channels(filters)
    value = sum(counts[CHANNEL_MAP[c]] for c in channels)
    details = {"by_marketing_channel": {c: {"acquisition_channel": CHANNEL_MAP[c], "new_customers": counts[CHANNEL_MAP[c]]}
                                        for c in channels}}
    if "marketing_channel" not in filters:
        details["organic_reported_separately"] = {c: counts[c] for c in ORGANIC}
    return kpi_result(ds, definition, period, filters, value, OK, None, {"new_customers": value}, details=details,
                      labels=(ATTRIBUTION_LABEL,))


def attributed_cac(ds, definition, period, filters):
    rows = spend_rows_in_scope(ds, "marketing", period, filters)
    counts = _counts_by_acquisition(_signups(ds, period))
    channels = _channels(filters)
    per_channel = {}
    for c in channels:
        spend_c = round(float(rows.loc[rows["channel"] == c, "spend"].sum()), 2)
        cac, status_c, reason_c = ratio(spend_c, counts[CHANNEL_MAP[c]], "no_new_customers")
        per_channel[c] = {"acquisition_channel": CHANNEL_MAP[c], "spend": spend_c,
                          "new_customers": counts[CHANNEL_MAP[c]], "cac": cac, "status": status_c, "reason": reason_c}
    spend = round(sum(v["spend"] for v in per_channel.values()), 2)
    new = sum(v["new_customers"] for v in per_channel.values())
    value, status, reason = ratio(spend, new, "no_new_customers")
    details = {"spend": spend, "new_customers": new, "by_marketing_channel": per_channel, "note": SAME_PERIOD_NOTE}
    labels = (ATTRIBUTION_LABEL,)
    if "marketing_channel" not in filters:
        details["organic_reported_separately"] = {c: {"new_customers": counts[c], "cac": None} for c in ORGANIC}
        labels += ("blended across paid channels: total paid spend / total attributed new customers",)
    return kpi_result(ds, definition, period, filters, value, status, reason, {"new_customers": new}, details=details,
                      labels=labels)


def last_complete_signup(ds):
    """The last signup date whose 30-day window ends inside the window (R-7): window end - 29 days."""
    return ds.window[1] - timedelta(days=COHORT_DAYS - 1)


def cohort_revenue(ds, cohort: pd.DataFrame) -> dict:
    """core.metrics over each signup day's 30-day window, for the customers in ``cohort`` (one acquisition channel)."""
    sales, returns, products = ds.table("sales"), ds.table("returns"), ds.table("products")
    order_dates = pd.to_datetime(sales["order_date"])
    totals = {"cohort_revenue_30d": 0.0, "net_sales": 0.0, "refunds": 0.0, "orders": 0}
    for signup, group in cohort.groupby("signup_date"):
        start, end = signup.date(), (signup + pd.Timedelta(days=COHORT_DAYS - 1)).date()
        lines = sales[sales["customer_id"].isin(set(group["customer_id"]))
                      & (order_dates >= pd.Timestamp(start)) & (order_dates <= pd.Timestamp(end))]
        core = revenue_metrics(lines, returns, products, ds.business_id, (start, end))
        totals["cohort_revenue_30d"] += core["net_realised_revenue"]
        totals["net_sales"] += core["net_sales"]
        totals["refunds"] += core["refunds"]
        totals["orders"] += core["orders"]
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in totals.items()} | {"cohort_size": len(cohort)}


def cohort_revenue_30d(ds, definition, period, filters):
    signups = _signups(ds, period)
    cutoff = pd.Timestamp(last_complete_signup(ds))
    complete, excluded = signups[signups["signup_date"] <= cutoff], signups[signups["signup_date"] > cutoff]
    channels = _channels(filters)
    per_channel = {c: cohort_revenue(ds, complete[complete["acquisition_channel"] == CHANNEL_MAP[c]]) for c in channels}
    size = sum(v["cohort_size"] for v in per_channel.values())
    value = round(sum(v["cohort_revenue_30d"] for v in per_channel.values()), 2)
    acquisitions = {CHANNEL_MAP[c] for c in channels}
    details = {"by_marketing_channel": {c: {"acquisition_channel": CHANNEL_MAP[c], **v} for c, v in per_channel.items()},
               "last_complete_signup": cutoff.date().isoformat(),
               "excluded_signups_incomplete_window": int(excluded["acquisition_channel"].isin(acquisitions).sum()),
               "cohort_window_days": COHORT_DAYS}
    if "marketing_channel" not in filters:
        details["organic_reported_separately"] = {c: cohort_revenue(ds, complete[complete["acquisition_channel"] == c])
                                                  for c in ORGANIC}
    counts = {"cohort_size": size}
    if size == 0:
        return kpi_result(ds, definition, period, filters, None, UNDEFINED, "no_complete_cohort_window", counts,
                          details=details, labels=(ATTRIBUTION_LABEL,))
    return kpi_result(ds, definition, period, filters, value, OK, None, counts, details=details,
                      labels=(ATTRIBUTION_LABEL,))
