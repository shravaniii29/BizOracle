"""Expense KPIs (docs/stage-3-kpi-catalogue.md §11, R-8, change log C-13).

All four take one calendar month (Q-6): expense_by_category, expense_change and rising_expenses refuse other
periods; expense_to_revenue returns undefined: month_granularity_required (as operating_profit does).
- expense_by_category: Σ amount per category for the month; every category listed.
- expense_change: per category, the change vs the previous month (₹ and fraction) and vs the mean of the previous 3
  complete months (₹ and fraction). January has no previous month in the window (incomplete_period); the trailing
  comparison exists from April. A fraction is undefined (base_zero) when its base is 0.
- rising_expenses: categories whose MoM change is at least +10% AND at least ₹10,000 (both inclusive, R-8).
- expense_to_revenue: opex / core net_realised_revenue; undefined when that is zero or negative (C-13).
Flagged expense records (cleaning rule CLN_FLAG_ONLY) stay in every total; each category row shows the flagged amount
and count it contains, so a change driven by a flagged record is visible.
"""

import pandas as pd

from analytics import periods as P
from analytics.data import FLAG_ONLY, spend_rows_in_scope
from analytics.kpis import common_fields, core_values, diff_vs, kpi_result, ratio
from analytics.results import INCOMPLETE_PERIOD, OK, UNDEFINED, RankingResult
from pipeline.quality.config import get_contract

RISE_FRACTION = 0.10                     # R-8
RISE_AMOUNT = 10_000.0                   # R-8, ₹
TRAILING_MONTHS = 3


def categories(ds) -> tuple:
    return tuple(get_contract(ds.business_id).vocabularies["expense_category"].canonical)


def month_of(period, ds) -> P.Period:
    """The calendar month the (already validated) period covers."""
    return P.month(f"{period.start.year:04d}-{period.start.month:02d}", ds.window)


def by_category(ds, period) -> dict:
    """category -> {amount, records, flagged_amount, flagged_records} for the rows dated in the period."""
    rows = spend_rows_in_scope(ds, "expenses", period, {})
    flagged = rows[ds_flag_mask(rows)]
    out = {}
    for category in categories(ds):
        mine, mine_flagged = rows[rows["category"] == category], flagged[flagged["category"] == category]
        out[category] = {"amount": round(float(mine["amount"].sum()), 2), "records": int(len(mine)),
                         "flagged_amount": round(float(mine_flagged["amount"].sum()), 2),
                         "flagged_records": int(len(mine_flagged))}
    return out


def ds_flag_mask(rows: pd.DataFrame):
    """Boolean row mask of flagged records (a numpy array, so an empty table still filters rows, not columns)."""
    return rows["dq_flags"].fillna("").astype(str).str.split(";").apply(lambda tokens: FLAG_ONLY in tokens) \
        .to_numpy(dtype=bool)


def expense_by_category(ds, definition, period, filters):
    month = month_of(period, ds)
    data = by_category(ds, month)
    total = round(sum(v["amount"] for v in data.values()), 2)
    ordered = sorted(data, key=lambda c: (-data[c]["amount"], c))
    rows = [{"rank": rank, "member": c, "value": data[c]["amount"], "share": (data[c]["amount"] / total) if total else None,
             "records": data[c]["records"], "flagged_amount": data[c]["flagged_amount"],
             "flagged_records": data[c]["flagged_records"]} for rank, c in enumerate(ordered, start=1)]
    fields = common_fields(ds, definition, period, filters, {})
    return RankingResult(**fields, status=OK, reason=None,
                         counts={"records": sum(v["records"] for v in data.values()),
                                 "flagged_records": sum(v["flagged_records"] for v in data.values())},
                         details={"month": month.label, "total": total,
                                  "flagged_amount": round(sum(v["flagged_amount"] for v in data.values()), 2),
                                  "note": "flagged records are kept in every total"},
                         dimension="category", metric="amount", order="desc", top_n=None,
                         members_total=len(ordered), rows=tuple(rows))


def _changes(ds, period):
    """(month, previous month or None, trailing months or None, per-category change rows in catalogue order)."""
    month = month_of(period, ds)
    previous = P.previous(month, ds.window)
    trailing, cursor = [], month
    for _ in range(TRAILING_MONTHS):
        cursor = P.previous(cursor, ds.window) if cursor else None
        if cursor is None or not cursor.complete:
            trailing = None
            break
        trailing.append(cursor)
    current = by_category(ds, month)
    before = by_category(ds, previous) if previous else None
    history = [by_category(ds, m) for m in trailing] if trailing else None
    rows = []
    for category in categories(ds):
        row = {"member": category, "value": current[category]["amount"],
               "flagged_amount": current[category]["flagged_amount"],
               "flagged_records": current[category]["flagged_records"],
               "previous_amount": None, "mom_change": None, "mom_fraction": None, "mom_reason": None,
               "trailing_mean": None, "vs_trailing_change": None, "vs_trailing_fraction": None, "trailing_reason": None}
        if before is not None:
            base = before[category]["amount"]
            row["previous_amount"] = base
            row["mom_change"] = round(current[category]["amount"] - base, 2)
            row["mom_fraction"], _, row["mom_reason"] = ratio(row["mom_change"], base, "base_zero")
        if history is not None:
            mean = round(sum(h[category]["amount"] for h in history) / TRAILING_MONTHS, 2)
            row["trailing_mean"] = mean
            row["vs_trailing_change"] = round(current[category]["amount"] - mean, 2)
            row["vs_trailing_fraction"], _, row["trailing_reason"] = ratio(row["vs_trailing_change"], mean, "base_zero")
        else:
            row["trailing_reason"] = "trailing comparison exists from April onwards"
        rows.append(row)
    return month, previous, trailing, rows


def _months_details(month, previous, trailing) -> dict:
    return {"month": month.label, "previous_month": previous.label if previous else None,
            "trailing_months": [m.label for m in trailing] if trailing else None}


def expense_change(ds, definition, period, filters):
    month, previous, trailing, rows = _changes(ds, period)
    status, reason = (OK, None) if previous else (INCOMPLETE_PERIOD, "base_period_outside_window")
    rows = [{"rank": rank, "share": None, **row} for rank, row in enumerate(rows, start=1)]
    fields = common_fields(ds, definition, period, filters, {})
    return RankingResult(**fields, status=status, reason=reason, counts={"categories": len(rows)},
                         details=_months_details(month, previous, trailing), dimension="category",
                         metric="mom_change", order="catalogue", top_n=None, members_total=len(rows), rows=tuple(rows))


def rising_expenses(ds, definition, period, filters):
    month, previous, trailing, rows = _changes(ds, period)
    if previous is None:
        rising, status, reason = [], INCOMPLETE_PERIOD, "base_period_outside_window"
    else:
        rising = [r for r in rows if r["mom_fraction"] is not None
                  and diff_vs(r["mom_fraction"], RISE_FRACTION) >= 0 and diff_vs(r["mom_change"], RISE_AMOUNT) >= 0]
        rising.sort(key=lambda r: (-r["mom_change"], r["member"]))
        status, reason = OK, None
    out = [{"rank": rank, "share": None, **row} for rank, row in enumerate(rising, start=1)]
    fields = common_fields(ds, definition, period, filters, {})
    return RankingResult(**fields, status=status, reason=reason, counts={"rising": len(out)},
                         details={**_months_details(month, previous, trailing), "min_fraction": RISE_FRACTION,
                                  "min_amount": RISE_AMOUNT},
                         dimension="category", metric="mom_change", order="desc", top_n=None,
                         members_total=len(out), rows=tuple(out))


def expense_to_revenue(ds, definition, period, filters):
    month = month_of(period, ds)
    opex = round(sum(v["amount"] for v in by_category(ds, month).values()), 2)
    revenue = core_values(ds, month, {})["net_realised_revenue"]
    details = {"opex": opex, "net_realised_revenue": revenue, "month": month.label}
    if revenue is None or revenue <= 0:
        return kpi_result(ds, definition, period, filters, None, UNDEFINED, "net_realised_revenue_not_positive", {},
                          details=details)
    return kpi_result(ds, definition, period, filters, opex / revenue, OK, None, {}, details=details)
