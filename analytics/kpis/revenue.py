"""Revenue and sales KPIs (docs/stage-3-kpi-catalogue.md §4).

The eight core KPIs are core.metrics values, unchanged. The derived KPIs are ratios of those values (P-2: computed
from core's figures, so every number traces to a cited money value). Growth and share are defined in the catalogue;
a negative growth base is undefined with reason base_negative (P-9, an approved extension of the catalogue).
"""

from analytics import periods as P
from analytics.data import returns_in_scope, sales_in_scope
from analytics.kpis import (CORE_KPIS, core_by_bucket, core_by_member, core_values, common_fields, growth,
                            kpi_result, ratio, scope_counts)
from analytics.results import INCOMPLETE_PERIOD, OK, UNDEFINED, RankingResult, SeriesResult


def _counts(ds, period, filters, core):
    return scope_counts(core, len(sales_in_scope(ds, period, filters)), len(returns_in_scope(ds, period, filters)))


def core_kpi(ds, definition, period, filters):
    """Any of the eight core KPIs."""
    core = core_values(ds, period, filters)
    value = core[definition.kpi_id]
    status, reason = (OK, None) if value is not None else (UNDEFINED, "no_units")
    return kpi_result(ds, definition, period, filters, value, status, reason, _counts(ds, period, filters, core),
                      details={"core_metrics": core})


_DERIVED = {
    # kpi_id: (numerator, denominator, reason when undefined)
    "discount_rate": ("discounts", "gross_sales", "gross_sales_zero"),
    "aov": ("net_sales", "orders", "no_orders"),
    "units_per_order": ("units", "orders", "no_orders"),
    "avg_selling_price": ("net_sales", "units", "no_units"),
}


def derived_kpi(ds, definition, period, filters):
    core = core_values(ds, period, filters)
    numerator, denominator, reason = _DERIVED[definition.kpi_id]
    value, status, reason = ratio(core[numerator], core[denominator], reason)
    return kpi_result(ds, definition, period, filters, value, status, reason, _counts(ds, period, filters, core),
                      details={numerator: core[numerator], denominator: core[denominator]})


def revenue_growth(ds, definition, period, filters, metric="net_realised_revenue"):
    """Growth of a revenue KPI against the previous day, ISO week or month. Both periods must be complete."""
    base_period = P.previous(period, ds.window)
    params = {"metric": metric}
    current = core_values(ds, period, filters)
    details = {"metric": metric, "current": current[metric], "base": None,
               "base_period": base_period.to_dict() if base_period else None}
    if base_period is None or not period.complete or not base_period.complete:
        reason = "base_period_outside_window" if base_period is None else "incomplete_period"
        return kpi_result(ds, definition, period, filters, None, INCOMPLETE_PERIOD, reason,
                          scope_counts(current), params, details)
    base = core_values(ds, base_period, filters)
    details["base"] = base[metric]
    value, status, reason = growth(current[metric], base[metric])
    counts = {"current": scope_counts(current), "base": scope_counts(base)}
    return kpi_result(ds, definition, period, filters, value, status, reason, counts, params, details)


def members_of(ds, dimension: str) -> tuple:
    return tuple(ds.vocabularies[dimension])


def revenue_share(ds, definition, period, filters, dimension, metric="net_realised_revenue", top_n=50):
    """X(member) / sum of X over all members of the dimension, with the same other filters."""
    members = members_of(ds, dimension)
    by_member = core_by_member(ds, period, filters, dimension, members)
    values = {m: by_member[m][metric] for m in members}
    total = sum(values.values())
    status, reason = (OK, None) if total != 0 else (UNDEFINED, "total_zero")
    ordered = sorted(members, key=lambda m: (-(values[m] / total) if status == OK else 0.0, m))
    rows = []
    for rank, member in enumerate(ordered[:top_n], start=1):
        share = values[member] / total if status == OK else None
        rows.append({"rank": rank, "member": member, "value": values[member], "share": share,
                     "counts": scope_counts(by_member[member])})
    params = {"dimension": dimension, "metric": metric, "top_n": top_n}
    fields = common_fields(ds, definition, period, filters, params)
    return RankingResult(**fields, status=status, reason=reason, counts={"members": len(members)},
                         details={"total": round(total, 2), "share_sum": (sum(values[m] for m in members) / total
                                                                          if status == OK else None)},
                         dimension=dimension, metric=metric, order="desc", top_n=top_n,
                         members_total=len(members), rows=tuple(rows))


def series(ds, definition, period, filters, granularity):
    """Values of a core or derived revenue KPI per day, ISO week or month; partial buckets are flagged."""
    buckets = P.buckets(period, granularity, ds.window)
    cores = core_by_bucket(ds, buckets, filters)
    points = []
    for bucket, core in zip(buckets, cores):
        if definition.kpi_id in CORE_KPIS:
            value = core[definition.kpi_id]
            status, reason = (OK, None) if value is not None else (UNDEFINED, "no_units")
        elif definition.kpi_id == "refund_ratio":
            value, status, reason = ratio(core["refunds"], core["net_sales"], "net_sales_zero")
        else:
            numerator, denominator, why = _DERIVED[definition.kpi_id]
            value, status, reason = ratio(core[numerator], core[denominator], why)
        points.append({"period": bucket.to_dict(), "value": value, "status": status, "reason": reason,
                       "counts": scope_counts(core)})
    params = {"granularity": granularity}
    fields = common_fields(ds, definition, period, filters, params)
    return SeriesResult(**fields, status=OK, reason=None, counts={"buckets": len(points)},
                        granularity=granularity, points=tuple(points))
