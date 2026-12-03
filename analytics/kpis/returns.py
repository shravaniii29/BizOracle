"""Returns KPIs (docs/stage-3-kpi-catalogue.md §5).

- refund_ratio: core refunds (by return_date) / core net_sales (by order_date), same period and filters.
- returned_units, restockable_returned_units: by return_date; restockable excludes the non-restockable reasons of
  the validation settings (V6: defective). Filters apply to the sale each return reverses (refund attribution).
- cohort_return_rate, defective_rate (cohort KPIs): returns of the sales whose order_date is in the period (any
  return up to the data end) / units of those sales (core units). Computable only when the period ends on or
  before window end - 30 days (D-6), otherwise not_mature.
- return_reason_mix: share of returned units by reason, by return_date; every reason listed; sums to 1.
"""

from analytics import periods as P
from analytics.data import COHORT, returns_in_scope
from analytics.kpis import common_fields, core_values, kpi_result, ratio, scope_counts
from analytics.results import NOT_MATURE, OK, UNDEFINED, RankingResult
from pipeline.quality import validate_rules as V

DEFECTIVE = "defective"


def refund_ratio(ds, definition, period, filters):
    core = core_values(ds, period, filters)
    value, status, reason = ratio(core["refunds"], core["net_sales"], "net_sales_zero")
    counts = scope_counts(core, returns=len(returns_in_scope(ds, period, filters)))
    return kpi_result(ds, definition, period, filters, value, status, reason, counts,
                      details={"refunds": core["refunds"], "net_sales": core["net_sales"]})


def _non_restockable(ds) -> tuple:
    return tuple(V.SETTINGS[ds.business_id].non_restockable_reasons)


def returned_units(ds, definition, period, filters):
    scope = returns_in_scope(ds, period, filters)
    if definition.kpi_id == "restockable_returned_units":
        scope = scope[~scope["reason"].isin(_non_restockable(ds))]
    return kpi_result(ds, definition, period, filters, int(scope["quantity"].sum()), OK, None,
                      {"returns": len(scope)})


def cohort_rate(ds, period, filters, defective_only: bool, units: int | None = None):
    """(value, status, reason, returned units, cohort units) for the cohort of sales dated in the period."""
    if units is None:
        units = core_values(ds, period, filters)["units"]
    scope = returns_in_scope(ds, period, filters, COHORT)
    if defective_only:
        scope = scope[scope["reason"] == DEFECTIVE]
    returned = int(scope["quantity"].sum())
    if not P.is_mature(period, ds.window):
        return None, NOT_MATURE, f"cohort must end on or before {P.return_maturity_cutoff(ds.window)}", returned, units
    value, status, reason = ratio(returned, units, "no_units_sold")
    return value, status, reason, returned, units


def cohort_kpi(ds, definition, period, filters):
    core = core_values(ds, period, filters)
    defective_only = definition.kpi_id == "defective_rate"
    value, status, reason, returned, units = cohort_rate(ds, period, filters, defective_only, core["units"])
    if status == NOT_MATURE:
        value = None
    counts = {"cohort_orders": core["orders"], "cohort_units": units, "returned_units_of_cohort": returned}
    details = {"maturity_cutoff": P.return_maturity_cutoff(ds.window).isoformat()}
    return kpi_result(ds, definition, period, filters, value, status, reason, counts, details=details)


def return_reason_mix(ds, definition, period, filters):
    scope = returns_in_scope(ds, period, filters)
    reasons = tuple(ds.vocabularies["return_reason"])
    units = {r: int(scope.loc[scope["reason"] == r, "quantity"].sum()) for r in reasons}
    total = sum(units.values())
    status, reason = (OK, None) if total else (UNDEFINED, "no_returns")
    ordered = sorted(reasons, key=lambda r: (-units[r], r))
    rows = [{"rank": rank, "member": r, "value": units[r], "share": (units[r] / total) if total else None,
             "counts": {"returned_units": units[r]}} for rank, r in enumerate(ordered, start=1)]
    fields = common_fields(ds, definition, period, filters, {})
    unclassified = int(scope.loc[~scope["reason"].isin(reasons), "quantity"].sum())
    return RankingResult(**fields, status=status, reason=reason,
                         counts={"returns": len(scope), "returned_units": total},
                         details={"unclassified_units": unclassified}, dimension="reason",
                         metric="returned_units", order="desc", top_n=None, members_total=len(reasons),
                         rows=tuple(rows))
