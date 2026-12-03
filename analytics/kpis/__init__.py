"""KPI families (revenue, products, returns) and the helpers they share.

Revenue figures come ONLY from core.metrics.revenue_metrics, called unchanged (roadmap principle 1, P-1):
- ``category`` and ``channel`` filters are passed as core's own arguments;
- ``subcategory``, ``product_id`` and ``payment_method`` (which core does not take) are applied by keeping only the
  matching processed sales rows before the call. Core joins returns to sales on sale_id (inner join), so refunds
  follow the kept sales: the same attribution rule core applies to category and channel.

For speed, rankings and series call core on partitions of the data (by member, or by period bucket) instead of on
the whole table each time. A bucket partition holds the sales dated in the bucket plus every sale reversed by a
return dated in the bucket, so core sees exactly what it would see on the whole table. Tests prove that
partitioned results equal unpartitioned core calls.

KPI functions have the signature fn(ds, definition, period, filters, **params) and are called through
analytics.catalogue.compute, which validates the request first.
"""

import numpy as np
import pandas as pd

from analytics.data import COHORT, TRANSACTION, scope_coverage
from analytics.results import INSUFFICIENT_DATA, OK, UNDEFINED, KPIResult, make_result_id
from core.metrics import revenue_metrics

CORE_KPIS = ("gross_sales", "discounts", "net_sales", "refunds", "net_realised_revenue", "orders", "units",
             "avg_unit_price")
MONEY_KPIS = ("gross_sales", "discounts", "net_sales", "refunds", "net_realised_revenue")
ROW_FILTERS = ("subcategory", "product_id", "payment_method")      # applied to sales rows before calling core
MIN_ORDERS = 30                                                     # D-5


# ---------- core.metrics calls ----------

def _core(ds, sales: pd.DataFrame, returns: pd.DataFrame, period, filters: dict) -> dict:
    return revenue_metrics(sales, returns, ds.table("products"), ds.business_id, (period.start, period.end),
                           category=filters.get("category"), channel=filters.get("channel"))


def _row_mask(ds, filters: dict) -> np.ndarray:
    """Processed sales rows kept for the filters core does not take (aligned with ds.table('sales'))."""
    attributes = ds.sale_attributes
    if len(attributes) != len(ds.table("sales")):
        raise RuntimeError("sale attributes are not aligned with the sales table")
    mask = np.ones(len(attributes), dtype=bool)
    for key in ROW_FILTERS:
        if key in filters:
            mask &= (attributes[key].astype(object) == filters[key]).to_numpy()
    return mask


def core_values(ds, period, filters: dict) -> dict:
    """One unpartitioned core.metrics call for the period and filters."""
    sales = ds.table("sales")
    return _core(ds, sales[_row_mask(ds, filters)], ds.table("returns"), period, filters)


def core_by_member(ds, period, filters: dict, dimension: str, members) -> dict:
    """core.metrics per member of ``dimension`` (category, subcategory, product_id, channel, payment_method),
    called on that member's sales and the returns of those sales."""
    sales, returns = ds.table("sales"), ds.table("returns")
    mask = _row_mask(ds, filters)
    attributes = ds.sale_attributes
    member_of_row = attributes[dimension].astype(object).to_numpy()
    member_of_sale = dict(zip(attributes["sale_id"], member_of_row))
    return_members = returns["sale_id"].map(member_of_sale).astype(object).to_numpy()
    sale_positions = pd.Series(np.arange(len(sales)))[mask].groupby(member_of_row[mask]).indices
    sale_positions = {k: np.flatnonzero(mask)[v] for k, v in sale_positions.items()}
    return_positions = pd.Series(np.arange(len(returns))).groupby(return_members).indices
    out = {}
    member_filters = dict(filters)
    for member in members:
        s = sales.iloc[sale_positions.get(member, [])]
        r = returns.iloc[return_positions.get(member, [])]
        if dimension in ("category", "channel"):
            member_filters[dimension] = member
        out[member] = _core(ds, s, r, period, member_filters)
    return out


def core_by_bucket(ds, buckets, filters: dict) -> list:
    """core.metrics per period bucket, each on the bucket's sales plus the sales its returns reverse."""
    sales, returns = ds.table("sales"), ds.table("returns")
    mask = _row_mask(ds, filters)
    order_dates = pd.to_datetime(sales["order_date"]).to_numpy()
    return_dates = pd.to_datetime(returns["return_date"]).to_numpy()
    position_of_sale = pd.Series(np.arange(len(sales)), index=sales["sale_id"].to_numpy())
    position_of_sale = position_of_sale[~position_of_sale.index.duplicated()]
    out = []
    for bucket in buckets:
        start, end = np.datetime64(bucket.start, "ns"), np.datetime64(bucket.end, "ns")
        in_bucket = (order_dates >= start) & (order_dates <= end) & mask
        r_mask = (return_dates >= start) & (return_dates <= end)
        r = returns[r_mask]
        reversed_positions = position_of_sale.reindex(r["sale_id"].to_numpy()).dropna().astype(int).to_numpy()
        keep = in_bucket.copy()
        keep[reversed_positions[mask[reversed_positions]]] = True
        out.append(_core(ds, sales[keep], r, bucket, filters))
    return out


# ---------- small calculations shared by the families ----------

def ratio(numerator, denominator, reason: str):
    """(value, status, reason): undefined when the denominator is missing or zero."""
    if numerator is None or denominator is None or denominator == 0:
        return None, UNDEFINED, reason
    return numerator / denominator, OK, None


def growth(current, base):
    """(X_t - X_{t-1}) / X_{t-1}. Undefined with reason base_zero (catalogue) or base_negative (approved P-9)."""
    if current is None or base is None:
        return None, UNDEFINED, "missing_value"
    if base == 0:
        return None, UNDEFINED, "base_zero"
    if base < 0:
        return None, UNDEFINED, "base_negative"
    return (current - base) / base, OK, None


def diff_vs(value: float, threshold: float) -> float:
    """value - threshold with binary noise removed, for inclusive boundary tests (D-5)."""
    return round(value - threshold, 12)


# ---------- building results ----------

def params_for(period, filters: dict, params: dict) -> dict:
    return {"period": period.to_dict(), "filters": dict(sorted(filters.items())), **params}


def common_fields(ds, definition, period, filters: dict, params: dict, timing: str | None = None) -> dict:
    filters = dict(sorted(filters.items()))
    return {
        "result_id": make_result_id(definition.kpi_id, params_for(period, filters, params), ds.fingerprint),
        "kpi_id": definition.kpi_id, "name": definition.name, "formula": definition.formula,
        "unit": definition.unit, "period": period.to_dict(), "filters": filters, "params": dict(params),
        "coverage": scope_coverage(ds, definition.coverage_tables, period, filters, timing or definition.timing),
        "labels": tuple(definition.labels), "data_fingerprint": ds.fingerprint,
    }


def kpi_result(ds, definition, period, filters, value, status=OK, reason=None, counts=None, params=None,
               details=None, labels=()):
    fields = common_fields(ds, definition, period, filters, params or {})
    fields["labels"] = tuple(fields["labels"]) + tuple(labels)
    return KPIResult(**fields, status=status, reason=reason, counts=counts or {}, details=details or {},
                     value=value)


def scope_counts(core: dict, sales_lines: int | None = None, returns: int | None = None) -> dict:
    counts = {"orders": core["orders"], "units": core["units"]}
    if sales_lines is not None:
        counts["sales_lines"] = int(sales_lines)
    if returns is not None:
        counts["returns"] = int(returns)
    return counts


__all__ = ["CORE_KPIS", "MONEY_KPIS", "MIN_ORDERS", "COHORT", "TRANSACTION", "INSUFFICIENT_DATA", "core_values",
           "core_by_member", "core_by_bucket", "ratio", "growth", "diff_vs", "common_fields", "kpi_result",
           "scope_counts"]
