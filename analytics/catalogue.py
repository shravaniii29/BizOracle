"""The KPI registry (CP 3.1 part of docs/stage-3-kpi-catalogue.md) and request validation.

Formula and unit text is copied from the catalogue tables; tests/analytics/test_results.py checks it against the
document so the two cannot drift. ``compute`` is the single entry point: it validates the KPI id, the period, the
filters and the parameters (principle 6: unknown or invalid input is refused, never reinterpreted), then calls the
KPI function.

Dimensions: as in the catalogue's Dimensions column. "as above" is read literally, as the row directly above:
so avg_selling_price and revenue_growth (below units_per_order) accept the channel filter only.

Filters: exact canonical values only (P-13). ``unknown`` selects an approved empty subcategory or payment method.
A subcategory that does not belong to the given category is refused.
"""

from dataclasses import dataclass, field

from analytics.data import COHORT, FILTER_KEYS, TRANSACTION
from analytics.kpis import CORE_KPIS, MONEY_KPIS, products, returns, revenue
from analytics.periods import Period
from analytics.results import COUNT, FRACTION, FRACTIONS, INR, RANKING, RATIO

ALL_DIMENSIONS = FILTER_KEYS                      # category, subcategory, product_id, channel, payment_method
SHARE_DIMENSIONS = ("category", "subcategory", "product_id", "channel")
RANKING_DIMENSIONS = ("product_id", "subcategory", "category")
RANKING_METRICS = ("net_realised_revenue", "net_sales", "units")
SHARE_METRICS = MONEY_KPIS + ("units",)           # additive only (P-10)
TOP_N_CAP = 50                                    # R-8
ORDERS_LABEL = ("An order spanning categories counts in each, so per-category orders don't add up to the total")


class UnknownKPIError(KeyError):
    """The KPI id is not in the catalogue."""


class InvalidRequestError(ValueError):
    """A filter or parameter is not valid for the KPI."""


@dataclass(frozen=True)
class Param:
    choices: tuple | None = None
    default: object = None
    integer_range: tuple | None = None


@dataclass(frozen=True)
class KPIDefinition:
    kpi_id: str
    name: str
    formula: str
    unit: str
    kind: str                          # kpi | ranking
    family: str                        # revenue | products | returns
    function: object
    dimensions: tuple = ALL_DIMENSIONS # allowed filter keys
    coverage_tables: tuple = ("sales", "returns")
    timing: str = TRANSACTION
    params: dict = field(default_factory=dict)
    labels: tuple = ()


_CORE_TEXT = {
    "gross_sales": ("Gross sales", "Σ unit_price × quantity", INR, ("sales",)),
    "discounts": ("Discounts", "Σ discount_amount", INR, ("sales",)),
    "net_sales": ("Net sales", "Σ net_amount", INR, ("sales",)),
    "refunds": ("Refunds", "Σ refund_amount, by return_date", INR, ("returns",)),
    "net_realised_revenue": ("Net realised revenue", "net_sales − refunds", INR, ("sales", "returns")),
    "orders": ("Orders", "distinct order_id", COUNT, ("sales",)),
    "units": ("Units", "Σ quantity", COUNT, ("sales",)),
    "avg_unit_price": ("Average unit price", "gross_sales / units", INR, ("sales",)),
}


def _definitions() -> list:
    out = []
    for kpi_id in CORE_KPIS:
        name, formula, unit, tables = _CORE_TEXT[kpi_id]
        out.append(KPIDefinition(kpi_id, name, formula, unit, "kpi", "revenue", revenue.core_kpi,
                                 coverage_tables=tables, labels=(ORDERS_LABEL,) if kpi_id == "orders" else ()))
    out += [
        KPIDefinition("discount_rate", "Discount rate", "discounts / gross_sales", FRACTION, "kpi", "revenue",
                      revenue.derived_kpi, coverage_tables=("sales",)),
        KPIDefinition("aov", "Average order value", "net_sales / orders", INR, "kpi", "revenue",
                      revenue.derived_kpi, dimensions=("channel", "payment_method", "category"),
                      coverage_tables=("sales",),
                      labels=("Per category: category net_sales / orders containing the category",)),
        KPIDefinition("units_per_order", "Units per order", "units / orders", RATIO, "kpi", "revenue",
                      revenue.derived_kpi, dimensions=("channel",), coverage_tables=("sales",)),
        KPIDefinition("avg_selling_price", "Average selling price", "net_sales / units", INR, "kpi", "revenue",
                      revenue.derived_kpi, dimensions=("channel",), coverage_tables=("sales",)),
        KPIDefinition("revenue_growth", "Revenue growth",
                      "growth of `net_realised_revenue` (or of any revenue KPI passed in)", FRACTION, "kpi",
                      "revenue", revenue.revenue_growth, dimensions=("channel",),
                      params={"metric": Param(choices=MONEY_KPIS, default="net_realised_revenue")}),
        KPIDefinition("revenue_share", "Revenue share", "X(member) / X(all members, same other filters)", FRACTION,
                      "ranking", "revenue", revenue.revenue_share,
                      params={"dimension": Param(choices=SHARE_DIMENSIONS, default="category"),
                              "metric": Param(choices=SHARE_METRICS, default="net_realised_revenue"),
                              "top_n": Param(default=TOP_N_CAP, integer_range=(1, TOP_N_CAP))}),
        KPIDefinition("top_products", "Top products", "ranking by net_realised_revenue (or units or net_sales)",
                      RANKING, "ranking", "products", products.top_products, dimensions=(),
                      params={"metric": Param(choices=RANKING_METRICS, default="net_realised_revenue"),
                              "dimension": Param(choices=RANKING_DIMENSIONS, default="product_id"),
                              "top_n": Param(default=10, integer_range=(1, TOP_N_CAP)),
                              "order": Param(choices=("desc", "asc"), default="desc")}),
        KPIDefinition("refund_ratio", "Refund ratio",
                      "refunds (by return_date) / net_sales (by order_date), same period", FRACTION, "kpi",
                      "returns", returns.refund_ratio),
        KPIDefinition("returned_units", "Returned units", "Σ returns.quantity, by return_date", COUNT, "kpi",
                      "returns", returns.returned_units, coverage_tables=("returns",)),
        KPIDefinition("restockable_returned_units", "Restockable returned units",
                      "Σ quantity of returns whose reason ≠ defective, by return_date", COUNT, "kpi", "returns",
                      returns.returned_units, coverage_tables=("returns",)),
        KPIDefinition("cohort_return_rate", "Cohort return rate",
                      "returned units **of sales with order_date in the cohort period** (any return up to the data "
                      "end) / units sold in the cohort period", FRACTION, "kpi", "returns", returns.cohort_kpi,
                      timing=COHORT),
        KPIDefinition("return_reason_mix", "Return reason mix", "share of returned units by reason, by return_date",
                      FRACTIONS, "ranking", "returns", returns.return_reason_mix, coverage_tables=("returns",)),
        KPIDefinition("defective_rate", "Defective rate",
                      "defective returned units of the cohort / units sold in the cohort", FRACTION, "kpi",
                      "returns", returns.cohort_kpi, timing=COHORT),
        KPIDefinition("underperforming_categories", "Underperforming categories",
                      "growth test (M vs M-1): g_c <= g_B - 0.10; return-rate test (latest mature month R): "
                      "r_c >= r_B + 0.03; each needs >= 30 orders in its periods (catalogue §8, D-5)",
                      "status", "ranking", "products", products.underperforming_categories, dimensions=(),
                      params={"as_of": Param(default=None)}),
    ]
    return out


REGISTRY: dict = {d.kpi_id: d for d in _definitions()}
SERIES_KPIS = CORE_KPIS + ("discount_rate", "aov", "units_per_order", "avg_selling_price", "refund_ratio")


def get_definition(kpi_id: str) -> KPIDefinition:
    try:
        return REGISTRY[kpi_id]
    except (KeyError, TypeError):
        raise UnknownKPIError(f"unknown KPI {kpi_id!r}; known: {', '.join(REGISTRY)}") from None


def normalise_filters(definition: KPIDefinition, filters: dict | None, ds) -> dict:
    filters = dict(filters or {})
    problems = []
    for key in sorted(filters):
        value = filters[key]
        if key not in ALL_DIMENSIONS:
            problems.append(f"unknown filter {key!r}")
        elif key not in definition.dimensions:
            allowed = ", ".join(definition.dimensions) or "none"
            problems.append(f"{definition.kpi_id} does not accept the filter {key!r} (allowed: {allowed})")
        elif not isinstance(value, str) or value not in ds.vocabularies[key]:
            problems.append(f"invalid value {value!r} for filter {key!r}")
    category, subcategory = filters.get("category"), filters.get("subcategory")
    if category and subcategory and subcategory != "unknown" and not problems:
        if subcategory not in ds.subcategories_by_category.get(category, ()):
            problems.append(f"subcategory {subcategory!r} does not belong to category {category!r}")
    if problems:
        raise InvalidRequestError("; ".join(problems))
    return dict(sorted(filters.items()))


def normalise_params(definition: KPIDefinition, params: dict, ds) -> dict:
    out, problems = {}, []
    for key in params:
        if key not in definition.params:
            problems.append(f"{definition.kpi_id} has no parameter {key!r}")
    for key, spec in definition.params.items():
        value = params.get(key, spec.default)
        if spec.choices is not None and value not in spec.choices:
            problems.append(f"invalid {key} {value!r}: expected one of {', '.join(map(str, spec.choices))}")
        if spec.integer_range is not None:
            low, high = spec.integer_range
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                problems.append(f"invalid {key} {value!r}: expected an integer from {low} to {high}")
        out[key] = value
    if definition.kpi_id == "underperforming_categories" and out.get("as_of") not in (None, ds.window[1].isoformat()):
        problems.append("underperforming_categories is evaluated only as of the data end in CP 3.1 "
                        f"({ds.window[1].isoformat()})")
    if problems:
        raise InvalidRequestError("; ".join(problems))
    return out


def compute(ds, kpi_id: str, period: Period, filters: dict | None = None, **params):
    """Validate the request, then compute the KPI. Returns a KPIResult or RankingResult."""
    definition = get_definition(kpi_id)
    if not isinstance(period, Period):
        raise InvalidRequestError("period must be an analytics.periods.Period")
    if period.start < ds.window[0] or period.end > ds.window[1]:
        raise InvalidRequestError(f"period {period.label} is outside the window")
    filters = normalise_filters(definition, filters, ds)
    params = normalise_params(definition, params, ds)
    dimension = params.get("dimension")
    if definition.kpi_id == "revenue_share" and dimension in filters:
        raise InvalidRequestError(f"revenue_share by {dimension} cannot also filter on {dimension}")
    if definition.kpi_id == "underperforming_categories":
        params.pop("as_of", None)
    return definition.function(ds, definition, period, filters, **params)


def compute_series(ds, kpi_id: str, period: Period, granularity: str, filters: dict | None = None):
    """A SeriesResult for a core or derived revenue KPI, or the refund ratio."""
    definition = get_definition(kpi_id)
    if kpi_id not in SERIES_KPIS:
        raise InvalidRequestError(f"no series for {kpi_id} in CP 3.1; available: {', '.join(SERIES_KPIS)}")
    filters = normalise_filters(definition, filters, ds)
    return revenue.series(ds, definition, period, filters, granularity)
