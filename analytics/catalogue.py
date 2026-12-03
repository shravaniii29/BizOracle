"""The KPI registry (CP 3.1 part of docs/stage-3-kpi-catalogue.md) and request validation.

Formula and unit text is copied from the catalogue tables; tests/analytics/test_results.py checks it against the
document so the two cannot drift. ``compute`` is the single entry point: it validates the KPI id, the period, the
filters and the parameters (principle 6: unknown or invalid input is refused, never reinterpreted), then calls the
KPI function.

Dimensions: as in the catalogue's Dimensions column. "as above" is read literally, as the row directly above:
so avg_selling_price and revenue_growth (below units_per_order) accept the channel filter only.

Inventory (CP 3.2a): all six KPIs accept category and product filters (catalogue C-9). Customers (CP 3.2a): only
new_customers accepts a filter (acquisition_channel). KPIs marked ``as_of`` take a single-day period: that day is
their as-of date, and some need a minimum history inside the window (catalogue §7, §9).

Marketing, expenses, profitability (CP 3.2b): marketing KPIs accept marketing_channel, the four paid channels only
(catalogue C-11); the six sales-side profitability KPIs accept category and product_id, and opex, marketing_spend
and operating_profit accept none (C-12). KPIs marked ``month_only`` need a period that is exactly one calendar month:
expense_by_category, expense_change and rising_expenses refuse other periods; expense_to_revenue and operating_profit
return undefined: month_granularity_required.

Filters: exact canonical values only (P-13). ``unknown`` selects an approved empty subcategory or payment method.
A subcategory that does not belong to the given category is refused.
"""

from dataclasses import dataclass, field
from datetime import timedelta

from analytics.data import COHORT, FILTER_KEYS, TRANSACTION
from analytics.kpis import (CORE_KPIS, MONEY_KPIS, customers, expenses, inventory, kpi_result, marketing, products,
                            profitability, returns, revenue)
from analytics.periods import Period
from pipeline.quality.config import get_contract
from analytics.results import COUNT, FRACTION, FRACTIONS, INR, RANKING, RATIO, UNDEFINED

ALL_DIMENSIONS = FILTER_KEYS                      # category, subcategory, product_id, channel, payment_method
CUSTOMER_DIMENSIONS = ("acquisition_channel",)    # new_customers only (CP 3.2a)
INVENTORY_DIMENSIONS = ("category", "product_id") # all six inventory KPIs (catalogue C-9)
INACTIVE_LIST_CAP = 100                           # R-8
MARKETING_DIMENSIONS = ("marketing_channel",)     # the four paid channels (catalogue C-11)
PROFIT_DIMENSIONS = ("category", "product_id")    # six sales-side profitability KPIs (catalogue C-12)
EXTRA_DIMENSIONS = CUSTOMER_DIMENSIONS + MARKETING_DIMENSIONS
REFUSE, UNDEFINED_RESULT = "refuse", "undefined"  # how a month_only KPI treats other periods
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
    required: bool = False
    validator: object = None             # callable(ds, value) -> problem text or None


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
    as_of: bool = False                # takes a single-day period: its as-of date
    min_history_days: int = 0          # as_of must be at least window start + this many days
    month_only: str | None = None      # REFUSE or UNDEFINED_RESULT for periods other than one calendar month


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
    out += _inventory_definitions() + _customer_definitions() + _marketing_definitions() + _expense_definitions()
    out += _profitability_definitions()
    return out


def _marketing_definitions() -> list:
    common = {"family": "marketing", "dimensions": MARKETING_DIMENSIONS}
    cohort_text = ("for customers acquired via the channel with signup in the period: Σ net_sales of their orders "
                   "dated within 30 days of signup (signup day plus the next 29 days), minus refunds of those orders "
                   "processed within the same 30 days")
    return [
        KPIDefinition("spend", "Marketing spend by channel", "Σ by spend_date", INR, "kpi",
                      function=marketing.totals_kpi, coverage_tables=("marketing",), **common),
        KPIDefinition("impressions", "Impressions", "Σ by spend_date", COUNT, "kpi", function=marketing.totals_kpi,
                      coverage_tables=("marketing",), **common),
        KPIDefinition("clicks", "Clicks", "Σ by spend_date", COUNT, "kpi", function=marketing.totals_kpi,
                      coverage_tables=("marketing",), **common),
        KPIDefinition("ctr", "Click-through rate", "clicks / impressions", FRACTION, "kpi",
                      function=marketing.efficiency_kpi, coverage_tables=("marketing",), **common),
        KPIDefinition("cpc", "Cost per click", "spend / clicks", INR, "kpi", function=marketing.efficiency_kpi,
                      coverage_tables=("marketing",), **common),
        KPIDefinition("attributed_new_customers", "Attributed new customers",
                      "new_customers with the mapped acquisition channel, signup in the period", COUNT, "kpi",
                      function=marketing.attributed_new_customers, coverage_tables=("customers",), **common),
        KPIDefinition("attributed_cac", "Attributed customer acquisition cost",
                      "spend(channel, period) / attributed_new_customers(channel, period)", INR, "kpi",
                      function=marketing.attributed_cac, coverage_tables=("marketing", "customers"), **common),
        KPIDefinition("cohort_revenue_30d", "30-day cohort revenue", cohort_text, INR, "kpi",
                      function=marketing.cohort_revenue_30d, coverage_tables=("customers",), **common),
    ]


def _expense_definitions() -> list:
    common = {"family": "expenses", "dimensions": (), "coverage_tables": ("expenses",)}
    return [
        KPIDefinition("expense_by_category", "Expenses by category", "Σ amount by category and month", INR, "ranking",
                      function=expenses.expense_by_category, month_only=REFUSE, **common),
        KPIDefinition("expense_change", "Expense change",
                      "MoM change, and change vs the mean of the previous 3 complete months, by category",
                      "₹, fraction", "ranking", function=expenses.expense_change, month_only=REFUSE, **common),
        KPIDefinition("rising_expenses", "Rising expenses",
                      "categories whose MoM change is at least +10% **and** at least ₹10,000", RANKING, "ranking",
                      function=expenses.rising_expenses, month_only=REFUSE, **common),
        KPIDefinition("expense_to_revenue", "Expense to revenue", "opex / net_realised_revenue", FRACTION, "kpi",
                      "expenses", expenses.expense_to_revenue, dimensions=(),
                      coverage_tables=("expenses", "sales", "returns"), month_only=UNDEFINED_RESULT),
    ]


def _profitability_definitions() -> list:
    side = {"family": "profitability", "dimensions": PROFIT_DIMENSIONS, "function": profitability.sales_side_kpi}
    return [
        KPIDefinition("cogs", "Cost of goods sold", "Σ sales.quantity × products.unit_cost, by order_date", INR, "kpi",
                      coverage_tables=("sales",), **side),
        KPIDefinition("gross_profit", "Gross profit", "net_sales − cogs", INR, "kpi", coverage_tables=("sales",),
                      **side),
        KPIDefinition("gross_margin", "Gross margin", "gross_profit / net_sales", FRACTION, "kpi",
                      coverage_tables=("sales",), **side),
        KPIDefinition("restocked_cost", "Restocked cost",
                      "Σ restockable returned units × unit_cost, by return_date", INR, "kpi",
                      coverage_tables=("returns",), **side),
        KPIDefinition("realised_gross_profit", "Realised gross profit", "net_realised_revenue − cogs + restocked_cost",
                      INR, "kpi", coverage_tables=("sales", "returns"), **side),
        KPIDefinition("realised_gross_margin", "Realised gross margin",
                      "realised_gross_profit / net_realised_revenue", FRACTION, "kpi",
                      coverage_tables=("sales", "returns"), **side),
        KPIDefinition("opex", "Operating expenses", "Σ expenses.amount, by expense_date", INR, "kpi", "profitability",
                      profitability.opex, dimensions=(), coverage_tables=("expenses",)),
        KPIDefinition("marketing_spend", "Marketing spend", "Σ marketing.spend, by spend_date", INR, "kpi",
                      "profitability", profitability.marketing_spend, dimensions=(), coverage_tables=("marketing",)),
        KPIDefinition("operating_profit", "Operating profit", "realised_gross_profit − opex − marketing_spend", INR,
                      "kpi", "profitability", profitability.operating_profit, dimensions=(),
                      coverage_tables=("sales", "returns", "expenses", "marketing"), month_only=UNDEFINED_RESULT),
    ]


def _known_customer(ds, value):
    if not isinstance(value, str) or value not in set(ds.table("customers")["customer_id"].dropna()):
        return f"unknown customer_id {value!r}"
    return None


def _inventory_definitions() -> list:
    ranking_cap = {"top_n": Param(default=TOP_N_CAP, integer_range=(1, TOP_N_CAP))}
    common = {"family": "inventory", "dimensions": INVENTORY_DIMENSIONS, "coverage_tables": ("inventory",)}
    return [
        KPIDefinition("stockout_days", "Stockout days", "count of product-days with closing_stock = 0", COUNT, "kpi",
                      function=inventory.stockout_kpi, **common),
        KPIDefinition("stockout_rate", "Stockout rate", "stockout_days / product-days in scope", FRACTION, "kpi",
                      function=inventory.stockout_kpi, **common),
        KPIDefinition("below_reorder", "Below reorder point",
                      "products whose closing_stock on `as_of` ≤ reorder_point", "list + count", "ranking",
                      function=inventory.below_reorder, as_of=True, params=dict(ranking_cap), **common),
        KPIDefinition("days_of_cover", "Days of cover",
                      "closing_stock(as_of) / mean daily units_sold over the 28 days ending on as_of", "days", "kpi",
                      function=inventory.days_of_cover, as_of=True, min_history_days=27, **common),
        KPIDefinition("shortage_list", "Shortage list",
                      "products with below_reorder **or** days_of_cover < *T* **or** a stockout in the last 7 days",
                      RANKING, "ranking", function=inventory.shortage_list, as_of=True, min_history_days=27,
                      params=dict(ranking_cap), **common),
        KPIDefinition("inventory_value", "Inventory value", "Σ closing_stock(as_of) × unit_cost", INR, "kpi",
                      function=inventory.inventory_value, as_of=True, **common),
    ]


def _customer_definitions() -> list:
    common = {"family": "customers", "dimensions": (), "coverage_tables": ("sales",)}
    status_text = ("`active_recent` (recency < 60), `inactive` (recency ≥ 60, i.e. no order in the 60 days up to "
                   "as_of, D-2), `no_purchase_in_window` (no order in the window up to as_of, R-6)")
    return [
        KPIDefinition("active_customers", "Active customers", "distinct customer_id with ≥ 1 order in the period",
                      COUNT, "kpi", function=customers.active_customers, **common),
        KPIDefinition("new_customers", "New customers", "customers with signup_date in the period", COUNT, "kpi",
                      "customers", customers.new_customers, dimensions=CUSTOMER_DIMENSIONS,
                      coverage_tables=("customers",)),
        KPIDefinition("repeat_rate", "Repeat rate",
                      "customers with ≥ 2 distinct orders in the period / active_customers", FRACTION, "kpi",
                      function=customers.repeat_rate, **common),
        KPIDefinition("recency_days", "Recency", "as_of − date of the last order on or before as_of", "days", "kpi",
                      function=customers.recency_days, as_of=True,
                      params={"customer_id": Param(required=True, validator=_known_customer)}, **common),
        KPIDefinition("customer_status", "Customer status", status_text, "label", "ranking",
                      function=customers.customer_status, as_of=True, min_history_days=59, **common),
        KPIDefinition("inactive_customers", "Inactive customers", "count and list of `inactive`", "count / list",
                      "ranking", function=customers.inactive_customers, as_of=True, min_history_days=59,
                      params={"top_n": Param(default=INACTIVE_LIST_CAP, integer_range=(1, INACTIVE_LIST_CAP))},
                      **common),
        KPIDefinition("revenue_per_customer", "Revenue per customer",
                      "net_realised_revenue of identified customers / active_customers", INR, "kpi",
                      function=customers.revenue_per_customer, family="customers", dimensions=(),
                      coverage_tables=("sales", "returns")),
    ]


REGISTRY: dict = {d.kpi_id: d for d in _definitions()}
SERIES_KPIS = CORE_KPIS + ("discount_rate", "aov", "units_per_order", "avg_selling_price", "refund_ratio")


def get_definition(kpi_id: str) -> KPIDefinition:
    try:
        return REGISTRY[kpi_id]
    except (KeyError, TypeError):
        raise UnknownKPIError(f"unknown KPI {kpi_id!r}; known: {', '.join(REGISTRY)}") from None


def _allowed_values(ds, key: str) -> tuple:
    if key in ds.vocabularies:
        return tuple(ds.vocabularies[key])
    return tuple(get_contract(ds.business_id).vocabularies[key].canonical)      # acquisition / marketing channel


def normalise_filters(definition: KPIDefinition, filters: dict | None, ds) -> dict:
    filters = dict(filters or {})
    problems = []
    for key in sorted(filters):
        value = filters[key]
        if key not in ALL_DIMENSIONS + EXTRA_DIMENSIONS:
            problems.append(f"unknown filter {key!r}")
        elif key not in definition.dimensions:
            allowed = ", ".join(definition.dimensions) or "none"
            problems.append(f"{definition.kpi_id} does not accept the filter {key!r} (allowed: {allowed})")
        elif not isinstance(value, str) or value not in _allowed_values(ds, key):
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
        if spec.required and key not in params:
            problems.append(f"{definition.kpi_id} needs the parameter {key!r}")
            continue
        if spec.validator is not None:
            problem = spec.validator(ds, value)
            if problem:
                problems.append(problem)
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
    if definition.as_of:
        _check_as_of(definition, period, ds)
    if definition.month_only and not is_calendar_month(period):
        if definition.month_only == REFUSE:
            raise InvalidRequestError(f"{definition.kpi_id} needs a period that is exactly one calendar month")
        return kpi_result(ds, definition, period, filters, None, UNDEFINED, "month_granularity_required", {})
    return definition.function(ds, definition, period, filters, **params)


def is_calendar_month(period: Period) -> bool:
    """True when the period is exactly one calendar month (first to last day of the same month)."""
    if period.start.day != 1 or (period.start.year, period.start.month) != (period.end.year, period.end.month):
        return False
    return (period.end + timedelta(days=1)).day == 1


def earliest_as_of(definition: KPIDefinition, ds):
    return ds.window[0] + timedelta(days=definition.min_history_days)


def _check_as_of(definition: KPIDefinition, period: Period, ds) -> None:
    if period.start != period.end:
        raise InvalidRequestError(f"{definition.kpi_id} is computed as of one date: give a single-day period")
    earliest = earliest_as_of(definition, ds)
    if period.start < earliest:
        raise InvalidRequestError(f"{definition.kpi_id} needs as_of on or after {earliest.isoformat()} "
                                  f"(window start + {definition.min_history_days} days)")


def compute_series(ds, kpi_id: str, period: Period, granularity: str, filters: dict | None = None):
    """A SeriesResult for a core or derived revenue KPI, or the refund ratio."""
    definition = get_definition(kpi_id)
    if kpi_id not in SERIES_KPIS:
        raise InvalidRequestError(f"no series for {kpi_id} in CP 3.1; available: {', '.join(SERIES_KPIS)}")
    filters = normalise_filters(definition, filters, ds)
    return revenue.series(ds, definition, period, filters, granularity)
