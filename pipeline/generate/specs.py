"""Building blocks used to describe a business to the generator.

A business config (for example ``config/fashion_retail.py``) is just a
``GeneratorConfig`` filled in with these specs. The engine reads only these
fields, so adding a new business means writing a new config, not new code.
"""

from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class CategorySpec:
    name: str
    subcategories: tuple[str, ...]
    n_products: int
    price_range: tuple[int, int]        # list price in the business currency
    cost_ratio: tuple[float, float]     # unit cost as a share of list price
    demand_share: float                 # share of all sales lines (normalised later)
    return_rate: float                  # probability that a sold line is returned


@dataclass(frozen=True)
class MarketingChannelSpec:
    name: str
    daily_spend: float                  # at scale 1.0
    cpm: float                          # cost per 1,000 impressions
    ctr: float                          # click-through rate
    campaign_themes: tuple[str, ...]


@dataclass(frozen=True)
class FixedExpenseSpec:
    category: str
    vendor: str
    monthly_amount: float               # at scale 1.0
    day_of_month: int                   # -1 means the last day of the month
    variation: float = 0.0              # +/- relative random variation
    description: str = ""
    month_multipliers: dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class IssueSpec:
    """One kind of data quality problem to inject into the raw files.

    ``rate`` is the share of rows affected in ``table`` (at least one row).
    ``params`` holds type-specific options, documented in inject_issues.py.
    """

    issue_id: str
    type: str
    table: str
    column: str | None
    rate: float
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class GeneratorConfig:
    business_id: str
    default_seed: int

    # Catalogue and customers
    categories: tuple[CategorySpec, ...]
    product_adjectives: tuple[str, ...]
    product_colours: tuple[str, ...]
    sku_prefix: str
    n_existing_customers: int           # signed up before the data period
    n_new_customers: int                # sign up during the data period
    existing_customer_signup_start: date
    cities: dict[str, float]
    age_bands: dict[str, float]
    loyalty_tiers: dict[str, float]
    acquisition_channels: dict[str, float]

    # Demand
    base_store_lines_per_day: float
    base_online_lines_per_day: float    # before marketing-driven demand
    online_lines_per_click: float
    weekday_multipliers: tuple[float, ...]   # Monday ... Sunday
    month_multipliers: dict[int, float]
    daily_noise_sd: float
    quantity_probabilities: dict[int, float]
    order_size_p: float                 # geometric parameter for lines per order
    max_lines_per_order: int
    discount_probability: dict[int, float]   # by month
    discount_rates: tuple[float, ...]
    payment_methods: dict[str, dict[str, float]]  # by channel

    # Returns
    return_lag_days: tuple[int, int]
    return_reasons: dict[str, float]
    non_restockable_reasons: tuple[str, ...]
    online_only_return_reasons: tuple[str, ...]   # never used for store purchases
    partial_return_probability: float

    # Inventory policy, in days of expected demand
    initial_stock_days: tuple[float, float]
    reorder_point_days: float
    reorder_quantity_days: float
    lead_time_days: tuple[int, int]

    # Costs
    marketing_channels: tuple[MarketingChannelSpec, ...]
    fixed_expenses: tuple[FixedExpenseSpec, ...]
    logistics_cost_per_online_unit: float
    packaging_cost_per_order: float
    misc_expenses_per_month: tuple[int, int]
    misc_expense_amount: tuple[float, float]  # at scale 1.0
    misc_expense_vendors: dict[str, str]      # vendor -> description

    # Planted business problems and data quality issues
    anomalies: tuple = ()
    issues: tuple[IssueSpec, ...] = ()

    # Periods used to measure anomaly effects
    baseline_period: tuple[date, date] = (date(2026, 3, 1), date(2026, 4, 30))
    comparison_period: tuple[date, date] = (date(2026, 5, 1), date(2026, 6, 30))
