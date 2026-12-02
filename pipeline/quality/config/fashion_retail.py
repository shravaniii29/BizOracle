"""Fashion Retail data quality contract.

Every value here is a reviewed business decision, not something learned from
the data. Matching rules (see contracts.normalise_label): values are compared
after trimming spaces and ignoring letter case; anything else must be listed
as an explicit alias. There is no fuzzy matching.

Approved decisions recorded here:
- City aliases: Bombay -> Mumbai, Bangalore -> Bengaluru. New Delhi stays a
  separate city from Delhi.
- Missing vendors are not filled: VENDOR_BY_DESCRIPTION is intentionally empty.
- Cleaning (Stage 2.3, decision D6) never fills a missing subcategory, payment
  method or vendor: they are kept empty and flagged.
- Required/optional: everything is required except customers.city and
  customers.age_band. sales.customer_id is required (no guest checkout).
- All four relationships are mandatory, so a broken link is an orphan record.
- ID formats verified against the Stage 1 generator and every raw value
  (0 mismatches); full-string match, no trimming.
- The date window comes from core.businesses; signup dates may predate it.

Approved cleaning decisions (Stage 2.3, contract 1.2.0), recorded in CLEANING:
- D1 quantity from (net + discount) / unit_price; D2 unit_price / 100 when the
  list-price ratio and the arithmetic both hold; D3 negative refund made positive
  when it equals the expected refund; D4 ambiguous order_date resolved from the
  other kept lines of the same order (otherwise quarantined).
- D5/D6 missing customer_id, payment_method, subcategory and vendor kept empty
  and flagged (never inferred).
- D7 cascade quarantine, D8 dq_status/dq_flags, D9 conflicting duplicate keys
  quarantined, D10 unknown category values emptied and flagged: fixed behaviour
  of pipeline/quality/clean.py (see docs/data-cleaning-rules.md).
"""

from pipeline.quality.contracts import (
    BusinessContract,
    CleaningSettings,
    ColumnSpec,
    DateWindow,
    Dimension,
    ForeignKey,
    GroupDates,
    IssueCategory,
    Kind,
    Level,
    Method,
    PriceScale,
    QuantityFromArithmetic,
    RefundSign,
    RuleSpec,
    Severity,
    TableContract,
    Vocabulary,
)

MAX_UNITS_PER_SALES_LINE = 10

THRESHOLDS = {
    "max_units_per_sales_line": MAX_UNITS_PER_SALES_LINE,   # above this a line quantity is implausible
    # unit_price / product list_price outside this range is implausible. Verified: the generator's
    # legitimate ratios are 1.00-1.25 (list price, or a 15% rise rounded to ..99) and discounts never
    # change unit_price; the raw data's valid sales show 1.00-1.18 and 0 values outside the range.
    "unit_price_to_list_price_range": (0.5, 2.0),
    "expense_outlier_ratio": 5.0,                          # > 5x or < 1/5 of the category's median
    "expense_outlier_excluded_categories": ("other",),     # naturally varied; never flagged as outlier
    "expense_outlier_min_observations": 5,                 # fewer valid values: category not checked
    "date_order_min_agreement": 0.95,                      # day/month evidence: reported only
    "money_tolerance": 0.01,                               # rupees, for arithmetic comparisons
}

SUBCATEGORIES_BY_CATEGORY = {
    "Dresses": ("Midi Dress", "Maxi Dress", "Shirt Dress", "Wrap Dress", "Mini Dress"),
    "Tops": ("T-Shirt", "Blouse", "Crop Top", "Tunic", "Shirt"),
    "Denim": ("Skinny Jeans", "Straight Jeans", "Wide-Leg Jeans", "Denim Jacket", "Denim Skirt"),
    "Ethnic Wear": ("Kurta", "Kurta Set", "Saree", "Lehenga", "Dupatta"),
    "Footwear": ("Sneakers", "Sandals", "Heels", "Flats", "Boots"),
    "Accessories": ("Handbag", "Belt", "Scarf", "Earrings", "Sunglasses"),
    "Activewear": ("Leggings", "Sports Bra", "Track Pants", "Hoodie", "Shorts"),
}

# description -> vendor. Empty on purpose: no deterministic mapping has been approved.
VENDOR_BY_DESCRIPTION: dict[str, str] = {}

# Identifier formats (full-string regular expressions; at least the observed number of digits).
PRODUCT_ID = r"P\d{4,}"
SKU = r"FR-[A-Z]{3}-\d{4,}"
CUSTOMER_ID = r"C\d{6,}"
SALE_ID = r"S\d{7,}"
ORDER_ID = r"O\d{7,}"
RETURN_ID = r"R\d{6,}"
EXPENSE_ID = r"E\d{5,}"
SPEND_ID = r"M\d{5,}"

VOCABULARIES = {
    v.name: v for v in (
        Vocabulary("product_category",
                   ("Dresses", "Tops", "Denim", "Ethnic Wear", "Footwear", "Accessories", "Activewear"),
                   {"Dress": "Dresses", "Top": "Tops", "Denims": "Denim", "Foot Wear": "Footwear",
                    "Ethnicwear": "Ethnic Wear", "Active Wear": "Activewear", "Accessory": "Accessories"}),
        Vocabulary("product_subcategory",
                   tuple(s for subs in SUBCATEGORIES_BY_CATEGORY.values() for s in subs)),
        Vocabulary("city",
                   ("Mumbai", "Pune", "Delhi", "New Delhi", "Bengaluru", "Hyderabad", "Ahmedabad",
                    "Chennai", "Kolkata", "Jaipur"),
                   {"Bombay": "Mumbai", "Bangalore": "Bengaluru"}),
        Vocabulary("age_band", ("18-24", "25-34", "35-44", "45-54", "55+")),
        Vocabulary("loyalty_tier", ("Bronze", "Silver", "Gold")),
        Vocabulary("acquisition_channel",
                   ("store_walk_in", "instagram", "google_search", "referral", "influencer", "email")),
        Vocabulary("sales_channel", ("store", "online")),
        Vocabulary("payment_method", ("upi", "card", "cash", "cod", "wallet")),
        Vocabulary("return_reason",
                   ("size_issue", "changed_mind", "not_as_described", "defective", "late_delivery")),
        Vocabulary("expense_category",
                   ("rent", "salaries", "utilities", "software", "logistics", "packaging", "other")),
        Vocabulary("marketing_channel", ("paid_social", "search_ads", "email", "influencer"),
                   {"Paid Social": "paid_social", "Google Ads": "search_ads"}),
    )
}

C, R = Dimension.CONSISTENCY, Dimension.VALIDITY
IV, OUT = IssueCategory.INCONSISTENT_VALUES, IssueCategory.OUTLIER
HIGH, MEDIUM = Severity.HIGH, Severity.MEDIUM
REC, XDS = Level.RECORD, Level.CROSS_DATASET
WITHIN, NOT_AFTER_END = DateWindow.WITHIN, DateWindow.NOT_AFTER_END

TABLES = {
    t.name: t for t in (
        TableContract(
            "products",
            columns=(
                ColumnSpec("product_id", Kind.ID, id_pattern=PRODUCT_ID),
                ColumnSpec("sku", Kind.ID, id_pattern=SKU),
                ColumnSpec("name", Kind.TEXT),
                ColumnSpec("category", Kind.CATEGORY, vocabulary="product_category"),
                ColumnSpec("subcategory", Kind.CATEGORY, vocabulary="product_subcategory"),
                ColumnSpec("unit_cost", Kind.MONEY, min_value=0.01),
                ColumnSpec("list_price", Kind.MONEY, min_value=0.01),
            ),
            key=("product_id",),
            rules=(
                RuleSpec("PRD_COST_BELOW_PRICE", C, "unit_cost is below list_price", ("unit_cost", "list_price"),
                         issue_category=IV, severity=HIGH, level=REC),
                RuleSpec("PRD_SUBCATEGORY_IN_CATEGORY", C, "subcategory belongs to the product's category",
                         ("category", "subcategory"), issue_category=IV, severity=MEDIUM, level=REC),
            ),
            description="Product catalogue (snapshot)",
        ),
        TableContract(
            "customers",
            columns=(
                ColumnSpec("customer_id", Kind.ID, id_pattern=CUSTOMER_ID),
                ColumnSpec("signup_date", Kind.DATE, date_window=NOT_AFTER_END),
                ColumnSpec("city", Kind.CATEGORY, required=False, vocabulary="city"),
                ColumnSpec("age_band", Kind.CATEGORY, required=False, vocabulary="age_band"),
                ColumnSpec("loyalty_tier", Kind.CATEGORY, vocabulary="loyalty_tier"),
                ColumnSpec("acquisition_channel", Kind.CATEGORY, vocabulary="acquisition_channel"),
            ),
            key=("customer_id",),
            description="Customer master data (signups may predate the data period)",
        ),
        TableContract(
            "sales",
            columns=(
                ColumnSpec("sale_id", Kind.ID, id_pattern=SALE_ID),
                ColumnSpec("order_id", Kind.ID, id_pattern=ORDER_ID),
                ColumnSpec("order_date", Kind.DATE, date_window=WITHIN),
                ColumnSpec("customer_id", Kind.ID, id_pattern=CUSTOMER_ID),
                ColumnSpec("product_id", Kind.ID, id_pattern=PRODUCT_ID),
                ColumnSpec("quantity", Kind.INTEGER, min_value=1, max_value=MAX_UNITS_PER_SALES_LINE),
                ColumnSpec("unit_price", Kind.MONEY, min_value=0.01),
                ColumnSpec("discount_amount", Kind.MONEY, min_value=0),
                ColumnSpec("net_amount", Kind.MONEY, min_value=0.01),
                ColumnSpec("channel", Kind.CATEGORY, vocabulary="sales_channel"),
                ColumnSpec("payment_method", Kind.CATEGORY, vocabulary="payment_method"),
            ),
            key=("sale_id",),
            foreign_keys=(
                ForeignKey(("customer_id",), "customers", ("customer_id",), mandatory=True),
                ForeignKey(("product_id",), "products", ("product_id",), mandatory=True),
            ),
            rules=(
                RuleSpec("SAL_LINE_ARITHMETIC", C, "quantity x unit_price - discount_amount = net_amount",
                         ("quantity", "unit_price", "discount_amount", "net_amount"),
                         issue_category=IV, severity=HIGH, level=REC),
                RuleSpec("SAL_PRICE_VS_LIST", R, "unit_price within the approved ratio of the product list_price",
                         ("unit_price", "product_id"), issue_category=OUT, severity=HIGH, level=XDS,
                         issue_subtype="business_rule", method=Method.CROSS_DATASET),
                RuleSpec("SAL_ORDER_SAME_DATE", C, "all lines of one order share the same order_date",
                         ("order_id", "order_date"), issue_category=IV, severity=MEDIUM, level=REC),
            ),
            date_column="order_date",
            description="One row per order line",
        ),
        TableContract(
            "returns",
            columns=(
                ColumnSpec("return_id", Kind.ID, id_pattern=RETURN_ID),
                ColumnSpec("sale_id", Kind.ID, id_pattern=SALE_ID),
                ColumnSpec("return_date", Kind.DATE, date_window=WITHIN),
                ColumnSpec("quantity", Kind.INTEGER, min_value=1, max_value=MAX_UNITS_PER_SALES_LINE),
                ColumnSpec("refund_amount", Kind.MONEY, min_value=0.01),
                ColumnSpec("reason", Kind.CATEGORY, vocabulary="return_reason"),
            ),
            key=("return_id",),
            foreign_keys=(ForeignKey(("sale_id",), "sales", ("sale_id",), mandatory=True),),
            rules=(
                RuleSpec("RET_AFTER_SALE", C, "return_date is not before the sale's order_date (same day allowed)",
                         ("sale_id", "return_date"), issue_category=IV, severity=HIGH, level=XDS,
                         method=Method.CROSS_DATASET),
                RuleSpec("RET_TOTAL_QTY_NOT_ABOVE_SALE", C,
                         "all returns of a sale together do not exceed the sold quantity",
                         ("sale_id", "quantity"), issue_category=IV, severity=HIGH, level=XDS,
                         method=Method.CROSS_DATASET),
                RuleSpec("RET_REFUND_MATCHES_SALE", C,
                         "refund = sale net_amount x returned quantity / sold quantity",
                         ("sale_id", "quantity", "refund_amount"), issue_category=IV, severity=HIGH,
                         level=XDS, method=Method.CROSS_DATASET),
            ),
            date_column="return_date",
        ),
        TableContract(
            "inventory",
            columns=(
                ColumnSpec("snapshot_date", Kind.DATE, date_window=WITHIN),
                ColumnSpec("product_id", Kind.ID, id_pattern=PRODUCT_ID),
                ColumnSpec("opening_stock", Kind.INTEGER, min_value=0),
                ColumnSpec("units_received", Kind.INTEGER, min_value=0),
                ColumnSpec("units_returned", Kind.INTEGER, min_value=0),
                ColumnSpec("units_sold", Kind.INTEGER, min_value=0),
                ColumnSpec("closing_stock", Kind.INTEGER, min_value=0),
                ColumnSpec("reorder_point", Kind.INTEGER, min_value=0),
                ColumnSpec("is_stockout", Kind.BOOLEAN),
            ),
            key=("snapshot_date", "product_id"),
            foreign_keys=(ForeignKey(("product_id",), "products", ("product_id",), mandatory=True),),
            rules=(
                RuleSpec("INV_BALANCE", C, "opening + received + returned - sold = closing",
                         ("opening_stock", "units_received", "units_returned", "units_sold", "closing_stock"),
                         issue_category=IV, severity=HIGH, level=REC),
                RuleSpec("INV_STOCKOUT_FLAG", C, "is_stockout is true exactly when closing_stock is 0",
                         ("closing_stock", "is_stockout"), issue_category=IV, severity=MEDIUM, level=REC),
                RuleSpec("INV_CARRY_FORWARD", C,
                         "opening_stock equals the same product's closing_stock on the previous calendar day",
                         ("snapshot_date", "product_id", "opening_stock", "closing_stock"),
                         issue_category=IV, severity=HIGH, level=REC),
            ),
            date_column="snapshot_date",
            description="Daily stock per product",
        ),
        TableContract(
            "expenses",
            columns=(
                ColumnSpec("expense_id", Kind.ID, id_pattern=EXPENSE_ID),
                ColumnSpec("expense_date", Kind.DATE, date_window=WITHIN),
                ColumnSpec("category", Kind.CATEGORY, vocabulary="expense_category"),
                ColumnSpec("vendor", Kind.TEXT),
                ColumnSpec("amount", Kind.MONEY, min_value=0.01),
                ColumnSpec("description", Kind.TEXT),
            ),
            key=("expense_id",),
            rules=(
                RuleSpec("EXP_AMOUNT_TYPICAL", R,
                         "amount within the approved ratio of its category's median (flag only, kept in totals)",
                         ("category", "amount"), issue_category=OUT, severity=MEDIUM, level=REC,
                         issue_subtype="statistical", method=Method.STATISTICAL),
            ),
            date_column="expense_date",
        ),
        TableContract(
            "marketing",
            columns=(
                ColumnSpec("spend_id", Kind.ID, id_pattern=SPEND_ID),
                ColumnSpec("spend_date", Kind.DATE, date_window=WITHIN),
                ColumnSpec("channel", Kind.CATEGORY, vocabulary="marketing_channel"),
                ColumnSpec("campaign", Kind.TEXT),
                ColumnSpec("spend", Kind.MONEY, min_value=0.01),
                ColumnSpec("impressions", Kind.INTEGER, min_value=0),
                ColumnSpec("clicks", Kind.INTEGER, min_value=0),
            ),
            key=("spend_id",),
            rules=(
                RuleSpec("MKT_CLICKS_LE_IMPRESSIONS", C, "clicks do not exceed impressions",
                         ("impressions", "clicks"), issue_category=IV, severity=HIGH, level=REC),
                RuleSpec("MKT_CHANNEL_MATCHES_CAMPAIGN", C,
                         "campaign name starts with the (standardised) channel", ("channel", "campaign"),
                         issue_category=IV, severity=MEDIUM, level=REC),
            ),
            date_column="spend_date",
        ),
    )
}

# Approved cleaning switches (D1-D6). Cleaning never uses VENDOR_BY_DESCRIPTION.
CLEANING = CleaningSettings(
    quantity_from_arithmetic=QuantityFromArithmetic(                      # D1
        "sales", quantity="quantity", unit_price="unit_price", discount="discount_amount", net="net_amount"),
    price_scale=PriceScale(                                               # D2
        "sales", unit_price="unit_price", quantity="quantity", discount="discount_amount", net="net_amount",
        link_column="product_id", list_table="products", list_price="list_price", factor=100.0),
    refund_sign=RefundSign(                                               # D3
        "returns", refund="refund_amount", quantity="quantity", link_column="sale_id",
        sale_table="sales", sale_quantity="quantity", sale_net="net_amount"),
    group_dates=GroupDates("sales", date_column="order_date", group_column="order_id"),   # D4
    keep_when_missing=(("sales", "customer_id"), ("sales", "payment_method"),            # D5, D6
                       ("products", "subcategory"), ("expenses", "vendor")),
)

CONTRACT = BusinessContract(
    business_id="fashion_retail",
    contract_version="1.2.0",
    tables=TABLES,
    vocabularies=VOCABULARIES,
    thresholds=THRESHOLDS,
    description="Fashion Retail: one store plus an online shop, INR",
    extra={
        "subcategories_by_category": SUBCATEGORIES_BY_CATEGORY,
        "vendor_by_description": VENDOR_BY_DESCRIPTION,
    },
    cleaning=CLEANING,
)
