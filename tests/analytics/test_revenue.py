"""Revenue KPIs: hand-worked figures, refund attribution across periods for every filter, exact parity with
core.metrics.revenue_metrics (every month x category x channel), partitioned = unpartitioned core calls, the rules
that must hold, growth and share, and the full-size run on the real processed data (pytest -m slow)."""

import json

import pytest

from analytics import periods as P
from analytics.catalogue import compute, compute_series
from analytics.kpis import MONEY_KPIS, core_by_bucket, core_by_member, core_values
from core.metrics import revenue_metrics
from tests.analytics.conftest import B

CATEGORIES = ("Dresses", "Tops", "Denim", "Ethnic Wear", "Footwear", "Accessories", "Activewear")
CHANNELS = ("store", "online")
MONTHS = ("2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06")


def direct(ds, period, category=None, channel=None, subcategory=None, product_id=None, payment_method=None):
    """Reference: core.metrics on the whole processed tables. The filters core does not take are applied here
    independently of analytics (through a products lookup written in the test)."""
    sales, returns, products = ds.table("sales"), ds.table("returns"), ds.table("products")
    if subcategory is not None:
        sub = products["subcategory"].where(products["subcategory"].notna(), "unknown")
        sales = sales[sales["product_id"].isin(products.loc[sub == subcategory, "product_id"])]
    if product_id is not None:
        sales = sales[sales["product_id"] == product_id]
    if payment_method is not None:
        pm = sales["payment_method"].where(sales["payment_method"].notna(), "unknown")
        sales = sales[pm == payment_method]
    return revenue_metrics(sales, returns, products, B, (period.start, period.end), category=category, channel=channel)


# ---------- hand-worked tiny data (tests/analytics/conftest.py: tiny_tables) ----------

def test_march_figures(tiny):
    march = P.month("2026-03", tiny.window)
    expected = {"gross_sales": 8500.0, "discounts": 200.0, "net_sales": 8300.0, "refunds": 3000.0,
                "net_realised_revenue": 5300.0, "orders": 2, "units": 6, "avg_unit_price": 1416.67}
    for kpi_id, value in expected.items():
        assert compute(tiny, kpi_id, march).value == value, kpi_id
    assert compute(tiny, "discount_rate", march).value == pytest.approx(200 / 8500)
    assert compute(tiny, "aov", march).value == 4150.0
    assert compute(tiny, "units_per_order", march).value == 3.0
    assert compute(tiny, "avg_selling_price", march).value == pytest.approx(8300 / 6)


def test_net_realised_revenue_can_be_negative(tiny):
    may = compute(tiny, "net_realised_revenue", P.month("2026-05", tiny.window))
    assert (may.value, may.details["core_metrics"]["net_sales"], may.details["core_metrics"]["refunds"]) == \
        (-450.0, 450.0, 900.0)


def test_undefined_ratios_without_sales(tiny):
    april = P.month("2026-04", tiny.window)
    for kpi_id, reason in (("discount_rate", "gross_sales_zero"), ("aov", "no_orders"),
                           ("units_per_order", "no_orders"), ("avg_selling_price", "no_units"),
                           ("avg_unit_price", "no_units")):
        r = compute(tiny, kpi_id, april)
        assert (r.value, r.status, r.reason) == (None, "undefined", reason), kpi_id


# ---------- refunds of sales from outside the refund period, for every filter ----------

ATTRIBUTION_CASES = [
    # (period, filters, net_sales, refunds): R000001 refunds the February sale S0000003 (P0001 Dresses / Midi
    # Dress, online, card) in March; R000002 refunds the March sale S0000001 (P0001, store, upi) in May.
    ("2026-03", {}, 8300.0, 3000.0),
    ("2026-03", {"category": "Dresses"}, 7800.0, 3000.0),
    ("2026-03", {"category": "Tops"}, 500.0, 0.0),
    ("2026-03", {"subcategory": "Midi Dress"}, 1800.0, 1000.0),
    ("2026-03", {"subcategory": "Maxi Dress"}, 6000.0, 2000.0),
    ("2026-03", {"product_id": "P0001"}, 1800.0, 1000.0),
    ("2026-03", {"channel": "online"}, 6000.0, 3000.0),
    ("2026-03", {"channel": "store"}, 2300.0, 0.0),
    ("2026-03", {"payment_method": "card"}, 0.0, 1000.0),          # no March card sales, a refund of a Feb one
    ("2026-03", {"payment_method": "unknown"}, 6000.0, 2000.0),
    ("2026-03", {"category": "Dresses", "channel": "online"}, 6000.0, 3000.0),
    ("2026-05", {"channel": "store"}, 0.0, 900.0),                 # refund of a March sale, nothing sold in May
    ("2026-05", {"payment_method": "upi"}, 0.0, 900.0),
    ("2026-05", {"product_id": "P0001"}, 0.0, 900.0),
    ("2026-05", {"subcategory": "Midi Dress"}, 0.0, 900.0),
    ("2026-05", {"category": "Tops"}, 450.0, 0.0),
    ("2026-02", {"product_id": "P0001"}, 1000.0, 0.0),             # the February sale; its refund is in March
]


@pytest.mark.parametrize("month, filters, net_sales, refunds", ATTRIBUTION_CASES)
def test_refunds_follow_the_sale_and_keep_the_return_date(tiny, month, filters, net_sales, refunds):
    period = P.month(month, tiny.window)
    values = core_values(tiny, period, filters)
    assert (values["net_sales"], values["refunds"]) == (net_sales, refunds)
    assert values == direct(tiny, period, **filters)
    assert compute(tiny, "net_realised_revenue", period, filters).value == round(net_sales - refunds, 2)


@pytest.mark.parametrize("dimension", ["category", "subcategory", "product_id", "channel", "payment_method"])
def test_partitioned_equals_unpartitioned_on_tiny(tiny, dimension):
    members = tiny.vocabularies[dimension]
    for month in ("2026-02", "2026-03", "2026-05"):
        period = P.month(month, tiny.window)
        by_member = core_by_member(tiny, period, {}, dimension, members)
        for member in members:
            assert by_member[member] == direct(tiny, period, **{dimension: member}), (month, member)


def test_bucket_partitions_include_sales_from_earlier_buckets(tiny):
    window = P.make_range("2026-02-01", "2026-05-31", tiny.window)
    for filters in ({}, {"channel": "online"}, {"payment_method": "card"}, {"subcategory": "Midi Dress"},
                    {"product_id": "P0001"}, {"category": "Dresses"}):
        for granularity in (("day", "week", "month") if filters in ({}, {"payment_method": "card"})
                            else ("week", "month")):
            buckets = P.buckets(window, granularity, tiny.window)
            for bucket, values in zip(buckets, core_by_bucket(tiny, buckets, filters)):
                assert values == direct(tiny, bucket, **filters), (filters, bucket.label)


# ---------- parity with core.metrics on generated data ----------

def test_parity_for_every_month_category_and_channel(pipeline_ds):
    ds = pipeline_ds
    for month in MONTHS:
        period = P.month(month, ds.window)
        combos = [{}] + [{"category": c} for c in CATEGORIES] + [{"channel": ch} for ch in CHANNELS] + \
                 [{"category": c, "channel": ch} for c in CATEGORIES for ch in CHANNELS]
        for filters in combos:
            reference = direct(ds, period, **filters)
            result = compute(ds, "net_realised_revenue", period, filters)
            assert result.details["core_metrics"] == reference, (month, filters)      # all eight core values
            assert result.value == reference["net_realised_revenue"]
    period = P.month("2026-05", ds.window)
    for filters in ({}, {"category": "Denim", "channel": "online"}):
        reference = direct(ds, period, **filters)
        for kpi_id in ("gross_sales", "discounts", "net_sales", "refunds", "orders", "units", "avg_unit_price"):
            assert compute(ds, kpi_id, period, filters).value == reference[kpi_id], (filters, kpi_id)


def test_partitioned_equals_unpartitioned_for_every_filter(pipeline_ds):
    ds = pipeline_ds
    window = P.make_range(ds.window[0], ds.window[1], ds.window)
    months = P.buckets(window, "month", ds.window)
    filter_sets = [{}] + [{"category": c} for c in CATEGORIES] + [{"channel": c} for c in CHANNELS] + \
                  [{"payment_method": p} for p in ds.vocabularies["payment_method"]] + \
                  [{"subcategory": s} for s in ("Midi Dress", "Kurta", "Sneakers", "unknown")] + \
                  [{"category": "Dresses", "channel": "online", "payment_method": "upi"}]
    for filters in filter_sets:
        for bucket, values in zip(months, core_by_bucket(ds, months, filters)):
            assert values == direct(ds, bucket, **filters), (filters, bucket.label)
    for dimension in ("category", "subcategory", "channel", "payment_method"):
        for month in months[2:4]:
            by_member = core_by_member(ds, month, {}, dimension, ds.vocabularies[dimension])
            for member, values in by_member.items():
                assert values == direct(ds, month, **{dimension: member}), (dimension, member)


def test_partitioned_products_and_days_include_cross_period_refunds(pipeline_ds):
    ds = pipeline_ds
    r = ds.return_attributes
    crossing = r[r["order_date"].dt.month != r["return_date"].dt.month]
    assert len(crossing) > 0                                     # the property under test occurs in the data
    products = sorted(crossing["product_id"].value_counts().index[:12])
    month = P.month("2026-04", ds.window)
    by_product = core_by_member(ds, month, {}, "product_id", products)
    for pid in products:
        assert by_product[pid] == direct(ds, month, product_id=pid), pid
    days = sorted({d.date() for d in crossing["return_date"]})[:15]
    buckets = [P.day(d, ds.window) for d in days]
    for bucket, values in zip(buckets, core_by_bucket(ds, buckets, {})):
        assert values == direct(ds, bucket), bucket.label
    for bucket, values in zip(buckets, core_by_bucket(ds, buckets, {"channel": "online"})):
        assert values == direct(ds, bucket, channel="online"), bucket.label


# ---------- rules that must hold ----------

def test_category_sum_equals_total_and_months_sum_to_the_window(pipeline_ds):
    ds = pipeline_ds
    window = P.make_range(ds.window[0], ds.window[1], ds.window)
    totals = core_values(ds, window, {})
    monthly = core_by_bucket(ds, P.buckets(window, "month", ds.window), {})
    by_category = core_by_member(ds, window, {}, "category", CATEGORIES)
    for metric in MONEY_KPIS + ("units",):
        assert round(sum(m[metric] for m in monthly), 2) == pytest.approx(totals[metric], abs=0.01), metric
        assert round(sum(c[metric] for c in by_category.values()), 2) == pytest.approx(totals[metric], abs=0.01)
    assert totals["net_realised_revenue"] == round(totals["net_sales"] - totals["refunds"], 2)
    assert totals["net_sales"] == pytest.approx(totals["gross_sales"] - totals["discounts"], abs=0.01)
    assert sum(c["orders"] for c in by_category.values()) >= totals["orders"]      # multi-category orders


def test_shares_sum_to_one(pipeline_ds, tiny):
    for ds in (pipeline_ds, tiny):
        march = P.month("2026-03", ds.window)
        for dimension in ("category", "channel", "subcategory"):
            for metric in ("net_realised_revenue", "net_sales", "units"):
                r = compute(ds, "revenue_share", march, dimension=dimension, metric=metric)
                assert r.details["share_sum"] == pytest.approx(1.0), (dimension, metric)
    r = compute(tiny, "revenue_share", P.month("2026-03", tiny.window), dimension="category")
    assert [(row["member"], round(row["share"], 4)) for row in r.rows[:2]] == [("Dresses", 0.9057), ("Tops", 0.0943)]
    assert r.members_total == 7


def test_share_is_undefined_when_the_total_is_zero(tiny):
    r = compute(tiny, "revenue_share", P.month("2026-04", tiny.window), dimension="channel")
    assert (r.status, r.reason) == ("undefined", "total_zero") and all(row["share"] is None for row in r.rows)


def test_growth(tiny):
    W = tiny.window
    march = compute(tiny, "revenue_growth", P.month("2026-03", W))
    assert march.status == "ok" and march.value == pytest.approx((5300 - 1000) / 1000)
    assert march.details["base_period"]["label"] == "2026-02"
    assert compute(tiny, "revenue_growth", P.month("2026-03", W), metric="net_sales").value == pytest.approx(7.3)
    may = compute(tiny, "revenue_growth", P.month("2026-05", W))                  # April net realised = 0
    assert (may.value, may.status, may.reason) == (None, "undefined", "base_zero")
    june = compute(tiny, "revenue_growth", P.month("2026-06", W))                 # May net realised = -450
    assert (june.value, june.status, june.reason) == (None, "undefined", "base_negative")
    january = compute(tiny, "revenue_growth", P.month("2026-01", W))
    assert (january.status, january.reason) == ("incomplete_period", "base_period_outside_window")
    week2 = compute(tiny, "revenue_growth", P.iso_week("2026-W02", W))            # W01 is partial
    assert (week2.status, week2.reason) == ("incomplete_period", "incomplete_period")
    with pytest.raises(P.PeriodError):
        compute(tiny, "revenue_growth", P.make_range("2026-03-01", "2026-03-31", W))


def test_channel_filter_for_growth_and_average_selling_price(tiny):
    W = tiny.window
    online = compute(tiny, "revenue_growth", P.month("2026-03", W), {"channel": "online"})
    assert online.value == pytest.approx((3000 - 1000) / 1000)                  # March 6000 - 3000; Feb 1000
    store = compute(tiny, "avg_selling_price", P.month("2026-03", W), {"channel": "store"})
    assert store.value == pytest.approx(2300 / 3)


def test_orders_carry_the_multi_category_label(tiny):
    r = compute(tiny, "orders", P.month("2026-03", tiny.window), {"category": "Dresses"})
    assert any("counts in each" in label for label in r.labels)


def test_series_matches_single_period_calls(pipeline_ds):
    ds = pipeline_ds
    window = P.make_range(ds.window[0], ds.window[1], ds.window)
    s = compute_series(ds, "net_realised_revenue", window, "week", {"channel": "online"})
    assert len(s.points) == 27 and not s.points[0]["period"]["complete"] and not s.points[-1]["period"]["complete"]
    for point in s.points[:4] + s.points[-2:]:
        bucket = P.make_range(point["period"]["start"], point["period"]["end"], ds.window)
        assert point["value"] == direct(ds, bucket, channel="online")["net_realised_revenue"]


# ---------- full size: the real processed data (pytest -m slow) ----------

# Candidate reference values are printed by the first run for your review (P-18). They become expectations only
# after you approve them; until then this stays None and only the invariants and core parity are asserted.
APPROVED_REFERENCE_VALUES = None


def _real_dataset():
    from analytics.data import AnalyticsInputError, load_dataset
    from core.paths import DATA_DIR
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        pytest.skip("pyarrow is needed to read the real processed Parquet data")
    if not (DATA_DIR / "quality_reports" / B / "validation" / "validation_summary.json").is_file():
        pytest.skip("no validated data in data/ (run detection, cleaning and validation first)")
    try:
        return load_dataset(B, DATA_DIR)
    except AnalyticsInputError as error:
        pytest.fail(f"the real data is present but not trusted: {error}")


def candidate_reference_values(ds) -> dict:
    window = P.make_range(ds.window[0], ds.window[1], ds.window)
    months = P.buckets(window, "month", ds.window)
    monthly = dict(zip([m.label for m in months], core_by_bucket(ds, months, {})))
    under = compute(ds, "underperforming_categories", window)
    return {
        "net_realised_revenue_by_month": {m: v["net_realised_revenue"] for m, v in monthly.items()},
        "net_sales_by_month": {m: v["net_sales"] for m, v in monthly.items()},
        "refunds_by_month": {m: v["refunds"] for m, v in monthly.items()},
        "window": {k: v for k, v in core_values(ds, window, {}).items()},
        "refund_ratio_window": compute(ds, "refund_ratio", window).value,
        "cohort_return_rate_by_month": {m.label: compute(ds, "cohort_return_rate", m).value for m in months},
        "defective_rate_by_month": {m.label: compute(ds, "defective_rate", m).value for m in months},
        "top_5_products_window": [(r["member"], r["value"]) for r in
                                  compute(ds, "top_products", window, top_n=5).rows],
        "underperforming_categories": [
            {"category": r["member"], "status": r["status"], "failed_tests": r["failed_tests"],
             "g_c": r["growth_test"]["g_c"], "g_b": r["growth_test"]["g_b"],
             "r_c": r["return_rate_test"]["r_c"], "r_b": r["return_rate_test"]["r_b"],
             "orders_june": r["growth_test"]["orders_m"], "orders_may": r["growth_test"]["orders_m_minus_1"]}
            for r in under.rows],
    }


@pytest.mark.slow
def test_full_size_kpis():
    """Real validated data (data/): core parity for every month x category x channel, the invariants, a memory
    bound, and the candidate reference values printed for review (not asserted until approved)."""
    import tracemalloc

    tracemalloc.start()
    try:
        ds = _real_dataset()
        test_parity_for_every_month_category_and_channel(ds)
        test_category_sum_equals_total_and_months_sum_to_the_window(ds)
        candidates = candidate_reference_values(ds)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print("\nCANDIDATE REFERENCE VALUES (for review; not yet expectations):")
    print(json.dumps(candidates, indent=2, ensure_ascii=False, default=str))
    print(f"peak traced memory: {peak / 2**20:.0f} MiB")
    assert peak < 400 * 2**20, peak                      # measured about 112 MiB on the workspace copy
    if APPROVED_REFERENCE_VALUES is not None:
        assert candidates == APPROVED_REFERENCE_VALUES
