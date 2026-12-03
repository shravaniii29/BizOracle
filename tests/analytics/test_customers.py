"""Customer KPIs (catalogue §9): identified customers only, hand-worked counts and rates, the status boundaries at
59 and 60 days (D-2), the population rule, the as-of limit, recency per customer, the inactive list, revenue per
customer from core.metrics, properties on generated data, and the full-size run on the real data (candidate values
printed for review, not asserted)."""

import json

import pytest

from analytics import periods as P
from analytics.catalogue import REGISTRY, InvalidRequestError, compute
from analytics.report import build_report
from core.metrics import revenue_metrics
from pipeline.quality import clean_log as L
from tests.analytics.conftest import B, product, ret, sale, write_dataset
from tests.analytics.test_inventory import _catalogue_section, removed_kpis

CUSTOMER_KPIS = ("active_customers", "new_customers", "repeat_rate", "recency_days", "customer_status",
                 "inactive_customers", "revenue_per_customer")


def _customer(cid, signup, channel="instagram"):
    return {"customer_id": cid, "signup_date": signup, "city": "Pune", "age_band": "25-34", "loyalty_tier": "Silver",
            "acquisition_channel": channel}


def customer_tables():
    """Signups: C000002 (2026-02-10, email) and C000003 (2026-03-05, referral) are new in the window; the rest signed
    up in 2025. Orders (one unit of 1,000 each unless stated):
    C000001: O0000001 2026-01-10 (two lines, 1,000 + 500), O0000002 2026-03-20
    C000002: O0000003 2026-03-02, O0000006 2026-03-25
    C000005: O0000005 2026-03-01        (recency 60 on 2026-04-30: inactive)
    C000007: O0000007 2026-03-02        (recency 59 on 2026-04-30: active_recent)
    C000008, C000009: 2026-01-05        (recency 115 on 2026-04-30: inactive, tied)
    C000003, C000006: no orders         (no_purchase_in_window)
    An anonymous line (no customer_id) on 2026-03-10 for 2,000.
    Refunds in March: 1,000 for C000001's January line (S0000001) and 500 for the anonymous line."""
    sales = [
        sale("S0000001", "O0000001", "2026-01-10", "P0001", 1, 1000.0, customer="C000001"),
        sale("S0000002", "O0000001", "2026-01-10", "P0001", 1, 500.0, customer="C000001"),
        sale("S0000003", "O0000002", "2026-03-20", "P0001", 1, 1000.0, customer="C000001"),
        sale("S0000004", "O0000003", "2026-03-02", "P0001", 1, 1000.0, customer="C000002"),
        sale("S0000005", "O0000006", "2026-03-25", "P0001", 1, 1000.0, customer="C000002"),
        sale("S0000006", "O0000005", "2026-03-01", "P0001", 1, 1000.0, customer="C000005"),
        sale("S0000007", "O0000007", "2026-03-02", "P0001", 1, 1000.0, customer="C000007"),
        sale("S0000008", "O0000008", "2026-01-05", "P0001", 1, 1000.0, customer="C000008"),
        sale("S0000009", "O0000009", "2026-01-05", "P0001", 1, 1000.0, customer="C000009"),
        sale("S0000010", "O0000010", "2026-03-10", "P0001", 1, 2000.0, customer=None),
    ]
    return {
        "products": [product("P0001", "Dresses", "Midi Dress")],
        "customers": [_customer("C000001", "2025-06-01"), _customer("C000002", "2026-02-10", "email"),
                      _customer("C000003", "2026-03-05", "referral"), _customer("C000005", "2025-01-01"),
                      _customer("C000006", "2025-01-01"), _customer("C000007", "2025-01-01"),
                      _customer("C000008", "2025-01-01", "email"), _customer("C000009", "2025-01-01")],
        "sales": sales,
        "returns": [ret("R000001", "S0000001", "2026-03-15", 1, 1000.0), ret("R000002", "S0000010", "2026-03-12", 1, 500.0)],
    }


@pytest.fixture
def cust(tmp_path):
    from analytics.data import load_dataset
    return load_dataset(B, write_dataset(tmp_path / "data", customer_tables()), L.PickleTableFormat())


def month(ds, label):
    return P.month(label, ds.window)


def day(ds, text):
    return P.day(text, ds.window)


def test_active_customers_exclude_unidentified_lines(cust):
    march = compute(cust, "active_customers", month(cust, "2026-03"))
    assert march.value == 4 and march.counts == {"sales_lines": 5, "orders": 5}        # C1, C2, C5, C7
    assert compute(cust, "active_customers", month(cust, "2026-01")).value == 3         # C1 (two lines), C8, C9
    assert march.coverage["approved_empty_values"]["sales.customer_id"]["records_in_scope"] == 1
    assert any("Identified customers only" in label for label in march.labels)


def test_new_customers_and_the_acquisition_channel_filter(cust):
    W = cust.window
    assert compute(cust, "new_customers", month(cust, "2026-02")).value == 1
    assert compute(cust, "new_customers", P.make_range(W[0], W[1], W)).value == 2       # 2025 signups are not new
    assert compute(cust, "new_customers", P.make_range(W[0], W[1], W), {"acquisition_channel": "email"}).value == 1
    for filters, fragment in (({"acquisition_channel": "Email"}, "invalid value"),
                              ({"category": "Dresses"}, "does not accept")):
        with pytest.raises(InvalidRequestError, match=fragment):
            compute(cust, "new_customers", month(cust, "2026-02"), filters)


def test_repeat_rate(cust):
    W = cust.window
    march = compute(cust, "repeat_rate", month(cust, "2026-03"))
    assert march.value == 0.25 and march.counts == {"active_customers": 4, "repeat_customers": 1}   # only C2
    assert compute(cust, "repeat_rate", P.make_range(W[0], W[1], W)).value == pytest.approx(2 / 6)  # C1, C2
    april = compute(cust, "repeat_rate", month(cust, "2026-04"))
    assert (april.value, april.status, april.reason) == (None, "undefined", "no_active_customers")


def test_customer_kpis_other_than_new_customers_take_no_filters(cust):
    for kpi_id in ("active_customers", "repeat_rate", "revenue_per_customer"):
        with pytest.raises(InvalidRequestError, match="does not accept"):
            compute(cust, kpi_id, month(cust, "2026-03"), {"channel": "online"})
    for kpi_id in ("customer_status", "inactive_customers"):
        with pytest.raises(InvalidRequestError, match="does not accept"):
            compute(cust, kpi_id, day(cust, "2026-04-30"), {"acquisition_channel": "email"})


def test_status_boundaries_and_population(cust):
    r = compute(cust, "customer_status", day(cust, "2026-04-30"))
    assert [(row["member"], row["value"]) for row in r.rows] == [
        ("active_recent", 3), ("inactive", 3), ("no_purchase_in_window", 2)]           # C7 at 59 days is active
    assert r.counts["population"] == 8 == sum(row["value"] for row in r.rows)
    assert r.details["lookback_window"] == {"start": "2026-03-02", "end": "2026-04-30"}
    early = compute(cust, "customer_status", day(cust, "2026-03-01"))                  # C000003 signs up 2026-03-05
    assert early.counts == {"population": 7, "active_recent": 4, "inactive": 0, "no_purchase_in_window": 3}


def test_status_needs_as_of_from_2026_03_01(cust):
    for kpi_id in ("customer_status", "inactive_customers"):
        with pytest.raises(InvalidRequestError, match="on or after 2026-03-01"):
            compute(cust, kpi_id, day(cust, "2026-02-28"))
        with pytest.raises(InvalidRequestError, match="single-day period"):
            compute(cust, kpi_id, month(cust, "2026-04"))


def test_inactive_list_order_cap_and_total(cust):
    r = compute(cust, "inactive_customers", day(cust, "2026-04-30"))
    assert [(row["member"], row["value"]) for row in r.rows] == [("C000008", 115), ("C000009", 115), ("C000005", 60)]
    assert r.members_total == 3 and r.top_n == 100
    capped = compute(cust, "inactive_customers", day(cust, "2026-04-30"), top_n=2)
    assert [row["member"] for row in capped.rows] == ["C000008", "C000009"] and capped.members_total == 3
    with pytest.raises(InvalidRequestError, match="invalid top_n"):
        compute(cust, "inactive_customers", day(cust, "2026-04-30"), top_n=101)


def test_recency_for_one_customer(cust):
    as_of = day(cust, "2026-04-30")
    r = compute(cust, "recency_days", as_of, customer_id="C000001")
    assert r.value == 41 and r.details["last_order_date"] == "2026-03-20"
    none = compute(cust, "recency_days", as_of, customer_id="C000003")
    assert (none.value, none.status, none.reason) == (None, "undefined", "no_order_by_as_of")
    assert compute(cust, "recency_days", day(cust, "2026-03-01"), customer_id="C000002").reason == "no_order_by_as_of"
    with pytest.raises(InvalidRequestError, match="unknown customer_id"):
        compute(cust, "recency_days", as_of, customer_id="C999999")
    with pytest.raises(InvalidRequestError, match="needs the parameter 'customer_id'"):
        compute(cust, "recency_days", as_of)


def test_revenue_per_customer_uses_core_metrics(cust):
    march = month(cust, "2026-03")
    r = compute(cust, "revenue_per_customer", march)
    # identified: net sales 5,000 - refund 1,000 (C000001's January line, refunded in March) = 4,000; 4 active
    assert r.value == 1000.0 and r.details["net_realised_revenue_identified"] == 4000.0
    sales = cust.table("sales")
    direct = revenue_metrics(sales[sales["customer_id"].notna()], cust.table("returns"), cust.table("products"), B,
                             (march.start, march.end))
    assert r.details["core_metrics"] == direct
    assert compute(cust, "net_realised_revenue", march).value == 5500.0                 # everyone, for contrast
    april = compute(cust, "revenue_per_customer", month(cust, "2026-04"))
    assert (april.value, april.status, april.reason) == (None, "undefined", "no_active_customers")


def test_registry_matches_catalogue_section_9_minus_removals():
    rows = _catalogue_section("9")
    removed = removed_kpis()
    assert "top_decile_share" in removed
    assert set(rows) - removed == set(CUSTOMER_KPIS)
    for kpi_id in CUSTOMER_KPIS:
        assert (REGISTRY[kpi_id].formula, REGISTRY[kpi_id].unit) == (rows[kpi_id]["formula"], rows[kpi_id]["unit"])
    assert REGISTRY["new_customers"].dimensions == ("acquisition_channel",)
    assert all(REGISTRY[k].dimensions == () for k in CUSTOMER_KPIS if k != "new_customers")


def test_report_skips_status_before_march_and_recency(cust):
    february = build_report(cust, month(cust, "2026-02"))
    skipped = {s["kpi_id"]: s["reason"] for s in february["skipped"]}
    assert skipped["customer_status"] == "needs as_of on or after 2026-03-01"
    assert skipped["recency_days"] == "needs a customer_id"
    april = build_report(cust, month(cust, "2026-04"))
    status = next(r for r in april["results"] if r["kpi_id"] == "customer_status")
    assert status["period"]["label"] == "2026-04-30"


def test_properties_on_generated_data(pipeline_ds):
    ds = pipeline_ds
    as_of = P.day(ds.window[1], ds.window)
    status = compute(ds, "customer_status", as_of)
    assert sum(row["value"] for row in status.rows) == status.counts["population"]
    assert compute(ds, "inactive_customers", as_of).members_total == status.counts["inactive"]
    may = P.month("2026-05", ds.window)
    rpc = compute(ds, "revenue_per_customer", may)
    active = compute(ds, "active_customers", may).value
    assert rpc.value * active == pytest.approx(rpc.details["net_realised_revenue_identified"], abs=0.01)


@pytest.mark.slow
def test_full_size_customer_candidates():
    """Real validated data: properties asserted; candidate values printed for review (not expectations)."""
    from tests.analytics.test_revenue import _real_dataset
    ds = _real_dataset()
    window = P.make_range(ds.window[0], ds.window[1], ds.window)
    months = P.buckets(window, "month", ds.window)
    as_of = P.day(ds.window[1], ds.window)
    status = compute(ds, "customer_status", as_of)
    assert sum(row["value"] for row in status.rows) == status.counts["population"]
    assert compute(ds, "inactive_customers", as_of).members_total == status.counts["inactive"]
    channels = ("store_walk_in", "instagram", "google_search", "referral", "influencer", "email")
    candidates = {
        "sales_lines_without_customer_id":
            compute(ds, "active_customers", window).coverage["approved_empty_values"]["sales.customer_id"]["records_in_scope"],
        "active_customers_by_month": {m.label: compute(ds, "active_customers", m).value for m in months},
        "new_customers_by_month": {m.label: compute(ds, "new_customers", m).value for m in months},
        "new_customers_window_by_channel": {c: compute(ds, "new_customers", window, {"acquisition_channel": c}).value
                                            for c in channels},
        "repeat_rate_by_month": {m.label: compute(ds, "repeat_rate", m).value for m in months},
        "repeat_rate_window": compute(ds, "repeat_rate", window).value,
        "customer_status_as_of": {row["member"]: row["value"] for row in status.rows},
        "revenue_per_customer_by_month": {m.label: compute(ds, "revenue_per_customer", m).value for m in months},
    }
    print("\nCP 3.2a CUSTOMER CANDIDATE VALUES (for review; not expectations):")
    print(json.dumps(candidates, indent=2))
