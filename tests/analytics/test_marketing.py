"""Marketing KPIs (catalogue §10, D-3, R-7, C-11): sums and ratios of sums, attribution through the D-3 mapping only,
organic channels reported separately, blended vs per-channel CAC, the 30-day cohort window (day 0 and day 29 in,
day 30 out; refunds of the cohort's own orders inside the window only), the R-7 cut-off, cohort revenue from
core.metrics checked against an independent calculation, no ROAS-like KPI, properties on generated data, and the
full-size run (candidate values printed for review, not asserted)."""

import json

import pandas as pd
import pytest

from analytics import periods as P
from analytics.catalogue import REGISTRY, InvalidRequestError, compute
from pipeline.quality import clean_log as L
from tests.analytics.conftest import B, product, ret, sale, write_dataset
from tests.analytics.test_customers import _customer
from tests.analytics.test_inventory import _catalogue_section, removed_kpis

MARKETING_KPIS = ("spend", "impressions", "clicks", "ctr", "cpc", "attributed_new_customers", "attributed_cac",
                  "cohort_revenue_30d")
LABEL = "acquisition-channel attribution, not ROAS (no campaign-to-sale or click-to-sale linkage)"


def _spend(sid, day, channel, spend, impressions, clicks):
    return {"spend_id": sid, "spend_date": day, "channel": channel, "campaign": f"{channel}_test", "spend": spend,
            "impressions": impressions, "clicks": clicks}


def marketing_tables():
    """March spend: paid_social 1,000 + 3,000 (clicks 1,000 + 500 on impressions 100,000 + 10,000); search_ads 2,000
    (400 clicks on 20,000); email 500 with 0 impressions and 0 clicks; influencer none.
    March signups: C000001 and C000002 instagram, C000003 google_search, C000004 store_walk_in, C000005 referral.
    C000006 email signs up 2026-06-01 (last complete cohort window), C000007 email 2026-06-02 (incomplete), C000008
    instagram 2025-12-01 (not new). Orders: C000001 day 0 (1,000), day 29 (500), day 30 (700, outside) and before
    signup (300, outside); refund 200 of the day-0 order inside the window, refund 100 of the day-29 order on day 30
    (outside). C000002 day 5 (800). C000004 day 0 (400). C000006 2026-06-30 (600). C000008 (not in any cohort) and an
    unidentified line also order and are refunded in March."""
    sales = [
        sale("S0000001", "O0000001", "2026-03-05", "P0001", 1, 1000.0, customer="C000001"),
        sale("S0000002", "O0000002", "2026-04-03", "P0001", 1, 500.0, customer="C000001"),
        sale("S0000003", "O0000003", "2026-04-04", "P0001", 1, 700.0, customer="C000001"),
        sale("S0000004", "O0000004", "2026-03-01", "P0001", 1, 300.0, customer="C000001"),
        sale("S0000005", "O0000005", "2026-03-15", "P0001", 1, 800.0, customer="C000002"),
        sale("S0000006", "O0000006", "2026-03-08", "P0001", 1, 400.0, customer="C000004"),
        sale("S0000007", "O0000007", "2026-06-30", "P0001", 1, 600.0, customer="C000006"),
        sale("S0000008", "O0000008", "2026-03-06", "P0001", 1, 900.0, customer="C000008"),
        sale("S0000009", "O0000009", "2026-03-06", "P0001", 1, 950.0, customer=None),
    ]
    returns = [ret("R000001", "S0000001", "2026-03-20", 1, 200.0), ret("R000002", "S0000002", "2026-04-04", 1, 100.0),
               ret("R000003", "S0000008", "2026-03-10", 1, 900.0), ret("R000004", "S0000009", "2026-03-11", 1, 950.0)]
    return {
        "products": [product("P0001", "Dresses", "Midi Dress")],
        "customers": [_customer("C000001", "2026-03-05", "instagram"), _customer("C000002", "2026-03-10", "instagram"),
                      _customer("C000003", "2026-03-07", "google_search"),
                      _customer("C000004", "2026-03-05", "store_walk_in"), _customer("C000005", "2026-03-09", "referral"),
                      _customer("C000006", "2026-06-01", "email"), _customer("C000007", "2026-06-02", "email"),
                      _customer("C000008", "2025-12-01", "instagram")],
        "sales": sales, "returns": returns,
        "marketing": [_spend("M00001", "2026-03-01", "paid_social", 1000.0, 100000, 1000),
                      _spend("M00002", "2026-03-02", "paid_social", 3000.0, 10000, 500),
                      _spend("M00003", "2026-03-01", "search_ads", 2000.0, 20000, 400),
                      _spend("M00004", "2026-03-01", "email", 500.0, 0, 0)],
    }


@pytest.fixture
def mkt(tmp_path):
    from analytics.data import load_dataset
    return load_dataset(B, write_dataset(tmp_path / "data", marketing_tables()), L.PickleTableFormat())


def march(ds):
    return P.month("2026-03", ds.window)


def test_sums_by_channel(mkt):
    assert compute(mkt, "spend", march(mkt)).value == 6500.0
    assert compute(mkt, "spend", march(mkt), {"marketing_channel": "paid_social"}).value == 4000.0
    assert compute(mkt, "impressions", march(mkt), {"marketing_channel": "paid_social"}).value == 110000
    assert compute(mkt, "clicks", march(mkt)).value == 1900
    assert compute(mkt, "spend", march(mkt)).details["by_channel"] == {"email": 500.0, "paid_social": 4000.0,
                                                                       "search_ads": 2000.0}
    assert compute(mkt, "spend", march(mkt), {"marketing_channel": "influencer"}).value == 0.0


def test_ctr_and_cpc_are_ratios_of_sums(mkt):
    ps = {"marketing_channel": "paid_social"}
    assert compute(mkt, "ctr", march(mkt), ps).value == pytest.approx(1500 / 110000)   # not the mean of 1% and 5%
    assert compute(mkt, "cpc", march(mkt), ps).value == pytest.approx(4000 / 1500)
    email = {"marketing_channel": "email"}
    ctr, cpc = compute(mkt, "ctr", march(mkt), email), compute(mkt, "cpc", march(mkt), email)
    assert (ctr.status, ctr.reason, cpc.status, cpc.reason) == ("undefined", "no_impressions", "undefined", "no_clicks")


def test_filter_is_the_four_paid_channels_only(mkt):
    for value in ("store_walk_in", "instagram", "Paid Social"):
        with pytest.raises(InvalidRequestError, match="invalid value"):
            compute(mkt, "spend", march(mkt), {"marketing_channel": value})
    for kpi_id in MARKETING_KPIS:
        with pytest.raises(InvalidRequestError, match="does not accept"):
            compute(mkt, kpi_id, march(mkt), {"category": "Dresses"})


def test_attributed_new_customers_with_organic_separately(mkt):
    unfiltered = compute(mkt, "attributed_new_customers", march(mkt))
    assert unfiltered.value == 3                                     # 2 instagram + 1 google_search
    assert unfiltered.details["organic_reported_separately"] == {"store_walk_in": 1, "referral": 1}
    assert compute(mkt, "attributed_new_customers", march(mkt), {"marketing_channel": "paid_social"}).value == 2
    assert LABEL in unfiltered.labels
    window = P.make_range(mkt.window[0], mkt.window[1], mkt.window)
    assert compute(mkt, "attributed_new_customers", window, {"marketing_channel": "paid_social"}).value == 2  # 2025 signup is not new
    assert compute(mkt, "attributed_new_customers", window, {"marketing_channel": "email"}).value == \
        compute(mkt, "new_customers", window, {"acquisition_channel": "email"}).value == 2


def test_cac_per_channel_and_blended(mkt):
    assert compute(mkt, "attributed_cac", march(mkt), {"marketing_channel": "paid_social"}).value == 2000.0
    email = compute(mkt, "attributed_cac", march(mkt), {"marketing_channel": "email"})
    assert (email.value, email.status, email.reason) == (None, "undefined", "no_new_customers")
    blended = compute(mkt, "attributed_cac", march(mkt))
    assert blended.value == pytest.approx(6500 / 3)                  # total paid spend / total attributed customers
    channel_cacs = [v["cac"] for v in blended.details["by_marketing_channel"].values() if v["cac"] is not None]
    assert blended.value != pytest.approx(sum(channel_cacs) / len(channel_cacs))     # not an average of CACs
    assert blended.details["organic_reported_separately"]["store_walk_in"] == {"new_customers": 1, "cac": None}
    assert any("blended across paid channels" in label for label in blended.labels) and LABEL in blended.labels


def direct_cohort_revenue(ds, customer_ids):
    """Independent check: direct sums over each customer's own 30-day window (no core.metrics)."""
    customers = ds.table("customers").set_index("customer_id")
    sales, returns = ds.table("sales"), ds.table("returns")
    total = 0.0
    for cid in customer_ids:
        start = pd.Timestamp(customers.loc[cid, "signup_date"])
        end = start + pd.Timedelta(days=29)
        mine = sales[(sales["customer_id"] == cid) & (pd.to_datetime(sales["order_date"]) >= start)
                     & (pd.to_datetime(sales["order_date"]) <= end)]
        refunds = returns[returns["sale_id"].isin(mine["sale_id"]) & (pd.to_datetime(returns["return_date"]) >= start)
                          & (pd.to_datetime(returns["return_date"]) <= end)]
        total += mine["net_amount"].sum() - refunds["refund_amount"].sum()
    return round(total, 2)


def test_cohort_window_and_refunds(mkt):
    r = compute(mkt, "cohort_revenue_30d", march(mkt), {"marketing_channel": "paid_social"})
    # C000001: 1,000 (day 0) + 500 (day 29) - 200 (refund in window); day-30 order, pre-signup order and the
    # day-30 refund excluded. C000002: 800.
    assert r.value == 2100.0 and r.counts == {"cohort_size": 2}
    assert r.value == direct_cohort_revenue(mkt, ["C000001", "C000002"])
    detail = r.details["by_marketing_channel"]["paid_social"]
    assert (detail["net_sales"], detail["refunds"]) == (2300.0, 200.0)
    assert LABEL in r.labels


def test_cohort_unfiltered_reports_organic_separately(mkt):
    r = compute(mkt, "cohort_revenue_30d", march(mkt))
    assert r.value == 2100.0                                         # paid channels only (search_ads cohort is 0)
    assert r.details["organic_reported_separately"]["store_walk_in"]["cohort_revenue_30d"] == 400.0
    assert r.details["organic_reported_separately"]["referral"]["cohort_revenue_30d"] == 0.0


def test_cohort_cutoff_r7(mkt):
    W = mkt.window
    june = compute(mkt, "cohort_revenue_30d", P.month("2026-06", W), {"marketing_channel": "email"})
    assert june.value == 600.0 and june.counts == {"cohort_size": 1}                # 2026-06-01 included
    assert june.details["excluded_signups_incomplete_window"] == 1                  # 2026-06-02 excluded
    assert june.details["last_complete_signup"] == "2026-06-01"
    late = compute(mkt, "cohort_revenue_30d", P.make_range("2026-06-02", "2026-06-30", W), {"marketing_channel": "email"})
    assert (late.value, late.status, late.reason) == (None, "undefined", "no_complete_cohort_window")


def test_registry_matches_catalogue_section_10_minus_removals():
    rows = _catalogue_section("10")
    removed = removed_kpis()
    assert {"cpm", "cohort_revenue_per_acquired", "attributed_return_on_spend"} <= removed
    assert set(rows) - removed == set(MARKETING_KPIS) - {"impressions", "clicks"}   # one row lists the three sums
    assert rows["spend"] == {"formula": "Σ by spend_date", "unit": "₹ / count"}
    for kpi_id in ("spend", "impressions", "clicks"):
        assert REGISTRY[kpi_id].formula == "Σ by spend_date"
    for kpi_id in ("ctr", "cpc", "attributed_new_customers", "attributed_cac", "cohort_revenue_30d"):
        assert (REGISTRY[kpi_id].formula, REGISTRY[kpi_id].unit) == (rows[kpi_id]["formula"], rows[kpi_id]["unit"])
    assert all(REGISTRY[k].dimensions == ("marketing_channel",) for k in MARKETING_KPIS)


def test_no_roas_or_return_on_spend_anywhere():
    for kpi_id, definition in REGISTRY.items():
        text = f"{kpi_id} {definition.name} {definition.formula}".lower()
        assert "roas" not in text and "return on spend" not in text and "return_on_spend" not in text, kpi_id
    assert "cpm" not in REGISTRY and "cohort_revenue_per_acquired" not in REGISTRY


def test_properties_on_generated_data(pipeline_ds):
    ds = pipeline_ds
    window = P.make_range(ds.window[0], ds.window[1], ds.window)
    channels = ("paid_social", "search_ads", "email", "influencer")
    total = compute(ds, "marketing_spend", window).value
    assert sum(compute(ds, "spend", window, {"marketing_channel": c}).value for c in channels) == pytest.approx(total, abs=0.05)
    assert compute(ds, "spend", window).value == total
    mapping = {"paid_social": "instagram", "search_ads": "google_search", "email": "email", "influencer": "influencer"}
    for c, acq in mapping.items():
        assert compute(ds, "attributed_new_customers", window, {"marketing_channel": c}).value == \
            compute(ds, "new_customers", window, {"acquisition_channel": acq}).value
    ctr = compute(ds, "ctr", window).value
    assert 0 < ctr < 1


@pytest.mark.slow
def test_full_size_marketing_candidates():
    """Real validated data: properties asserted; candidate values printed for review (not expectations)."""
    from tests.analytics.test_revenue import _real_dataset
    ds = _real_dataset()
    window = P.make_range(ds.window[0], ds.window[1], ds.window)
    channels = ("paid_social", "search_ads", "email", "influencer")
    total = compute(ds, "marketing_spend", window).value
    assert sum(compute(ds, "spend", window, {"marketing_channel": c}).value for c in channels) == pytest.approx(total, abs=0.05)
    cohort = compute(ds, "cohort_revenue_30d", window)
    candidates = {
        c: {"spend": compute(ds, "spend", window, {"marketing_channel": c}).value,
            "ctr": compute(ds, "ctr", window, {"marketing_channel": c}).value,
            "cpc": compute(ds, "cpc", window, {"marketing_channel": c}).value,
            "attributed_new_customers": compute(ds, "attributed_new_customers", window, {"marketing_channel": c}).value,
            "attributed_cac": compute(ds, "attributed_cac", window, {"marketing_channel": c}).value,
            "cohort_revenue_30d": cohort.details["by_marketing_channel"][c]["cohort_revenue_30d"],
            "cohort_size": cohort.details["by_marketing_channel"][c]["cohort_size"]} for c in channels}
    candidates["blended_attributed_cac"] = compute(ds, "attributed_cac", window).value
    candidates["organic"] = {k: {"cohort_revenue_30d": v["cohort_revenue_30d"], "cohort_size": v["cohort_size"]}
                             for k, v in cohort.details["organic_reported_separately"].items()}
    candidates["excluded_signups_incomplete_window"] = cohort.details["excluded_signups_incomplete_window"]
    print("\nCP 3.2b MARKETING CANDIDATE VALUES (for review; not expectations):")
    print(json.dumps(candidates, indent=2))
