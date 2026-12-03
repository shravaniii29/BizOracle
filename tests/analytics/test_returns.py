"""Returns KPIs: refund ratio, returned and restockable units (V6), cohort return rate and defective rate with
the 30-day maturity rule (D-6), and the return-reason mix."""

import pytest

from analytics import periods as P
from analytics.catalogue import compute


def test_refund_ratio(tiny):
    r = compute(tiny, "refund_ratio", P.month("2026-03", tiny.window))
    assert r.value == pytest.approx(3000 / 8300) and r.details == {"refunds": 3000.0, "net_sales": 8300.0}
    april = compute(tiny, "refund_ratio", P.month("2026-04", tiny.window))
    assert (april.value, april.status, april.reason) == (None, "undefined", "net_sales_zero")


def test_returned_and_restockable_units_by_return_date(tiny):
    march, may = P.month("2026-03", tiny.window), P.month("2026-05", tiny.window)
    assert compute(tiny, "returned_units", march).value == 2                        # R000001 (Feb sale), R000003
    assert compute(tiny, "restockable_returned_units", march).value == 1            # R000001 is defective (V6)
    assert compute(tiny, "returned_units", may).value == 1
    assert compute(tiny, "returned_units", march, {"channel": "online"}).value == 2
    assert compute(tiny, "returned_units", march, {"payment_method": "card"}).value == 1   # the Feb card sale


def test_cohort_return_rate_counts_later_returns_of_the_cohort(tiny):
    W = tiny.window
    march = compute(tiny, "cohort_return_rate", P.month("2026-03", W))
    assert march.value == pytest.approx(2 / 6)              # S1, S2, S4: R000002 (May) and R000003; not R000001
    assert march.counts == {"cohort_orders": 2, "cohort_units": 6, "returned_units_of_cohort": 2}
    assert compute(tiny, "cohort_return_rate", P.month("2026-02", W)).value == 1.0
    assert compute(tiny, "cohort_return_rate", P.month("2026-03", W), {"category": "Dresses"}).value == pytest.approx(2 / 5)
    assert compute(tiny, "cohort_return_rate", P.month("2026-03", W), {"channel": "online"}).value == pytest.approx(1 / 3)
    january = compute(tiny, "cohort_return_rate", P.month("2026-01", W))
    assert (january.value, january.status, january.reason) == (None, "undefined", "no_units_sold")


def test_defective_rate(tiny):
    W = tiny.window
    assert compute(tiny, "defective_rate", P.month("2026-02", W)).value == 1.0
    assert compute(tiny, "defective_rate", P.month("2026-03", W)).value == 0.0


@pytest.mark.parametrize("kpi_id", ["cohort_return_rate", "defective_rate"])
def test_cohorts_must_be_mature(tiny, kpi_id):
    W = tiny.window
    for period in (P.month("2026-06", W), P.make_range("2026-05-01", "2026-06-01", W), P.iso_week("2026-W23", W)):
        r = compute(tiny, kpi_id, period)
        assert (r.value, r.status) == (None, "not_mature"), period.label
        assert "2026-05-31" in r.reason
    assert compute(tiny, kpi_id, P.make_range("2026-05-01", "2026-05-31", W)).status == "ok"
    w22 = compute(tiny, kpi_id, P.iso_week("2026-W22", W))                       # ends on the cut-off: mature
    assert (w22.status, w22.reason) == ("undefined", "no_units_sold")             # (no sales that week)


def test_return_reason_mix(tiny):
    r = compute(tiny, "return_reason_mix", P.month("2026-03", tiny.window))
    assert [(row["member"], row["share"]) for row in r.rows] == [
        ("changed_mind", 0.5), ("defective", 0.5), ("late_delivery", 0.0), ("not_as_described", 0.0),
        ("size_issue", 0.0)]
    assert sum(row["share"] for row in r.rows) == 1.0 and r.members_total == 5
    april = compute(tiny, "return_reason_mix", P.month("2026-04", tiny.window))
    assert (april.status, april.reason) == ("undefined", "no_returns")


def test_returns_kpis_on_generated_data(pipeline_ds):
    ds = pipeline_ds
    W = ds.window
    for month in ("2026-01", "2026-02", "2026-03", "2026-04", "2026-05"):
        r = compute(ds, "cohort_return_rate", P.month(month, W))
        assert r.status == "ok" and 0 < r.value < 1
        assert compute(ds, "defective_rate", P.month(month, W)).value <= r.value
    assert compute(ds, "cohort_return_rate", P.month("2026-06", W)).status == "not_mature"
    window = P.make_range(W[0], W[1], W)
    mix = compute(ds, "return_reason_mix", window)
    assert sum(row["share"] for row in mix.rows) == pytest.approx(1.0)
    total = compute(ds, "returned_units", window).value
    restockable = compute(ds, "restockable_returned_units", window).value
    defective = [row["value"] for row in mix.rows if row["member"] == "defective"][0]
    assert total == mix.counts["returned_units"] and restockable == total - defective
