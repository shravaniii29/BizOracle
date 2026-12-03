"""Expense KPIs (catalogue §11, R-8, C-13, Q-6): calendar-month periods only, category sums with every category
listed, MoM and trailing-3-month changes (January incomplete, trailing from April, base_zero), the inclusive +10% and
₹10,000 thresholds, flagged records kept in totals and exposed, expense to revenue and its ≤ 0 case, coverage of
expense flags and empty vendors (Q-8), properties on generated data, and the full-size run (candidates printed)."""

import json

import pytest

from analytics import periods as P
from analytics.catalogue import REGISTRY, InvalidRequestError, compute
from pipeline.quality import clean_log as L
from tests.analytics.conftest import B, product, ret, sale, write_dataset
from tests.analytics.test_inventory import _catalogue_section, removed_kpis

EXPENSE_KPIS = ("expense_by_category", "expense_change", "rising_expenses", "expense_to_revenue")
_n = iter(range(1, 1000))


def _exp(day, category, amount, vendor="Vendor", flags=""):
    return {"expense_id": f"E{next(_n):05d}", "expense_date": day, "category": category, "vendor": vendor,
            "amount": amount, "description": category, "dq_flags": flags}


def expense_tables():
    """rent 100,000 each month Jan-Apr. logistics 50,000 / 50,000 / 60,000 (+10,000, +20%: rising) / 66,000 (+10%
    exactly but only +6,000: not rising). packaging 0 / 20,000 (base zero) / 22,000 (+10% but +2,000) / 24,200 plus a
    FLAGGED 200,000 record (rising, mostly the flagged record). utilities 0 / 0 / 100,000 / 110,000 (+10% and +10,000
    exactly: rising). other: one April record with an empty vendor. Sales: 1,000,000 in April; in May only a refund,
    so May net realised revenue is negative."""
    expenses = []
    for month in ("01", "02", "03", "04"):
        expenses.append(_exp(f"2026-{month}-01", "rent", 100000.0))
    expenses += [_exp("2026-01-15", "logistics", 50000.0), _exp("2026-02-15", "logistics", 50000.0),
                 _exp("2026-03-15", "logistics", 60000.0), _exp("2026-04-15", "logistics", 66000.0),
                 _exp("2026-02-20", "packaging", 20000.0), _exp("2026-03-20", "packaging", 22000.0),
                 _exp("2026-04-20", "packaging", 24200.0),
                 _exp("2026-04-11", "packaging", 200000.0, flags="CLN_FLAG_ONLY"),
                 _exp("2026-03-10", "utilities", 100000.0), _exp("2026-04-10", "utilities", 110000.0),
                 _exp("2026-04-25", "other", 1000.0, vendor=None, flags="CLN_MISSING_KEEP"),
                 _exp("2026-05-01", "rent", 100000.0)]
    return {"products": [product("P0001", "Dresses", "Midi Dress")], "expenses": expenses,
            "sales": [sale("S0000001", "O0000001", "2026-04-05", "P0001", 1, 1000000.0),
                      sale("S0000002", "O0000002", "2026-03-05", "P0001", 1, 500.0)],
            "returns": [ret("R000001", "S0000002", "2026-05-03", 1, 500.0)]}


@pytest.fixture
def exp(tmp_path):
    from analytics.data import load_dataset
    return load_dataset(B, write_dataset(tmp_path / "data", expense_tables()), L.PickleTableFormat())


def month(ds, label):
    return P.month(label, ds.window)


def test_expense_by_category_lists_every_category_with_flagged_amounts(exp):
    r = compute(exp, "expense_by_category", month(exp, "2026-04"))
    assert [(row["member"], row["value"]) for row in r.rows] == [
        ("packaging", 224200.0), ("utilities", 110000.0), ("rent", 100000.0), ("logistics", 66000.0),
        ("other", 1000.0), ("salaries", 0.0), ("software", 0.0)]
    packaging = r.rows[0]
    assert (packaging["flagged_amount"], packaging["flagged_records"]) == (200000.0, 1)
    assert r.details["total"] == 501200.0 and r.details["flagged_amount"] == 200000.0      # kept in the total
    assert r.members_total == 7


def test_changes_mom_trailing_and_base_zero(exp):
    april = {row["member"]: row for row in compute(exp, "expense_change", month(exp, "2026-04")).rows}
    assert (april["logistics"]["mom_change"], april["logistics"]["mom_fraction"]) == (6000.0, pytest.approx(0.10))
    assert april["logistics"]["trailing_mean"] == pytest.approx(53333.33)
    assert april["logistics"]["vs_trailing_change"] == pytest.approx(12666.67)
    march = compute(exp, "expense_change", month(exp, "2026-03"))
    rows = {row["member"]: row for row in march.rows}
    assert rows["utilities"]["mom_fraction"] is None and rows["utilities"]["mom_reason"] == "base_zero"
    assert rows["logistics"]["trailing_mean"] is None
    assert rows["logistics"]["trailing_reason"] == "trailing comparison exists from April onwards"
    assert [row["member"] for row in march.rows] == ["rent", "salaries", "utilities", "software", "logistics",
                                                     "packaging", "other"]                      # catalogue order
    january = compute(exp, "expense_change", month(exp, "2026-01"))
    assert (january.status, january.reason) == ("incomplete_period", "base_period_outside_window")


def test_rising_thresholds_are_inclusive_and_both_required(exp):
    march = compute(exp, "rising_expenses", month(exp, "2026-03"))
    assert [row["member"] for row in march.rows] == ["logistics"]            # +10,000 exactly and +20%
    april = compute(exp, "rising_expenses", month(exp, "2026-04"))
    assert [(row["member"], row["mom_change"]) for row in april.rows] == [("packaging", 202200.0), ("utilities", 10000.0)]
    assert april.rows[0]["flagged_amount"] == 200000.0                       # the rise is visibly the flagged record
    assert april.members_total == 2                                          # logistics +10% but +6,000: not rising
    january = compute(exp, "rising_expenses", month(exp, "2026-01"))
    assert (january.status, january.rows) == ("incomplete_period", ())


def test_calendar_month_periods_only(exp):
    W = exp.window
    for kpi_id in ("expense_by_category", "expense_change", "rising_expenses"):
        for period in (P.iso_week("2026-W14", W), P.make_range("2026-03-01", "2026-04-30", W),
                       P.make_range("2026-03-02", "2026-03-31", W)):
            with pytest.raises(InvalidRequestError, match="exactly one calendar month"):
                compute(exp, kpi_id, period)
        compute(exp, kpi_id, P.make_range("2026-03-01", "2026-03-31", W))     # a range that is one month is fine
    r = compute(exp, "expense_to_revenue", P.iso_week("2026-W14", W))
    assert (r.value, r.status, r.reason) == (None, "undefined", "month_granularity_required")
    assert compute(exp, "opex", P.iso_week("2026-W16", W)).value == 66000.0      # 13-19 April; opex takes any period


def test_expense_to_revenue(exp):
    april = compute(exp, "expense_to_revenue", month(exp, "2026-04"))
    assert april.value == pytest.approx(501200 / 1000000)
    may = compute(exp, "expense_to_revenue", month(exp, "2026-05"))           # net realised revenue -500
    assert (may.value, may.status, may.reason) == (None, "undefined", "net_realised_revenue_not_positive")
    assert may.details["net_realised_revenue"] == -500.0


def test_coverage_reports_flags_and_empty_vendors(exp):
    c = compute(exp, "opex", month(exp, "2026-04")).coverage
    assert c["flags_in_scope"]["expenses"] == {"CLN_FLAG_ONLY": 1, "CLN_MISSING_KEEP": 1}
    assert c["approved_empty_values"]["expenses.vendor"] == {"records_in_scope": 1, "treatment": "no effect on totals"}
    assert any("1 flagged expense records (kept in totals): ₹200,000.00" in n for n in c["notes"])
    march = compute(exp, "opex", month(exp, "2026-03")).coverage
    assert march["flags_in_scope"]["expenses"] == {} and march["approved_empty_values"]["expenses.vendor"]["records_in_scope"] == 0


def test_existing_kpis_get_no_new_coverage_entries(tiny):
    """Q-8 regression: KPIs that do not list expenses or marketing keep exactly their earlier coverage keys."""
    march = P.month("2026-03", tiny.window)
    for kpi_id, definition in REGISTRY.items():
        if definition.family in ("marketing", "expenses", "profitability") or definition.as_of or \
                kpi_id in ("recency_days", "underperforming_categories"):
            continue
        c = compute(tiny, kpi_id, march).coverage
        assert set(c["flags_in_scope"]) <= {"sales", "returns"}, kpi_id
        assert all(k.split(".")[0] in ("sales", "products") for k in c["approved_empty_values"]), kpi_id
        assert not any("expense" in note for note in c["notes"]), kpi_id


def test_registry_matches_catalogue_section_11():
    rows = _catalogue_section("11")
    assert set(rows) - removed_kpis() == set(EXPENSE_KPIS)
    for kpi_id in EXPENSE_KPIS:
        assert (REGISTRY[kpi_id].formula, REGISTRY[kpi_id].unit) == (rows[kpi_id]["formula"], rows[kpi_id]["unit"])
        assert REGISTRY[kpi_id].dimensions == ()


def test_expense_kpis_take_no_filters(exp):
    for kpi_id in EXPENSE_KPIS:
        with pytest.raises(InvalidRequestError, match="does not accept"):
            compute(exp, kpi_id, month(exp, "2026-04"), {"category": "Dresses"})


def test_properties_on_generated_data(pipeline_ds):
    ds = pipeline_ds
    for label in ("2026-02", "2026-04", "2026-06"):
        m = P.month(label, ds.window)
        by_category = compute(ds, "expense_by_category", m)
        assert sum(row["value"] for row in by_category.rows) == pytest.approx(compute(ds, "opex", m).value, abs=0.05)
        changes = {row["member"]: row for row in compute(ds, "expense_change", m).rows}
        for row in compute(ds, "rising_expenses", m).rows:
            assert changes[row["member"]]["mom_fraction"] >= 0.10 and changes[row["member"]]["mom_change"] >= 10000
    categories = {row["member"] for row in compute(ds, "expense_by_category", P.month("2026-03", ds.window)).rows}
    assert not any("marketing" in c for c in categories)                  # marketing is never part of opex


@pytest.mark.slow
def test_full_size_expense_candidates():
    """Real validated data: properties asserted; candidate values printed for review (not expectations)."""
    from tests.analytics.test_revenue import _real_dataset
    ds = _real_dataset()
    months = P.buckets(P.make_range(ds.window[0], ds.window[1], ds.window), "month", ds.window)
    candidates = {"expense_by_category": {}, "rising_expenses": {}, "expense_to_revenue": {}}
    for m in months:
        rows = compute(ds, "expense_by_category", m)
        assert sum(r["value"] for r in rows.rows) == pytest.approx(compute(ds, "opex", m).value, abs=0.05)
        candidates["expense_by_category"][m.label] = {r["member"]: r["value"] for r in rows.rows}
        rising = compute(ds, "rising_expenses", m)
        candidates["rising_expenses"][m.label] = [(r["member"], r["mom_change"], r["flagged_amount"]) for r in rising.rows]
        candidates["expense_to_revenue"][m.label] = compute(ds, "expense_to_revenue", m).value
    print("\nCP 3.2b EXPENSE CANDIDATE VALUES (for review; not expectations):")
    print(json.dumps(candidates, indent=2))
