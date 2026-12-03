"""Profitability KPIs (catalogue §6, D-4, V6, C-12, Q-5): COGS from processed sale quantities and dates (units equal
core units), gross profit on core net sales, restocked cost for restockable returns only (defective never added back),
realised gross profit on core net realised revenue with no second refund deduction, undefined margins, opex with
flagged records, marketing outside opex, operating profit for calendar months only, the approved filters, properties
on generated data, and the full-size run (candidate values printed for review, not asserted)."""

import json

import pytest

from analytics import periods as P
from analytics.catalogue import REGISTRY, InvalidRequestError, compute
from analytics.kpis import core_values
from pipeline.quality import clean_log as L
from tests.analytics.conftest import B, product, ret, sale, write_dataset
from tests.analytics.test_expenses import _exp
from tests.analytics.test_inventory import _catalogue_section, removed_kpis
from tests.analytics.test_marketing import _spend

SALES_SIDE = ("cogs", "gross_profit", "gross_margin", "restocked_cost", "realised_gross_profit",
              "realised_gross_margin")
PROFIT_KPIS = SALES_SIDE + ("opex", "marketing_spend", "operating_profit")


def profit_tables(defective_reason="defective"):
    """P0001 Dresses (cost 400), P0002 Tops (cost 100).
    March sales: S0000001 P0001 2 units net 1,800 (gross 2,000, discount 200); S0000002 P0002 1 unit net 500.
    February sale S0000003 P0001 1 unit net 1,000.
    Returns: R000001 (S0000003, a February sale) on 2026-03-02, refund 1,000, reason defective (no add-back);
    R000002 (S0000001) on 2026-03-20, 1 unit, refund 900, size_issue (add back 400); R000003 (S0000002) on
    2026-05-05, refund 500 (May net realised revenue -500).
    March: rent 300, flagged packaging 50; marketing spend 100 (separate table)."""
    return {
        "products": [product("P0001", "Dresses", "Midi Dress", cost=400.0), product("P0002", "Tops", "T-Shirt", cost=100.0)],
        "sales": [sale("S0000001", "O0000001", "2026-03-10", "P0001", 2, 1000.0, 200.0, "store", "upi"),
                  sale("S0000002", "O0000002", "2026-03-12", "P0002", 1, 500.0, 0.0, "online", "card"),
                  sale("S0000003", "O0000003", "2026-02-20", "P0001", 1, 1000.0, 0.0, "online", "card")],
        "returns": [ret("R000001", "S0000003", "2026-03-02", 1, 1000.0, defective_reason),
                    ret("R000002", "S0000001", "2026-03-20", 1, 900.0, "size_issue"),
                    ret("R000003", "S0000002", "2026-05-05", 1, 500.0, "changed_mind")],
        "expenses": [_exp("2026-03-01", "rent", 300.0), _exp("2026-03-05", "packaging", 50.0, flags="CLN_FLAG_ONLY")],
        "marketing": [_spend("M00001", "2026-03-03", "email", 100.0, 1000, 10)],
    }


def load(tmp_path, **kwargs):
    from analytics.data import load_dataset
    return load_dataset(B, write_dataset(tmp_path / "data", profit_tables(**kwargs)), L.PickleTableFormat())


@pytest.fixture
def prof(tmp_path):
    return load(tmp_path)


def month(ds, label):
    return P.month(label, ds.window)


def test_cogs_uses_sale_quantities_and_dates(prof):
    r = compute(prof, "cogs", month(prof, "2026-03"))
    assert r.value == 900.0                                        # 2 x 400 + 1 x 100; returns do not reduce COGS
    assert r.counts["units_sold"] == core_values(prof, month(prof, "2026-03"), {})["units"] == 3
    assert compute(prof, "cogs", month(prof, "2026-02")).value == 400.0
    assert any("current unit cost" in label for label in r.labels)


def test_gross_profit_and_margin_on_core_net_sales(prof):
    march = month(prof, "2026-03")
    assert compute(prof, "gross_profit", march).value == 1400.0    # 2,300 - 900
    assert compute(prof, "gross_margin", march).value == pytest.approx(1400 / 2300)
    may = compute(prof, "gross_margin", month(prof, "2026-05"))
    assert (may.value, may.status, may.reason) == (None, "undefined", "net_sales_zero")


def test_restocked_cost_excludes_defective_returns(prof):
    r = compute(prof, "restocked_cost", month(prof, "2026-03"))
    assert r.value == 400.0                                        # R000002 only (P0001 cost); defective R000001 none
    assert r.details["defective_units_no_add_back"] == 1


def test_realised_gross_profit_deducts_refunds_once(prof):
    march = month(prof, "2026-03")
    r = compute(prof, "realised_gross_profit", march)
    core = core_values(prof, march, {})
    assert core["net_realised_revenue"] == 400.0                   # 2,300 - refunds 1,900 (dated in March)
    assert r.value == -100.0 == round(core["net_realised_revenue"] - 900.0 + 400.0, 2)
    assert compute(prof, "realised_gross_margin", march).value == pytest.approx(-100 / 400)


def test_a_defective_return_gets_no_cost_add_back(tmp_path):
    defective = load(tmp_path / "a")
    restockable = load(tmp_path / "b", defective_reason="size_issue")
    march_a, march_b = month(defective, "2026-03"), month(restockable, "2026-03")
    difference = (compute(restockable, "realised_gross_profit", march_b).value
                  - compute(defective, "realised_gross_profit", march_a).value)
    assert difference == 400.0                                     # exactly the unit cost of P0001
    assert compute(defective, "net_realised_revenue", march_a).value == \
        compute(restockable, "net_realised_revenue", march_b).value  # the refund itself counts the same


def test_realised_margin_undefined_when_revenue_not_positive(prof):
    may = compute(prof, "realised_gross_margin", month(prof, "2026-05"))
    assert (may.value, may.status, may.reason) == (None, "undefined", "net_realised_revenue_not_positive")
    dresses = compute(prof, "realised_gross_margin", month(prof, "2026-03"), {"category": "Dresses"})
    assert dresses.reason == "net_realised_revenue_not_positive"   # 1,800 - 1,900 = -100


def test_category_and_product_filters_for_sales_side_kpis(prof):
    march = month(prof, "2026-03")
    assert compute(prof, "cogs", march, {"category": "Dresses"}).value == 800.0
    assert compute(prof, "realised_gross_profit", march, {"category": "Dresses"}).value == -500.0   # -100 - 800 + 400
    assert compute(prof, "gross_profit", march, {"product_id": "P0002"}).value == 400.0
    for kpi_id in SALES_SIDE:
        with pytest.raises(InvalidRequestError, match="does not accept"):
            compute(prof, kpi_id, march, {"channel": "online"})
    for kpi_id in ("opex", "marketing_spend", "operating_profit"):
        with pytest.raises(InvalidRequestError, match="does not accept"):
            compute(prof, kpi_id, march, {"category": "Dresses"})


def test_opex_keeps_flagged_records_and_excludes_marketing(prof):
    r = compute(prof, "opex", month(prof, "2026-03"))
    assert r.value == 350.0 and r.details["flagged_amount"] == 50.0 and r.counts["flagged_records"] == 1
    assert "Outliers included (flagged)" in r.labels
    assert compute(prof, "marketing_spend", month(prof, "2026-03")).value == 100.0 == \
        compute(prof, "spend", month(prof, "2026-03")).value


def test_operating_profit_for_calendar_months_only(prof):
    W = prof.window
    r = compute(prof, "operating_profit", month(prof, "2026-03"))
    assert r.value == -550.0                                       # -100 - opex 350 - marketing 100
    assert (r.details["opex"], r.details["marketing_spend"]) == (350.0, 100.0)
    for period in (P.iso_week("2026-W11", W), P.make_range("2026-03-01", "2026-04-30", W),
                   P.make_range("2026-03-01", "2026-03-30", W)):
        other = compute(prof, "operating_profit", period)
        assert (other.value, other.status, other.reason) == (None, "undefined", "month_granularity_required")
    assert compute(prof, "operating_profit", P.make_range("2026-03-01", "2026-03-31", W)).value == -550.0


def test_registry_matches_catalogue_section_6():
    rows = _catalogue_section("6")
    assert set(rows) - removed_kpis() == set(PROFIT_KPIS)
    for kpi_id in PROFIT_KPIS:
        assert (REGISTRY[kpi_id].formula, REGISTRY[kpi_id].unit) == (rows[kpi_id]["formula"], rows[kpi_id]["unit"])
    assert all(REGISTRY[k].dimensions == ("category", "product_id") for k in SALES_SIDE)
    assert all(REGISTRY[k].dimensions == () for k in ("opex", "marketing_spend", "operating_profit"))


def test_properties_on_generated_data(pipeline_ds):
    ds = pipeline_ds
    window = P.make_range(ds.window[0], ds.window[1], ds.window)
    categories = ds.vocabularies["category"]
    for kpi_id in ("cogs", "gross_profit", "restocked_cost", "realised_gross_profit"):
        total = compute(ds, kpi_id, window).value
        assert sum(compute(ds, kpi_id, window, {"category": c}).value for c in categories) == pytest.approx(total, abs=0.1)
    assert compute(ds, "cogs", window).counts["units_sold"] == core_values(ds, window, {})["units"]
    for label in ("2026-03", "2026-06"):
        m = P.month(label, ds.window)
        op = compute(ds, "operating_profit", m).value
        assert op == pytest.approx(compute(ds, "realised_gross_profit", m).value - compute(ds, "opex", m).value
                                   - compute(ds, "marketing_spend", m).value, abs=0.01)


@pytest.mark.slow
def test_full_size_profitability_candidates():
    """Real validated data: properties asserted; candidate values printed for review (not expectations)."""
    from tests.analytics.test_revenue import _real_dataset
    ds = _real_dataset()
    months = P.buckets(P.make_range(ds.window[0], ds.window[1], ds.window), "month", ds.window)
    candidates = {}
    for m in months:
        values = {k: compute(ds, k, m).value for k in PROFIT_KPIS}
        assert values["operating_profit"] == pytest.approx(values["realised_gross_profit"] - values["opex"]
                                                           - values["marketing_spend"], abs=0.01)
        candidates[m.label] = values
    print("\nCP 3.2b PROFITABILITY CANDIDATE VALUES (for review; not expectations):")
    print(json.dumps(candidates, indent=2))
