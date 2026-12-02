"""Revenue definitions (core/metrics.py), checked against hand-calculated examples and the real data.

gross_sales          = unit_price x quantity              (sales dated in the period)
net_sales            = gross_sales - discounts
refunds              = refunds dated in the period, including refunds for earlier sales
net_realised_revenue = net_sales - refunds
"""

from datetime import date

import pandas as pd
import pytest

from core.metrics import PRIMARY_REVENUE_METRIC, REVENUE_DEFINITIONS, revenue_metrics
from core.paths import PROJECT_ROOT

BASELINE = (date(2026, 3, 1), date(2026, 4, 30))
COMPARISON = (date(2026, 5, 1), date(2026, 6, 30))
B = "fashion_retail"
OTHER = "cafe"


@pytest.fixture
def tiny():
    """Three Fashion Retail sales and two returns, plus a second business that must be ignored.

    The other business deliberately reuses the same ids (P1, S1) to prove that
    joins match on business_id as well as the id.
    """
    products = pd.DataFrame({"business_id": [B, B, OTHER], "product_id": ["P1", "P2", "P1"],
                             "category": ["Dresses", "Tops", "Coffee"]})
    sales = pd.DataFrame({
        "business_id": [B, B, B, OTHER],
        "sale_id": ["S1", "S2", "S3", "S1"],
        "order_id": ["O1", "O2", "O3", "O1"],
        "order_date": ["2026-03-10", "2026-05-05", "2026-02-20", "2026-03-10"],
        "product_id": ["P1", "P2", "P1", "P1"],
        "quantity": [2, 1, 1, 10],
        "unit_price": [1000.0, 500.0, 1000.0, 200.0],
        "discount_amount": [200.0, 0.0, 0.0, 0.0],
        "net_amount": [1800.0, 500.0, 1000.0, 2000.0],
        "channel": ["store", "online", "online", "store"],
    })
    returns = pd.DataFrame({
        "business_id": [B, B, OTHER],
        "return_id": ["R1", "R2", "R1"],
        "sale_id": ["S3", "S1", "S1"],
        "return_date": ["2026-03-02", "2026-05-02", "2026-03-15"],   # R1 refunds a February sale in March
        "quantity": [1, 1, 5],
        "refund_amount": [1000.0, 900.0, 1000.0],
    })
    return sales, returns, products


def test_baseline_period_definitions(tiny):
    m = revenue_metrics(*tiny, B, BASELINE)
    assert m["gross_sales"] == 2000.0          # 2 x 1000; the other business's 10 x 200 is ignored
    assert m["discounts"] == 200.0
    assert m["net_sales"] == 1800.0
    assert m["refunds"] == 1000.0              # processed in March for a February sale
    assert m["net_realised_revenue"] == 800.0
    assert m["orders"] == 1 and m["units"] == 2
    assert m["avg_unit_price"] == 1000.0


def test_comparison_period_can_be_negative_after_refunds(tiny):
    m = revenue_metrics(*tiny, B, COMPARISON)
    assert (m["gross_sales"], m["net_sales"], m["refunds"]) == (500.0, 500.0, 900.0)
    assert m["net_realised_revenue"] == -400.0


def test_refunds_follow_the_category_and_channel_of_the_original_sale(tiny):
    dresses = revenue_metrics(*tiny, B, COMPARISON, category="Dresses")
    assert (dresses["net_sales"], dresses["refunds"], dresses["net_realised_revenue"]) == (0.0, 900.0, -900.0)
    online = revenue_metrics(*tiny, B, BASELINE, channel="online")
    assert (online["net_sales"], online["refunds"]) == (0.0, 1000.0)


def test_other_business_is_isolated(tiny):
    m = revenue_metrics(*tiny, OTHER, BASELINE)
    assert (m["gross_sales"], m["refunds"], m["net_realised_revenue"]) == (2000.0, 1000.0, 1000.0)


def test_overall_uses_net_realised_revenue_consistently(clean, truth):
    overall = truth["business_effects"]["overall"]
    assert overall["primary_revenue_metric"] == PRIMARY_REVENUE_METRIC == "net_realised_revenue"
    for name, text in REVENUE_DEFINITIONS.items():
        assert overall["definitions"][name] == text

    # Independent recalculation straight from the clean tables.
    sales, returns = clean["sales"], clean["returns"]
    for label in ("baseline", "comparison"):
        start, end = truth["measurement_periods"][label]
        s = sales[sales["order_date"].between(start, end)]
        r = returns[returns["return_date"].between(start, end)]
        recorded = overall[label]
        assert recorded["gross_sales"] == pytest.approx((s["unit_price"] * s["quantity"]).sum(), abs=0.01)
        assert recorded["net_sales"] == pytest.approx(s["net_amount"].sum(), abs=0.01)
        assert recorded["net_sales"] == pytest.approx(recorded["gross_sales"] - recorded["discounts"], abs=0.02)
        assert recorded["refunds"] == pytest.approx(r["refund_amount"].sum(), abs=0.01)
        assert recorded["net_realised_revenue"] == pytest.approx(
            recorded["net_sales"] - recorded["refunds"], abs=0.01)

    base, comp = overall["baseline"]["net_realised_revenue"], overall["comparison"]["net_realised_revenue"]
    assert overall["net_realised_revenue_change_pct"] == round((comp - base) / base * 100, 1)


def test_period_refunds_include_refunds_for_earlier_sales(clean, truth):
    """The convention matters in practice: some refunds in a period belong to earlier sales."""
    start, end = truth["measurement_periods"]["comparison"]
    r = clean["returns"].merge(clean["sales"][["business_id", "sale_id", "order_date"]],
                               on=["business_id", "sale_id"])
    in_period = r[r["return_date"].between(start, end)]
    earlier = in_period[in_period["order_date"] < start]
    assert len(earlier) > 0
    recorded = truth["business_effects"]["overall"]["comparison"]["refunds"]
    assert recorded == pytest.approx(in_period["refund_amount"].sum(), abs=0.01)


def test_every_reported_revenue_change_names_its_metric(truth):
    """No ambiguous 'revenue_*' keys: every revenue figure says which definition it uses."""
    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                assert not key.startswith("revenue"), key
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)
    walk(truth["business_effects"])


def test_documentation_lists_every_definition():
    text = (PROJECT_ROOT / "docs" / "metric-definitions.md").read_text(encoding="utf-8")
    for name in REVENUE_DEFINITIONS:
        assert f"`{name}`" in text, name
    assert "including refunds for sales from earlier periods" in text
