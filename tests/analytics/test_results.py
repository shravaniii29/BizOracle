"""Result objects (deterministic result_id, JSON safety, display rounding) and the catalogue registry
(formula and unit text identical to docs/stage-3-kpi-catalogue.md; request validation)."""

import json

import numpy as np
import pytest

from analytics import periods as P
from analytics.catalogue import (REGISTRY, InvalidRequestError, UnknownKPIError, compute, compute_series,
                                 get_definition)
from analytics.results import KPIResult, canonical_json, format_value, json_safe, make_result_id
from core.paths import PROJECT_ROOT

FP = {"contract_version": "1.2.0", "inputs_sha256": {"processed/sales": "a" * 64}, "digest": "b" * 64}
PARAMS = {"period": {"start": "2026-03-01", "end": "2026-03-31"}, "filters": {"category": "Dresses"}}


# ---------- result_id ----------

def test_result_id_is_deterministic_and_well_formed():
    rid = make_result_id("net_sales", PARAMS, FP)
    assert rid == make_result_id("net_sales", json.loads(json.dumps(PARAMS)), dict(FP))
    assert rid.startswith("kpi:") and len(rid) == 20 and int(rid[4:], 16) >= 0


def test_result_id_changes_with_every_input():
    base = make_result_id("net_sales", PARAMS, FP)
    assert make_result_id("gross_sales", PARAMS, FP) != base
    assert make_result_id("net_sales", {**PARAMS, "filters": {"category": "Tops"}}, FP) != base
    assert make_result_id("net_sales", {**PARAMS, "top_n": 5}, FP) != base
    assert make_result_id("net_sales", PARAMS, {**FP, "digest": "c" * 64}) != base


def test_result_id_ignores_key_order():
    a = {"filters": {"channel": "online", "category": "Dresses"}, "period": {"end": "x", "start": "y"}}
    b = {"period": {"start": "y", "end": "x"}, "filters": {"category": "Dresses", "channel": "online"}}
    assert make_result_id("net_sales", a, FP) == make_result_id("net_sales", b, FP)


def test_same_request_same_id_on_real_results(tiny):
    march = P.month("2026-03", tiny.window)
    a = compute(tiny, "net_sales", march, {"channel": "online", "category": "Dresses"})
    b = compute(tiny, "net_sales", march, {"category": "Dresses", "channel": "online"})
    c = compute(tiny, "net_sales", P.month("2026-04", tiny.window), {"category": "Dresses", "channel": "online"})
    assert a.result_id == b.result_id != c.result_id
    assert a.filters == {"category": "Dresses", "channel": "online"}


# ---------- serialisation ----------

def test_json_safe_values():
    assert json_safe({"a": float("nan"), "b": float("inf"), "c": np.int64(3), "d": np.float64(1.5),
                      "e": (1, 2), "f": np.bool_(True)}) == {"a": None, "b": None, "c": 3, "d": 1.5, "e": [1, 2],
                                                             "f": True}
    assert canonical_json({"b": 1, "a": "₹"}) == '{"a":"₹","b":1}'


def test_results_serialise_to_plain_json(tiny):
    march = P.month("2026-03", tiny.window)
    for kpi_id, params in (("net_sales", {}), ("top_products", {"top_n": 2}), ("return_reason_mix", {})):
        d = compute(tiny, kpi_id, march, **params).to_dict()
        text = json.dumps(d, allow_nan=False)
        assert json.loads(text)["result_id"] == d["result_id"]
        for field in ("kpi_id", "name", "formula", "unit", "period", "filters", "status", "counts", "coverage",
                      "labels", "data_fingerprint"):
            assert field in d
    s = compute_series(tiny, "net_sales", P.make_range("2026-02-01", "2026-03-31", tiny.window), "month").to_dict()
    assert s["result_type"] == "series" and [p["value"] for p in s["points"]] == [1000.0, 8300.0]


def test_status_must_be_known():
    with pytest.raises(ValueError):
        KPIResult("kpi:0", "x", "x", "x", "₹", {}, {}, {}, "maybe", None, {}, {}, (), {})


def test_display_rounding_only_at_display():
    assert format_value(1234.5, "₹") == "₹1,234.50"
    assert format_value(0.08765, "fraction") == "8.8%"
    assert format_value(12345, "count") == "12,345"
    assert format_value(None, "₹") == "-"


# ---------- the registry matches the catalogue document ----------

CP31_KPIS = ("gross_sales", "discounts", "net_sales", "refunds", "net_realised_revenue", "orders", "units",
             "avg_unit_price", "discount_rate", "aov", "units_per_order", "avg_selling_price", "revenue_growth",
             "revenue_share", "top_products", "refund_ratio", "returned_units", "cohort_return_rate",
             "return_reason_mix", "defective_rate", "restockable_returned_units")


def _catalogue_rows():
    text = (PROJECT_ROOT / "docs" / "stage-3-kpi-catalogue.md").read_text(encoding="utf-8")
    rows = {}
    for section in ("## 4.", "## 5."):
        part = text.split(section)[1].split("\n## ")[0]
        for line in part.splitlines():
            if line.startswith("| `") or line.startswith("| **`"):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                kpi_id = cells[0].replace("*", "").split("`")[1]
                rows[kpi_id] = {"formula": cells[1], "unit": cells[2],
                                "dimensions": cells[3] if section == "## 4." else None}
    return rows


def test_every_cp31_catalogue_kpi_is_registered_with_the_document_text():
    rows = _catalogue_rows()
    assert set(rows) == set(CP31_KPIS)
    for kpi_id in CP31_KPIS:
        definition = get_definition(kpi_id)
        assert definition.formula == rows[kpi_id]["formula"], kpi_id
        assert definition.unit == rows[kpi_id]["unit"], kpi_id
    assert "underperforming_categories" in REGISTRY


def test_explicit_dimensions_match_the_document():
    rows = _catalogue_rows()
    as_named = {"product": "product_id"}
    for kpi_id in ("gross_sales", "units_per_order"):
        names = tuple(as_named.get(d.strip(), d.strip()) for d in rows[kpi_id]["dimensions"].split(","))
        assert get_definition(kpi_id).dimensions == names, kpi_id
    assert set(get_definition("aov").dimensions) == {"channel", "payment_method", "category"}
    assert get_definition("top_products").dimensions == ()


def test_as_above_is_read_literally():
    """'as above' means the row directly above: avg_selling_price and revenue_growth follow units_per_order."""
    rows = _catalogue_rows()
    order = list(rows)
    for kpi_id in ("avg_selling_price", "revenue_growth"):
        assert rows[kpi_id]["dimensions"] == "as above"
        assert order[order.index(kpi_id) - 1] in ("units_per_order", "avg_selling_price")
        assert get_definition(kpi_id).dimensions == ("channel",) == get_definition("units_per_order").dimensions


# ---------- request validation ----------

def test_unknown_kpi(tiny):
    with pytest.raises(UnknownKPIError):
        compute(tiny, "revenue", P.month("2026-03", tiny.window))


@pytest.mark.parametrize("kpi_id, filters, params, fragment", [
    ("net_sales", {"category": "dresses"}, {}, "invalid value"),                 # exact values only
    ("net_sales", {"category": "Dress"}, {}, "invalid value"),                   # aliases are not accepted
    ("net_sales", {"colour": "red"}, {}, "unknown filter"),
    ("units_per_order", {"category": "Dresses"}, {}, "does not accept"),
    ("avg_selling_price", {"category": "Dresses"}, {}, "does not accept"),
    ("avg_selling_price", {"payment_method": "upi"}, {}, "does not accept"),
    ("revenue_growth", {"category": "Dresses"}, {}, "does not accept"),
    ("revenue_growth", {"product_id": "P0001"}, {}, "does not accept"),
    ("net_sales", {"category": "Tops", "subcategory": "Midi Dress"}, {}, "does not belong"),
    ("net_sales", {"product_id": "P9999"}, {}, "invalid value"),
    ("top_products", {}, {"top_n": 51}, "invalid top_n"),
    ("top_products", {}, {"top_n": 0}, "invalid top_n"),
    ("top_products", {}, {"top_n": True}, "invalid top_n"),
    ("top_products", {}, {"metric": "orders"}, "invalid metric"),
    ("top_products", {"channel": "online"}, {}, "does not accept"),
    ("revenue_share", {}, {"metric": "orders"}, "invalid metric"),                # not additive (P-10)
    ("revenue_share", {"category": "Dresses"}, {"dimension": "category"}, "cannot also filter"),
    ("net_sales", {}, {"top_n": 3}, "has no parameter"),
    ("underperforming_categories", {}, {"as_of": "2026-05-31"}, "only as of the data end"),
])
def test_invalid_requests_are_refused(tiny, kpi_id, filters, params, fragment):
    with pytest.raises(InvalidRequestError) as error:
        compute(tiny, kpi_id, P.month("2026-03", tiny.window), filters, **params)
    assert fragment in str(error.value)


def test_unknown_values_select_approved_empty_values(tiny):
    march = P.month("2026-03", tiny.window)
    assert compute(tiny, "net_sales", march, {"payment_method": "unknown"}).value == 6000.0
    assert compute(tiny, "net_sales", march, {"subcategory": "unknown"}).value == 500.0


def test_series_only_for_revenue_kpis(tiny):
    with pytest.raises(InvalidRequestError):
        compute_series(tiny, "cohort_return_rate", P.month("2026-03", tiny.window), "day")
