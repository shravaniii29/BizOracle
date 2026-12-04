"""S1: the dashboard service over the real analytics tools (pure Python, runs anywhere).

Every view must return exactly what the tools return for the same request (no KPI computed in the backend), invalid
requests must be ApiErrors with the tools' messages, and every response must be strict JSON."""

import json

import pytest

from analytics.tools import call_tool
from backend.app.errors import ApiError
from backend.app.services.dashboard import SUMMARY_KPIS, DashboardService, make_filters

MARCH = ("2026-03-01", "2026-03-31")


@pytest.fixture(scope="module")
def svc(rich_ds):
    return DashboardService(rich_ds)


def tool(ds, name, args):
    envelope = call_tool(ds, name, args)
    assert envelope["ok"], envelope
    return envelope


def strict_json(value):
    return json.loads(json.dumps(value, allow_nan=False))


def test_single_tool_views_equal_the_direct_tool_output(svc, rich_ds):
    start, end = MARCH
    assert svc.kpi("orders", start, end) == tool(rich_ds, "get_kpi", {"kpi_id": "orders", "start": start,
                                                                       "end": end})
    assert svc.trends("net_sales", "week", start, end, {"channel": "online"}) == tool(
        rich_ds, "get_trend", {"kpi_id": "net_sales", "start": start, "end": end, "granularity": "week",
                               "filters": {"channel": "online"}})
    assert svc.products("net_sales", 5, "asc", start, end) == tool(
        rich_ds, "rank", {"kpi_id": "net_sales", "dimension": "product_id", "start": start, "end": end,
                          "top_n": 5, "order": "asc"})
    assert svc.marketing(start, end) == tool(rich_ds, "marketing_efficiency", {"start": start, "end": end})
    assert svc.data_quality() == tool(rich_ds, "data_quality_context", {})


def test_composite_views_are_built_from_tool_envelopes(svc, rich_ds):
    start, end = MARCH
    cats = svc.categories("net_sales", start, end, {"channel": "online", "category": "Tops"})
    assert cats["ranking"] == tool(rich_ds, "rank", {"kpi_id": "net_sales", "dimension": "category", "start": start,
                                                     "end": end, "top_n": 50, "filters": {"channel": "online"}})
    assert cats["underperforming"] == tool(rich_ds, "underperforming_categories", {})
    customers = svc.customers(start, end)
    assert customers["activity"] == tool(rich_ds, "customer_activity", {"as_of": end})
    assert [c["data"] for c in customers["cards"]] == [
        tool(rich_ds, "get_kpi", {"kpi_id": k, "start": start, "end": end})
        for k in ("new_customers", "active_customers", "repeat_rate", "revenue_per_customer")]
    inventory = svc.inventory(start, end, {"category": "Tops", "channel": "online"})
    assert inventory["status"] == tool(rich_ds, "inventory_status", {"as_of": end, "filters": {"category": "Tops"}})
    returns = svc.returns(start, end)
    assert [c["kpi_id"] for c in returns["cards"]] == ["refund_ratio", "returned_units", "defective_rate",
                                                         "return_reason_mix"]
    assert returns["cards"][3]["data"] == tool(rich_ds, "get_kpi", {"kpi_id": "return_reason_mix", "start": start,
                                                                    "end": end})
    expenses = svc.expenses("2026-03")
    assert expenses["changes"] == tool(rich_ds, "expense_changes", {"month": "2026-03"})
    assert expenses["cards"][0]["data"] == tool(rich_ds, "get_kpi", {"kpi_id": "expense_by_category",
                                                                     "start": start, "end": end})


def test_the_summary_has_every_card_with_its_comparison(svc, rich_ds):
    start, end = MARCH
    summary = svc.summary(start, end)
    assert summary["previous_period"] == {"start": "2026-01-29", "end": "2026-02-28"}
    assert [c["kpi_id"] for c in summary["cards"]] == list(SUMMARY_KPIS)
    first = summary["cards"][0]
    assert first["available"] and first["data"] == tool(rich_ds, "get_kpi", {"kpi_id": "net_sales", "start": start,
                                                                             "end": end})
    assert first["comparison"]["data"] == tool(rich_ds, "compare_periods", {
        "kpi_id": "net_sales", "period_a": "2026-01-29..2026-02-28", "period_b": "2026-03-01..2026-03-31"})
    january = svc.summary("2026-01-01", "2026-01-31")
    assert january["previous_period"] is None
    assert january["cards"][0]["comparison"] == {"available": False, "reason": "no_previous_period",
                                                 "message": "the previous period of the same length starts before "
                                                            "the data window"}


def test_a_filter_a_kpi_does_not_take_marks_only_that_card(svc):
    summary = svc.summary(*MARCH, {"channel": "online"})
    by_id = {c["kpi_id"]: c for c in summary["cards"]}
    assert by_id["net_sales"]["available"] is True
    assert by_id["active_customers"] == {"kpi_id": "active_customers", "available": False,
                                         "reason": "not_applicable",
                                         "message": "active_customers cannot be filtered by channel"}


def test_defaults_cover_the_whole_data_window(svc, rich_ds):
    assert svc.period() == ("2026-01-01", "2026-06-30")
    assert svc.kpi("orders") == tool(rich_ds, "get_kpi", {"kpi_id": "orders", "start": "2026-01-01",
                                                           "end": "2026-06-30"})
    assert svc.expenses()["month"] == "2026-06" and svc.expenses(end="2026-04-15")["month"] == "2026-04"


@pytest.mark.parametrize("call, status, kind, parameter", [
    (lambda s: s.summary("2025-01-01", "2026-01-31"), 422, "invalid_parameter", "start"),
    (lambda s: s.summary("2026-03-31", "2026-03-01"), 422, "invalid_parameter", None),
    (lambda s: s.summary("March", None), 422, "invalid_parameter", "start"),
    (lambda s: s.summary(filters={"category": "Nope"}), 422, "invalid_parameter", "filters"),
    (lambda s: s.customers(filters={"channel": "fax"}), 422, "invalid_parameter", "filters"),
    (lambda s: s.kpi("nope"), 404, "unknown_kpi", "kpi_id"),
    (lambda s: s.trends(granularity="year"), 422, "invalid_parameter", "granularity"),
    (lambda s: s.trends("customer_status"), 422, "refused", "kpi_id"),
    (lambda s: s.products(top_n=99), 422, "invalid_parameter", "top_n"),
    (lambda s: s.products(order="up"), 422, "invalid_parameter", "order"),
    (lambda s: s.expenses(month="2026-13"), 422, "invalid_parameter", "month"),
    (lambda s: s.expenses(month="2025-12"), 422, None, None)])
def test_invalid_requests_are_api_errors(svc, call, status, kind, parameter):
    with pytest.raises(ApiError) as caught:
        call(svc)
    error = caught.value
    assert error.status == status and error.message
    if kind:
        assert error.type == kind
    if parameter:
        assert error.parameter == parameter
    assert error.envelope()["ok"] is False


def test_every_view_is_strict_json(svc):
    for value in (svc.meta(), svc.summary(*MARCH), svc.trends(), svc.categories(), svc.products(), svc.customers(),
                  svc.inventory(), svc.returns(), svc.expenses(), svc.marketing(), svc.data_quality()):
        assert strict_json(value) == value or strict_json(value)


def test_meta_lists_filters_and_the_catalogue(svc, rich_ds):
    meta = svc.meta()
    assert meta["window"] == {"start": "2026-01-01", "end": "2026-06-30"}
    assert meta["filters"]["category"] == list(rich_ds.vocabularies["category"])
    assert meta["filters"]["subcategory_by_category"]["Tops"][0] == "T-Shirt"
    assert len(meta["kpis"]) == 56 and meta["granularities"] == ["day", "week", "month"]


def test_make_filters_and_the_cache(svc):
    assert make_filters(" Tops ", "", None, "upi") == {"category": "Tops", "payment_method": "upi"}
    first = svc.kpi("units", *MARCH)
    assert svc.kpi("units", *MARCH) is first                      # served from the cache
    small = DashboardService(svc.ds, cache_size=2)
    small.kpi("units", *MARCH)
    small.kpi("orders", *MARCH)
    assert len(small._cache) == 2
