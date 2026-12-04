"""The tool contract (CP 3.3; catalogue §12 as amended by C-7, C-8, C-14): validation, equality with direct KPI
calls, contributions, composite tools, deterministic IDs and the structured errors of call_tool."""

from decimal import Decimal

import pytest

from analytics import periods as P
from analytics import tools as T
from analytics.catalogue import REGISTRY, SERIES_KPIS, compute, compute_series
from analytics.results import canonical_json
from tests.analytics.conftest import B, rich_tables, tiny_tables, write_dataset

REMOVED = ("top_decile_share", "cpm", "sell_through", "inventory_turnover", "cohort_revenue_per_acquired",
           "attributed_return_on_spend")
TOOL_NAMES = ("list_kpis", "get_kpi", "get_trend", "rank", "compare_periods", "underperforming_categories",
              "inventory_status", "customer_activity", "expense_changes", "marketing_efficiency",
              "data_quality_context")


def _error(out):
    assert out["ok"] is False, out
    return out["error"]


# ---------- tool table ----------

def test_the_eleven_tools_and_their_schemas():
    assert tuple(T.TOOLS) == TOOL_NAMES
    for tool in T.list_tools():
        for name, spec in tool["parameters"].items():
            assert {"type", "required", "description"} <= set(spec), (tool["name"], name)
    assert set(T.TOOLS["get_kpi"].parameters) == {"kpi_id", "start", "end", "filters", "params"}
    assert set(T.TOOLS["get_trend"].parameters) == {"kpi_id", "start", "end", "granularity", "filters", "params"}
    assert set(T.TOOLS["rank"].parameters) == {"kpi_id", "dimension", "start", "end", "top_n", "order", "filters",
                                                "params"}
    assert set(T.TOOLS["compare_periods"].parameters) == {"kpi_id", "period_a", "period_b", "by", "filters"}


def test_list_kpis_gives_parameters_with_choices_defaults_and_required(tiny):
    out = T.call_tool(tiny, "list_kpis", {})
    assert out["ok"] and out["result"]["count"] == len(REGISTRY) == 56
    entries = {e["kpi_id"]: e for e in out["result"]["kpis"]}
    assert not set(REMOVED) & set(entries)
    top = entries["top_products"]["params"]
    assert top["metric"]["choices"] == ["net_realised_revenue", "net_sales", "units"]
    assert top["top_n"] == {"choices": None, "default": 10, "required": False, "integer_range": [1, 50],
                            "validated": False}
    assert entries["recency_days"]["params"]["customer_id"]["required"] is True
    assert entries["days_of_cover"]["as_of"] is True and entries["days_of_cover"]["min_history_days"] == 27
    assert entries["expense_change"]["month_only"] == "refuse"


# ---------- validation: every invalid parameter is refused ----------

INVALID = [
    ("no_such_tool", {}, "unknown_tool", None),
    ("get_kpi", {"kpi_id": "nope", "start": "2026-05-01", "end": "2026-05-31"}, "unknown_kpi", "kpi_id"),
    ("get_kpi", {"kpi_id": "net_sales", "start": "2026-05-01", "end": "2026-05-31", "extra": 1},
     "unexpected_parameter", "extra"),
    ("get_kpi", {"kpi_id": "net_sales", "start": "2026-05-01"}, "missing_parameter", "end"),
    ("get_kpi", {"kpi_id": "net_sales", "start": "2026/05/01", "end": "2026-05-31"}, "invalid_parameter", "start"),
    ("get_kpi", {"kpi_id": "net_sales", "start": "2026-05-31", "end": "2026-05-01"}, "invalid_parameter", "start"),
    ("get_kpi", {"kpi_id": "net_sales", "start": "2025-12-31", "end": "2026-05-01"}, "invalid_parameter", "start"),
    ("get_kpi", {"kpi_id": "net_sales", "start": "2026-05-01", "end": "2026-07-01"}, "invalid_parameter", "end"),
    ("get_kpi", {"kpi_id": "net_sales", "start": 20260501, "end": "2026-05-31"}, "invalid_parameter", "start"),
    ("get_kpi", {"kpi_id": "units_per_order", "start": "2026-05-01", "end": "2026-05-31",
                 "filters": {"category": "Dresses"}}, "invalid_parameter", "filters"),
    ("get_kpi", {"kpi_id": "net_sales", "start": "2026-05-01", "end": "2026-05-31",
                 "filters": {"category": "dresses"}}, "invalid_parameter", "filters"),
    ("get_kpi", {"kpi_id": "net_sales", "start": "2026-05-01", "end": "2026-05-31",
                 "filters": {"colour": "red"}}, "invalid_parameter", "filters"),
    ("get_kpi", {"kpi_id": "net_sales", "start": "2026-05-01", "end": "2026-05-31", "params": {"top_n": 5}},
     "invalid_parameter", "params"),
    ("get_kpi", {"kpi_id": "top_products", "start": "2026-05-01", "end": "2026-05-31", "params": {"top_n": 51}},
     "invalid_parameter", "params"),
    ("get_kpi", {"kpi_id": "top_products", "start": "2026-05-01", "end": "2026-05-31", "params": {"top_n": 0}},
     "invalid_parameter", "params"),
    ("get_kpi", {"kpi_id": "recency_days", "start": "2026-06-30", "end": "2026-06-30"}, "invalid_parameter",
     "params"),
    ("get_kpi", {"kpi_id": "days_of_cover", "start": "2026-06-01", "end": "2026-06-30"}, "refused", "end"),
    ("get_kpi", {"kpi_id": "days_of_cover", "start": "2026-01-05", "end": "2026-01-05"}, "refused", "start"),
    ("get_kpi", {"kpi_id": "expense_change", "start": "2026-05-01", "end": "2026-05-20"}, "refused", "start"),
    ("get_kpi", {"kpi_id": "net_sales", "start": "2026-05-01", "end": "2026-05-31", "filters": "category"},
     "invalid_parameter", "filters"),
    ("get_trend", {"kpi_id": "net_sales", "start": "2026-04-01", "end": "2026-05-31", "granularity": "year"},
     "invalid_parameter", "granularity"),
    ("get_trend", {"kpi_id": "days_of_cover", "start": "2026-04-01", "end": "2026-05-31", "granularity": "month"},
     "refused", "kpi_id"),
    ("get_trend", {"kpi_id": "top_products", "start": "2026-04-01", "end": "2026-05-31", "granularity": "month"},
     "refused", "kpi_id"),
    ("get_trend", {"kpi_id": "expense_by_category", "start": "2026-04-01", "end": "2026-05-31",
                   "granularity": "week"}, "refused", "kpi_id"),
    ("get_trend", {"kpi_id": "opex", "start": "2026-04-10", "end": "2026-05-31", "granularity": "month"},
     "ok", None),
    ("rank", {"kpi_id": "net_sales", "dimension": "colour", "start": "2026-05-01", "end": "2026-05-31"},
     "invalid_parameter", "dimension"),
    ("rank", {"kpi_id": "units_per_order", "dimension": "category", "start": "2026-05-01", "end": "2026-05-31"},
     "invalid_parameter", "dimension"),
    ("rank", {"kpi_id": "net_sales", "dimension": "category", "start": "2026-05-01", "end": "2026-05-31",
              "filters": {"category": "Dresses"}}, "invalid_parameter", "filters"),
    ("rank", {"kpi_id": "net_sales", "dimension": "category", "start": "2026-05-01", "end": "2026-05-31",
              "top_n": 0}, "invalid_parameter", "top_n"),
    ("rank", {"kpi_id": "net_sales", "dimension": "category", "start": "2026-05-01", "end": "2026-05-31",
              "top_n": 51}, "invalid_parameter", "top_n"),
    ("rank", {"kpi_id": "net_sales", "dimension": "category", "start": "2026-05-01", "end": "2026-05-31",
              "top_n": True}, "invalid_parameter", "top_n"),
    ("rank", {"kpi_id": "net_sales", "dimension": "category", "start": "2026-05-01", "end": "2026-05-31",
              "top_n": "5"}, "invalid_parameter", "top_n"),
    ("rank", {"kpi_id": "net_sales", "dimension": "category", "start": "2026-05-01", "end": "2026-05-31",
              "order": "up"}, "invalid_parameter", "order"),
    ("rank", {"kpi_id": "top_products", "dimension": "category", "start": "2026-05-01", "end": "2026-05-31"},
     "refused", "kpi_id"),
    ("compare_periods", {"kpi_id": "aov", "period_a": "2026-04", "period_b": "2026-05", "by": "category"},
     "refused", "by"),
    ("compare_periods", {"kpi_id": "orders", "period_a": "2026-04", "period_b": "2026-05", "by": "category"},
     "refused", "by"),
    ("compare_periods", {"kpi_id": "net_sales", "period_a": "2026-04", "period_b": "2026-05",
                         "by": "acquisition_channel"}, "invalid_parameter", "by"),
    ("compare_periods", {"kpi_id": "net_sales", "period_a": "2026-04", "period_b": "2026-05", "by": "category",
                         "filters": {"category": "Tops"}}, "invalid_parameter", "filters"),
    ("compare_periods", {"kpi_id": "net_sales", "period_a": "2026-13", "period_b": "2026-05"},
     "invalid_parameter", "period_a"),
    ("compare_periods", {"kpi_id": "net_sales", "period_a": "2026-04", "period_b": "2026-W99"},
     "invalid_parameter", "period_b"),
    ("compare_periods", {"kpi_id": "recency_days", "period_a": "2026-06-01", "period_b": "2026-06-30"},
     "refused", "kpi_id"),
    ("compare_periods", {"kpi_id": "net_sales", "period_a": "2026-04", "period_b": "2026-05", "params": {}},
     "unexpected_parameter", "params"),
    ("inventory_status", {"as_of": "2026-01-10"}, "refused", "as_of"),
    ("inventory_status", {"as_of": "2026-07-01"}, "invalid_parameter", "as_of"),
    ("inventory_status", {"filters": {"channel": "online"}}, "invalid_parameter", "filters"),
    ("customer_activity", {"as_of": "2026-02-01"}, "refused", "as_of"),
    ("customer_activity", {"top_n": 5}, "unexpected_parameter", "top_n"),
    ("expense_changes", {"month": "2026-5"}, "invalid_parameter", "month"),
    ("expense_changes", {"month": "2026-07"}, "invalid_parameter", "month"),
    ("expense_changes", {}, "missing_parameter", "month"),
    ("marketing_efficiency", {"start": "2026-05-01", "end": "2026-05-31", "filters": {}}, "unexpected_parameter",
     "filters"),
    ("data_quality_context", {"dataset": "orders"}, "invalid_parameter", "dataset"),
    ("data_quality_context", {"start": "2026-05-01"}, "missing_parameter", "end"),
]


@pytest.mark.parametrize("name, arguments, error_type, parameter", INVALID,
                         ids=[f"{i}-{c[0]}" for i, c in enumerate(INVALID)])
def test_invalid_requests_are_refused_with_a_structured_error(tiny, name, arguments, error_type, parameter):
    out = T.call_tool(tiny, name, arguments)
    if error_type == "ok":
        assert out["ok"] is True
        return
    error = _error(out)
    assert error["type"] == error_type, error
    assert error["parameter"] == parameter, error
    assert error["message"]


@pytest.mark.parametrize("kpi_id", REMOVED)
def test_removed_kpis_are_unknown_to_every_kpi_tool(tiny, kpi_id):
    for name, arguments in (("get_kpi", {"start": "2026-05-01", "end": "2026-05-31"}),
                            ("get_trend", {"start": "2026-05-01", "end": "2026-05-31", "granularity": "week"}),
                            ("rank", {"dimension": "category", "start": "2026-05-01", "end": "2026-05-31"}),
                            ("compare_periods", {"period_a": "2026-04", "period_b": "2026-05"})):
        assert _error(T.call_tool(tiny, name, {"kpi_id": kpi_id, **arguments}))["type"] == "unknown_kpi"


def test_direct_functions_raise_instead_of_returning_errors(tiny):
    with pytest.raises(T.ToolRequestError):
        T.get_kpi(tiny, "net_sales", "2026-05-31", "2026-05-01")
    with pytest.raises(KeyError):
        T.get_kpi(tiny, "cpm", "2026-05-01", "2026-05-31")


def test_a_bug_is_not_turned_into_a_tool_error(tiny, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("bug")
    monkeypatch.setattr(T, "compute", broken)
    with pytest.raises(RuntimeError, match="bug"):
        T.call_tool(tiny, "get_kpi", {"kpi_id": "net_sales", "start": "2026-05-01", "end": "2026-05-31"})


# ---------- tool output equals direct KPI calls ----------

def _direct_period(ds, definition):
    if definition.kpi_id == "underperforming_categories":
        return None
    return P.day(ds.window[1], ds.window) if definition.as_of else P.month("2026-05", ds.window)


def test_get_kpi_equals_compute_for_every_kpi(pipeline_ds):
    ds = pipeline_ds
    customer = ds.table("customers")["customer_id"].iloc[0]
    for kpi_id, definition in REGISTRY.items():
        if kpi_id == "underperforming_categories":
            out = T.underperforming_categories(ds)
            window = P.make_range(ds.window[0], ds.window[1], ds.window)
            assert out["result"] == compute(ds, kpi_id, window).to_dict()
            continue
        period = _direct_period(ds, definition)
        params = {"customer_id": customer} if kpi_id == "recency_days" else {}
        out = T.call_tool(ds, "get_kpi", {"kpi_id": kpi_id, "start": period.start.isoformat(),
                                          "end": period.end.isoformat(), "params": params})
        assert out["ok"], out
        direct = compute(ds, kpi_id, period, {}, **params).to_dict()
        assert out["result"] == direct, kpi_id
        assert out["result_ids"] == [direct["result_id"]]


@pytest.mark.parametrize("start, end, granularity, label", [
    ("2026-05-01", "2026-05-31", "month", "2026-05"),
    ("2026-05-04", "2026-05-10", "week", "2026-W19"),
    ("2026-05-04", "2026-05-04", "day", "2026-05-04"),
    ("2026-05-04", "2026-05-11", "range", "2026-05-04..2026-05-11"),
    ("2026-01-01", "2026-01-04", "range", "2026-01-01..2026-01-04"),        # the clipped first ISO week
])
def test_dates_get_their_canonical_period(tiny, start, end, granularity, label):
    period = T._period(tiny, start, end)
    assert (period.granularity, period.label) == (granularity, label)
    assert (period.start.isoformat(), period.end.isoformat()) == (start, end)


def test_a_month_asked_as_dates_is_the_month(tiny):
    out = T.get_kpi(tiny, "revenue_growth", "2026-05-01", "2026-05-31")
    assert out["result"] == compute(tiny, "revenue_growth", P.month("2026-05", tiny.window)).to_dict()


def test_trend_fast_path_equals_the_per_bucket_path(pipeline_ds):
    ds = pipeline_ds
    period = T._period(ds, "2026-03-04", "2026-05-12")
    for granularity in ("week", "month"):
        buckets = P.buckets(period, granularity, ds.window)
        for kpi_id in SERIES_KPIS:
            definition = REGISTRY[kpi_id]
            fast = T.get_trend(ds, kpi_id, "2026-03-04", "2026-05-12", granularity)["result"]
            slow = T.trend_by_bucket(ds, definition, period, buckets, granularity, {}, {}, {})
            assert [(p["period"], p["value"], p["status"]) for p in fast["points"]] == \
                   [(p["period"], p["value"], p["status"]) for p in slow["points"]], (kpi_id, granularity)
            assert fast == compute_series(ds, kpi_id, period, granularity).to_dict()
        complete = [p["period"]["complete"] for p in fast["points"]]
        assert complete[0] is False and complete[-1] is False and all(complete[1:-1])


def test_trend_of_other_kpis_is_one_compute_call_per_bucket(tiny):
    out = T.get_trend(tiny, "returned_units", "2026-02-01", "2026-05-31", "month")
    points = out["result"]["points"]
    for point in points:
        bucket = P.month(point["period"]["label"], tiny.window)
        direct = compute(tiny, "returned_units", bucket)
        assert (point["value"], point["result_id"]) == (direct.value, direct.result_id)
    assert [p["value"] for p in points] == [0, 2, 0, 1]
    assert set(out["result_ids"]) >= {p["result_id"] for p in points}


@pytest.mark.parametrize("kpi_id, dimension, filters", [
    ("net_sales", "category", {}), ("net_realised_revenue", "channel", {}), ("units", "payment_method", {}),
    ("refunds", "subcategory", {"category": "Dresses"}), ("gross_sales", "product_id", {"channel": "online"}),
    ("avg_unit_price", "category", {}),
])
def test_rank_fast_path_equals_filtered_compute_calls(pipeline_ds, kpi_id, dimension, filters):
    ds = pipeline_ds
    out = T.rank(ds, kpi_id, dimension, "2026-04-01", "2026-05-31", top_n=50, filters=filters)
    assert out["result"]["details"]["path"] == "core_by_member"
    period = T._period(ds, "2026-04-01", "2026-05-31")
    for row in out["result"]["rows"]:
        assert row["value"] == compute(ds, kpi_id, period, {**filters, dimension: row["member"]}).value
    values = [r["value"] for r in out["result"]["rows"]]
    assert values == sorted(values, reverse=True)


def test_rank_slow_path_cites_each_member(pipeline_ds):
    ds = pipeline_ds
    out = T.rank(ds, "gross_margin", "category", "2026-05-01", "2026-05-31", top_n=3, order="asc")
    result = out["result"]
    assert result["details"]["path"] == "compute_per_member" and len(result["rows"]) == 3
    period = P.month("2026-05", ds.window)
    for row in result["rows"]:
        direct = compute(ds, "gross_margin", period, {"category": row["member"]})
        assert (row["value"], row["result_id"]) == (direct.value, direct.result_id)
    assert [r["value"] for r in result["rows"]] == sorted(r["value"] for r in result["rows"])


def test_rank_ties_undefined_members_and_impossible_members(tiny):
    out = T.rank(tiny, "returned_units", "category", "2026-04-01", "2026-04-30", top_n=50)
    rows = out["result"]["rows"]
    assert all(r["value"] == 0 for r in rows)
    assert [r["member"] for r in rows] == sorted(r["member"] for r in rows)        # ties: by member
    undefined = T.rank(tiny, "avg_unit_price", "product_id", "2026-04-01", "2026-04-30")["result"]
    assert undefined["rows"] == [] and undefined["status"] == "undefined"
    assert [m["member"] for m in undefined["details"]["undefined_members"]] == ["P0001", "P0002", "P0003"]
    dresses = T.rank(tiny, "net_sales", "product_id", "2026-03-01", "2026-03-31", filters={"category": "Dresses"})
    assert [r["member"] for r in dresses["result"]["rows"]] == ["P0003", "P0001"]


# ---------- compare_periods ----------

def test_compare_periods_values_change_and_growth_rules(tiny):
    out = T.compare_periods(tiny, "net_sales", "2026-03", "2026-05")["result"]
    assert (out["period_a"]["value"], out["period_b"]["value"], out["change"]) == (8300.0, 450.0, -7850.0)
    assert out["percent_change"] == pytest.approx(-7850 / 8300)
    zero = T.compare_periods(tiny, "net_sales", "2026-04", "2026-05")["result"]
    assert (zero["percent_change"], zero["percent_change_reason"]) == (None, "base_zero")
    negative = T.compare_periods(tiny, "net_realised_revenue", "2026-05", "2026-06")["result"]
    assert negative["period_a"]["value"] == -450.0
    assert (negative["percent_change"], negative["percent_change_reason"]) == (None, "base_negative")
    rate = T.compare_periods(tiny, "discount_rate", "2026-03", "2026-05")["result"]
    assert rate["percent_change"] is None and rate["percent_change_reason"] == "rate_kpi_use_change_in_points"
    assert rate["change"] == pytest.approx(50 / 500 - 200 / 8500)


def test_compare_periods_with_filters_and_label_forms(tiny):
    filtered = T.compare_periods(tiny, "net_sales", "2026-03-01..2026-03-31", "2026-05", filters={"channel": "online"})
    assert filtered["result"]["period_a"]["value"] == 6000.0
    assert filtered["request"]["period_a"]["label"] == "2026-03"                    # canonical: the month
    week = T.compare_periods(tiny, "units", "2026-W11", "2026-03-15")["result"]
    assert (week["period_a"]["value"], week["period_b"]["value"]) == (6, 3)


def _sum_check(contributions, change, unit):
    exact = Decimal if unit == "₹" else int
    total = sum(exact(str(m["change"])) for m in contributions["members"]) + exact(str(contributions["rounding"]))
    assert total == exact(str(change)), (total, change)
    return total


@pytest.fixture
def rich(tmp_path):
    from analytics.data import load_dataset
    from pipeline.quality import clean_log as L
    return load_dataset(B, write_dataset(tmp_path / "data", rich_tables()), L.PickleTableFormat())


def _check_contributions(ds, kpi_id, by):
    definition = REGISTRY[kpi_id]
    out = T.compare_periods(ds, kpi_id, "2026-03", "2026-04", by=by)["result"]
    contributions = out["contributions"]
    _sum_check(contributions, out["change"], definition.unit)
    assert abs(contributions["rounding"]) <= 0.01 * len(contributions["members"])
    assert {m["member"] for m in contributions["members"]} == set(T._members(ds, by, {}))
    return out


def test_contributions_sum_exactly_to_the_change_for_every_additive_kpi(rich):
    """Every additive KPI along every dimension it accepts, on small data where each has non-zero values."""
    checked = 0
    for kpi_id in T.ADDITIVE_KPIS:
        for by in REGISTRY[kpi_id].dimensions:
            if by in T.RANK_DIMENSIONS:
                out = _check_contributions(rich, kpi_id, by)
                assert out["period_a"]["value"] or out["period_b"]["value"], kpi_id      # a real test, not 0 = 0
                checked += 1
    assert checked >= 40


@pytest.mark.parametrize("kpi_id, by", [
    ("net_realised_revenue", "category"), ("net_sales", "subcategory"), ("refunds", "channel"),
    ("units", "payment_method"), ("gross_sales", "product_id"), ("cogs", "category"), ("spend", "marketing_channel"),
])
def test_contributions_on_generated_data(pipeline_ds, kpi_id, by):
    """The same identity on realistic data: core KPIs on member partitions, and two KPIs computed per member."""
    _check_contributions(pipeline_ds, kpi_id, by)


def test_contributions_with_the_unknown_member_and_counts(tiny):
    out = T.compare_periods(tiny, "net_sales", "2026-03", "2026-05", by="subcategory")["result"]
    members = {m["member"]: m["change"] for m in out["contributions"]["members"]}
    assert members["unknown"] == -50.0 and members["Midi Dress"] == -1800.0 and members["Maxi Dress"] == -6000.0
    assert out["contributions"]["rounding"] == 0.0
    units = T.compare_periods(tiny, "units", "2026-03", "2026-05", by="channel")["result"]
    assert {m["member"]: m["change"] for m in units["contributions"]["members"]} == {"store": -3, "online": -2}
    assert units["contributions"]["rounding"] == 0


def test_an_incomplete_partition_is_an_internal_error(tiny, monkeypatch):
    real = T.member_values
    calls = []

    def lossy(ds, definition, period, filters, dimension, members, params):
        out = real(ds, definition, period, filters, dimension, members, params)
        calls.append(period)
        if len(calls) == 1:                                   # period_a only: the members no longer add up
            out[members[0]] = {**out[members[0]], "value": out[members[0]]["value"] + 5}
        return out
    monkeypatch.setattr(T, "member_values", lossy)
    with pytest.raises(RuntimeError, match="partition is incomplete"):
        T.compare_periods(tiny, "net_sales", "2026-03", "2026-05", by="channel")


# ---------- composite tools ----------

def test_marketing_efficiency_returns_only_the_c7_figures(pipeline_ds):
    out = T.marketing_efficiency(pipeline_ds, "2026-04-01", "2026-05-31")["result"]
    assert out["label"] == "acquisition-channel attribution"
    assert [c["channel"] for c in out["channels"]] == ["all", "paid_social", "search_ads", "email", "influencer"]
    for row in out["channels"]:
        assert set(row) == {"channel", "ctr", "cpc", "attributed_cac", "cohort_revenue_30d"}
    assert {r["kpi_id"] for r in out["results"]} == {"ctr", "cpc", "attributed_cac", "cohort_revenue_30d"}
    assert not {r["kpi_id"] for r in out["results"]} & set(REMOVED)
    assert all("not roas" in " ".join(r["labels"]).lower() for r in out["results"] if r["kpi_id"] == "attributed_cac")


def test_inventory_and_customer_tools_default_to_the_data_end(pipeline_ds):
    ds = pipeline_ds
    inventory = T.inventory_status(ds)
    assert inventory["request"]["as_of"] == "2026-06-30"
    assert [r["kpi_id"] for r in inventory["result"]["results"]] == ["below_reorder", "shortage_list",
                                                                    "days_of_cover"]
    end = P.day(ds.window[1], ds.window)
    assert inventory["result"]["results"][2] == compute(ds, "days_of_cover", end).to_dict()
    customers = T.customer_activity(ds)["result"]
    inactive = compute(ds, "inactive_customers", end, top_n=100).to_dict()
    assert customers["results"][1] == inactive
    assert customers["inactive_total"] == inactive["members_total"]
    assert customers["inactive_listed"] == min(100, inactive["members_total"]) and customers["inactive_cap"] == 100
    assert sum(customers["status_counts"].values()) == compute(ds, "customer_status", end).to_dict()["counts"][
        "population"]
    filtered = T.inventory_status(ds, "2026-05-31", {"category": "Dresses"})
    assert all(r["filters"] == {"category": "Dresses"} for r in filtered["result"]["results"])


def test_expense_changes_and_underperformers(pipeline_ds):
    ds = pipeline_ds
    out = T.expense_changes(ds, "2026-05")["result"]
    may = P.month("2026-05", ds.window)
    assert out["results"] == [compute(ds, "expense_change", may).to_dict(),
                              compute(ds, "rising_expenses", may).to_dict()]


def test_data_quality_context_for_every_dataset(tiny, pipeline_ds):
    out = T.data_quality_context(pipeline_ds)["result"]
    assert out["validation_gate"] == pipeline_ds.gate and out["warnings"] == pipeline_ds.warnings
    assert out["checks"] and all({"severity", "failed"} <= set(c) for c in out["checks"].values())
    for dataset in out["datasets"]:
        one = T.data_quality_context(pipeline_ds, dataset, "2026-05-01", "2026-05-31")["result"]
        assert one["datasets"] == [dataset] and "quarantined_excluded" in one["coverage"]
    assert T.data_quality_context(tiny)["result"]["checks"] == {}


# ---------- IDs and determinism ----------

def test_same_request_same_bytes_and_ids(tiny):
    a = T.call_tool(tiny, "rank", {"kpi_id": "net_sales", "dimension": "category", "start": "2026-03-01",
                                   "end": "2026-03-31", "filters": {"channel": "online", "payment_method": "card"}})
    b = T.call_tool(tiny, "rank", {"filters": {"payment_method": "card", "channel": "online"}, "end": "2026-03-31",
                                   "start": "2026-03-01", "dimension": "category", "kpi_id": "net_sales"})
    assert canonical_json(a) == canonical_json(b)
    c = T.call_tool(tiny, "rank", {"kpi_id": "net_sales", "dimension": "category", "start": "2026-03-01",
                                   "end": "2026-03-31", "top_n": 3})
    assert a["tool_id"] != c["tool_id"] and a["tool_id"].startswith("tool:") and len(a["tool_id"]) == 21
    assert a["result"]["result_id"] != c["result"]["result_id"]


def test_rank_ids_never_collide_with_kpi_ids(tiny):
    ranked = T.rank(tiny, "net_sales", "category", "2026-03-01", "2026-03-31")["result"]["result_id"]
    plain = compute(tiny, "net_sales", P.month("2026-03", tiny.window)).result_id
    assert ranked != plain


def test_envelopes_list_every_inner_result_id(pipeline_ds):
    out = T.compare_periods(pipeline_ds, "cogs", "2026-04", "2026-05", by="category")
    inner = {out["result"]["period_a"]["result_id"], out["result"]["period_b"]["result_id"]}
    inner |= {m["result_id_a"] for m in out["result"]["contributions"]["members"]}
    assert inner <= set(out["result_ids"])


def test_tools_read_no_files(tiny, monkeypatch):
    """After load, the tools work in memory (the audit-hook isolation test checks this in a subprocess too)."""
    import builtins
    opened = []
    real_open = builtins.open
    monkeypatch.setattr(builtins, "open", lambda *a, **k: opened.append(a[0]) or real_open(*a, **k))
    for name, arguments in (("get_kpi", {"kpi_id": "net_sales", "start": "2026-03-01", "end": "2026-03-31"}),
                            ("compare_periods", {"kpi_id": "units", "period_a": "2026-03", "period_b": "2026-05",
                                                 "by": "category"}),
                            ("data_quality_context", {})):
        assert T.call_tool(tiny, name, arguments)["ok"]
    assert opened == []


def test_rank_by_marketing_and_acquisition_channel(tmp_path):
    tables = tiny_tables()
    tables["marketing"] = [
        {"spend_id": "M0001", "spend_date": "2026-03-02", "channel": "email", "campaign": "spring_email",
         "spend": 100.0, "impressions": 1000, "clicks": 10},
        {"spend_id": "M0002", "spend_date": "2026-03-03", "channel": "paid_social", "campaign": "spring_social",
         "spend": 300.0, "impressions": 3000, "clicks": 60}]
    ds_dir = write_dataset(tmp_path / "data", tables)
    from analytics.data import load_dataset
    from pipeline.quality import clean_log as L
    ds = load_dataset(B, ds_dir, L.PickleTableFormat())
    out = T.rank(ds, "spend", "marketing_channel", "2026-03-01", "2026-03-31")["result"]
    assert [(r["member"], r["value"]) for r in out["rows"]][:2] == [("paid_social", 300.0), ("email", 100.0)]
    change = T.compare_periods(ds, "clicks", "2026-02", "2026-03", by="marketing_channel")["result"]
    assert change["change"] == 70 and _sum_check(change["contributions"], 70, "count") == 70
