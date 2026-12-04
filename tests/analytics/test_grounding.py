"""check_grounding (CP 3.3; catalogue §12 grounding rules, C-15; decisions G-1 to G-5).

Most cases use small hand-made result dicts so each formatting rule is visible; the typed-harvest test runs every
KPI and tool on generated data. The scope tests pin the documented limitation: the check verifies numerical
support only, not semantic correctness or relevance, and reports where each number was found.
"""

import pytest

from analytics import periods as P
from analytics import tools as T
from analytics.catalogue import REGISTRY, compute
from analytics.grounding import check_grounding, untyped_leaves

PERIOD = {"start": "2026-05-01", "end": "2026-05-31", "granularity": "month", "label": "2026-05", "complete": True}


def result(rid, unit, value, kpi_id="x", **extra):
    return {"result_type": "kpi", "result_id": rid, "kpi_id": kpi_id, "unit": unit, "value": value,
            "period": PERIOD, **extra}


NET_SALES = result("kpi:" + "a" * 16, "₹", 439318238.30, "net_sales")
REFUND_RATIO = result("kpi:" + "b" * 16, "fraction", 0.08756, "refund_ratio")
ORDERS = result("kpi:" + "c" * 16, "count", 1234567, "orders")
COVER_FRACTIONAL = result("kpi:" + "d" * 16, "days", 12.34, "days_of_cover")
COVER_WHOLE = result("kpi:" + "e" * 16, "days", 45, "recency_days")
RATIO = result("kpi:" + "f" * 16, "ratio", 1.3651, "units_per_order")
RENT = result("kpi:" + "1" * 16, "₹", 3200000.0, "opex")
NEGATIVE = result("kpi:" + "2" * 16, "fraction", -0.0523, "revenue_growth")
ALL = [NET_SALES, REFUND_RATIO, ORDERS, COVER_FRACTIONAL, COVER_WHOLE, RATIO, RENT, NEGATIVE]


def grounded(text, results=ALL):
    return check_grounding(text, results)["grounded"]


def unmatched(text, results=ALL):
    return check_grounding(text, results)["unmatched"]


# ---------- money ----------

@pytest.mark.parametrize("text", [
    "Net sales were ₹439,318,238.30.", "Net sales were ₹43,93,18,238.30.", "Net sales were Rs. 439,318,238.30.",
    "Net sales were Rs 439318238.30.", "Net sales were INR 439,318,238.30.", "Net sales were 439,318,238.30.",
    "Net sales were ₹43.93 crore.", "Net sales were ₹43.9 crore.", "Net sales were ₹44 crore.",
    "Net sales were ₹4,393.18 lakh.", "Net sales were ₹439,318.24 thousand.", "Net sales were ₹439,318.2k.",
    "Rent was ₹3,200,000 in May.", "Rent was ₹32 lakh.", "Rent was ₹3,200,000.00.",
])
def test_money_formats_that_match(text):
    assert grounded(text), check_grounding(text, ALL)


@pytest.mark.parametrize("text, token", [
    ("Net sales were ₹439,318,238.", "₹439,318,238."),         # whole-rupee rounding (G-2)
    ("Net sales were ₹439,318,238.3.", "₹439,318,238.3"),
    ("Net sales were ₹439,318,238.31.", "₹439,318,238.31"),
    ("Net sales were ₹43.94 crore.", "₹43.94 crore"),
    ("Net sales were ₹4.39 million.", "₹4.39 million"),           # unsupported scale
    ("Net sales were ₹439.32 bn.", "₹439.32 bn"),
    ("Net sales were 439318238.", "439318238"),                   # plain integer: not money (G-1)
    ("Net sales were ₹4,39,318,238.30.", "₹4,39,318,238.30"),     # malformed grouping
    ("Net sales were ₹43.932 crore.", "₹43.932 crore"),           # more than 2 decimals of a scale
])
def test_money_formats_that_do_not_match(text, token):
    found = unmatched(text)
    assert found and found[0].rstrip(".") == token.rstrip("."), found


def test_malformed_and_unsupported_tokens_say_why():
    report = check_grounding("₹4,39,318,238.30 and ₹4.39 million", ALL)
    problems = [t.get("problem") for t in report["tokens"]]
    assert problems == ["invalid digit grouping", "unsupported scale 'million'"]


# ---------- rates, counts, days, ratios ----------

@pytest.mark.parametrize("text, ok", [
    ("Refund ratio 8.8%.", True), ("Refund ratio 8.8 %.", True), ("Refund ratio 8.8 percent.", True),
    ("Refund ratio 8.8 pp above.", True), ("Refund ratio 8.8 percentage points.", True),
    ("Refund ratio 8.76%.", False), ("Refund ratio 9%.", False), ("Refund ratio 8.80%.", False),
    ("Refund ratio 0.09.", False), ("Refund ratio 8.7%.", False),
])
def test_rates_to_exactly_one_decimal(text, ok):
    assert grounded(text) is ok


@pytest.mark.parametrize("text, ok", [
    ("Orders: 1,234,567.", True), ("Orders: 12,34,567.", True), ("Orders: 1234567.", True),
    ("Orders: 1,234,568.", False), ("Orders: 1.23 lakh.", False), ("Orders: 1,234,567.0.", False),
])
def test_counts_exactly(text, ok):
    assert grounded(text) is ok


@pytest.mark.parametrize("text, ok", [
    ("Cover is 12.3 days.", True), ("Cover is 12 days.", False), ("Cover is 12.30 days.", False),
    ("Recency 45 days.", True), ("Recency 45.0 days.", False),
])
def test_days_integer_when_whole_otherwise_one_decimal(text, ok):
    assert grounded(text) is ok


@pytest.mark.parametrize("text, ok", [("1.37 units per order", True), ("1.4 units per order", False),
                                      ("1.365 units per order", False)])
def test_ratios_to_two_decimals(text, ok):
    assert grounded(text) is ok


def test_a_percentage_never_matches_money_and_money_never_matches_a_rate():
    money = result("kpi:" + "3" * 16, "₹", 8.8)
    assert not grounded("8.8%", [money])
    assert not grounded("₹8.80", [REFUND_RATIO])


# ---------- signs ----------

def test_signs():
    assert grounded("Growth was 5.2% lower.")                     # unsigned matches the negative value
    assert grounded("Growth was -5.2%.") and grounded("Growth was −5.2%.")
    assert not grounded("Growth was +5.2%.")
    assert not grounded("Refund ratio -8.8%.")                    # explicit minus on a positive value


# ---------- exemptions ----------

@pytest.mark.parametrize("text", [
    "In 2026-05, net sales were ₹439,318,238.30.", "From 2026-05-01 to 2026-05-31: ₹439,318,238.30.",
    "Between 2026-05-01..2026-05-31.", "Week 2026-W19 and 2026-W20.", "On 30 June 2026 and May 2026.",
    "On June 30, 2026.", "In Q2 2026.", "The 1st and 3rd categories.", "The top 5 products; Top-10 list.",
    "1. Dresses\n2) Tops", "Product P0161 and customer C000016.", "See kpi:" + "a" * 16 + ".",
    "In 2026 the business grew.",
])
def test_exempt_spans(text):
    report = check_grounding(text, ALL)
    assert report["grounded"], report["unmatched"]
    assert report["exempt"]


def test_a_year_outside_the_window_is_not_exempt():
    assert unmatched("Back in 2031 it was different.") == ["2031"]


def test_numbers_in_prose_are_not_hidden_by_dates():
    assert unmatched("In 2026-05 we sold 99 units.") == ["99"]


# ---------- citations (G-4) ----------

def test_unknown_citation_makes_the_text_not_grounded():
    report = check_grounding("Net sales ₹439,318,238.30 (kpi:0123456789abcdef).", ALL)
    assert report["unknown_citations"] == ["kpi:0123456789abcdef"] and not report["grounded"]
    assert report["unmatched"] == []


def test_a_number_only_in_an_uncited_result_is_unmatched():
    assert unmatched("Refund ratio 8.8%.", [NET_SALES]) == ["8.8%"]


def test_a_difference_the_text_works_out_is_unmatched():
    a = result("kpi:" + "4" * 16, "fraction", 0.10)
    b = result("kpi:" + "5" * 16, "fraction", 0.132)
    assert unmatched("from 10.0% to 13.2%, up 3.2 pp", [a, b]) == ["3.2 pp"]
    stored = result("kpi:" + "6" * 16, "fraction", 0.032)
    assert grounded("from 10.0% to 13.2%, up 3.2 pp", [a, b, stored])


# ---------- scope and traceability ----------

def test_each_match_reports_the_result_id_and_path():
    report = check_grounding("Net sales ₹439,318,238.30 and refund ratio 8.8%.", ALL)
    first, second = report["tokens"]
    assert first["matches"] == [{"result_id": NET_SALES["result_id"], "path": "value", "kind": "money"}]
    assert second["matches"][0]["result_id"] == REFUND_RATIO["result_id"]
    used = {u["id"]: u["tokens"] for u in report["results_used"]}
    assert used == {NET_SALES["result_id"]: ["₹439,318,238.30"], REFUND_RATIO["result_id"]: ["8.8%"]}
    assert ORDERS["result_id"] in report["results_unused"]
    assert "numerical support only" in report["scope"]


def test_scope_limitation_a_number_from_an_irrelevant_result_still_matches():
    """Documented behaviour: the check does not know that the sentence is about refunds."""
    report = check_grounding("Refunds were ₹439,318,238.30.", [NET_SALES])
    assert report["grounded"] is True
    assert report["tokens"][0]["matches"][0]["result_id"] == NET_SALES["result_id"]


def test_rejects_non_text_and_unknown_result_types():
    with pytest.raises(TypeError):
        check_grounding(None, ALL)
    with pytest.raises(TypeError):
        check_grounding("1", ["not a result"])


def test_deterministic_and_does_not_change_its_inputs():
    import copy
    before = copy.deepcopy(ALL)
    text = "Net sales ₹43.93 crore, refund ratio 8.8%, 1,234,567 orders, cover 12.3 days, 1.37 units per order."
    assert check_grounding(text, ALL) == check_grounding(text, ALL)
    assert ALL == before


# ---------- real results ----------

def test_a_correctly_cited_answer_from_real_tools_is_grounded(tiny):
    kpi = T.get_kpi(tiny, "net_sales", "2026-03-01", "2026-03-31")
    change = T.compare_periods(tiny, "net_sales", "2026-03", "2026-05", by="channel")
    text = (f"Net sales in 2026-03 were ₹8,300.00 ({kpi['result_ids'][0]}); in 2026-05 they fell to ₹450.00, "
            f"a change of -₹7,850.00 ({change['tool_id']}). Online fell by ₹5,550.00 and store by ₹2,300.00.")
    report = check_grounding(text, [kpi, change])
    assert report["grounded"], report["unmatched"]
    invented = text.replace("₹2,300.00", "₹2,400.00")
    assert check_grounding(invented, [kpi, change])["unmatched"] == ["₹2,400.00"]
    altered = text.replace("₹8,300.00", "₹8,300.01")
    assert check_grounding(altered, [kpi, change])["unmatched"] == ["₹8,300.01"]
    assert check_grounding(text, [kpi])["grounded"] is False            # the change was not cited


def test_every_numeric_field_of_every_kpi_and_tool_has_a_kind(pipeline_ds):
    ds = pipeline_ds
    items = []
    may, end = P.month("2026-05", ds.window), P.day(ds.window[1], ds.window)
    customer = ds.table("customers")["customer_id"].iloc[0]
    for kpi_id, definition in REGISTRY.items():
        if kpi_id == "underperforming_categories":
            continue
        params = {"customer_id": customer} if kpi_id == "recency_days" else {}
        items.append(compute(ds, kpi_id, end if definition.as_of else may, {}, **params).to_dict())
    calls = [("list_kpis", {}), ("underperforming_categories", {}), ("inventory_status", {}),
             ("customer_activity", {}), ("expense_changes", {"month": "2026-05"}),
             ("marketing_efficiency", {"start": "2026-05-01", "end": "2026-05-31"}), ("data_quality_context", {}),
             ("get_trend", {"kpi_id": "cogs", "start": "2026-04-01", "end": "2026-05-31", "granularity": "month"}),
             ("get_trend", {"kpi_id": "net_sales", "start": "2026-04-01", "end": "2026-05-31",
                            "granularity": "week"}),
             ("rank", {"kpi_id": "gross_margin", "dimension": "category", "start": "2026-05-01",
                       "end": "2026-05-31"}),
             ("rank", {"kpi_id": "units", "dimension": "channel", "start": "2026-05-01", "end": "2026-05-31"}),
             ("compare_periods", {"kpi_id": "cogs", "period_a": "2026-04", "period_b": "2026-05", "by": "category"}),
             ("compare_periods", {"kpi_id": "units", "period_a": "2026-04", "period_b": "2026-05",
                                  "by": "channel"}),
             ("compare_periods", {"kpi_id": "refund_ratio", "period_a": "2026-04", "period_b": "2026-05"})]
    for name, arguments in calls:
        out = T.call_tool(ds, name, arguments)
        assert out["ok"], out
        items.append(out)
    assert untyped_leaves(items) == []
