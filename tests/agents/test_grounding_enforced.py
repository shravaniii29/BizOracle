"""Answer verification (CP 3.4, agents/verify.py): every number must be supported by the result cited next to it,
facts and causes are kept apart, and the fallback answer contains only values formatted by code."""

import copy
import json
import re

import pytest

from agents.tools import execute
from agents.verify import (FALLBACK_WITH_VALUES, FALLBACK_WITHOUT_VALUES, citation_map, data_notes, display,
                           fallback_answer, feedback, index_results, parse_answer, render_markdown, verify_answer)


@pytest.fixture(scope="module")
def evidence(rich_ds):
    kpi = execute(rich_ds, "get_kpi", {"kpi_id": "net_realised_revenue", "start": "2026-03-01", "end": "2026-03-31"})
    change = execute(rich_ds, "compare_periods", {"kpi_id": "net_realised_revenue", "period_a": "2026-03",
                                                  "period_b": "2026-04", "by": "channel"})
    rate = execute(rich_ds, "get_kpi", {"kpi_id": "refund_ratio", "start": "2026-03-01", "end": "2026-03-31"})
    assert kpi["ok"] and change["ok"] and rate["ok"]
    return {"kpi": kpi, "change": change, "rate": rate, "all": [kpi, change, rate]}


def _answer(observed, hypotheses=(), recommendations=(), assumptions=()):
    return json.dumps({"observed": list(observed), "hypotheses": list(hypotheses),
                       "recommendations": list(recommendations), "assumptions": list(assumptions)})


def _check(content, envelopes):
    answer, problems = parse_answer(content)
    return verify_answer(answer, envelopes, problems)


def _codes(report):
    return [p["code"] for p in report["problems"]]


def _good(evidence):
    kpi, change, rate = evidence["kpi"], evidence["change"], evidence["rate"]
    value = kpi["result"]["value"]
    members = {m["member"]: m["change"] for m in change["result"]["contributions"]["members"]}
    return _answer(
        observed=[{"text": f"Net realised revenue in 2026-03 was {display(value, '₹')}.",
                   "citations": [kpi["result_ids"][0]]},
                  {"text": f"From 2026-03 to 2026-04 it changed by {display(change['result']['change'], '₹')}; "
                           f"store changed by {display(members['store'], '₹')}.", "citations": [change["tool_id"]]},
                  {"text": f"The refund ratio in 2026-03 was {display(rate['result']['value'], 'fraction')}.",
                   "citations": [rate["result_ids"][0]]}],
        hypotheses=[{"text": "The fall may be because fewer online orders were placed in April.",
                     "citations": [change["tool_id"]]}],
        recommendations=[{"text": "Check whether the online assortment changed between March and April."}],
        assumptions=["Revenue means net realised revenue", "Periods: March 2026 and April 2026"])


def test_a_correct_answer_passes(evidence):
    report = _check(_good(evidence), evidence["all"])
    assert report["passed"], report["problems"]
    assert set(report["cited_ids"]) == {evidence["kpi"]["result_ids"][0], evidence["change"]["tool_id"],
                                        evidence["rate"]["result_ids"][0]}


def test_fenced_json_is_accepted(evidence):
    assert _check("```json\n" + _good(evidence) + "\n```", evidence["all"])["passed"]


def test_an_invented_number_fails(evidence):
    content = _answer([{"text": "Net realised revenue in 2026-03 was ₹1,234.56.",
                        "citations": [evidence["kpi"]["result_ids"][0]]}])
    report = _check(content, evidence["all"])
    assert "unsupported_number" in _codes(report) and not report["passed"]


def test_an_altered_digit_fails(evidence):
    value = display(evidence["kpi"]["result"]["value"], "₹")
    altered = value[:-1] + ("1" if value[-1] != "1" else "2")
    content = _answer([{"text": f"Net realised revenue was {altered}.",
                        "citations": [evidence["kpi"]["result_ids"][0]]}])
    assert "unsupported_number" in _codes(_check(content, evidence["all"]))


def test_a_number_cited_next_to_the_wrong_result_fails(evidence):
    """Per-statement grounding (A-4): the change exists in the conversation, but this item cites only the KPI."""
    change = display(evidence["change"]["result"]["change"], "₹")
    content = _answer([{"text": f"Revenue changed by {change}.", "citations": [evidence["kpi"]["result_ids"][0]]},
                       {"text": "See the comparison.", "citations": [evidence["change"]["tool_id"]]}])
    report = _check(content, evidence["all"])
    assert [p for p in report["problems"] if p["code"] == "unsupported_number" and p.get("item") == 0]


def test_uncited_observations_and_unknown_citations_fail(evidence):
    value = display(evidence["kpi"]["result"]["value"], "₹")
    uncited = _check(_answer([{"text": f"Revenue was {value}.", "citations": []}]), evidence["all"])
    assert "uncited_observation" in _codes(uncited)
    invented = _check(_answer([{"text": f"Revenue was {value}.", "citations": ["kpi:0123456789abcdef"]}]),
                      evidence["all"])
    assert "unknown_citation" in _codes(invented)
    in_text = _check(_answer([{"text": f"Revenue was {value} (kpi:0123456789abcdef).",
                               "citations": [evidence["kpi"]["result_ids"][0]]}]), evidence["all"])
    assert "unknown_citation" in _codes(in_text)


def test_causes_belong_in_hypotheses(evidence):
    value = display(evidence["kpi"]["result"]["value"], "₹")
    cid = evidence["kpi"]["result_ids"][0]
    for phrase in ("because of discounts", "due to returns", "which led to lower sales", "owing to the season"):
        report = _check(_answer([{"text": f"Revenue was {value}, {phrase}.", "citations": [cid]}]), evidence["all"])
        assert "causal_claim_in_observed" in _codes(report), phrase
    moved = _answer([{"text": f"Revenue was {value}.", "citations": [cid]}],
                    hypotheses=[{"text": "This may be due to returns.", "citations": [cid]}])
    assert _check(moved, evidence["all"])["passed"]


def test_numbers_in_uncited_hypotheses_or_recommendations_fail(evidence):
    cid = evidence["kpi"]["result_ids"][0]
    value = display(evidence["kpi"]["result"]["value"], "₹")
    for section in ("hypotheses", "recommendations"):
        content = json.dumps({"observed": [{"text": f"Revenue was {value}.", "citations": [cid]}],
                              section: [{"text": "Cut prices by 15% next month."}]})
        report = _check(content, evidence["all"])
        assert [p for p in report["problems"] if p["code"] == "unsupported_number" and p.get("section") == section]


def test_a_value_whose_status_is_not_ok_cannot_be_an_observed_fact(evidence):
    envelope = copy.deepcopy(evidence["kpi"])
    envelope["result"]["status"], envelope["result"]["reason"] = "incomplete_period", "period_not_complete"
    envelope["result"]["value"] = 4321.0                       # a value found nowhere else in the result
    cid = envelope["result_ids"][0]
    value = display(envelope["result"]["value"], "₹")
    report = _check(_answer([{"text": f"Revenue was {value}.", "citations": [cid]}]), [envelope])
    assert "unreliable_value" in _codes(report)
    notes = data_notes([envelope], [cid])
    assert any("incomplete period" in note for note in notes)


@pytest.mark.parametrize("content, code", [
    ("no json here", "not_json"),
    ("{broken", "not_json"),
    ("[1, 2]", "not_json"),
    (json.dumps({"observed": [], "extra": 1}), "unknown_key"),
    (json.dumps({"observed": "text"}), "bad_shape"),
    (json.dumps({"observed": [{"text": ""}]}), "bad_shape"),
    (json.dumps({"observed": [{"text": "x", "citations": "kpi:1"}]}), "bad_shape"),
    (json.dumps({"observed": [{"text": "x" * 601, "citations": []}]}), "too_long"),
    (json.dumps({"hypotheses": [{"text": "maybe"}]}), "no_observations"),
    (json.dumps({"observed": [{"text": "x", "citations": []}], "assumptions": "June"}), "bad_shape"),
])
def test_malformed_answers_fail(content, code, evidence):
    report = _check(content, evidence["all"])
    assert code in _codes(report) and not report["passed"]


def test_feedback_names_each_problem_and_the_fix(evidence):
    content = _answer([{"text": "Revenue was ₹9.99, because of rain.", "citations": ["kpi:0123456789abcdef"]}])
    text = feedback(_check(content, evidence["all"]))
    for code in ("unknown_citation", "unsupported_number", "causal_claim_in_observed"):
        assert code in text
    assert "Move explanations of causes to hypotheses" in text


def test_the_fallback_contains_only_values_formatted_by_code_and_passes_verification(evidence):
    answer = fallback_answer(evidence["all"])
    assert answer["observed"] and not answer["hypotheses"] and not answer["recommendations"]
    report = verify_answer(answer, evidence["all"])
    assert report["passed"], report["problems"]
    index = index_results(evidence["all"])
    for item in answer["observed"]:
        result = index[item["citations"][0]]
        assert item["text"].endswith(display(result["value"], result["unit"]))
    assert answer["notice"] == FALLBACK_WITH_VALUES


def test_the_fallback_with_no_reliable_value_is_a_notice_without_facts_or_numbers(rich_ds, evidence):
    undefined = copy.deepcopy(evidence["kpi"])
    undefined["result"]["status"], undefined["result"]["value"] = "undefined", None
    incomplete = copy.deepcopy(evidence["rate"])
    incomplete["result"]["status"] = "incomplete_period"            # has a value, but not a reliable one
    error = execute(rich_ds, "rank", {"kpi_id": "net_sales"})            # a structured tool error
    ranking = execute(rich_ds, "rank", {"kpi_id": "net_sales", "dimension": "category", "start": "2026-03-01",
                                        "end": "2026-03-31"})            # a ranking, not a single value
    for envelopes in ([], [error], [undefined, incomplete], [undefined, incomplete, error, ranking]):
        answer = fallback_answer(envelopes)
        assert answer["observed"] == [] and answer["hypotheses"] == [] and answer["recommendations"] == []
        assert answer["notice"] == FALLBACK_WITHOUT_VALUES
        text = render_markdown(answer)
        assert re.search(r"\d", text) is None, text                   # no figures at all
        assert text.strip() == FALLBACK_WITHOUT_VALUES


def test_citation_map_data_notes_and_rendering(rich_ds, evidence):
    marketing = execute(rich_ds, "marketing_efficiency", {"start": "2026-03-01", "end": "2026-04-30"})
    cac = next(r for r in marketing["result"]["results"] if r["kpi_id"] == "attributed_cac")
    notes = data_notes([marketing], [cac["result_id"]])
    assert any("acquisition-channel attribution" in note.lower() for note in notes)
    quarantined = copy.deepcopy(evidence["kpi"])
    quarantined["result"]["coverage"]["quarantined_excluded"]["sales"]["records"] = 3
    assert any(note.startswith("sales: 3 quarantined records excluded") for note in
               data_notes([quarantined], [quarantined["result_ids"][0]]))
    cmap = citation_map(evidence["all"], [evidence["kpi"]["result_ids"][0], evidence["change"]["tool_id"]])
    assert cmap[evidence["kpi"]["result_ids"][0]]["kpi_id"] == "net_realised_revenue"
    assert cmap[evidence["change"]["tool_id"]] == {"type": "tool", "tool": "compare_periods",
                                                   "request": evidence["change"]["request"]}
    answer, _ = parse_answer(_good(evidence))
    text = render_markdown(answer, ["a note"], status_line="Verified answer")
    assert text.index("**Observed**") < text.index("**Hypotheses**") < text.index("**Recommendations**") \
        < text.index("**Data notes**")
    assert evidence["change"]["tool_id"] in text and text.startswith("Verified answer")


@pytest.mark.parametrize("value, unit, shown", [
    (1234.5, "₹", "₹1,234.50"), (0.0876, "fraction", "8.8%"), (12, "count", "12"), (45.0, "days", "45"),
    (12.34, "days", "12.3"), (1.3651, "ratio", "1.37"), (None, "₹", "-"),
])
def test_display_uses_the_formats_the_grounding_check_accepts(value, unit, shown):
    assert display(value, unit) == shown
