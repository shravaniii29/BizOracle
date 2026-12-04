"""G1: verification transparency and rule fixes (CP 3.4, after the q01 grounding review). Offline.

- G1-a: the status rule (no figure supported only by a value whose status is not ok) applies to every section.
- G1-b: every number's matched result and field are reported (`grounding`).
- G1-c: label_mismatch warnings when the metric named nearest before a number is not a label of the field it
  matched. NON-BLOCKING: warnings never fail an answer and never trigger a retry.
- G1-d: the answer prompt tells the model that copied figures are facts for Observed.

The pure verification tests run anywhere. Tests marked `needs_langgraph` drive the real Analyst workflow and REQUIRE
THE REAL LANGGRAPH (the project .venv); during development they ran only against a local stand-in."""

import importlib.util
import json

import pytest

from agents import benchmark as BM
from agents import prompts
from agents.llm import ChatReply, ToolCall
from agents.tools import execute
from agents.verify import MAX_WARNINGS, display, feedback, verify_answer

needs_langgraph = pytest.mark.skipif(importlib.util.find_spec("langgraph") is None,
                                     reason="requires the real LangGraph (project .venv)")

NRR_MAY = {"kpi_id": "net_realised_revenue", "start": "2026-05-01", "end": "2026-05-31"}


@pytest.fixture(scope="module")
def nrr(rich_ds):
    env = execute(rich_ds, "get_kpi", NRR_MAY)
    result = env["result"]
    metrics = result["details"]["core_metrics"]
    assert len({metrics["discounts"], metrics["refunds"], result["value"]}) == 3   # distinct values, a fair test
    return {"env": env, "rid": result["result_id"], "value": display(result["value"], "₹"),
            "discounts": display(metrics["discounts"], "₹"), "refunds": display(metrics["refunds"], "₹")}


def answer(nrr, *, hypotheses=(), recommendations=(), observed=None):
    return {"observed": observed or [{"text": f"Net realised revenue in 2026-05 was {nrr['value']}.",
                                      "citations": [nrr["rid"]]}],
            "hypotheses": list(hypotheses), "recommendations": list(recommendations), "assumptions": []}


def immature_result(value=1234.5):
    return {"ok": True, "tool": "get_kpi", "tool_id": "tool:immature000000",
            "result": {"result_type": "kpi", "result_id": "kpi:immature000000", "kpi_id": "cohort_return_rate",
                       "name": "Cohort return rate", "unit": "₹", "status": "not_mature", "value": value,
                       "coverage": {}}}


# ---------- G1-a: the status rule in every section ----------

@pytest.mark.parametrize("section", ["observed", "hypotheses", "recommendations"])
def test_a_value_that_is_not_ok_fails_in_every_section(nrr, section):
    ans = answer(nrr)
    ans[section].append({"text": "The immature figure may be ₹1,234.50.", "citations": ["kpi:immature000000"]})
    report = verify_answer(ans, [nrr["env"], immature_result()])
    assert not report["passed"]
    assert {"code": "unreliable_value", "section": section, "item": len(ans[section]) - 1,
            "detail": ["₹1,234.50"]} in report["problems"]
    assert "not ok" in feedback(report)


def test_reliable_figures_in_hypotheses_still_pass(nrr):
    hyp = {"text": f"Revenue may have been reduced by discounts of {nrr['discounts']} and refunds of "
                   f"{nrr['refunds']}.", "citations": [nrr["rid"]]}
    report = verify_answer(answer(nrr, hypotheses=[hyp]), [nrr["env"]])
    assert report["passed"] and report["problems"] == [] and report["warnings"] == []


def test_the_causal_rule_stays_observed_only(nrr):
    hyp = {"text": "Revenue may have fallen because refunds rose.", "citations": [nrr["rid"]]}
    assert verify_answer(answer(nrr, hypotheses=[hyp]), [nrr["env"]])["passed"]


# ---------- G1-b: every number's source ----------

def test_every_number_reports_the_field_it_matched(nrr):
    hyp = {"text": f"Revenue may have been reduced by discounts of {nrr['discounts']} and refunds of "
                   f"{nrr['refunds']}.", "citations": [nrr["rid"]]}
    rec = {"text": "Review the refund process.", "citations": []}
    report = verify_answer(answer(nrr, hypotheses=[hyp], recommendations=[rec]), [nrr["env"]])
    observed, hypothesis, recommendation = report["grounding"]
    assert observed["section"] == "observed" and {"result_id": nrr["rid"], "path": "value"} in \
        observed["numbers"][0]["sources"]
    assert hypothesis == {"section": "hypotheses", "item": 0, "numbers": [
        {"text": nrr["discounts"], "sources": [{"result_id": nrr["rid"], "path": "details.core_metrics.discounts"}]},
        {"text": nrr["refunds"], "sources": [{"result_id": nrr["rid"], "path": "details.core_metrics.refunds"}]}]}
    assert recommendation == {"section": "recommendations", "item": 0, "numbers": []}
    unsupported = verify_answer(answer(nrr, hypotheses=[{"text": "It may be ₹12,345.67.", "citations": [nrr["rid"]]}]),
                                [nrr["env"]])
    assert unsupported["grounding"][1]["numbers"] == [{"text": "₹12,345.67", "sources": []}]


def test_an_unparsable_answer_has_empty_grounding():
    report = verify_answer(None, [])
    assert report["grounding"] == [] and report["warnings"] == [] and not report["passed"]


# ---------- G1-c: label warnings, never blocking ----------

def test_swapped_labels_give_warnings_but_still_pass(nrr):
    hyp = {"text": f"Revenue may have been reduced by discounts of {nrr['refunds']} and refunds of "
                   f"{nrr['discounts']}.", "citations": [nrr["rid"]]}
    report = verify_answer(answer(nrr, hypotheses=[hyp]), [nrr["env"]])
    assert report["passed"] and report["problems"] == []
    assert report["warnings"] == [
        {"code": "label_mismatch", "section": "hypotheses", "item": 0, "number": nrr["refunds"],
         "label_found": "discounts", "expected": ["refunds"]},
        {"code": "label_mismatch", "section": "hypotheses", "item": 0, "number": nrr["discounts"],
         "label_found": "refunds", "expected": ["discounts"]}]


def test_a_headline_value_is_labelled_by_its_kpi_name_or_alias(nrr):
    for text in (f"Net realised revenue in 2026-05 was {nrr['value']}.", f"Revenue in 2026-05 was {nrr['value']}."):
        obs = [{"text": text, "citations": [nrr["rid"]]}]
        assert verify_answer(answer(nrr, observed=obs), [nrr["env"]])["warnings"] == []
    wrong = [{"text": f"Discounts in 2026-05 were {nrr['value']}.", "citations": [nrr["rid"]]}]
    report = verify_answer(answer(nrr, observed=wrong), [nrr["env"]])
    assert report["passed"] and [w["label_found"] for w in report["warnings"]] == ["discounts"]
    assert "net realised revenue" in report["warnings"][0]["expected"]


def test_no_warning_without_a_preceding_metric_name(nrr):
    obs = [{"text": f"In 2026-05 the figure was {nrr['value']}.", "citations": [nrr["rid"]]}]
    assert verify_answer(answer(nrr, observed=obs), [nrr["env"]])["warnings"] == []


def test_comparisons_and_rankings_get_no_false_warnings(rich_ds):
    change = execute(rich_ds, "compare_periods", {"kpi_id": "net_sales", "period_a": "2026-04",
                                                  "period_b": "2026-05"})
    obs = [{"text": f"Net sales changed by {display(change['result']['change'], '₹')} from 2026-04 to 2026-05.",
            "citations": [change["tool_id"]]}]
    report = verify_answer({"observed": obs, "hypotheses": [], "recommendations": [], "assumptions": []}, [change])
    assert report["passed"] and report["warnings"] == []
    rank = execute(rich_ds, "rank", {"kpi_id": "net_sales", "dimension": "category", "start": "2026-04-01",
                                     "end": "2026-06-30"})
    row = rank["result"]["rows"][0]
    obs = [{"text": f"{row['member']} led net sales with {display(row['value'], '₹')} in Q2 2026.",
            "citations": [rank["tool_id"]]}]
    report = verify_answer({"observed": obs, "hypotheses": [], "recommendations": [], "assumptions": []}, [rank])
    assert report["passed"] and report["warnings"] == []


def test_warnings_are_capped_and_never_reach_the_feedback(nrr):
    items = [{"text": f"Discounts were {nrr['refunds']}.", "citations": [nrr["rid"]]} for _ in range(MAX_WARNINGS + 5)]
    report = verify_answer(answer(nrr, hypotheses=items), [nrr["env"]])
    assert report["passed"] and len(report["warnings"]) == MAX_WARNINGS
    report["problems"] = [{"code": "unsupported_number", "section": "observed", "item": 0, "detail": ["₹1.00"]}]
    assert "label" not in feedback(report).lower()


# ---------- G1-d: the prompt ----------

def test_the_answer_prompt_puts_copied_figures_in_observed():
    assert "are facts: put them in observed with their metric names" in prompts.ANSWER_FORMAT


# ---------- through the Analyst and the benchmark ----------

INTAKE = json.dumps({"route": "answer", "assumptions": [], "plan": [{"step": "get it", "tool": "get_kpi"}]})


def scripted(nrr, hypothesis_text):
    composed = json.dumps({"observed": [{"text": f"Net realised revenue in 2026-05 was {nrr['value']}.",
                                         "citations": [nrr["rid"]]}],
                           "hypotheses": [{"text": hypothesis_text, "citations": [nrr["rid"]]}],
                           "recommendations": [], "assumptions": []})
    return [INTAKE, ChatReply("", tool_calls=(ToolCall("c1", "get_kpi", NRR_MAY),)), composed]


@needs_langgraph
def test_the_result_carries_grounding_and_warnings_without_a_retry(rich_ds, fake_chat, nrr):
    from agents.analyst import Analyst
    swapped = f"Revenue may have been reduced by discounts of {nrr['refunds']}."
    client = fake_chat(scripted(nrr, swapped))
    result = Analyst(rich_ds, client).ask("What was net realised revenue in May 2026?")
    assert result["status"] == "answered" and not client.replies
    assert result["verification"] == {"passed": True, "problems": [], "attempts": 1}     # no retry, unchanged shape
    assert [w["code"] for w in result["grounding"]["warnings"]] == ["label_mismatch"]
    paths = [s["path"] for item in result["grounding"]["numbers"] for n in item["numbers"] for s in n["sources"]]
    assert "details.core_metrics.refunds" in paths and "value" in paths
    json.dumps(result)


@needs_langgraph
def test_the_benchmark_counts_label_warnings(rich_ds, fake_chat, nrr):
    doc = {"benchmark_version": 1, "questions": [
        {"id": "a1", "group": "single_value", "question": "What was net realised revenue in May 2026?",
         "expected_route": "answer", "expected_tools": ["get_kpi"],
         "expected_figures": [{"tool": "get_kpi", "args": NRR_MAY, "path": "value"}]}]}
    swapped = f"Revenue may have been reduced by discounts of {nrr['refunds']}."
    records = BM.run_benchmark(rich_ds, fake_chat(scripted(nrr, swapped)), doc)
    assert records[0]["status"] == "answered" and records[0]["label_warnings"] == 1
    assert records[0]["figures"][0]["status"] == "found"
    summary = BM.summarize(records)
    assert summary["label_warnings"] == 1
    assert "Label warnings (non-blocking): 1" in BM.render_summary(BM.build_document(records, rich_ds, "fake"))
