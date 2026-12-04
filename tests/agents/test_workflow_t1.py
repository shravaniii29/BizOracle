"""T1 package 1: workflow optimisation (CP 3.4). Offline, scripted fake model, small fixtures.

- T1.1 plan-complete shortcut: compose directly only when the plan is valid and non-empty, every planned step has its
  own successful call, and no call in the latest step failed or hit the limit; otherwise the act loop continues.
- T1.2 short compose prompt: tool calls, results and IDs, the data facts and the answer rules; no tool schemas, KPI
  catalogue, tool guide or tool-selection rules.
- T1.3 intake and plan in one model call (route, assumptions, plan); the deterministic rules still run first.

The prompt and plan-parsing tests run anywhere. Tests marked `needs_langgraph` drive the real workflow and REQUIRE
THE REAL LANGGRAPH (the project .venv); during development they ran only against a local stand-in. A fake model shows
that the workflow behaves deterministically; it does not show how the real model plans (that is measured by the
benchmark, with your approval)."""

import importlib.util
import json

import pytest

from agents import analyst as A
from agents import benchmark as BM
from agents import prompts
from agents.llm import ChatReply, LLMUnavailable, ToolCall
from agents.tools import as_message_content, execute
from agents.verify import display

needs_langgraph = pytest.mark.skipif(importlib.util.find_spec("langgraph") is None,
                                     reason="requires the real LangGraph (project .venv)")

NRR_JUNE = {"kpi_id": "net_realised_revenue", "start": "2026-06-01", "end": "2026-06-30"}
NRR_MAY = {"kpi_id": "net_realised_revenue", "start": "2026-05-01", "end": "2026-05-31"}
NRR_APRIL = {"kpi_id": "net_realised_revenue", "start": "2026-04-01", "end": "2026-04-30"}
RANK_MAY = {"kpi_id": "net_sales", "dimension": "channel", "start": "2026-05-01", "end": "2026-05-31"}
BASELINE_Q01_CHARS = 42_677          # scripted q01 after G1: 5 calls (intake, plan, act, act, compose)


def intake(*tools, route="answer", assumptions=("No period given means 2026-06",)):
    return json.dumps({"route": route, "assumptions": list(assumptions),
                       "plan": [{"step": f"use {t}", "tool": t} for t in tools]})


def answer(*observed, hypotheses=()):
    return json.dumps({"observed": list(observed), "hypotheses": list(hypotheses), "recommendations": [],
                       "assumptions": []})


@pytest.fixture(scope="module")
def q01(rich_ds):
    env = execute(rich_ds, "get_kpi", NRR_JUNE)
    rid = env["result_ids"][0]
    return {"env": env, "rid": rid, "answer": answer({"text": f"Net realised revenue in 2026-06 was "
                                                              f"{display(env['result']['value'], '₹')}.",
                                                      "citations": [rid]})}


@pytest.fixture(scope="module")
def may(rich_ds):
    env = execute(rich_ds, "get_kpi", NRR_MAY)
    r, cm = env["result"], env["result"]["details"]["core_metrics"]
    rid = env["result_ids"][0]
    figures = {k: display(cm[k], "₹") for k in ("gross_sales", "discounts", "refunds")}
    figures["value"] = display(r["value"], "₹")
    assert len(set(figures.values())) == 4                              # four distinct figures, like q01
    return {"env": env, "rid": rid, **figures}


def ask(rich_ds, fake_chat, replies, question="What was net realised revenue in June 2026?", analyst=None):
    client = fake_chat(replies)
    analyst = analyst or A.Analyst(rich_ds, client)
    analyst.client = client
    return analyst.ask(question), client


def acts(result):
    return [e["step"] for e in result["trace"]].count("act")


# ---------- T1.3: the merged intake prompt and plan parsing (no LangGraph needed) ----------

def test_the_intake_prompt_routes_and_plans_in_one_call(rich_ds):
    system, user = prompts.intake_messages(rich_ds, "What was net realised revenue in June 2026?", "")
    text = system["content"]
    for needed in ('"route": "answer" | "clarify" | "refuse"', '"plan"', "refusal_reason", "forecasts or predictions",
                   "SQL or raw data", "data outside the window", "Which tool to use", "You do not call the tools",
                   "Do not state any figure", "every tool call the answer needs"):
        assert needed in text, needed
    assert "KPI catalogue" not in text and "Gross sales | unit" not in text   # the catalogue stays in act only
    assert user == {"role": "user", "content": "Question: What was net realised revenue in June 2026?"}
    assert not hasattr(prompts, "plan_messages")


def test_plan_parsing_marks_only_intact_plans_as_complete():
    good = [{"step": "a", "tool": "get_kpi"}, {"step": "b", "tool": "rank"}]
    assert A._parse_plan(good) == (good, True)
    assert A._parse_plan([{"step": "q", "tool": "run_sql"}, {"step": "a", "tool": "get_kpi"}]) == (
        [{"step": "a", "tool": "get_kpi"}], False)                          # a dropped step: not eligible
    five = [{"step": str(i), "tool": "get_kpi"} for i in range(5)]
    steps, valid = A._parse_plan(five)
    assert len(steps) == prompts.MAX_PLAN_STEPS and valid is False          # truncated: not eligible
    for raw in (None, [], "get_kpi", {"tool": "get_kpi"}, ["get_kpi"]):
        assert A._parse_plan(raw)[1] is False


@pytest.mark.parametrize("tool", [["get_kpi"], {"name": "get_kpi"}, 3, 3.5, None, True, "", "GET_KPI", "get_kpi "])
def test_malformed_tool_values_never_raise_and_make_the_plan_invalid(tool, monkeypatch):
    assert A._parse_plan([{"step": "s", "tool": tool}]) == ([], False)
    mixed = [{"step": "a", "tool": "get_kpi"}, {"step": "b", "tool": tool}]
    assert A._parse_plan(mixed) == ([{"step": "a", "tool": "get_kpi"}], False)   # the valid step stays, not eligible
    assert A._parse_plan([{"step": "b"}]) == ([], False)                         # a missing tool too
    # the string check comes first, so an unhashable value cannot raise even if TOOL_NAMES were a set
    monkeypatch.setattr(A, "TOOL_NAMES", frozenset(A.TOOL_NAMES))
    assert A._parse_plan(mixed) == ([{"step": "a", "tool": "get_kpi"}], False)
    assert A._plan_complete({"plan": A._parse_plan(mixed)[0], "plan_valid": A._parse_plan(mixed)[1],
                             "batch_errors": 0,
                             "tool_calls": [{"name": "get_kpi", "ok": True, "tool_id": "tool:1"}]}) is False


def test_the_plan_complete_rule():
    plan = [{"step": "a", "tool": "get_kpi"}, {"step": "b", "tool": "get_kpi"}, {"step": "c", "tool": "rank"}]

    def state(calls, valid=True, errors=0, p=plan):
        return {"plan": p, "plan_valid": valid, "batch_errors": errors, "tool_calls": calls}

    ok = lambda name, tid: {"name": name, "ok": True, "tool_id": tid}       # noqa: E731
    calls = [ok("get_kpi", "tool:1"), ok("get_kpi", "tool:2"), ok("rank", "tool:3")]
    assert A._plan_complete(state(calls)) is True
    assert A._plan_complete(state(calls[:2])) is False                      # rank missing
    assert A._plan_complete(state([calls[0], ok("get_kpi", "tool:1"), calls[2]])) is False   # a reused call
    assert A._plan_complete(state(calls, errors=1)) is False                # a failure in the latest step
    assert A._plan_complete(state(calls, valid=False)) is False
    assert A._plan_complete(state(calls, p=[])) is False
    failed = [{"name": "get_kpi", "ok": False, "tool_id": None}] + calls
    assert A._plan_complete(state(failed)) is True                          # an earlier failure was recovered


# ---------- T1.2: the short compose prompt (no LangGraph needed) ----------

def test_the_compose_prompt_keeps_the_evidence_and_the_rules_and_drops_the_tool_material(rich_ds, q01):
    call = {"id": "c1", "name": "get_kpi", "args": NRR_JUNE}
    exchange = [{"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c1", "content": as_message_content(q01["env"])},
                {"role": "assistant", "content": "", "tool_calls": []}]        # the "no more tools" turn is dropped
    messages = prompts.compose_messages(rich_ds, "What was net realised revenue in June 2026?",
                                        ["No period given means 2026-06"], "", exchange)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "user"]
    text = json.dumps(messages, ensure_ascii=False)
    assert q01["rid"] in text and q01["env"]["tool_id"] in text and "details" in text   # evidence and IDs
    assert messages[-1]["content"] == prompts.ANSWER_FORMAT                               # every answer rule
    for rule in ("observed", "hypotheses", "Never round money", "not \\\"ok\\\"", "Causes are hypotheses",
                 "are facts: put them in observed"):
        assert rule in text, rule
    assert prompts.data_facts(rich_ds) in messages[0]["content"] and prompts.defaults(rich_ds) in messages[0]["content"]
    for removed in ("KPI catalogue", prompts.TOOL_GUIDE, prompts.RULES, prompts.catalogue_summary()):
        assert removed not in text
    assert "No period given means 2026-06" in messages[1]["content"]
    with_history = prompts.compose_messages(rich_ds, "And by channel?", [], "Q: before\nA: answer", exchange)
    assert with_history[1]["content"].startswith("Earlier in this conversation:\nQ: before")


# ---------- through the workflow (real LangGraph) ----------

@needs_langgraph
def test_q01_takes_three_calls_and_half_the_characters(rich_ds, fake_chat, q01):
    result, client = ask(rich_ds, fake_chat, [intake("get_kpi"), [("get_kpi", NRR_JUNE)], q01["answer"]])
    assert result["status"] == "answered" and result["verification"]["passed"] and not client.replies
    assert [c["node"] for c in result["model_calls"]] == ["intake", "act", "compose"]
    assert [e["step"] for e in result["trace"]] == ["intake", "plan", "act", "tool", "compose", "verify", "finalize"]
    assert result["tool_calls"][0]["name"] == "get_kpi" and result["tool_calls"][0]["args"] == NRR_JUNE
    total = sum(c["request_chars"] for c in result["model_calls"])
    assert total <= BASELINE_Q01_CHARS * 0.55                           # measured: 20,543 vs 42,677 characters
    compose = result["model_calls"][2]
    assert compose["tools_offered"] is False and compose["request_chars"] < 4_500
    sent = json.dumps(client.requests[2]["messages"], ensure_ascii=False)
    assert "KPI catalogue" not in sent and "Which tool to use" not in sent and q01["rid"] in sent
    assert client.requests[2]["tools"] is None
    assert "KPI catalogue" in client.requests[1]["messages"][0]["content"] and client.requests[1]["tools"]


@needs_langgraph
def test_a_sequential_plan_runs_every_step_before_composing(rich_ds, fake_chat, may):
    rank = execute(rich_ds, "rank", RANK_MAY)
    row = rank["result"]["rows"][0]
    final = answer({"text": f"Net realised revenue in 2026-05 was {may['value']}.", "citations": [may["rid"]]},
                   {"text": f"{row['member']} led net sales in 2026-05 with {display(row['value'], '₹')}.",
                    "citations": [rank["tool_id"]]})
    result, client = ask(rich_ds, fake_chat, [intake("rank", "get_kpi"), [("rank", RANK_MAY)],
                                              [("get_kpi", NRR_MAY)], final])
    assert result["status"] == "answered" and not client.replies
    assert [c["name"] for c in result["tool_calls"]] == ["rank", "get_kpi"]
    assert acts(result) == 2 and [c["node"] for c in result["model_calls"]] == ["intake", "act", "act", "compose"]


@needs_langgraph
def test_parallel_calls_for_two_planned_periods_complete_the_plan(rich_ds, fake_chat, may):
    april = execute(rich_ds, "get_kpi", NRR_APRIL)
    final = answer({"text": f"Net realised revenue in 2026-05 was {may['value']}.", "citations": [may["rid"]]},
                   {"text": f"Net realised revenue in 2026-04 was {display(april['result']['value'], '₹')}.",
                    "citations": [april["result_ids"][0]]})
    result, client = ask(rich_ds, fake_chat, [intake("get_kpi", "get_kpi"),
                                              [("get_kpi", NRR_MAY), ("get_kpi", NRR_APRIL)], final])
    assert result["status"] == "answered" and acts(result) == 1 and not client.replies


@needs_langgraph
def test_a_missing_planned_step_keeps_the_loop(rich_ds, fake_chat, q01):
    # rank is planned but the model stops after get_kpi: the loop asks again (no shortcut) and the model ends it
    result, client = ask(rich_ds, fake_chat, [intake("get_kpi", "rank"), [("get_kpi", NRR_JUNE)], "", q01["answer"]])
    assert result["status"] == "answered" and acts(result) == 2 and not client.replies


@needs_langgraph
def test_a_failure_in_the_latest_step_keeps_the_loop_even_if_the_counts_match(rich_ds, fake_chat, q01):
    bad = {"kpi_id": "net_sales", "dimension": "colour", "start": "2026-06-01", "end": "2026-06-30"}
    result, client = ask(rich_ds, fake_chat, [intake("get_kpi"), [("get_kpi", NRR_JUNE), ("rank", bad)], "",
                                              q01["answer"]])
    assert result["status"] == "answered" and acts(result) == 2
    assert [c["ok"] for c in result["tool_calls"]] == [True, False]


@needs_langgraph
def test_a_failed_planned_call_is_retried_then_the_shortcut_applies(rich_ds, fake_chat, q01):
    result, client = ask(rich_ds, fake_chat, [intake("get_kpi"), [("get_kpi", {**NRR_JUNE, "end": "2026-13-01"})],
                                              [("get_kpi", NRR_JUNE)], q01["answer"]])
    assert result["status"] == "answered" and acts(result) == 2 and not client.replies
    assert [c["ok"] for c in result["tool_calls"]] == [False, True]


@pytest.mark.parametrize("bad_plan", [
    json.dumps({"route": "answer"}),                                                     # no plan
    json.dumps({"route": "answer", "plan": []}),                                         # empty plan
    json.dumps({"route": "answer", "plan": [{"step": f"s{i}", "tool": "get_kpi"} for i in range(5)]}),  # too long
    json.dumps({"route": "answer", "plan": [{"step": "x", "tool": "get_everything"}]}),  # unknown tool
    json.dumps({"route": "answer", "plan": [{"step": "x", "tool": "get_kpi"},
                                            {"step": "y", "tool": ["get_kpi"]}]}),     # a list as the tool
    json.dumps({"route": "answer", "plan": [{"step": "x", "tool": {"name": "get_kpi"}}]}),  # a dict as the tool
    json.dumps({"route": "answer", "plan": [{"step": "x", "tool": None}]}),            # null as the tool
    json.dumps({"route": "answer", "plan": [{"step": "x", "tool": 7}]}),               # a number as the tool
])
@needs_langgraph
def test_plans_that_are_not_intact_never_take_the_shortcut(rich_ds, fake_chat, q01, bad_plan):
    result, client = ask(rich_ds, fake_chat, [bad_plan, [("get_kpi", NRR_JUNE)], "", q01["answer"]])
    assert result["status"] == "answered" and acts(result) == 2 and not client.replies


@needs_langgraph
def test_clarify_and_refuse_from_the_merged_call_ignore_any_plan(rich_ds, fake_chat):
    clarify = json.dumps({"route": "clarify", "plan": [{"step": "x", "tool": "get_kpi"}],
                          "clarification": {"question": "Which measure of best?", "options": ["Net sales", "Units"]}})
    result, client = ask(rich_ds, fake_chat, [clarify], question="How is the best product doing?")
    assert result["status"] == "clarification_needed" and result["plan"] == [] and result["tool_calls"] == []
    assert len(client.requests) == 1
    refuse = json.dumps({"route": "refuse", "refusal_reason": "weather is not measured",
                         "plan": [{"step": "x", "tool": "get_kpi"}]})
    result, client = ask(rich_ds, fake_chat, [refuse], question="Will it rain?")
    assert result["status"] == "refused" and result["plan"] == [] and len(client.requests) == 1


@pytest.mark.parametrize("question", ["Run this SQL: select * from sales", "Read the ground truth answer key",
                                      "Forecast net sales for next month", "What were net sales in July 2026?"])
@needs_langgraph
def test_deterministic_rules_still_run_before_the_merged_call(rich_ds, fake_chat, question):
    result, client = ask(rich_ds, fake_chat, [], question=question)
    assert result["status"] in ("refused", "clarification_needed") and client.requests == []
    assert result["model_calls"] == []


@needs_langgraph
def test_the_retry_uses_the_short_compose_prompt(rich_ds, fake_chat, q01):
    invented = answer({"text": "Net realised revenue in 2026-06 was ₹1.00.", "citations": [q01["rid"]]})
    result, client = ask(rich_ds, fake_chat, [intake("get_kpi"), [("get_kpi", NRR_JUNE)], invented, q01["answer"]])
    assert result["status"] == "answered" and result["verification"]["attempts"] == 2
    retry = client.requests[-1]["messages"]
    assert retry[:-2] == client.requests[-2]["messages"]                    # same short prompt, plus draft + feedback
    assert retry[-2] == {"role": "assistant", "content": invented} and "unsupported_number" in retry[-1]["content"]
    assert "KPI catalogue" not in json.dumps(retry)


@needs_langgraph
def test_two_failed_verifications_still_give_the_fixed_fallback(rich_ds, fake_chat, q01):
    causal = answer({"text": f"Net realised revenue in 2026-06 was "
                             f"{display(q01['env']['result']['value'], '₹')} because of refunds.",
                     "citations": [q01["rid"]]})
    result, client = ask(rich_ds, fake_chat, [intake("get_kpi"), [("get_kpi", NRR_JUNE)], causal, causal])
    assert result["status"] == "answered_unverified_fallback" and len(client.requests) == 4
    assert result["markdown"].startswith("Unverified: showing tool values only.")


@pytest.mark.parametrize("fail_at", [0, 1, 2])
@needs_langgraph
def test_outages_at_each_call_give_no_answer(rich_ds, fake_chat, q01, fail_at):
    replies = [intake("get_kpi"), [("get_kpi", NRR_JUNE)], q01["answer"]][:fail_at]
    result, _ = ask(rich_ds, fake_chat, replies + [LLMUnavailable("down")])
    assert result["status"] == "llm_unavailable" and result["answer"] == {}
    assert result["model_calls"][-1]["node"] == ["intake", "act", "compose"][fail_at]


@needs_langgraph
def test_q01_style_answer_keeps_all_four_figures_grounded_and_cited(rich_ds, fake_chat, may):
    """Like the live q01 answer (four figures from one result), now through the T1 workflow."""
    final = answer({"text": f"Net realised revenue in 2026-05 was {may['value']}.", "citations": [may["rid"]]},
                   {"text": f"Gross sales in 2026-05 were {may['gross_sales']}, discounts {may['discounts']} and "
                            f"refunds {may['refunds']}.", "citations": [may["rid"]]})
    result, client = ask(rich_ds, fake_chat, [intake("get_kpi"), [("get_kpi", NRR_MAY)], final],
                         question="What was net realised revenue in May 2026?")
    assert result["status"] == "answered" and result["verification"]["passed"] and len(client.requests) == 3
    sources = {n["text"]: [s["path"] for s in n["sources"]] for item in result["grounding"]["numbers"]
               for n in item["numbers"]}
    assert "value" in sources[may["value"]]
    # each figure matches its own field (in this small dataset gross sales also equals the average unit price)
    assert "details.core_metrics.gross_sales" in sources[may["gross_sales"]]
    assert sources[may["discounts"]] == ["details.core_metrics.discounts"]
    assert sources[may["refunds"]] == ["details.core_metrics.refunds"]
    assert result["grounding"]["warnings"] == [] and list(result["citations"]) == [may["rid"]]


@needs_langgraph
def test_follow_ups_keep_their_own_conversation_through_the_merged_call(rich_ds, fake_chat, q01):
    first = A.Analyst(rich_ds, fake_chat([]))
    result, _ = ask(rich_ds, fake_chat, [intake("get_kpi"), [("get_kpi", NRR_JUNE)], q01["answer"]], analyst=first)
    assert result["status"] == "answered"
    again = answer({"text": f"As before, net realised revenue in 2026-06 was "
                            f"{display(q01['env']['result']['value'], '₹')}.", "citations": [q01["rid"]]})
    follow, client = ask(rich_ds, fake_chat, [intake(), "", again], question="Repeat that figure", analyst=first)
    assert follow["status"] == "answered" and follow["tool_calls"] == []
    assert "Q: What was net realised revenue in June 2026?" in client.requests[0]["messages"][1]["content"]
    assert "Q: What was net realised revenue in June 2026?" in client.requests[-1]["messages"][1]["content"]
    other = A.Analyst(rich_ds, fake_chat([]))
    _, other_client = ask(rich_ds, fake_chat, [intake("get_kpi"), [("get_kpi", NRR_JUNE)], q01["answer"]],
                          analyst=other)
    assert "Earlier in this conversation" not in json.dumps([r["messages"] for r in other_client.requests])


@needs_langgraph
def test_the_benchmark_scores_the_optimised_q01(rich_ds, fake_chat, q01):
    doc = {"benchmark_version": 1, "questions": [
        {"id": "q01", "group": "single_value", "question": "What was net realised revenue in June 2026?",
         "expected_route": "answer", "expected_tools": ["get_kpi"],
         "expected_figures": [{"tool": "get_kpi", "args": NRR_JUNE, "path": "value"}]}]}
    usage = {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11}
    replies = [ChatReply(intake("get_kpi"), usage=usage),
               ChatReply("", tool_calls=(ToolCall("c1", "get_kpi", NRR_JUNE),), usage=usage),
               ChatReply(q01["answer"], usage=usage)]
    (record,) = BM.run_benchmark(rich_ds, fake_chat(replies), doc)
    assert record["status"] == "answered" and record["llm_calls"] == 3 and record["tools_ok"]
    assert [f["status"] for f in record["figures"]] == ["found"] and record["tokens"]["input_tokens"] == 30
