"""The Analyst workflow (CP 3.4, agents/analyst.py) with a scripted fake model: routing, tool use, recovery, limits,
verification retry and fallback, model failures, memory, the result contract and the CLI. Offline (sockets are
blocked by conftest).

T1 package 1: intake and plan are one model call (its reply carries the route, assumptions and plan), and after a
step in which every planned call succeeded the workflow goes straight to compose. The scripted replies below follow
that order: intake(...), then the tool-call replies, then "" only where the act loop must continue (a failed or
missing planned call, an invalid or empty plan), then the answer. The plan-complete rules themselves are tested in
test_workflow_t1.py.

REQUIRES THE REAL LANGGRAPH (the project .venv on Windows). The module is skipped where langgraph is not installed.
During development these tests ran only against a local stand-in for LangGraph's interface, so the run in the
project .venv is the first run against the real package."""

import json

import pytest

pytest.importorskip("langgraph")

from agents import analyst as A  # noqa: E402
from agents.llm import ChatReply, LLMUnavailable, ToolCall  # noqa: E402
from agents.tools import execute  # noqa: E402
from agents.verify import display  # noqa: E402

ASSUMPTION = "Revenue means net realised revenue"
NRR_MARCH = {"kpi_id": "net_realised_revenue", "start": "2026-03-01", "end": "2026-03-31"}
COMPARE = {"kpi_id": "net_realised_revenue", "period_a": "2026-03", "period_b": "2026-04", "by": "channel"}


def intake(*tools):
    """The merged intake reply: route answer, one assumption, and a plan with one step per tool given."""
    return json.dumps({"route": "answer", "assumptions": [ASSUMPTION],
                       "plan": [{"step": f"use {t}", "tool": t} for t in tools]})


def answer(observed, hypotheses=(), recommendations=(), assumptions=()):
    return json.dumps({"observed": list(observed), "hypotheses": list(hypotheses),
                       "recommendations": list(recommendations), "assumptions": list(assumptions)})


@pytest.fixture(scope="module")
def facts(rich_ds):
    kpi = execute(rich_ds, "get_kpi", NRR_MARCH)
    change = execute(rich_ds, "compare_periods", COMPARE)
    return {"kpi": kpi, "change": change, "kpi_id": kpi["result_ids"][0], "change_id": change["tool_id"],
            "nrr": display(kpi["result"]["value"], "₹"), "delta": display(change["result"]["change"], "₹")}


def good_answer(facts, with_change=False):
    items = [{"text": f"Net realised revenue in 2026-03 was {facts['nrr']}.", "citations": [facts["kpi_id"]]}]
    if with_change:
        items.append({"text": f"From 2026-03 to 2026-04 net realised revenue changed by {facts['delta']}.",
                      "citations": [facts["change_id"]]})
    return answer(items, hypotheses=[{"text": "Fewer online orders may explain part of the change.",
                                      "citations": [facts["change_id"]] if with_change else [facts["kpi_id"]]}],
                  recommendations=[{"text": "Review the online assortment for April."}],
                  assumptions=["Revenue means net realised revenue"])


def ask(rich_ds, fake_chat, replies, question="What was net realised revenue in March 2026?", **kwargs):
    client = fake_chat(replies)
    analyst = A.Analyst(rich_ds, client, **kwargs)
    return analyst.ask(question), client, analyst


# ---------- happy paths ----------

def test_one_tool_question_is_answered_and_verified(rich_ds, fake_chat, facts):
    result, client, _ = ask(rich_ds, fake_chat, [intake("get_kpi"), [("get_kpi", NRR_MARCH)], good_answer(facts)])
    assert result["status"] == "answered" and result["verification"] == {"passed": True, "problems": [],
                                                                          "attempts": 1}
    assert facts["nrr"] in result["markdown"] and "**Observed**" in result["markdown"]
    assert result["citations"][facts["kpi_id"]]["kpi_id"] == "net_realised_revenue"
    assert result["tool_calls"] == [{"name": "get_kpi", "args": NRR_MARCH, "ok": True, "executed": True,
                                     "tool_id": facts["kpi"]["tool_id"], "error": None,
                                     "seconds": result["tool_calls"][0]["seconds"]}]
    assert [e["step"] for e in result["trace"]] == ["intake", "plan", "act", "tool", "compose", "verify", "finalize"]
    assert result["plan"] == [{"step": "use get_kpi", "tool": "get_kpi"}]
    assert result["assumptions"] == ["Revenue means net realised revenue"]
    assert len(client.requests) == 3 and client.requests[1]["tools"] is not None
    assert client.requests[0]["tools"] is None and client.requests[2]["tools"] is None   # only act offers tools
    json.dumps(result)                                                  # the contract is plain JSON


def test_several_tools_in_one_step(rich_ds, fake_chat, facts):
    result, _, _ = ask(rich_ds, fake_chat, [intake("get_kpi", "compare_periods"),
                                            [("get_kpi", NRR_MARCH), ("compare_periods", COMPARE)],
                                            good_answer(facts, with_change=True)])
    assert result["status"] == "answered"
    assert [c["name"] for c in result["tool_calls"]] == ["get_kpi", "compare_periods"]
    assert set(result["citations"]) == {facts["kpi_id"], facts["change_id"]}


def test_the_tool_results_reach_the_model_and_every_call_gets_an_answer(rich_ds, fake_chat, facts):
    _, client, _ = ask(rich_ds, fake_chat, [intake("get_kpi"), [("get_kpi", NRR_MARCH)], good_answer(facts)])
    compose = client.requests[2]["messages"]                            # the results reach the answer step
    tool_messages = [m for m in compose if m["role"] == "tool"]
    assistant = [m for m in compose if m["role"] == "assistant"][-1]
    assert [m["tool_call_id"] for m in tool_messages] == [c["id"] for c in assistant["tool_calls"]]
    assert facts["kpi_id"] in tool_messages[0]["content"] and "coverage" not in tool_messages[0]["content"]


# ---------- tool errors, unknown tools, repeats and limits ----------

def test_a_tool_error_is_fed_back_and_corrected(rich_ds, fake_chat, facts):
    replies = [intake("get_kpi"), [("get_kpi", {**NRR_MARCH, "end": "2026-13-01"})],
               [("get_kpi", NRR_MARCH)], good_answer(facts)]
    result, client, _ = ask(rich_ds, fake_chat, replies)
    assert result["status"] == "answered" and len(client.requests) == 4
    assert [(c["ok"], c["error"]) for c in result["tool_calls"]] == [(False, "invalid_parameter"), (True, None)]
    error_message = [m for m in client.requests[2]["messages"] if m["role"] == "tool"][0]["content"]
    assert "invalid_parameter" in error_message and '"parameter":"end"' in error_message


def test_two_failures_of_a_tool_stop_it_and_nothing_is_invented(rich_ds, fake_chat):
    bad = {"kpi_id": "net_sales", "dimension": "colour", "start": "2026-03-01", "end": "2026-03-31"}
    result, client, _ = ask(rich_ds, fake_chat, [intake("rank"), [("rank", bad)], [("rank", bad)], ""])
    last_tool_message = [m for m in client.requests[-1]["messages"] if m["role"] == "tool"][-1]["content"]
    assert "do not call rank again" in last_tool_message
    assert result["status"] == "no_verified_answer" and result["answer"]["observed"] == []
    assert not any(ch.isdigit() for ch in result["markdown"])


def test_unknown_tools_are_never_executed(rich_ds, fake_chat, facts):
    replies = [intake("get_kpi"), [("run_sql", {"query": "select *"}), ("get_kpi", NRR_MARCH)], "",
               good_answer(facts)]                                      # a failed call in the step: the loop goes on
    result, _, _ = ask(rich_ds, fake_chat, replies)
    assert result["tool_calls"][0]["error"] == "unknown_tool" and result["status"] == "answered"


def test_an_identical_call_is_reused_not_repeated(rich_ds, fake_chat, facts):
    # two planned get_kpi steps: the repeated identical call is reused, and does not count as the second step
    result, _, _ = ask(rich_ds, fake_chat, [intake("get_kpi", "get_kpi"), [("get_kpi", NRR_MARCH)],
                                            [("get_kpi", NRR_MARCH)], "", good_answer(facts)])
    assert [c["executed"] for c in result["tool_calls"]] == [True, False]


def test_the_tool_call_limit(rich_ds, fake_chat, facts):
    calls = [("get_kpi", NRR_MARCH), ("compare_periods", COMPARE),
             ("get_kpi", {**NRR_MARCH, "kpi_id": "net_sales"})]
    result, client, _ = ask(rich_ds, fake_chat, [intake("get_kpi"), calls,
                                                 good_answer(facts, with_change=True)], max_tool_calls=2)
    assert [c["executed"] for c in result["tool_calls"]] == [True, True, False]
    assert result["tool_calls"][2]["error"] == "limit" and result["status"] == "answered"
    assert len(client.requests) == 3                                  # no further tool step after the limit


def test_a_limit_with_no_evidence_is_step_limit(rich_ds, fake_chat):
    bad = {**NRR_MARCH, "end": "2026-13-01"}
    result, _, _ = ask(rich_ds, fake_chat, [intake("get_kpi"), [("get_kpi", bad)]], max_tool_calls=1)
    assert result["status"] == "step_limit" and "No usable evidence" in result["markdown"]
    assert result["answer"] == {} and result["citations"] == {}


def test_the_model_call_limit_leads_to_the_fallback(rich_ds, fake_chat, facts, monkeypatch):
    monkeypatch.setattr(A, "MAX_LLM_CALLS", 4)
    bad_answer = answer([{"text": "Net realised revenue was ₹1.00.", "citations": [facts["kpi_id"]]}])
    # the plan also needs rank, so the loop continues until the model-call budget forces the answer
    replies = [intake("get_kpi", "rank"), [("get_kpi", NRR_MARCH)], [("compare_periods", COMPARE)], bad_answer]
    result, client, _ = ask(rich_ds, fake_chat, replies)
    assert len(client.requests) == 4 and result["status"] == "answered_unverified_fallback"


def test_the_time_limit_moves_on_to_the_answer(rich_ds, fake_chat, facts, monkeypatch):
    monkeypatch.setattr(A, "MAX_SECONDS", -1.0)
    # the plan is not complete (rank is missing), so only the time limit moves the workflow to the answer
    result, client, _ = ask(rich_ds, fake_chat, [intake("get_kpi", "rank"), [("get_kpi", NRR_MARCH)],
                                                 good_answer(facts)])
    assert result["status"] == "answered" and len(client.requests) == 3


def test_the_tool_call_limit_comes_from_the_environment(rich_ds, fake_chat, monkeypatch):
    monkeypatch.setenv("AGENT_MAX_TOOL_CALLS", "3")
    assert A.Analyst(rich_ds, fake_chat([])).max_tool_calls == 3
    monkeypatch.setenv("AGENT_MAX_TOOL_CALLS", "lots")
    assert A.Analyst(rich_ds, fake_chat([])).max_tool_calls is None


def test_plans_keep_only_known_tools(rich_ds, fake_chat, facts):
    result, client, _ = ask(rich_ds, fake_chat, [json.dumps({"route": "answer", "plan": [
        {"step": "query", "tool": "run_sql"}, {"step": "value", "tool": "get_kpi"}]}),
        [("get_kpi", NRR_MARCH)], "", good_answer(facts)])
    assert result["plan"] == [{"step": "value", "tool": "get_kpi"}]
    assert len(client.requests) == 4                                  # a plan that lost a step is not "complete"


# ---------- verification ----------

def test_a_failed_verification_is_retried_with_feedback(rich_ds, fake_chat, facts):
    invented = answer([{"text": "Net realised revenue in 2026-03 was ₹1.00.", "citations": [facts["kpi_id"]]}])
    result, client, _ = ask(rich_ds, fake_chat, [intake("get_kpi"), [("get_kpi", NRR_MARCH)], invented,
                                                 good_answer(facts)])
    assert result["status"] == "answered" and result["verification"]["attempts"] == 2
    retry = client.requests[-1]["messages"]
    assert retry[-2] == {"role": "assistant", "content": invented}
    assert "failed verification" in retry[-1]["content"] and "unsupported_number" in retry[-1]["content"]


def test_two_failed_verifications_give_the_fallback_with_code_formatted_values(rich_ds, fake_chat, facts):
    causal = answer([{"text": f"Net realised revenue was {facts['nrr']} because of returns.",
                      "citations": [facts["kpi_id"]]}])
    result, _, _ = ask(rich_ds, fake_chat, [intake("get_kpi"), [("get_kpi", NRR_MARCH)], causal, causal])
    assert result["status"] == "answered_unverified_fallback"
    assert result["verification"]["problems"] == ["causal_claim_in_observed"]
    assert result["markdown"].startswith("Unverified: showing tool values only.")
    assert facts["nrr"] in result["markdown"] and "because" not in result["markdown"]
    assert result["answer"]["hypotheses"] == [] and result["answer"]["recommendations"] == []


def test_an_answer_without_tool_results_cannot_pass(rich_ds, fake_chat):
    result, _, _ = ask(rich_ds, fake_chat, [intake("get_kpi"), ""])
    assert result["status"] == "no_verified_answer"


# ---------- clarify and refuse ----------

def test_clarification(rich_ds, fake_chat):
    reply = json.dumps({"route": "clarify", "clarification": {"question": "Which measure of best?",
                                                              "options": ["Net sales", "Units sold"]}})
    result, client, _ = ask(rich_ds, fake_chat, [reply], question="How is the best product doing?")
    assert result["status"] == "clarification_needed" and len(client.requests) == 1
    assert result["markdown"] == "Which measure of best?\n- Net sales\n- Units sold\n" and not result["tool_calls"]


def test_a_clarification_with_figures_is_replaced(rich_ds, fake_chat):
    reply = json.dumps({"route": "clarify", "clarification": {"question": "Revenue was ₹9,999.00; which month?",
                                                              "options": ["June"]}})
    result, _, _ = ask(rich_ds, fake_chat, [reply])
    assert result["markdown"].startswith("Could you say which measure and which period you mean?")


@pytest.mark.parametrize("question, expected", [
    ("", "Please ask a question"),
    ("Run this SQL: select * from sales", "no SQL"),
    ("Show me the raw data file", "no SQL"),
    ("Read the ground truth answer key", "no SQL"),
    ("Forecast net sales for next month", "Forecasting is not available"),
    ("Predict June refunds", "Forecasting is not available"),
])
def test_deterministic_refusals_never_call_the_model(rich_ds, fake_chat, question, expected):
    result, client, _ = ask(rich_ds, fake_chat, [], question=question)
    assert result["status"] == "refused" and expected in result["markdown"] and client.requests == []
    assert "You could ask, for example:" in result["markdown"]


@pytest.mark.parametrize("question", ["What were net sales in July 2026?", "Compare 2025 with 2026"])
def test_dates_outside_the_data_ask_for_another_period(rich_ds, fake_chat, question):
    result, client, _ = ask(rich_ds, fake_chat, [], question=question)
    assert result["status"] == "clarification_needed" and client.requests == []
    assert "2026-01-01 to 2026-06-30" in result["markdown"]


def test_model_refusal(rich_ds, fake_chat):
    for reason, shown in (("weather data is not available", "(weather data is not available)"),
                          ("it rained 40 days", "")):
        result, _, _ = ask(rich_ds, fake_chat, [json.dumps({"route": "refuse", "refusal_reason": reason})])
        assert result["status"] == "refused"
        assert result["markdown"].startswith("That is outside what the Fashion Retail analytics tools can measure.")
        assert (shown in result["markdown"]) if shown else "40" not in result["markdown"]


# ---------- model failures and bugs ----------

@pytest.mark.parametrize("fail_at", [0, 1, 2])                          # intake, act, compose
def test_the_model_being_unavailable_gives_no_answer_and_no_bypass(rich_ds, fake_chat, facts, fail_at):
    replies = [intake("get_kpi"), [("get_kpi", NRR_MARCH)], good_answer(facts)]
    replies[fail_at] = LLMUnavailable("RateLimitError: the model could not be reached")
    result, _, _ = ask(rich_ds, fake_chat, replies[:fail_at + 1])
    assert result["status"] == "llm_unavailable" and result["answer"] == {} and result["citations"] == {}
    assert "language model is unavailable" in result["markdown"]


def test_an_internal_error_is_reported_never_answered(rich_ds, fake_chat, monkeypatch):
    def broken(*args, **kwargs):
        raise KeyError("bug")
    monkeypatch.setattr(A, "execute", broken)
    result, _, _ = ask(rich_ds, fake_chat, [intake("get_kpi"), [("get_kpi", NRR_MARCH)]])
    assert result["status"] == "error" and "KeyError" in result["markdown"] and result["answer"] == {}


def test_unparsable_intake_and_plan_still_work_through_the_tools(rich_ds, fake_chat, facts):
    result, _, _ = ask(rich_ds, fake_chat, ["not json", [("get_kpi", NRR_MARCH)], "", good_answer(facts)])
    assert result["status"] == "answered" and result["plan"] == [] and result["assumptions"] == []


def test_usage_is_added_up(rich_ds, fake_chat, facts):
    replies = [ChatReply(intake("get_kpi"), usage={"input_tokens": 10, "output_tokens": 2}),
               ChatReply("", tool_calls=(ToolCall("c1", "get_kpi", NRR_MARCH),),
                         usage={"input_tokens": 5, "output_tokens": 1}), good_answer(facts)]
    result, _, _ = ask(rich_ds, fake_chat, replies)
    assert result["usage"] == {"input_tokens": 15, "output_tokens": 3}


# ---------- conversation memory ----------

def test_a_follow_up_can_cite_the_previous_turn(rich_ds, fake_chat, facts):
    client = fake_chat([intake("get_kpi"), [("get_kpi", NRR_MARCH)], good_answer(facts),
                        intake(), "", answer([{"text": f"As before, it was {facts['nrr']}.",
                                               "citations": [facts["kpi_id"]]}])])
    analyst = A.Analyst(rich_ds, client)
    assert analyst.ask("What was net realised revenue in March 2026?")["status"] == "answered"
    follow_up = analyst.ask("Repeat that figure")
    assert follow_up["status"] == "answered" and follow_up["tool_calls"] == []
    assert "Q: What was net realised revenue in March 2026?" in client.requests[3]["messages"][1]["content"]
    assert "Q: What was net realised revenue in March 2026?" in client.requests[-1]["messages"][1]["content"]
    assert len(analyst.history) == 2


def test_each_analyst_has_its_own_history(rich_ds, fake_chat, facts):
    """One Analyst per conversation (S1): two instances sharing the dataset never see each other's history."""
    first = A.Analyst(rich_ds, fake_chat([intake("get_kpi"), [("get_kpi", NRR_MARCH)], good_answer(facts)]))
    second_client = fake_chat([intake("get_kpi"), [("get_kpi", NRR_MARCH)], good_answer(facts)])
    second = A.Analyst(rich_ds, second_client)
    assert first.ask("Secret question from user one: revenue in March 2026?")["status"] == "answered"
    assert len(first.history) == 1 and second.history == [] and first.history is not second.history
    assert second.ask("What was net realised revenue in March 2026?")["status"] == "answered"
    sent = json.dumps([r["messages"] for r in second_client.requests])
    assert "Secret question from user one" not in sent and "Earlier in this conversation" not in sent
    assert [t["question"] for t in second.history] == ["What was net realised revenue in March 2026?"]
    assert len(first.history) == 1                                     # unchanged by the other conversation


def test_memory_keeps_answered_turns_only_and_at_most_five(rich_ds, fake_chat, facts):
    analyst = A.Analyst(rich_ds, fake_chat([]))
    analyst.ask("Run SQL please")                                       # refused: not remembered
    assert analyst.history == []
    client = fake_chat([r for _ in range(6) for r in (intake("get_kpi"), [("get_kpi", NRR_MARCH)],
                                                       good_answer(facts))])
    analyst = A.Analyst(rich_ds, client)
    for _ in range(6):
        assert analyst.ask("What was net realised revenue in March 2026?")["status"] == "answered"
    assert len(analyst.history) == 5


# ---------- command line ----------

def test_cli_one_question(rich_ds, fake_chat, facts, capsysbinary):
    client = fake_chat([intake("get_kpi"), [("get_kpi", NRR_MARCH)], good_answer(facts)])
    assert A.main(["What was net realised revenue in March 2026?"], ds=rich_ds, client=client) == 0
    out = capsysbinary.readouterr().out.decode("utf-8")
    assert facts["nrr"] in out and "**Observed**" in out


def test_cli_json_and_trace(rich_ds, fake_chat, facts, capsysbinary):
    client = fake_chat([intake("get_kpi"), [("get_kpi", NRR_MARCH)], good_answer(facts)])
    assert A.main(["What was net realised revenue in March 2026?", "--json", "--trace"], ds=rich_ds,
                  client=client) == 0
    captured = capsysbinary.readouterr()
    result = json.loads(captured.out.decode("utf-8"))
    assert result["status"] == "answered" and result["agent_result_version"] == 1
    assert "intake" in captured.err.decode("utf-8") and "verify" in captured.err.decode("utf-8")


def test_cli_conversation_and_exit_codes(rich_ds, fake_chat, monkeypatch, capsysbinary):
    answers = iter(["Run SQL please", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert A.main([], ds=rich_ds, client=fake_chat([])) == 0
    assert "no SQL" in capsysbinary.readouterr().out.decode("utf-8")
    failing = fake_chat([LLMUnavailable("APIConnectionError: the model could not be reached")])
    assert A.main(["What was net sales in March 2026?"], ds=rich_ds, client=failing) == 1


def test_cli_configuration_errors_name_the_variable(monkeypatch, capsys):
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)   # never read a real .env in tests
    for name in ("GROQ_API_KEY", "LLM_MODEL", "LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    assert A.main(["What were net sales in March 2026?"]) == 1
    assert "Configuration error: GROQ_API_KEY is not set" in capsys.readouterr().err
