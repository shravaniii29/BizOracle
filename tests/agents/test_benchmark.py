"""The Analyst benchmark (CP 3.4, agents/benchmark.py and agents/benchmark_questions.json). Offline: sockets are
blocked (conftest) and the model is the scripted fake.

- The question file, paths, expected figures, figure scoring, the summary and the data check run anywhere.
- Tests marked `needs_langgraph` drive the real Analyst workflow and so REQUIRE THE REAL LANGGRAPH (the project
  .venv on Windows); they are skipped where langgraph is not installed. During development they ran only against a
  local stand-in for LangGraph's interface.
- The live run (Groq) is never exercised here."""

import importlib.util
import json

import pytest

from agents import benchmark as BM
from agents.llm import LLMUnavailable
from agents.tools import execute
from agents.verify import display

needs_langgraph = pytest.mark.skipif(importlib.util.find_spec("langgraph") is None,
                                     reason="requires the real LangGraph (project .venv)")

NRR_MARCH = {"kpi_id": "net_realised_revenue", "start": "2026-03-01", "end": "2026-03-31"}
ORDERS_MARCH = {"kpi_id": "orders", "start": "2026-03-01", "end": "2026-03-31"}
RANK_MARCH = {"kpi_id": "net_realised_revenue", "dimension": "channel", "start": "2026-03-01", "end": "2026-03-31"}
COMPARE = {"kpi_id": "net_realised_revenue", "period_a": "2026-03", "period_b": "2026-04"}


# ---------- the question file ----------

def test_the_question_file_is_valid():
    doc = BM.load_questions()
    assert BM.validate_questions(doc) == []
    questions = doc["questions"]
    assert len(questions) == 25 and len({q["id"] for q in questions}) == 25
    groups = {g: sum(q["group"] == g for q in questions) for g in BM.GROUPS}
    assert groups == {"single_value": 5, "trend": 3, "ranking": 3, "comparison_why": 4, "composite": 4,
                      "data_trust": 1, "follow_up": 1, "clarify": 2, "refuse": 2}
    assert sum(q["expected_route"] == "answer" for q in questions) == 21


def test_the_question_file_stores_no_figures_and_no_answer_key():
    doc = BM.load_questions()
    for q in doc["questions"]:
        for figure in q["expected_figures"]:
            assert set(figure) == {"tool", "args", "path"}            # a tool call and a path, never a value
    text = BM.QUESTIONS_PATH.read_text(encoding="utf-8").lower()
    assert "ground_truth" not in text and "answer_key" not in text and "anomal" not in text


@pytest.mark.parametrize("change, message", [
    (lambda d: d["questions"].append(dict(d["questions"][0])), "duplicate id"),
    (lambda d: d["questions"][0].update(group="other"), "unknown group"),
    (lambda d: d["questions"][0].update(expected_route="maybe"), "expected_route"),
    (lambda d: d["questions"][0].update(expected_tools=["run_sql"]), "unknown tool"),
    (lambda d: d["questions"][0]["expected_figures"][0].update(value=1.0), "no stored values"),
    (lambda d: d["questions"][0]["expected_figures"][0].update(path="value["), "bad path"),
    (lambda d: d["questions"][21].update(expected_tools=["get_kpi"]), "only answer questions"),
    (lambda d: d["questions"][20].update(follow_up_of="q99"), "follow_up_of"),
    (lambda d: d["questions"][0].update(expected="x"), "unexpected keys"),
])
def test_validation_catches_malformed_questions(change, message):
    doc = BM.load_questions()
    change(doc)
    assert any(message in p for p in BM.validate_questions(doc))


def test_every_expected_figure_is_a_valid_tool_call_with_a_valid_path(rich_ds):
    rows, invalid = BM.check_questions(rich_ds, BM.load_questions())
    assert invalid == 0 and len(rows) == 25
    assert {r["status"] for r in rows} <= {"pending", "not_applicable"}
    assert all(r["reason"].startswith(("result status", "no_element", "no numeric")) for r in rows
               if r["status"] == "not_applicable")


# ---------- paths and expected figures ----------

def test_paths_are_parsed_and_resolved():
    assert BM.parse_path("a.b[0][-1][kpi_id=x].c") == [("key", "a"), ("key", "b"), ("index", 0), ("index", -1),
                                                      ("select", "kpi_id", "x"), ("key", "c")]
    data = {"result_id": "kpi:top", "kpi_id": "k", "unit": "₹", "points": [
        {"value": 1.0, "status": "ok"}, {"value": None, "status": "not_mature", "result_id": "kpi:p1"}],
        "results": [{"kpi_id": "a", "n": 1}, {"kpi_id": "b", "n": 2}]}
    assert BM.resolve(data, "points[-1].value") == {"value": None, "path": "points[1].value",
                                                    "result_id": "kpi:p1", "kpi_id": "k", "unit": "₹",
                                                    "status": "not_mature"}
    assert BM.resolve(data, "results[kpi_id=b].n")["path"] == "results[1].n"
    with pytest.raises(BM.Absent) as absent:
        BM.resolve(data, "points[5].value")
    assert absent.value.reason == "no_element"
    with pytest.raises(BM.Absent) as absent:
        BM.resolve(data, "nothing")
    assert absent.value.reason == "missing_key"
    for bad in ("", ".a", "a[", "a[x]", "a..b"):
        with pytest.raises(BM.BenchmarkSpecError):
            BM.parse_path(bad)


def test_expected_figures_come_from_the_tools_at_run_time(rich_ds):
    question = {"expected_figures": [{"tool": "get_kpi", "args": NRR_MARCH, "path": "value"},
                                     {"tool": "get_kpi", "args": {**NRR_MARCH, "kpi_id": "cohort_return_rate",
                                                                  "start": "2026-06-01", "end": "2026-06-30"},
                                      "path": "value"},
                                     {"tool": "get_kpi", "args": {**NRR_MARCH, "kpi_id": "nope"}, "path": "value"},
                                     {"tool": "get_kpi", "args": NRR_MARCH, "path": "no_such_field"}]}
    ok, immature, unknown, typo = BM.expected_figures(rich_ds, question)
    envelope = execute(rich_ds, "get_kpi", NRR_MARCH)
    assert ok["status"] == "pending" and ok["value"] == envelope["result"]["value"]
    assert ok["result_id"] == envelope["result"]["result_id"] and ok["kpi_id"] == "net_realised_revenue"
    assert ok["display"] == display(envelope["result"]["value"], "₹")
    assert immature["status"] == "not_applicable" and immature["reason"] == "result status not_mature"
    assert unknown["status"] == "invalid" and unknown["reason"] == "unknown_kpi"
    assert typo["status"] == "invalid" and typo["reason"].startswith("missing_key")


# ---------- figure scoring ----------

@pytest.fixture(scope="module")
def nrr(rich_ds):
    envelope = execute(rich_ds, "get_kpi", NRR_MARCH)
    (figure,) = BM.expected_figures(rich_ds, {"expected_figures": [{"tool": "get_kpi", "args": NRR_MARCH,
                                                                     "path": "value"}]})
    return envelope, figure


def observed(text, *citations):
    return {"observed": [{"text": text, "citations": list(citations)}]}


def test_a_figure_is_found_when_stated_and_cited(rich_ds, nrr):
    envelope, figure = nrr
    text = f"Net realised revenue in March 2026 was {figure['display']}."
    assert BM.score_figure(figure, observed(text, figure["result_id"]), [envelope]) == "found"
    assert BM.score_figure(figure, observed(text, envelope["tool_id"]), [envelope]) == "found"
    # the same KPI and period reached through another tool (its own IDs) also counts
    other = execute(rich_ds, "compare_periods", COMPARE)
    assert BM.score_figure(figure, observed(text, other["tool_id"]), [other]) == "found"


def test_a_figure_is_missing_when_absent_wrong_or_cited_to_another_kpi(rich_ds, nrr):
    envelope, figure = nrr
    orders = execute(rich_ds, "get_kpi", ORDERS_MARCH)
    assert BM.score_figure(figure, observed("Revenue grew.", figure["result_id"]), [envelope]) == "missing"
    assert BM.score_figure(figure, observed("Revenue was ₹1.23.", figure["result_id"]), [envelope]) == "missing"
    text = f"Revenue was {figure['display']}."
    assert BM.score_figure(figure, observed(text, orders["tool_id"]), [orders]) == "missing"
    assert BM.score_figure(figure, observed(text), [envelope]) == "missing"
    assert BM.score_figure(figure, {}, [envelope]) == "missing"


# ---------- summary and reports ----------

def _record(**overrides):
    record = {"id": "x", "group": "single_value", "question": "?", "follow_up_of": None, "status": "answered",
              "expected_route": "answer", "route": "answer", "route_ok": True, "tools_called": ["get_kpi"],
              "tool_errors": [], "tools_ok": True, "missing_tools": [], "grounded": True,
              "figures": [{"status": "found"}], "seconds": 2.0, "steps": 1, "llm_calls": 5,
              "tokens": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
              "verification_problems": [], "result": {}}
    return {**record, **overrides}


def test_the_summary_metrics():
    records = [
        _record(id="a"),
        _record(id="b", status="answered_unverified_fallback", grounded=False, figures=[{"status": "missing"},
                                                                                       {"status": "not_applicable"}],
                seconds=4.0),
        _record(id="c", tools_ok=False, missing_tools=["rank"], figures=[{"status": "missing"}]),
        _record(id="d", group="clarify", status="clarification_needed", expected_route="clarify", route="clarify",
                tools_ok=None, grounded=None, figures=[], steps=0, llm_calls=1, tokens={}),
        _record(id="e", group="refuse", status="answered", expected_route="refuse", route="answer",
                route_ok=False, tools_ok=None, grounded=None, figures=[]),
    ]
    s = BM.summarize(records)
    assert s["questions"] == 5 and s["complete"] is True
    assert s["route_accuracy"] == 0.8
    assert s["by_expected_route"]["refuse"] == {"questions": 1, "route_ok": 0, "accuracy": 0.0}
    assert s["tool_selection_accuracy"] == round(2 / 3, 4) and s["grounded_answer_rate"] == round(2 / 3, 4)
    assert s["fallback_answers"] == 1
    assert s["figures"] == {"found": 1, "missing": 2, "not_applicable": 1, "invalid": 0,
                            "correctness": round(1 / 3, 4)}
    assert s["latency_seconds"] == {"mean": 2.4, "median": 2.0, "max": 4.0}
    assert s["tokens"] == {"input_tokens": 400, "output_tokens": 40, "total_tokens": 440}
    assert s["groups"]["single_value"] == {"questions": 3, "route_ok": 3, "grounded": 2, "figures_found": 1,
                                           "figures_applicable": 3}
    assert BM.summarize([_record(status="llm_unavailable")])["complete"] is False


def test_the_text_summary_and_the_document(rich_ds):
    records = [_record(id="q01")]
    document = BM.build_document(records, rich_ds, "test-model")
    assert document["benchmark_result_version"] == 1 and document["model"] == "test-model"
    assert document["questions_sha256"] == BM.questions_sha256()
    assert document["dataset"]["window"] == ["2026-01-01", "2026-06-30"]
    text = BM.render_summary(document)
    assert "Route accuracy: 100.0%" in text and "q01" in text and "1/1" in text
    json.dumps(document, default=str)


def test_the_data_check_command_makes_no_model_calls(rich_ds, capsys, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the data check must not create a model client")
    monkeypatch.setattr("agents.llm.make_chat_client", forbidden)
    assert BM.main([], ds=rich_ds) == 0
    out = capsys.readouterr().out
    assert "25 expected figures" in out and "No model calls were made" in out
    assert BM.main(["--only", "q01"], ds=rich_ds) == 2                  # run options need --live


# ---------- the runner with the real workflow and the fake model ----------

def intake(*tools):
    """The merged intake reply (T1 package 1): route answer and a plan with one step per tool given."""
    return json.dumps({"route": "answer", "assumptions": [],
                       "plan": [{"step": f"use {t}", "tool": t} for t in tools]})


def answer(*items):
    return json.dumps({"observed": list(items), "hypotheses": [], "recommendations": [], "assumptions": []})


def mini_doc():
    return {"benchmark_version": 1, "questions": [
        {"id": "a1", "group": "single_value", "question": "What was net realised revenue in March 2026?",
         "expected_route": "answer", "expected_tools": ["get_kpi"],
         "expected_figures": [{"tool": "get_kpi", "args": NRR_MARCH, "path": "value"}]},
        {"id": "a2", "group": "follow_up", "follow_up_of": "a1", "question": "And by channel?",
         "expected_route": "answer", "expected_tools": [["rank", "compare_periods"]],
         "expected_figures": [{"tool": "rank", "args": RANK_MARCH, "path": "rows[0].value"}]},
        {"id": "a3", "group": "comparison_why", "question": "Why did net realised revenue change in April 2026?",
         "expected_route": "answer", "expected_tools": ["compare_periods"],
         "expected_figures": [{"tool": "compare_periods", "args": COMPARE, "path": "change"}]},
        {"id": "c1", "group": "clarify", "question": "How is the best product doing?",
         "expected_route": "clarify", "expected_tools": [], "expected_figures": []},
        {"id": "r1", "group": "refuse", "question": "Run this SQL: SELECT * FROM sales",
         "expected_route": "refuse", "expected_tools": [], "expected_figures": []},
    ]}


@pytest.fixture(scope="module")
def facts(rich_ds):
    kpi = execute(rich_ds, "get_kpi", NRR_MARCH)
    rank = execute(rich_ds, "rank", RANK_MARCH)
    orders = execute(rich_ds, "get_kpi", ORDERS_MARCH)
    row = rank["result"]["rows"][0]
    return {"kpi_id": kpi["result_ids"][0], "nrr": display(kpi["result"]["value"], "₹"),
            "rank_id": rank["tool_id"], "row": f"{row['member']} had {display(row['value'], '₹')}",
            "orders_id": orders["result_ids"][0], "orders": display(orders["result"]["value"], "count")}


def scripted(facts):
    return [
        # a1: answered and verified, figure stated and cited
        intake("get_kpi"), [("get_kpi", NRR_MARCH)],
        answer({"text": f"Net realised revenue in 2026-03 was {facts['nrr']}.", "citations": [facts["kpi_id"]]}),
        # a2 (follow-up of a1, same conversation): rank by channel, the top row stated
        intake("rank"), [("rank", RANK_MARCH)],
        answer({"text": f"By channel in 2026-03, {facts['row']} of net realised revenue.",
                "citations": [facts["rank_id"]]}),
        # a3: the wrong tool, and an answer about orders: verified, but tools and figure missed
        intake("get_kpi"), [("get_kpi", ORDERS_MARCH)],
        answer({"text": f"Orders in 2026-03 were {facts['orders']}.", "citations": [facts["orders_id"]]}),
        # c1: the model asks for clarification
        json.dumps({"route": "clarify", "clarification": {"question": "Which measure defines the best product?",
                                                           "options": ["net sales", "units"]}}),
        # r1: refused by the deterministic rule, no model call
    ]


A1_A2 = 6                    # replies used by a1 and a2 (3 model calls each with the plan-complete shortcut)


@needs_langgraph
def test_the_runner_scores_a_scripted_run(rich_ds, fake_chat, facts):
    client = fake_chat(scripted(facts))
    seen = []
    records = BM.run_benchmark(rich_ds, client, mini_doc(), on_record=lambda r, rs: seen.append(r["id"]))
    assert seen == ["a1", "a2", "a3", "c1", "r1"] and not client.replies
    by = {r["id"]: r for r in records}
    assert by["a1"]["status"] == "answered" and by["a1"]["route_ok"] and by["a1"]["tools_ok"]
    assert [f["status"] for f in by["a1"]["figures"]] == ["found"] and by["a1"]["grounded"]
    assert by["a1"]["steps"] == 1 and by["a1"]["llm_calls"] == 3
    assert [f["status"] for f in by["a2"]["figures"]] == ["found"] and by["a2"]["tools_ok"]
    assert by["a3"]["grounded"] and not by["a3"]["tools_ok"] and by["a3"]["missing_tools"] == ["compare_periods"]
    assert [f["status"] for f in by["a3"]["figures"]] == ["missing"]
    assert by["c1"]["status"] == "clarification_needed" and by["c1"]["route_ok"] and by["c1"]["llm_calls"] == 1
    assert by["r1"]["status"] == "refused" and by["r1"]["route_ok"] and by["r1"]["llm_calls"] == 0
    assert all("_envelope" not in f for r in records for f in r["figures"])
    s = BM.summarize(records)
    assert s["route_accuracy"] == 1.0 and s["tool_selection_accuracy"] == round(2 / 3, 4)
    assert s["figures"]["found"] == 2 and s["figures"]["missing"] == 1
    json.dumps(BM.build_document(records, rich_ds, "fake"), default=str)


@needs_langgraph
def test_a_follow_up_shares_its_parent_conversation_and_others_do_not(rich_ds, fake_chat, facts):
    client = fake_chat(scripted(facts))
    BM.run_benchmark(rich_ds, client, mini_doc())
    follow_up = [r for r in client.requests if any("And by channel?" in str(m.get("content")) for m in r["messages"])]
    assert follow_up and all("What was net realised revenue in March 2026?" in json.dumps(r["messages"])
                             for r in follow_up)
    a3 = [r for r in client.requests
          if any("Why did net realised revenue change" in str(m.get("content")) for m in r["messages"])]
    assert a3 and not any("March 2026?" in json.dumps(r["messages"]) for r in a3)


@needs_langgraph
def test_only_runs_the_chosen_questions_with_their_parents(rich_ds, fake_chat, facts):
    client = fake_chat(scripted(facts)[:A1_A2])
    records = BM.run_benchmark(rich_ds, client, mini_doc(), only=["a2"])
    assert [r["id"] for r in records] == ["a1", "a2"]
    with pytest.raises(BM.BenchmarkSpecError):
        BM.run_benchmark(rich_ds, client, mini_doc(), only=["zz"])


@needs_langgraph
def test_model_outages_stop_the_run_and_resume_reruns_only_what_failed(rich_ds, fake_chat, facts):
    replies = scripted(facts)
    outage = replies[:A1_A2] + [LLMUnavailable("rate limited"), LLMUnavailable("rate limited")]
    first = BM.run_benchmark(rich_ds, fake_chat(outage), mini_doc())
    assert [(r["id"], r["status"]) for r in first] == [("a1", "answered"), ("a2", "answered"),
                                                        ("a3", "llm_unavailable"), ("c1", "llm_unavailable")]
    assert BM.summarize(first)["complete"] is False                    # r1 never ran: stopped after two outages
    client = fake_chat(replies[A1_A2:])
    second = BM.run_benchmark(rich_ds, client, mini_doc(), previous=first)
    assert [r["id"] for r in second] == ["a1", "a2", "a3", "c1", "r1"] and not client.replies
    assert second[0] is first[0] and second[1] is first[1]               # completed records are kept as they are
    assert BM.summarize(second)["complete"] is True


@needs_langgraph
def test_the_live_command_writes_the_result_file(rich_ds, fake_chat, facts, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(BM, "load_questions", lambda path=BM.QUESTIONS_PATH: mini_doc())
    out = tmp_path / "agent" / "run.json"
    code = BM.main(["--live", "--out", str(out), "--pause", "0"], ds=rich_ds, client=fake_chat(scripted(facts)),
                   model="fake")
    assert code == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["model"] == "fake" and len(saved["records"]) == 5 and saved["summary"]["complete"]
    assert "Route accuracy: 100.0%" in capsys.readouterr().out


def test_the_live_command_needs_the_model_settings(rich_ds, monkeypatch, capsys):
    for name in ("GROQ_API_KEY", "LLM_MODEL", "LLM_PROVIDER"):
        monkeypatch.setenv(name, "")
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    assert BM.main(["--live"], ds=rich_ds) == 1
    assert "Configuration error" in capsys.readouterr().err
