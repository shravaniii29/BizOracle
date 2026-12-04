"""P2-B: the deterministic pre-request token estimate, output reserves and estimation statistics. Offline, pure."""

import json

import pytest

from agents import token_estimate as TE
from agents.token_estimate import estimate_request, estimation_stats
from agents.tools import tool_schemas


def test_the_estimate_is_deterministic_and_counts_every_component():
    messages = [{"role": "system", "content": "s" * 300}, {"role": "user", "content": "u" * 30},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "get_kpi",
                                                                      "args": {"kpi_id": "net_sales"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "r" * 600},
                {"role": "user", "content": "feedback " * 10}]
    tools = tool_schemas()
    first = estimate_request(messages, tools, "act")
    assert first == estimate_request(messages, tools, "act")                      # deterministic
    calls = len(json.dumps(messages[2]["tool_calls"], ensure_ascii=False))
    schema = len(json.dumps(tools, ensure_ascii=False))
    text = 300 + 30 + 600 + len("feedback " * 10)
    assert (first.text_chars, first.tool_call_chars, first.schema_chars, first.messages) == (text, calls, schema, 5)
    expected = text / 3.0 + schema / 6.0 + calls / 3.0 + 4 * 5 + 8
    assert first.input_tokens == -(-expected // 1)                                 # ceil
    assert first.output_reserve == 300 and first.need == first.input_tokens + 300
    assert first.features() == {"text_chars": text, "schema_chars": schema, "tool_call_chars": calls, "messages": 5}


@pytest.mark.parametrize("part", ["system", "history", "tool_result", "retry_feedback"])
def test_each_kind_of_message_text_raises_the_estimate(part):
    base = [{"role": "system", "content": "rules"}, {"role": "user", "content": "q"}]
    extra = {"system": [{"role": "system", "content": "x" * 90}],
             "history": [{"role": "user", "content": "x" * 90}, {"role": "assistant", "content": "y" * 90}],
             "tool_result": [{"role": "tool", "tool_call_id": "c", "content": "x" * 90}],
             "retry_feedback": [{"role": "user", "content": "Rejected: x" * 9}]}[part]
    assert estimate_request(base + extra).input_tokens > estimate_request(base).input_tokens


def test_tool_schemas_and_tool_calls_are_counted_separately():
    messages = [{"role": "user", "content": "q"}]
    without = estimate_request(messages)
    with_tools = estimate_request(messages, tool_schemas())
    assert with_tools.schema_chars > 6000 and with_tools.input_tokens - without.input_tokens == pytest.approx(
        with_tools.schema_chars / 6.0, abs=1)
    called = estimate_request(messages + [{"role": "assistant", "content": "",
                                           "tool_calls": [{"id": "c", "name": "rank", "args": {"k": "v" * 30}}]}])
    assert called.tool_call_chars > 0 and called.input_tokens > without.input_tokens


def test_empty_and_non_ascii_content():
    assert estimate_request([]).input_tokens == 8                                   # the per-request allowance
    empty = estimate_request([{"role": "user", "content": None}])
    assert empty.text_chars == 0 and empty.input_tokens == 12
    rupee = estimate_request([{"role": "user", "content": "₹१२३ नमस्ते"}])
    assert rupee.text_chars == len("₹१२३ नमस्ते") and rupee == estimate_request([{"role": "user",
                                                                                   "content": "₹१२३ नमस्ते"}])


def test_output_reserves_by_node():
    m = [{"role": "user", "content": "q"}]
    assert [estimate_request(m, purpose=p).output_reserve for p in ("intake", "act", "compose", None, "other")] == \
        [400, 300, 1500, 1000, 1000]
    assert TE.OUTPUT_RESERVE == {"intake": 400, "act": 300, "compose": 1500} and TE.DEFAULT_OUTPUT_RESERVE == 1000


# The 9 distinct model calls recorded before P2-B (request characters as measured by the Analyst's _request_chars,
# whether tools were offered, and the provider's input tokens). A regression guard only: it proves the estimator does
# not underestimate these calls, NOT that it is reliable in general (one question, one schema).
RECORDED = [("intake", 1500, False, 458), ("plan", 1912, False, 557), ("act", 14444, True, 3241),
            ("act", 15455, True, 3583), ("compose", 10495, False, 2783), ("intake", 2865, False, 781),
            ("act", 14382, True, 3210), ("compose", 3736, False, 1107), ("compose", 6173, False, 1874)]


@pytest.mark.parametrize("node, chars, tools, actual", RECORDED)
def test_the_recorded_calls_are_not_underestimated(node, chars, tools, actual):
    schemas = tool_schemas() if tools else None
    text = chars - (len(json.dumps(schemas, ensure_ascii=False)) if tools else 0)
    messages = [{"role": "system", "content": "x" * (text - 1)}, {"role": "user", "content": "q"}]
    estimate = estimate_request(messages, schemas, node)
    assert estimate.input_tokens >= actual


def test_estimation_statistics():
    assert estimation_stats([]) == {"n": 0, "mean_error_pct": None, "mean_under_pct": None, "p90_under_pct": None,
                                    "max_under_pct": None}
    stats = estimation_stats([(110, 100), (90, 100), (100, 100), (100, 0), (None, 5), (True, 5)])
    assert stats == {"n": 3, "mean_error_pct": 0.0, "mean_under_pct": 3.33, "p90_under_pct": None,
                     "max_under_pct": 10.0}
    many = [(100, 100)] * 18 + [(80, 100), (50, 100)]                              # n = 20: p90 is available
    stats = estimation_stats(many)
    assert stats["n"] == 20 and stats["p90_under_pct"] == 0.0 and stats["max_under_pct"] == 50.0
    worse = [(100, 100)] * 17 + [(90, 100), (80, 100), (50, 100)]
    assert estimation_stats(worse)["p90_under_pct"] == 10.0                         # nearest rank: the 18th of 20
