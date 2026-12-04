"""The agent's tools are exactly the 11 analytics tools (CP 3.4, agents/tools.py)."""

import json

from agents.tools import MAX_ROWS_SHOWN, TOOL_NAMES, as_message_content, execute, shorten, tool_schemas
from analytics.tools import TOOLS, call_tool, list_tools


def test_the_schemas_are_generated_from_the_tool_contract():
    schemas = tool_schemas()
    assert [s["function"]["name"] for s in schemas] == list(TOOLS) == list(TOOL_NAMES)
    assert len(schemas) == 11
    for schema, contract in zip(schemas, list_tools()):
        assert schema["type"] == "function"
        parameters = schema["function"]["parameters"]
        assert parameters["type"] == "object" and parameters["additionalProperties"] is False
        assert set(parameters["properties"]) == set(contract["parameters"])
        assert parameters["required"] == [n for n, s in contract["parameters"].items() if s["required"]]
        for name, spec in contract["parameters"].items():
            prop = parameters["properties"][name]
            assert prop["type"] == spec["type"] and prop["description"] == spec["description"]
            assert prop.get("enum") == (list(spec["enum"]) if "enum" in spec else None)
    rank = next(s for s in schemas if s["function"]["name"] == "rank")["function"]["parameters"]["properties"]
    assert (rank["top_n"]["minimum"], rank["top_n"]["maximum"], rank["top_n"]["default"]) == (1, 50, 10)
    json.dumps(schemas)                                                  # plain JSON, as the provider needs


def test_nothing_outside_the_contract_can_be_executed(rich_ds):
    for name in ("run_sql", "read_file", "load_answer_key", "__import__", ""):
        out = execute(rich_ds, name, {})
        assert out["ok"] is False and out["error"]["type"] == "unknown_tool"


def test_execution_is_call_tool(rich_ds):
    arguments = {"kpi_id": "net_sales", "start": "2026-03-01", "end": "2026-03-31"}
    assert execute(rich_ds, "get_kpi", arguments) == call_tool(rich_ds, "get_kpi", arguments)
    assert execute(rich_ds, "get_kpi", json.dumps(arguments)) == call_tool(rich_ds, "get_kpi", arguments)
    bad = execute(rich_ds, "get_kpi", "{not json")
    assert bad["ok"] is False and bad["error"]["type"] == "invalid_parameter"
    refused = execute(rich_ds, "get_kpi", {"kpi_id": "cpm", "start": "2026-03-01", "end": "2026-03-31"})
    assert refused["error"]["type"] == "unknown_kpi"                     # removed KPIs stay removed


def test_the_model_sees_a_shortened_copy(rich_ds):
    envelope = execute(rich_ds, "customer_activity", {})
    before = json.dumps(envelope, sort_keys=True, default=str)
    short = shorten(envelope)
    text = json.dumps(short, default=str)
    assert "coverage" not in text and "data_fingerprint" not in text and "formula" not in text
    assert short["tool_id"] == envelope["tool_id"] and short["request"] == envelope["request"]
    assert json.dumps(envelope, sort_keys=True, default=str) == before   # the full result is not changed
    long_list = {"ok": True, "tool": "x", "tool_id": "tool:0", "request": {},
                 "result": {"rows": [{"rank": i} for i in range(25)]}}
    rows = shorten(long_list)["result"]["rows"]
    assert len(rows) == MAX_ROWS_SHOWN + 1 and "15 more rows not shown (25 in total)" in rows[-1]["note"]
    error = execute(rich_ds, "rank", {"kpi_id": "net_sales"})
    assert shorten(error) == error and json.loads(as_message_content(error)) == error
    assert json.loads(as_message_content(envelope))["tool_id"] == envelope["tool_id"]
