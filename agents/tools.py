"""The Analyst's tools: the 11 analytics tools of CP 3.3, unchanged.

- `tool_schemas()` gives the model the tools in the OpenAI-compatible function format (which Groq uses),
  generated from `analytics.tools.list_tools()`, so the agent's tools cannot drift from the contract.
- `execute(ds, name, arguments)` runs a call through `analytics.tools.call_tool`: an unknown tool or a bad argument
  comes back as the contract's structured error. Nothing else is callable; no SQL, files or network.
- `shorten(envelope)` is what the model sees of a result: the facts it needs, with long lists cut to 10 rows (the
  total is stated). The full envelope stays in the agent's state for citations and verification.
"""

import json

from analytics.tools import TOOLS, call_tool, list_tools

TOOL_NAMES = tuple(TOOLS)
MAX_ROWS_SHOWN = 10
# Fields the model does not need to choose tools or write prose (data notes are built from them in code)
HIDDEN_FIELDS = ("coverage", "data_fingerprint", "formula")


def _json_schema(parameters: dict) -> dict:
    properties, required = {}, []
    for name, spec in parameters.items():
        prop = {"description": spec["description"]}
        kind = spec["type"]
        prop["type"] = kind
        if "enum" in spec:
            prop["enum"] = list(spec["enum"])
        if "minimum" in spec:
            prop["minimum"], prop["maximum"] = spec["minimum"], spec["maximum"]
        if not spec["required"]:
            prop["default"] = spec.get("default")
        else:
            required.append(name)
        properties[name] = prop
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


def tool_schemas() -> list:
    """The analytics tools as function definitions for the model's native tool calling."""
    return [{"type": "function",
             "function": {"name": t["name"], "description": t["description"],
                          "parameters": _json_schema(t["parameters"])}}
            for t in list_tools()]


def execute(ds, name, arguments) -> dict:
    """One tool call through the contract. Arguments that are not an object come back as a structured error."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return {"ok": False, "tool": name, "error": {"type": "invalid_parameter", "parameter": None,
                                                          "message": "arguments are not valid JSON"}}
    return call_tool(ds, name, arguments)


def _shorten(value):
    if isinstance(value, dict):
        return {k: _shorten(v) for k, v in value.items() if k not in HIDDEN_FIELDS}
    if isinstance(value, list):
        if len(value) > MAX_ROWS_SHOWN:
            return [_shorten(v) for v in value[:MAX_ROWS_SHOWN]] + [
                {"note": f"{len(value) - MAX_ROWS_SHOWN} more rows not shown ({len(value)} in total)"}]
        return [_shorten(v) for v in value]
    return value


def shorten(envelope: dict) -> dict:
    """What the model sees of a tool result (errors are passed through whole)."""
    if not envelope.get("ok"):
        return envelope
    return {"ok": True, "tool": envelope["tool"], "tool_id": envelope["tool_id"],
            "request": envelope["request"], "result": _shorten(envelope["result"])}


def as_message_content(envelope: dict) -> str:
    """A tool result as the text of a tool message for the model."""
    return json.dumps(shorten(envelope), ensure_ascii=False, separators=(",", ":"), default=str)
