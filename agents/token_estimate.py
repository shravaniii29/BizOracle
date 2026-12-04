"""Deterministic pre-request token estimate for the rate governor (CP 3.4 P2-B).

    input = ceil(text/3.0 + schema/6.0 + tool_calls/3.0 + 4 * messages + 8)

- text: every message's content and name (system and user prompts, conversation history, tool results and the
  verification-retry feedback are all message content);
- tool_calls: the JSON of the tool calls the model made (assistant messages);
- schema: the JSON of the tool schemas offered with the request;
- 4 per message and 8 per request: an allowance for the chat format.

The output reserve is the expected largest output for the node (intake, act, compose); the request is planned as
input + reserve. No max_tokens is sent to the provider.

The constants are a provisional starting point, not a validated model: on the 9 distinct calls recorded before P2-B
(one question), the text/3.0 + schema/6.0 part estimated 9.2% to 25.7% above the provider's input tokens and never
below. They contain no deliberate safety margin (the governor's LLM_RATE_SAFETY is the only one); their error is
measured on every successful attempt (estimation_stats) and the constants change only through a reviewed code change
after enough benchmark evidence. There is no runtime adaptation.
"""

import json
import math
from dataclasses import dataclass

TEXT_CHARS_PER_TOKEN = 3.0
SCHEMA_CHARS_PER_TOKEN = 6.0
TOOL_CALL_CHARS_PER_TOKEN = 3.0
TOKENS_PER_MESSAGE = 4
TOKENS_PER_REQUEST = 8
OUTPUT_RESERVE = {"intake": 400, "act": 300, "compose": 1500}
DEFAULT_OUTPUT_RESERVE = 1000
MIN_SAMPLES_FOR_P90 = 20


@dataclass(frozen=True)
class RequestEstimate:
    input_tokens: int
    output_reserve: int
    text_chars: int
    schema_chars: int
    tool_call_chars: int
    messages: int

    @property
    def need(self) -> int:
        """Tokens planned for the request: estimated input plus the output reserve."""
        return self.input_tokens + self.output_reserve

    def features(self) -> dict:
        """The estimate's inputs (sizes only, never text), recorded for offline calibration."""
        return {"text_chars": self.text_chars, "schema_chars": self.schema_chars,
                "tool_call_chars": self.tool_call_chars, "messages": self.messages}


def _json_chars(value) -> int:
    return len(json.dumps(value, ensure_ascii=False, default=str))


def estimate_request(messages, tools=None, purpose=None) -> RequestEstimate:
    """The estimate for one model request (plain dict messages, as the Analyst sends them)."""
    messages = list(messages or [])
    text = tool_calls = 0
    for message in messages:
        text += len(str(message.get("content") or "")) + len(str(message.get("name") or ""))
        if message.get("tool_calls"):
            tool_calls += _json_chars(message["tool_calls"])
    schema = _json_chars(tools) if tools else 0
    tokens = (text / TEXT_CHARS_PER_TOKEN + schema / SCHEMA_CHARS_PER_TOKEN + tool_calls / TOOL_CALL_CHARS_PER_TOKEN
              + TOKENS_PER_MESSAGE * len(messages) + TOKENS_PER_REQUEST)
    reserve = OUTPUT_RESERVE.get(purpose, DEFAULT_OUTPUT_RESERVE)
    return RequestEstimate(input_tokens=math.ceil(tokens), output_reserve=reserve, text_chars=text,
                           schema_chars=schema, tool_call_chars=tool_calls, messages=len(messages))


def estimation_stats(pairs) -> dict:
    """Error of estimates against actual values: pairs of (estimate, actual), actual > 0 (others are ignored).

    mean_error_pct: mean of (estimate - actual) / actual (positive = overestimate);
    mean_under_pct, p90_under_pct, max_under_pct: of max(0, (actual - estimate) / actual), the underestimation that
    can cause a rate-limit error; p90 is None below MIN_SAMPLES_FOR_P90 samples (nearest-rank otherwise)."""
    rows = [(float(e), float(a)) for e, a in pairs
            if isinstance(e, (int, float)) and isinstance(a, (int, float)) and not isinstance(e, bool)
            and not isinstance(a, bool) and a > 0]
    if not rows:
        return {"n": 0, "mean_error_pct": None, "mean_under_pct": None, "p90_under_pct": None, "max_under_pct": None}
    errors = [(e - a) / a * 100 for e, a in rows]
    under = sorted(max(0.0, (a - e) / a * 100) for e, a in rows)
    p90 = under[math.ceil(0.9 * len(under)) - 1] if len(under) >= MIN_SAMPLES_FOR_P90 else None
    return {"n": len(rows), "mean_error_pct": round(sum(errors) / len(errors), 2),
            "mean_under_pct": round(sum(under) / len(under), 2),
            "p90_under_pct": None if p90 is None else round(p90, 2), "max_under_pct": round(under[-1], 2)}
