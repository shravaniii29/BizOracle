"""Chat-model configuration and adapter for the Analyst agent (CP 3.4).

Settings come from environment variables (the command line loads `.env` with python-dotenv first):

    LLM_PROVIDER          groq (the only provider implemented in v0.1)
    GROQ_API_KEY          required for live use; never printed or logged
    LLM_MODEL             required for live use, e.g. openai/gpt-oss-120b (check the Groq models page)
    LLM_TEMPERATURE       default 0
    LLM_TIMEOUT_SECONDS   default 60, per provider attempt (also bounded by the question's time left)
    LLM_MAX_RETRIES       default 2: retries per model call, done by this module (the groq SDK's own retries are
                          off, so every attempt and wait is visible)
    AGENT_MAX_WAIT_SECONDS      default 60 (0-300): the longest single retry wait; a longer provider request stops
    AGENT_BACKOFF_BASE_SECONDS  default 2 (0.1-10): rate-limit backoff when the provider gives no wait
    AGENT_BACKOFF_CAP_SECONDS   default 30 (1-120): its cap (base <= cap)
    LLM_PACING                  default on (on | off): the P2-B rate governor's pacing (off: decisions and headers
                                are still recorded; 429 blocks and the one-at-a-time gate still apply)
    LLM_TPM_LIMIT               default 8000 (1000-1000000): tokens per minute assumed (the free tier); a lower
                                limit in the provider's headers is used instead, a higher one never
    LLM_RPM_LIMIT               default 30 (1-1000): requests per minute, enforced locally only
    LLM_RATE_SAFETY             default 0.9 (0.5-1.0): the share of the limits the governor plans to use
    LLM_HEADER_MAX_AGE_SECONDS  default 10 (1-60): how long a response's rate-limit headers count as fresh
    AGENT_MAX_PACING_WAIT_SECONDS default 30 (0-120): the longest single pacing wait; a longer one stops the call

The agent talks to the model through a small interface,
`ChatClient.chat(messages, tools=None, *, time_left=None, ledger=None, purpose=None) -> ChatReply` (time_left: seconds
left in the question; ledger: the question's AttemptLedger, P2-A; purpose: the node, for the output reserve, P2-B),
with plain dict messages:
    {"role": "system" | "user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": [{"id", "name", "args"}]}
    {"role": "tool", "tool_call_id": str, "content": str}
Only GroqChatClient imports LangChain and Groq, and only when it is created, so the offline tests use a scripted
client and need no key and no network.

Diagnostics (CP 3.4 T0):
- `ChatReply.usage` is normalised per call to input_tokens, output_tokens, total_tokens, cached_input_tokens and
  reasoning_tokens; a key is present only when the provider reported it (0 is kept, "not reported" is absent).
- When the model cannot be reached, `LLMUnavailable.details` keeps what Groq said: the error type, HTTP status, the
  limit type (for example TPM, tokens per minute), the limit, used and requested figures, "try again in", and the
  retry-after and x-ratelimit-* headers. Every text is redacted first: the configured API key, any gsk_ key,
  organisation ids and bearer tokens never reach a message, trace or result file.

Retries (CP 3.4 P2-A): GroqChatClient makes the provider attempts itself (ChatGroq max_retries=0):
- every error is classified (classify_error): daily limits, 413/context overflow, 400/422, invalid responses and
  config errors (401/403/404) are never retried; rate limits (TPM, RPM, unnamed), 408/409/5xx, timeouts and network
  errors are retried; `x-should-retry: false` turns a retry off; any other exception propagates unchanged;
- the wait is the provider's own (retry-after-ms, retry-after, "try again in", reset-tokens for TPM), used exactly
  and never shortened, otherwise bounded exponential backoff with jitter; a wait longer than
  AGENT_MAX_WAIT_SECONDS or than the time left stops with a diagnostic instead of retrying early;
- each attempt's timeout is min(LLM_TIMEOUT_SECONDS, time left), and no attempt starts with less than
  MIN_ATTEMPT_SECONDS left;
- every attempt is counted in an AttemptLedger (one per question, owned by the Analyst) before it is sent, so the
  count is exact on every exit path, including exceptions that propagate.

Rate governor (CP 3.4 P2-B, agents.rate_governor): GroqChatClient owns one managed HTTP client
(groq.DefaultHttpxClient) whose response hook reads only the allowlisted rate-limit headers, and one RateGovernor.
Before each provider attempt the request is estimated (agents.token_estimate), a ticket is opened (atomic reservation
and queue place), and the attempt waits for its turn (capacity, requests per minute, 429 blocks); requests are sent one
at a time in ticket order. Pacing and queue waits never count as provider attempts, and a refusal (daily limit, a
request above the limit, a wait longer than allowed) makes no attempt. P2-A's classification, waits and attempt
accounting are unchanged; a provider-requested wait is never shortened. close() (or a with block) closes the HTTP
client; the command line and benchmark close the clients they create.
"""

import contextlib
import email.utils
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field, replace

SUPPORTED_PROVIDERS = ("groq",)
DEFAULTS = {"LLM_PROVIDER": "groq", "LLM_TEMPERATURE": "0", "LLM_TIMEOUT_SECONDS": "60", "LLM_MAX_RETRIES": "2",
            "AGENT_MAX_WAIT_SECONDS": "60", "AGENT_BACKOFF_BASE_SECONDS": "2", "AGENT_BACKOFF_CAP_SECONDS": "30",
            "LLM_PACING": "on", "LLM_TPM_LIMIT": "8000", "LLM_RPM_LIMIT": "30", "LLM_RATE_SAFETY": "0.9",
            "LLM_HEADER_MAX_AGE_SECONDS": "10", "AGENT_MAX_PACING_WAIT_SECONDS": "30"}


class LLMConfigError(ValueError):
    """The model settings are missing or invalid. The message names the variable, never its secret value."""


class LLMUnavailable(RuntimeError):
    """The model could not be reached or kept failing (timeout, rate limit, network or server error).
    `details` describes the provider's error (see describe_api_error); it is already redacted."""

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.details = dict(details or {})


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    model: str
    api_key: str = field(repr=False)
    temperature: float = 0.0
    timeout_seconds: float = 60.0
    max_retries: int = 2
    max_wait_seconds: float = 60.0
    backoff_base_seconds: float = 2.0
    backoff_cap_seconds: float = 30.0
    pacing: bool = True                     # P2-B
    tpm_limit: int = 8000
    rpm_limit: int = 30
    rate_safety: float = 0.9
    header_max_age_seconds: float = 10.0
    max_pacing_wait_seconds: float = 30.0


def _number(env, name, kind, low, high):
    raw = env.get(name, DEFAULTS[name]).strip()
    try:
        value = kind(raw)
    except ValueError:
        raise LLMConfigError(f"{name} must be a number, got {raw!r}") from None
    if not low <= value <= high:
        raise LLMConfigError(f"{name} must be between {low} and {high}, got {raw!r}")
    return value


def load_settings(env=None) -> LLMSettings:
    """Read and check the settings. Raises LLMConfigError naming the first problem."""
    env = os.environ if env is None else env
    provider = env.get("LLM_PROVIDER", DEFAULTS["LLM_PROVIDER"]).strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise LLMConfigError(f"LLM_PROVIDER {provider!r} is not implemented; supported: "
                             f"{', '.join(SUPPORTED_PROVIDERS)}")
    api_key = env.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise LLMConfigError("GROQ_API_KEY is not set (add it to .env)")
    model = env.get("LLM_MODEL", "").strip()
    if not model:
        raise LLMConfigError("LLM_MODEL is not set (add a current Groq model id to .env, e.g. openai/gpt-oss-120b)")
    base = _number(env, "AGENT_BACKOFF_BASE_SECONDS", float, 0.1, 10.0)
    cap = _number(env, "AGENT_BACKOFF_CAP_SECONDS", float, 1.0, 120.0)
    if base > cap:
        raise LLMConfigError(f"AGENT_BACKOFF_BASE_SECONDS ({base:g}) must not exceed AGENT_BACKOFF_CAP_SECONDS "
                             f"({cap:g})")
    pacing = env.get("LLM_PACING", DEFAULTS["LLM_PACING"]).strip().lower()
    if pacing not in ("on", "off"):
        raise LLMConfigError(f"LLM_PACING must be on or off, got {pacing!r}")
    return LLMSettings(provider=provider, model=model, api_key=api_key,
                       temperature=_number(env, "LLM_TEMPERATURE", float, 0.0, 2.0),
                       timeout_seconds=_number(env, "LLM_TIMEOUT_SECONDS", float, 1.0, 600.0),
                       max_retries=_number(env, "LLM_MAX_RETRIES", int, 0, 5),
                       max_wait_seconds=_number(env, "AGENT_MAX_WAIT_SECONDS", float, 0.0, 300.0),
                       backoff_base_seconds=base, backoff_cap_seconds=cap, pacing=pacing == "on",
                       tpm_limit=_number(env, "LLM_TPM_LIMIT", int, 1000, 1_000_000),
                       rpm_limit=_number(env, "LLM_RPM_LIMIT", int, 1, 1000),
                       rate_safety=_number(env, "LLM_RATE_SAFETY", float, 0.5, 1.0),
                       header_max_age_seconds=_number(env, "LLM_HEADER_MAX_AGE_SECONDS", float, 1.0, 60.0),
                       max_pacing_wait_seconds=_number(env, "AGENT_MAX_PACING_WAIT_SECONDS", float, 0.0, 120.0))


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass(frozen=True)
class ChatReply:
    content: str
    tool_calls: tuple = ()          # ToolCall
    usage: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict, compare=False)   # P2-A: a copy of this call's attempts (diagnostic)


# ---------- diagnostics: usage and provider errors ----------

USAGE_KEYS = ("input_tokens", "output_tokens", "total_tokens", "cached_input_tokens", "reasoning_tokens")


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def normalise_usage(usage_metadata=None, token_usage=None) -> dict:
    """One call's token usage as flat counts. Sources: LangChain's usage_metadata (input_tokens, output_tokens,
    total_tokens, input_token_details.cache_read, output_token_details.reasoning) and the provider's raw usage
    (prompt_tokens, completion_tokens, total_tokens, prompt_tokens_details.cached_tokens,
    completion_tokens_details.reasoning_tokens). Only reported values appear."""
    meta = usage_metadata if isinstance(usage_metadata, dict) else {}
    raw = token_usage if isinstance(token_usage, dict) else {}

    def nested(source, outer, inner):
        part = source.get(outer)
        return _count(part.get(inner)) if isinstance(part, dict) else None

    candidates = {
        "input_tokens": (_count(meta.get("input_tokens")), _count(raw.get("prompt_tokens"))),
        "output_tokens": (_count(meta.get("output_tokens")), _count(raw.get("completion_tokens"))),
        "total_tokens": (_count(meta.get("total_tokens")), _count(raw.get("total_tokens"))),
        "cached_input_tokens": (nested(meta, "input_token_details", "cache_read"),
                                nested(raw, "prompt_tokens_details", "cached_tokens")),
        "reasoning_tokens": (nested(meta, "output_token_details", "reasoning"),
                             nested(raw, "completion_tokens_details", "reasoning_tokens")),
    }
    usage = {}
    for key in USAGE_KEYS:
        value = next((v for v in candidates[key] if v is not None), None)
        if value is not None:
            usage[key] = value
    return usage


_SECRET_PATTERNS = (re.compile(r"gsk_[A-Za-z0-9_\-]{6,}"), re.compile(r"\borg_[A-Za-z0-9]+"),
                    re.compile(r"(?i)\bbearer\s+\S+"))
REDACTED = "[redacted]"


def redact(text, secrets=()) -> str:
    """The text with the given secrets, any gsk_ key, organisation ids and bearer tokens replaced."""
    text = str(text)
    for secret in secrets:
        if secret:
            text = text.replace(secret, REDACTED)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text


LIMIT_TYPES = {"requests per minute": "RPM", "requests per day": "RPD", "tokens per minute": "TPM",
               "tokens per day": "TPD", "input tokens per minute": "ITPM", "output tokens per minute": "OTPM"}
_LIMIT = re.compile(r"\b((?:input |output )?(?:tokens|requests) per (?:minute|day))\b", re.IGNORECASE)
_FIGURES = re.compile(r"\b(Limit|Used|Requested)\s*:?\s*(\d+)", re.IGNORECASE)
_TRY_AGAIN = re.compile(r"try again in\s+([0-9hms.]+)", re.IGNORECASE)
RATE_LIMIT_HEADERS = ("retry-after", "retry-after-ms", "x-should-retry", "x-ratelimit-limit-requests",
                      "x-ratelimit-limit-tokens", "x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens",
                      "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens")
MAX_MESSAGE_CHARS = 400


def describe_api_error(error, secrets=()) -> dict:
    """What the provider said about a failed call, redacted: error_type (the exception class), status_code, message,
    provider_error_type, provider_error_code, limit (RPM, RPD, TPM, TPD, ITPM, OTPM), limit_name, limit_value, used,
    requested, try_again_in, retry_after_seconds and the rate-limit headers. Fields the error lacks are absent."""
    details = {"error_type": type(error).__name__}
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        details["status_code"] = status
    message = None
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        inner = body["error"] if isinstance(body.get("error"), dict) else body
        message = inner.get("message")
        for key in ("type", "code"):
            if isinstance(inner.get(key), str):
                details[f"provider_error_{key}"] = redact(inner[key], secrets)[:80]
    if not isinstance(message, str) or not message.strip():
        message = getattr(error, "message", None) or str(error)
    message = redact(" ".join(str(message).split()), secrets)
    details["message"] = message[:MAX_MESSAGE_CHARS]
    limit = _LIMIT.search(message)
    if limit:
        name = limit.group(1).lower()
        details["limit"], details["limit_name"] = LIMIT_TYPES[name], name
    for label, value in _FIGURES.findall(message):
        details["limit_value" if label.lower() == "limit" else label.lower()] = int(value)
    again = _TRY_AGAIN.search(message)
    if again:
        details["try_again_in"] = again.group(1).rstrip(".")
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None and hasattr(headers, "get"):
        found = {h: redact(headers.get(h), secrets)[:40] for h in RATE_LIMIT_HEADERS if headers.get(h) is not None}
        if found:
            details["headers"] = found
            try:
                details["retry_after_seconds"] = float(found["retry-after"])
            except (KeyError, ValueError):
                pass
    return details


_KIND_TEXT = {
    "deadline": "not enough time left in this question for another model attempt",
    "attempt_budget": "the provider-attempt limit for this question was reached",
    "request_too_large": "the request is too large for the model (HTTP 413 or context length)",
    "rejected": "the provider rejected the request",
    "invalid_response": "the provider's response could not be read",
    "exceeds_rate_capacity": "the request is larger than the tokens-per-minute limit, so it was not sent",
}


def unavailable_summary(details: dict) -> str:
    """A short, redacted description for notices: the limit when known, otherwise the error type; P2-A kinds
    (deadline, attempt budget, a wait longer than allowed, rejected requests) are named."""
    kind = details.get("kind")
    if kind in ("deadline", "attempt_budget"):
        text = f"{_KIND_TEXT[kind]}"
        if kind == "attempt_budget" and details.get("cap") is not None:
            text += f" ({details['cap']})"
        if details.get("last_error"):
            text += f"; last error: {details['last_error']}"
        return text
    if kind == "wait_exceeds_budget":
        text = (f"{details.get('error_type', 'error')}: the provider asked to wait {details.get('wait_needed', 0):g} s "
                f"({details.get('wait_source', 'unknown')})")
        if details.get("max_wait") is not None and details.get("wait_needed", 0) > details["max_wait"]:
            text += f", more than the {details['max_wait']:g} s allowed"
        else:
            text += f", more than the time left in this question ({details.get('time_left', 0):g} s)"
        return text + "; not retried early"
    if kind == "pacing_exceeds_budget":
        if details.get("wait_needed") is not None:
            text = f"waiting for rate-limit capacity would take {details['wait_needed']:g} s"
            if details.get("max_wait") is not None and details["wait_needed"] > details["max_wait"]:
                text += f", more than the {details['max_wait']:g} s allowed"
            else:
                text += ", more than the time left in this question"
        else:
            text = "there was no time left in this question to send the request after waiting for its turn"
        return text + "; not sent"
    if kind == "exceeds_rate_capacity":
        return (f"{_KIND_TEXT[kind]} (about {details.get('need', '?')} tokens planned, limit "
                f"{details.get('effective_limit', '?')})")
    if kind == "daily_limit" and details.get("error_type") == "RateGovernor":
        return "the provider's daily request limit is used up (its headers or an earlier 429); not sent"
    if kind in ("request_too_large", "rejected", "invalid_response"):
        status = f" (HTTP {details['status_code']})" if details.get("status_code") else ""
        return f"{details.get('error_type', 'error')}: {_KIND_TEXT[kind]}{status}"
    text = details.get("error_type", "error")
    if details.get("limit"):
        text += f": {details['limit_name']} ({details['limit']}) limit reached"
        if details.get("limit_value") is not None:
            text += f" (limit {details['limit_value']}"
            text += f", used {details['used']}" if details.get("used") is not None else ""
            text += f", requested {details['requested']}" if details.get("requested") is not None else ""
            text += ")"
    else:
        text += ": the model could not be reached"
    if details.get("retry_after_seconds") is not None:
        text += f"; retry after {details['retry_after_seconds']:g} s"
    elif details.get("try_again_in"):
        text += f"; try again in {details['try_again_in']}"
    return text


def to_langchain_messages(messages: list):
    """Plain dict messages to LangChain message objects."""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
    out = []
    for message in messages:
        role = message["role"]
        if role == "system":
            out.append(SystemMessage(content=message["content"]))
        elif role == "user":
            out.append(HumanMessage(content=message["content"]))
        elif role == "assistant":
            calls = [{"id": c["id"], "name": c["name"], "args": c["args"], "type": "tool_call"}
                     for c in message.get("tool_calls", [])]
            out.append(AIMessage(content=message.get("content", ""), tool_calls=calls))
        elif role == "tool":
            out.append(ToolMessage(content=message["content"], tool_call_id=message["tool_call_id"]))
        else:
            raise ValueError(f"unknown message role {role!r}")
    return out


def from_langchain_reply(message) -> ChatReply:
    """A LangChain AIMessage to a ChatReply."""
    content = message.content if isinstance(message.content, str) else "".join(
        part.get("text", "") if isinstance(part, dict) else str(part) for part in message.content)
    calls = tuple(ToolCall(id=str(c.get("id") or f"call_{i}"), name=str(c.get("name", "")),
                           args=c.get("args") if isinstance(c.get("args"), dict) else {})
                  for i, c in enumerate(getattr(message, "tool_calls", None) or []))
    metadata = getattr(message, "response_metadata", None)
    token_usage = metadata.get("token_usage") if isinstance(metadata, dict) else None
    usage = normalise_usage(getattr(message, "usage_metadata", None), token_usage)
    return ChatReply(content=content, tool_calls=calls, usage=usage)


# ---------- P2-A: attempt accounting, classification, waits ----------

MIN_ATTEMPT_SECONDS = 5.0          # no attempt starts with less time than this left
DEADLINE_MARGIN_SECONDS = 5.0      # kept free at the end of the question's time budget
TRANSIENT_BACKOFF = (1.0, 8.0)     # base and cap for server, timeout and network retries
ATTEMPT_OUTCOMES = ("ok", "rate_limit", "daily_limit", "server", "timeout", "network", "request_too_large",
                    "rejected", "invalid_response", "config", "unexpected", "unavailable")
RETRYABLE = {"rate_limit", "server", "timeout", "network"}
MAX_STOP_ENTRIES = 20
MAX_PACE_ENTRIES = 50


class AttemptLedger:
    """Provider attempts for one question (P2-A). `begin` counts an attempt before it is sent, so `used` is exact on
    every exit path. `cap` is the per-question limit across all model calls (a positive integer; never unlimited).
    The log holds bounded entries only: one per attempt (at most `cap`) and at most MAX_STOP_ENTRIES stop entries."""

    def __init__(self, cap: int):
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            raise ValueError("the attempt cap must be a positive integer")
        self.cap, self.used, self.wait_s, self.log = cap, 0, 0.0, []
        self.pacing_s = 0.0             # P2-B: pacing and queue waits (never attempts)

    def remaining(self) -> int:
        return self.cap - self.used

    def begin(self, n: int, timeout_s=None) -> dict:
        if self.used >= self.cap:
            raise budget_exhausted(self)
        self.used += 1
        entry = {"type": "attempt", "n": n, "outcome": "pending", "status_code": None, "limit": None,
                 "seconds": None, "timeout_s": None if timeout_s is None else round(float(timeout_s), 3),
                 "wait_s": None, "wait_source": None, "error_type": None}
        self.log.append(entry)
        return entry

    def pace(self, n: int, pacing_s: float, gate_s: float, reasons) -> dict:
        """P2-B: a wait before attempt n (pacing and queue), bounded to MAX_PACE_ENTRIES entries."""
        self.pacing_s += pacing_s + gate_s
        entry = {"type": "pace", "n": n, "pacing_s": round(pacing_s, 3), "gate_s": round(gate_s, 3),
                 "reasons": list(reasons)}
        if sum(e["type"] == "pace" for e in self.log) < MAX_PACE_ENTRIES:
            self.log.append(entry)
        return entry

    def stop(self, kind: str, **numbers) -> dict:
        entry = {"type": "stop", "stop": kind,
                 **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in numbers.items()}}
        if sum(e["type"] == "stop" for e in self.log) < MAX_STOP_ENTRIES:
            self.log.append(entry)
        return entry


def budget_exhausted(ledger: AttemptLedger, last_details: dict | None = None) -> "LLMUnavailable":
    """The error for a question that has used its provider attempts; no attempt is made."""
    details = {"error_type": "LLMUnavailable", "kind": "attempt_budget", "cap": ledger.cap}
    if last_details:
        details["last_error"] = str(last_details.get("error_type", ""))[:64]
    return LLMUnavailable(unavailable_summary(details), details)


def _class_names(error) -> set:
    """Names of the error's classes that come from the provider libraries (groq, langchain_groq, httpx): matching on
    these, in a fixed order, classifies the real classes and same-named shaped test classes, and nothing else."""
    return {c.__name__ for c in type(error).__mro__
            if (getattr(c, "__module__", "") or "").split(".")[0] in ("groq", "langchain_groq", "httpx")}


def classify_error(error, details: dict | None = None) -> tuple:
    """(kind, retryable) for a provider error, or (None, False) for anything else, which must propagate unchanged.
    Ordered from the most specific class, because the provider classes inherit from one another."""
    names = _class_names(error)
    status = getattr(error, "status_code", None)
    status = status if isinstance(status, int) and not isinstance(status, bool) else None
    details = details or {}
    if "GroqContextOverflowError" in names:
        return "request_too_large", False
    if "RateLimitError" in names:
        message = str(details.get("message") or "").lower()
        if details.get("limit") in ("RPD", "TPD") or "per day" in message:
            return "daily_limit", False
        return "rate_limit", True
    if names & {"AuthenticationError", "PermissionDeniedError", "NotFoundError"}:
        return "config", False
    if names & {"BadRequestError", "UnprocessableEntityError"}:
        return "rejected", False
    if names & {"ConflictError", "InternalServerError"}:
        return "server", True
    if "APIStatusError" in names:
        if status == 408:
            return "timeout", True
        if status == 413:
            return "request_too_large", False
        if status == 429:
            return "rate_limit", True
        if status is not None and status >= 500:
            return "server", True
        return "rejected", False
    if "APITimeoutError" in names:
        return "timeout", True
    if "APIConnectionError" in names:
        return "network", True
    if "APIResponseValidationError" in names:
        return "invalid_response", False
    if "TimeoutException" in names:
        return "timeout", True
    if "NetworkError" in names:
        return "network", True
    return None, False


_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")


def parse_duration(text):
    """Seconds from Groq-style durations such as "7.66s", "2m59.56s", "1h2m", "250ms"; None if not one."""
    if not isinstance(text, str) or not text.strip():
        return None
    text = text.strip()
    parts = _DURATION_PART.findall(text)
    if not parts or "".join(n + u for n, u in parts) != text:
        return None
    scale = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
    return sum(float(n) * scale[u] for n, u in parts)


def _retry_after(headers: dict, wall_now=None):
    """(seconds, source) from retry-after-ms or retry-after (seconds or an HTTP date, against the wall clock
    `wall_now`, time.time when None, looked up at call time), else (None, None)."""
    try:
        value = float(headers["retry-after-ms"]) / 1000.0
        if value >= 0:
            return value, "retry-after-ms"
    except (KeyError, TypeError, ValueError):
        pass
    raw = headers.get("retry-after")
    if raw is None:
        return None, None
    try:
        value = float(raw)
        if value >= 0:
            return value, "retry-after"
    except (TypeError, ValueError):
        parsed = email.utils.parsedate_tz(str(raw))
        if parsed is not None:
            now = time.time() if wall_now is None else wall_now()
            return max(0.0, float(email.utils.mktime_tz(parsed) - now)), "retry-after"
    return None, None


def choose_wait(kind: str, details: dict, attempt: int, settings: "LLMSettings", rand=random.random,
                wall_now=None) -> tuple:
    """(seconds, source) before the next attempt. A wait the provider asked for is used exactly (never shortened);
    otherwise bounded exponential backoff with equal jitter."""
    headers = details.get("headers") or {}
    value, source = _retry_after(headers, wall_now)
    if value is not None:
        return value, source
    again = parse_duration(details.get("try_again_in"))
    if again is not None:
        return again, "try-again"
    if kind == "rate_limit" and details.get("limit") == "TPM":
        reset = parse_duration(headers.get("x-ratelimit-reset-tokens"))
        if reset is not None:
            return reset, "reset-tokens"
    base, cap = ((settings.backoff_base_seconds, settings.backoff_cap_seconds) if kind == "rate_limit"
                 else TRANSIENT_BACKOFF)
    return min(cap, base * 2 ** (attempt - 1)) * (0.5 + 0.5 * rand()), "backoff"


def _safe_details(error, secrets) -> dict:
    """describe_api_error, guarded: a failure here never changes what happens to the request."""
    try:
        return describe_api_error(error, secrets)
    except Exception as failure:                        # noqa: BLE001 - diagnostics must never break a request
        return {"error_type": type(error).__name__[:64], "diagnostics_error": type(failure).__name__[:64]}


class GroqChatClient:
    """Groq through langchain-groq, with the retries done here (P2-A): ChatGroq's max_retries is 0, every provider
    attempt is counted in an AttemptLedger and recorded, waits follow the provider's own retry-after when given, and
    no attempt starts without enough time left. Classified failures become LLMUnavailable (or LLMConfigError for
    401/403/404); any other exception propagates unchanged.

    P2-B: the client owns one managed HTTP client (groq.DefaultHttpxClient, with a response hook that reads only the
    allowlisted rate-limit headers) and one RateGovernor; every attempt is estimated, queued and paced through it.
    Close it with close() or a with block. `clock` is monotonic (all waits), `wall_clock` is used only for record
    timestamps and HTTP-date retry-after; `transport` is for offline tests (httpx.MockTransport)."""

    def __init__(self, settings: LLMSettings, *, clock=time.monotonic, wall_clock=time.time, sleep=time.sleep,
                 rand=random.random, transport=None):
        import groq
        from langchain_groq import ChatGroq

        from agents.rate_governor import RateGovernor
        self.settings = settings
        self._clock, self._wall, self._sleep, self._rand = clock, wall_clock, sleep, rand
        self._closed, self._hook_errors = False, 0
        self._local = threading.local()
        self._governor = RateGovernor(clock=lambda: self._clock(), tpm_limit=settings.tpm_limit,
                                      rpm_limit=settings.rpm_limit, safety=settings.rate_safety,
                                      header_max_age_s=settings.header_max_age_seconds, pacing=settings.pacing,
                                      max_pacing_wait_s=settings.max_pacing_wait_seconds,
                                      fallback_block_s=settings.backoff_base_seconds)
        http_options = {"event_hooks": {"response": [self._on_response]}}
        if transport is not None:
            http_options["transport"] = transport
        self._http = groq.DefaultHttpxClient(**http_options)
        try:
            self._model = ChatGroq(model=settings.model, api_key=settings.api_key, temperature=settings.temperature,
                                   timeout=settings.timeout_seconds, max_retries=0, http_client=self._http)
        except BaseException:
            self._http.close()
            raise

    # ----- lifecycle -----

    @property
    def closed(self) -> bool:
        return bool(getattr(self, "_closed", False))

    def close(self) -> None:
        """Close the managed HTTP client. Safe to call more than once; chat() fails afterwards."""
        self._closed = True
        http = getattr(self, "_http", None)
        if http is not None and not http.is_closed:
            http.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # ----- the response hook -----

    def _on_response(self, response):
        """httpx response hook (runs on the sending thread, before groq raises for a 4xx/5xx): only the allowlisted
        rate-limit headers and the status code are read, never the request, its headers or any body. Never raises."""
        from agents.rate_governor import parse_rate_headers
        ticket, status = getattr(self._local, "ticket", None), None
        try:
            status = response.status_code
            snap = parse_rate_headers(response.headers, mono=self._clock(), wall_now=self._wall,
                                      status_code=status)
            self._governor.on_response(ticket, snap, status_code=status)
        except Exception:                                   # noqa: BLE001 - a hook must never break a request
            self._hook_errors += 1
            try:
                if status == 429:
                    self._governor.on_429_without_snapshot(ticket)
            except Exception:                               # noqa: BLE001
                self._hook_errors += 1

    # ----- attempts -----

    def _left(self, deadline):
        return None if deadline is None else deadline - self._clock() - DEADLINE_MARGIN_SECONDS

    def _fail(self, ledger, kind, last, **numbers) -> "LLMUnavailable":
        ledger.stop(kind, **numbers)
        details = {**(last or {"error_type": "LLMUnavailable"}), "kind": kind,
                   **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in numbers.items()},
                   "attempts_made": sum(e["type"] == "attempt" for e in ledger.log),
                   "client_max_retries": self.settings.max_retries}
        if kind in ("deadline", "attempt_budget") and last:
            details["last_error"] = str(last.get("error_type", ""))[:64]
        return LLMUnavailable(unavailable_summary(details), details)

    def _refused(self, ledger, refused, last) -> "LLMUnavailable":
        """P2-B: the governor would not send the attempt (no attempt was made)."""
        numbers = {k: v for k, v in refused.numbers.items()
                   if v is not None and isinstance(v, (int, float, str)) and not isinstance(v, bool)}
        ledger.stop(refused.kind, **numbers)
        details = {"error_type": "RateGovernor", "kind": refused.kind,
                   **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in numbers.items()},
                   "attempts_made": sum(e["type"] == "attempt" for e in ledger.log),
                   "client_max_retries": self.settings.max_retries}
        if last:
            details["last_error"] = str(last.get("error_type", ""))[:64]
        return LLMUnavailable(unavailable_summary(details), details)

    def _block_end(self, kind, details, n) -> float:
        """For the governor only, when P2-A makes no further wait: the end of the deterministic wait P2-A would use
        (provider values first; backoff without jitter). Does not use the client's random source."""
        wait, _ = choose_wait(kind, details, n, self.settings, rand=lambda: 1.0, wall_now=self._wall)
        return self._clock() + float(wait)

    def chat(self, messages: list, tools: list | None = None, *, time_left=None, ledger=None,
             purpose=None) -> ChatReply:
        governor = getattr(self, "_governor", None)
        if governor is not None and self.closed:
            raise RuntimeError("the chat client is closed")
        lc_messages = to_langchain_messages(messages)             # not an attempt: errors propagate, uncounted
        model = self._model.bind_tools(tools) if tools else self._model
        limit = 1 + self.settings.max_retries
        if ledger is None:
            ledger = AttemptLedger(limit)
        deadline = None if time_left is None else self._clock() + float(time_left)
        first, last = len(ledger.log), None
        estimate = None
        if governor is not None:
            from agents.rate_governor import Refused
            from agents.token_estimate import estimate_request
            estimate = estimate_request(messages, tools, purpose)
        waited_until, provider_retry = None, False
        for n in range(1, limit + 1):
            left = self._left(deadline)
            if left is not None and left < MIN_ATTEMPT_SECONDS:
                raise self._fail(ledger, "deadline", last, time_left=max(left, 0.0)) from None
            if ledger.used >= ledger.cap:
                raise self._fail(ledger, "attempt_budget", last, cap=ledger.cap) from None
            ticket, waits, retry_wait = None, None, None
            if governor is not None:
                latest = None if deadline is None else deadline - DEADLINE_MARGIN_SECONDS - MIN_ATTEMPT_SECONDS
                try:
                    ticket = governor.open_ticket(estimate.need, latest_start=latest, waited_until=waited_until,
                                                  provider_retry=provider_retry)
                except Refused as refused:
                    raise self._refused(ledger, refused, last) from None
            with ticket if ticket is not None else contextlib.nullcontext():
                if ticket is not None:
                    try:
                        waits = governor.wait_turn(ticket, sleep=self._sleep, latest_start=latest)
                    except Refused as refused:
                        raise self._refused(ledger, refused, last) from None
                    if waits["pacing_s"] or waits["gate_s"]:
                        ledger.pace(n, waits["pacing_s"], waits["gate_s"], waits["reasons"])
                    left = self._left(deadline)                    # P2-A checks again after any wait
                    if left is not None and left < MIN_ATTEMPT_SECONDS:
                        raise self._fail(ledger, "deadline", last, time_left=max(left, 0.0)) from None
                    if ledger.used >= ledger.cap:
                        raise self._fail(ledger, "attempt_budget", last, cap=ledger.cap) from None
                timeout = self.settings.timeout_seconds if left is None else min(self.settings.timeout_seconds, left)
                entry = ledger.begin(n, timeout)
                if ticket is not None:
                    entry.update(est_input=estimate.input_tokens, est_reserve=estimate.output_reserve,
                                 est_features=estimate.features(), pacing_wait_s=round(waits["pacing_s"], 3),
                                 gate_wait_s=round(waits["gate_s"], 3), wait_reasons=list(waits["reasons"]))
                    governor.mark_sent(ticket, timeout_s=timeout)
                    self._local.ticket = ticket
                started = self._clock()
                try:
                    reply = model.invoke(lc_messages, timeout=timeout)
                except BaseException as error:
                    if ticket is not None:
                        self._local.ticket = None
                        entry.update(headers=ticket.headers, governor=ticket.record())
                    entry["seconds"] = round(self._clock() - started, 3)
                    entry["error_type"] = type(error).__name__[:64]
                    try:
                        kind, retryable = classify_error(error)
                    except Exception:                           # noqa: BLE001 - never mask the original error
                        kind, retryable = None, False
                    if kind is None:
                        entry["outcome"] = "unexpected"
                        raise                                   # unknown exceptions propagate unchanged
                    details = _safe_details(error, (self.settings.api_key,))
                    try:
                        kind, retryable = classify_error(error, details)
                    except Exception:                           # noqa: BLE001
                        pass
                    entry.update(outcome=kind, status_code=details.get("status_code"), limit=details.get("limit"))
                    if kind == "config":
                        raise _config_error(error, self.settings) from None
                    if retryable and str((details.get("headers") or {}).get("x-should-retry", "")).lower() == "false":
                        retryable = False
                        entry["provider_no_retry"] = True
                    last = details
                    if not retryable or n == limit:
                        if ticket is not None:
                            governor.on_classified(ticket, kind, details.get("limit"),
                                                   self._block_end(kind, details, n))
                        raise self._fail(ledger, kind, details) from None
                    wait, source = choose_wait(kind, details, n, self.settings, self._rand,
                                               getattr(self, "_wall", None))
                    left = self._left(deadline)
                    if wait > self.settings.max_wait_seconds or (left is not None
                                                                 and wait + MIN_ATTEMPT_SECONDS > left):
                        if ticket is not None:
                            governor.on_classified(ticket, kind, details.get("limit"), self._clock() + float(wait))
                        raise self._fail(ledger, "wait_exceeds_budget", details,
                                         wait_needed=float(wait), wait_source=source,
                                         max_wait=float(self.settings.max_wait_seconds),
                                         time_left=float(max(left, 0.0)) if left is not None else None) from None
                    entry.update(wait_s=round(float(wait), 3), wait_source=source)
                    ledger.wait_s += float(wait)
                    if ticket is not None:
                        governor.on_classified(ticket, kind, details.get("limit"), self._clock() + float(wait))
                        waited_until, provider_retry = self._clock() + float(wait), ticket.saw_429
                    retry_wait = float(wait)
                else:
                    entry.update(outcome="ok", seconds=round(self._clock() - started, 3))
                    result = from_langchain_reply(reply)
                    if ticket is not None:
                        self._local.ticket = None
                        entry.update(headers=ticket.headers, governor=ticket.record())
                        used = result.usage
                        if isinstance(used.get("input_tokens"), int) and isinstance(used.get("output_tokens"), int):
                            ticket.usage = (used["input_tokens"] - used.get("cached_input_tokens", 0)
                                            + used["output_tokens"])
                    attempts = [dict(e) for e in ledger.log[first:] if e["type"] == "attempt"]
                    return replace(result, meta={"attempts": attempts})
            self._sleep(retry_wait)                       # after the ticket is closed: the gate is free meanwhile
        raise AssertionError("unreachable: the attempt loop always returns or raises")   # pragma: no cover


def _config_error(error, settings) -> "LLMConfigError":
    names = _class_names(error)
    if "AuthenticationError" in names:
        return LLMConfigError("GROQ_API_KEY was rejected by Groq")
    if "PermissionDeniedError" in names:
        return LLMConfigError("Groq refused access (HTTP 403) for this API key or model")
    return LLMConfigError(f"LLM_MODEL {settings.model!r} is not available on Groq")


def make_chat_client(settings: LLMSettings):
    if settings.provider == "groq":
        return GroqChatClient(settings)
    raise LLMConfigError(f"LLM_PROVIDER {settings.provider!r} is not implemented")
