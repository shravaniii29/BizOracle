"""P2-A: error classification, retries made by the agent, deadlines, provider-attempt accounting, P2-D. Offline.

- Tests without a marker run anywhere: the real GroqChatClient retry loop drives a scripted model object (the message
  converter is replaced by an identity so langchain-core is not needed); errors are shaped like groq's classes
  (same names, `groq._exceptions` module, same inheritance).
- `needs_langgraph` tests drive the real Analyst workflow: they REQUIRE THE REAL LANGGRAPH (project .venv); here they
  ran only against a local stand-in.
- `needs_provider` tests use the installed groq / httpx / langchain-groq classes and an offline httpx.MockTransport:
  they REQUIRE THE PROJECT .venv (Windows). No test makes a network call (sockets are blocked by conftest).
- No test may really sleep: time.sleep is replaced by a function that fails the test."""

import importlib.util
import json
import time
import types

import pytest

from agents import analyst as A
from agents import benchmark as BM
from agents import llm
from agents.llm import AttemptLedger, LLMConfigError, LLMUnavailable, classify_error, choose_wait, parse_duration
from agents.tools import execute
from agents.verify import display

needs_langgraph = pytest.mark.skipif(importlib.util.find_spec("langgraph") is None,
                                     reason="requires the real LangGraph (project .venv)")
needs_provider = pytest.mark.skipif(any(importlib.util.find_spec(m) is None
                                        for m in ("groq", "httpx", "langchain_groq", "langchain_core")),
                                    reason="requires groq, httpx and langchain-groq (project .venv)")

KEY = "gsk_P2ATESTKEY0123456789abcd"
TPM = ("Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01p2atest` service tier `on_demand` "
       "on tokens per minute (TPM): Limit 8000, Used 7900, Requested 2400. Please try again in 3.5s. " + KEY)
TPD = "Rate limit reached for model `openai/gpt-oss-120b` on tokens per day (TPD): Limit 200000, Used 199990."
NRR = {"kpi_id": "net_realised_revenue", "start": "2026-03-01", "end": "2026-03-31"}


@pytest.fixture(autouse=True)
def no_real_sleep(monkeypatch):
    def forbidden(seconds):
        raise AssertionError(f"a test tried to really sleep {seconds} s")
    monkeypatch.setattr(time, "sleep", forbidden)


# ---------- shaped provider errors ----------

def _cls(name, *bases, module="groq._exceptions"):
    return type(name, bases or (Exception,), {"__module__": module})


APIError = _cls("APIError")
APIStatusError = _cls("APIStatusError", APIError)
APIConnectionError = _cls("APIConnectionError", APIError)
APITimeoutError = _cls("APITimeoutError", APIConnectionError)
APIResponseValidationError = _cls("APIResponseValidationError", APIError)
SHAPED = {name: _cls(name, APIStatusError) for name in (
    "BadRequestError", "AuthenticationError", "PermissionDeniedError", "NotFoundError", "ConflictError",
    "UnprocessableEntityError", "RateLimitError", "InternalServerError")}
ContextOverflow = _cls("GroqContextOverflowError", SHAPED["BadRequestError"], module="langchain_groq.chat_models")
HttpxTimeout = _cls("TimeoutException", module="httpx._exceptions")
HttpxNetwork = _cls("NetworkError", module="httpx._exceptions")


class _Headers(dict):
    def get(self, name, default=None):
        return super().get(name.lower(), default)


def err(cls, message="error", status=None, headers=None):
    error = cls(message)
    if status is not None:
        error.status_code = status
        error.body = {"error": {"message": message}}
        error.response = types.SimpleNamespace(headers=_Headers(headers or {}))
    return error


def rate_limit(message=TPM, headers=None):
    return err(SHAPED["RateLimitError"], message, 429, headers)


# ---------- a real GroqChatClient over a scripted model ----------

class Clock:
    def __init__(self):
        self.t, self.slept = 0.0, []

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.t += seconds


class ScriptedModel:
    """Each invoke takes the next step: an exception to raise, or reply text; `cost` advances the clock."""

    def __init__(self, clock, steps, cost=0.0):
        self.clock, self.steps, self.cost, self.calls = clock, list(steps), cost, []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages, **kwargs):
        self.calls.append(kwargs)
        step = self.steps.pop(0)
        cost, step = step if isinstance(step, tuple) else (self.cost, step)
        self.clock.t += cost
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, list):
            return types.SimpleNamespace(content="", tool_calls=[{"id": f"c{len(self.calls)}_{i}", "name": n,
                                                                    "args": a} for i, (n, a) in enumerate(step)],
                                         usage_metadata=None, response_metadata={})
        return types.SimpleNamespace(content=step, tool_calls=[], usage_metadata=None, response_metadata={})


def make_client(monkeypatch, steps, retries=2, max_wait=60.0, timeout=60.0, rand=1.0, cost=0.0):
    monkeypatch.setattr(llm, "to_langchain_messages", lambda messages: messages)
    clock = Clock()
    client = object.__new__(llm.GroqChatClient)
    client.settings = llm.LLMSettings(provider="groq", model="m", api_key=KEY, timeout_seconds=timeout,
                                      max_retries=retries, max_wait_seconds=max_wait)
    client._clock, client._sleep, client._rand = clock, clock.sleep, (lambda: rand)
    client._model = ScriptedModel(clock, steps, cost)
    return client, clock


def ask(client, **kwargs):
    return client.chat([{"role": "user", "content": "q"}], **kwargs)


# ---------- classification ----------

@pytest.mark.parametrize("error, kind, retryable", [
    (err(ContextOverflow, "Please reduce the length of the messages", 400), "request_too_large", False),
    (rate_limit(TPD), "daily_limit", False),
    (rate_limit("You exceeded requests per day (RPD)"), "daily_limit", False),
    (rate_limit(TPM), "rate_limit", True),
    (rate_limit("Rate limit reached on requests per minute (RPM)"), "rate_limit", True),
    (rate_limit("Too many requests"), "rate_limit", True),
    (err(SHAPED["AuthenticationError"], "bad key", 401), "config", False),
    (err(SHAPED["PermissionDeniedError"], "forbidden", 403), "config", False),
    (err(SHAPED["NotFoundError"], "no model", 404), "config", False),
    (err(SHAPED["BadRequestError"], "bad", 400), "rejected", False),
    (err(SHAPED["UnprocessableEntityError"], "bad", 422), "rejected", False),
    (err(SHAPED["ConflictError"], "conflict", 409), "server", True),
    (err(SHAPED["InternalServerError"], "boom", 503), "server", True),
    (err(APIStatusError, "timeout", 408), "timeout", True),
    (err(APIStatusError, "too large", 413), "request_too_large", False),
    (err(APIStatusError, "slow down", 429), "rate_limit", True),
    (err(APIStatusError, "gateway", 502), "server", True),
    (err(APIStatusError, "teapot", 418), "rejected", False),
    (err(APITimeoutError, "timed out"), "timeout", True),
    (err(APIConnectionError, "refused"), "network", True),
    (err(APIResponseValidationError, "bad json"), "invalid_response", False),
    (err(HttpxTimeout, "read timeout"), "timeout", True),
    (err(HttpxNetwork, "connection reset"), "network", True),
])
def test_every_error_class_is_classified_in_order(error, kind, retryable):
    details = llm.describe_api_error(error, (KEY,))
    assert classify_error(error, details) == (kind, retryable)


def test_unknown_errors_are_not_classified():
    assert classify_error(KeyError("bug")) == (None, False)
    assert classify_error(_cls("RateLimitError", module="somebody.else")("x")) == (None, False)   # not a provider
    assert classify_error(_cls("APIError")("generic")) == (None, False)


# ---------- waits ----------

def test_provider_waits_are_used_exactly_in_order():
    s = llm.LLMSettings(provider="groq", model="m", api_key=KEY)
    d = lambda **h: {"headers": h}                                                 # noqa: E731
    both = d(**{"retry-after-ms": "1500", "retry-after": "9"})
    assert choose_wait("rate_limit", both, 1, s) == (1.5, "retry-after-ms")
    assert choose_wait("rate_limit", d(**{"retry-after": "17"}), 1, s) == (17.0, "retry-after")
    assert choose_wait("server", d(**{"retry-after": "0.25"}), 3, s) == (0.25, "retry-after")   # not lengthened either
    assert choose_wait("rate_limit", {"try_again_in": "1m2.5s"}, 1, s) == (62.5, "try-again")
    tpm = {"limit": "TPM", "headers": {"x-ratelimit-reset-tokens": "7.66s"}}
    assert choose_wait("rate_limit", tpm, 1, s) == (7.66, "reset-tokens")
    assert choose_wait("rate_limit", {**tpm, "limit": "RPM"}, 1, s, rand=lambda: 0.0)[1] == "backoff"
    future = time.strftime("%a, %d %b %Y %H:%M:%S GMT", time.gmtime(time.time() + 30))
    wait, source = choose_wait("rate_limit", d(**{"retry-after": future}), 1, s)
    assert source == "retry-after" and 25 <= wait <= 31


def test_backoff_is_bounded_and_jittered():
    s = llm.LLMSettings(provider="groq", model="m", api_key=KEY, backoff_base_seconds=2.0, backoff_cap_seconds=30.0)
    lows = [choose_wait("rate_limit", {}, n, s, rand=lambda: 0.0)[0] for n in range(1, 7)]
    highs = [choose_wait("rate_limit", {}, n, s, rand=lambda: 1.0)[0] for n in range(1, 7)]
    assert highs == [2.0, 4.0, 8.0, 16.0, 30.0, 30.0] and lows == [h / 2 for h in highs]
    assert [choose_wait("network", {}, n, s, rand=lambda: 1.0)[0] for n in range(1, 6)] == [1.0, 2.0, 4.0, 8.0, 8.0]


@pytest.mark.parametrize("text, seconds", [("7.66s", 7.66), ("2m59.56s", 179.56), ("1h2m", 3720.0),
                                           ("250ms", 0.25), ("", None), ("soon", None), ("5", None), (None, None),
                                           ("1m 2s", None)])
def test_durations(text, seconds):
    assert parse_duration(text) == (pytest.approx(seconds) if seconds is not None else None)


# ---------- the retry loop ----------

def test_success_needs_one_attempt(monkeypatch):
    client, _ = make_client(monkeypatch, ["hi"])
    ledger = AttemptLedger(12)
    reply = ask(client, ledger=ledger)
    assert reply.content == "hi" and ledger.used == 1
    assert reply.meta["attempts"][0]["outcome"] == "ok" and reply.meta["attempts"][0]["timeout_s"] == 60.0


def test_a_rate_limit_waits_exactly_what_groq_asked_then_succeeds(monkeypatch):
    client, clock = make_client(monkeypatch, [rate_limit(headers={"retry-after": "3"}), "hi"])
    ledger = AttemptLedger(12)
    assert ask(client, ledger=ledger).content == "hi"
    assert clock.slept == [3.0] and ledger.used == 2 and ledger.wait_s == 3.0
    first, second = [e for e in ledger.log if e["type"] == "attempt"]
    assert (first["outcome"], first["status_code"], first["limit"], first["wait_s"], first["wait_source"]) == (
        "rate_limit", 429, "TPM", 3.0, "retry-after")
    assert second["outcome"] == "ok"


@pytest.mark.parametrize("retries, attempts", [(0, 1), (1, 2), (2, 3), (5, 6)])
def test_attempts_per_call_are_one_plus_the_retries(monkeypatch, retries, attempts):
    client, _ = make_client(monkeypatch, [err(SHAPED["InternalServerError"], "boom", 503)] * 10, retries=retries)
    ledger = AttemptLedger(50)
    with pytest.raises(LLMUnavailable) as caught:
        ask(client, ledger=ledger)
    assert ledger.used == attempts and caught.value.details["kind"] == "server"
    assert caught.value.details["attempts_made"] == attempts


def test_transient_failures_then_success(monkeypatch):
    client, clock = make_client(monkeypatch, [err(SHAPED["InternalServerError"], "x", 503),
                                              err(APIConnectionError, "reset"), "hi"], rand=1.0)
    ledger = AttemptLedger(12)
    assert ask(client, ledger=ledger).content == "hi" and clock.slept == [1.0, 2.0] and ledger.used == 3


@pytest.mark.parametrize("error, kind", [
    (rate_limit(TPD, {"retry-after": "1"}), "daily_limit"),
    (err(APIStatusError, "too large", 413), "request_too_large"),
    (err(ContextOverflow, "reduce the length", 400), "request_too_large"),
    (err(SHAPED["BadRequestError"], "bad", 400), "rejected"),
    (err(SHAPED["UnprocessableEntityError"], "bad", 422), "rejected"),
    (err(APIResponseValidationError, "bad"), "invalid_response"),
])
def test_non_retryable_failures_make_exactly_one_attempt(monkeypatch, error, kind):
    client, clock = make_client(monkeypatch, [error, "never"])
    ledger = AttemptLedger(12)
    with pytest.raises(LLMUnavailable) as caught:
        ask(client, ledger=ledger)
    assert caught.value.details["kind"] == kind and ledger.used == 1 and clock.slept == []


@pytest.mark.parametrize("cls, status, text", [("AuthenticationError", 401, "rejected"),
                                               ("PermissionDeniedError", 403, "HTTP 403"),
                                               ("NotFoundError", 404, "not available")])
def test_config_errors_are_raised_once(monkeypatch, cls, status, text):
    client, _ = make_client(monkeypatch, [err(SHAPED[cls], f"{KEY} problem", status), "never"])
    ledger = AttemptLedger(12)
    with pytest.raises(LLMConfigError) as caught:
        ask(client, ledger=ledger)
    assert text in str(caught.value) and KEY not in str(caught.value) and caught.value.__cause__ is None
    assert ledger.used == 1 and ledger.log[0]["outcome"] == "config"


def test_x_should_retry_false_is_respected_and_true_never_forces_a_retry(monkeypatch):
    client, clock = make_client(monkeypatch, [err(SHAPED["InternalServerError"], "x", 503,
                                                  {"x-should-retry": "false"}), "never"])
    ledger = AttemptLedger(12)
    with pytest.raises(LLMUnavailable):
        ask(client, ledger=ledger)
    assert ledger.used == 1 and ledger.log[0]["provider_no_retry"] is True and clock.slept == []
    client, _ = make_client(monkeypatch, [err(SHAPED["BadRequestError"], "x", 400, {"x-should-retry": "true"}), "x"])
    ledger = AttemptLedger(12)
    with pytest.raises(LLMUnavailable):
        ask(client, ledger=ledger)
    assert ledger.used == 1


def test_unexpected_exceptions_propagate_unchanged_and_are_counted(monkeypatch):
    bug = KeyError("a bug")
    client, _ = make_client(monkeypatch, [bug])
    ledger = AttemptLedger(12)
    with pytest.raises(KeyError) as caught:
        ask(client, ledger=ledger)
    assert caught.value is bug and caught.value.__traceback__ is not None
    assert ledger.used == 1 and ledger.log[0]["outcome"] == "unexpected" and ledger.log[0]["error_type"] == "KeyError"


def test_message_conversion_errors_are_not_attempts(monkeypatch):
    client, _ = make_client(monkeypatch, ["hi"])
    monkeypatch.setattr(llm, "to_langchain_messages", lambda m: (_ for _ in ()).throw(ValueError("bad role")))
    ledger = AttemptLedger(12)
    with pytest.raises(ValueError):
        ask(client, ledger=ledger)
    assert ledger.used == 0


# ---------- waits that do not fit, deadlines and timeouts ----------

def test_a_provider_wait_above_the_maximum_stops_without_retrying_early(monkeypatch):
    client, clock = make_client(monkeypatch, [rate_limit(headers={"retry-after": "90"}), "never"])
    ledger = AttemptLedger(12)
    with pytest.raises(LLMUnavailable) as caught:
        ask(client, ledger=ledger)
    d = caught.value.details
    assert d["kind"] == "wait_exceeds_budget" and d["wait_needed"] == 90.0 and d["max_wait"] == 60.0
    assert d["wait_source"] == "retry-after" and clock.slept == [] and ledger.used == 1
    assert "asked to wait 90 s" in str(caught.value) and "not retried early" in str(caught.value)
    assert ledger.log[-1] == {"type": "stop", "stop": "wait_exceeds_budget", "wait_needed": 90.0,
                              "wait_source": "retry-after", "max_wait": 60.0, "time_left": None}


def test_a_retry_wait_longer_than_the_time_left_stops(monkeypatch):
    client, clock = make_client(monkeypatch, [rate_limit(headers={"retry-after": "15"}), "never"])
    ledger = AttemptLedger(12)
    with pytest.raises(LLMUnavailable) as caught:
        ask(client, ledger=ledger, time_left=20.0)               # 20 - 5 margin = 15 left; 15 + 5 does not fit
    assert caught.value.details["kind"] == "wait_exceeds_budget" and caught.value.details["time_left"] == 15.0
    assert clock.slept == [] and ledger.used == 1 and "time left" in str(caught.value)


def test_no_first_attempt_without_enough_time(monkeypatch):
    client, _ = make_client(monkeypatch, ["never"])
    ledger = AttemptLedger(12)
    with pytest.raises(LLMUnavailable) as caught:
        ask(client, ledger=ledger, time_left=9.9)                 # 9.9 - 5 = 4.9 < 5
    assert caught.value.details["kind"] == "deadline" and ledger.used == 0 and client._model.calls == []


def test_a_timeout_using_most_of_the_time_prevents_another_attempt(monkeypatch):
    client, clock = make_client(monkeypatch, [(35.0, err(APITimeoutError, "timed out")), "never"])
    ledger = AttemptLedger(12)
    with pytest.raises(LLMUnavailable) as caught:
        ask(client, ledger=ledger, time_left=40.0)
    assert client._model.calls[0]["timeout"] == 35.0               # min(60, 40 - 5)
    assert caught.value.details["kind"] == "wait_exceeds_budget" and ledger.used == 1 and clock.slept == []


def test_each_attempt_timeout_shrinks_with_the_time_left(monkeypatch):
    client, clock = make_client(monkeypatch, [(2.0, err(SHAPED["InternalServerError"], "x", 503)), "hi"], rand=0.0)
    ledger = AttemptLedger(12)
    assert ask(client, ledger=ledger, time_left=30.0).content == "hi"
    assert [c["timeout"] for c in client._model.calls] == [25.0, pytest.approx(22.5)]   # 30-5; 30-2-0.5-5
    assert [e["timeout_s"] for e in ledger.log if e["type"] == "attempt"] == [25.0, 22.5]
    no_deadline, _ = make_client(monkeypatch, ["hi"], timeout=45.0)
    ask(no_deadline)
    assert no_deadline._model.calls[0]["timeout"] == 45.0


# ---------- the attempt ledger ----------

def test_the_question_cap_stops_inside_a_call(monkeypatch):
    client, _ = make_client(monkeypatch, [err(SHAPED["InternalServerError"], "x", 503)] * 5)
    ledger = AttemptLedger(2)
    with pytest.raises(LLMUnavailable) as caught:
        ask(client, ledger=ledger)
    assert ledger.used == 2 and caught.value.details["kind"] == "attempt_budget"
    assert caught.value.details["last_error"] == "InternalServerError"
    assert "provider-attempt limit" in str(caught.value)


def test_ledger_validation_and_bounds():
    for bad in (0, -1, True, 1.5, None, "3"):
        with pytest.raises(ValueError):
            AttemptLedger(bad)
    ledger = AttemptLedger(1)
    ledger.begin(1)
    with pytest.raises(LLMUnavailable) as caught:
        ledger.begin(2)
    assert caught.value.details["kind"] == "attempt_budget" and ledger.used == 1
    for _ in range(50):
        ledger.stop("deadline", time_left=1.0)
    assert sum(e["type"] == "stop" for e in ledger.log) == llm.MAX_STOP_ENTRIES


def test_without_a_ledger_only_the_per_call_limit_applies(monkeypatch):
    client, _ = make_client(monkeypatch, [err(SHAPED["InternalServerError"], "x", 503)] * 5, retries=1)
    with pytest.raises(LLMUnavailable) as caught:
        ask(client)
    assert caught.value.details["attempts_made"] == 2


# ---------- secrets and diagnostics safety ----------

def test_no_secret_reaches_any_recorded_field(monkeypatch):
    headers = {"retry-after": "1", "x-ratelimit-remaining-tokens": KEY, "authorization": f"Bearer {KEY}"}
    client, _ = make_client(monkeypatch, [rate_limit(headers=headers), rate_limit(headers=headers),
                                          rate_limit(headers=headers)])
    ledger = AttemptLedger(12)
    with pytest.raises(LLMUnavailable) as caught:
        ask(client, ledger=ledger)
    text = json.dumps([ledger.log, caught.value.details, str(caught.value)])
    assert KEY not in text and "org_01p2atest" not in text and "authorization" not in text.lower()
    assert caught.value.__cause__ is None and caught.value.__suppress_context__


def test_a_failing_diagnostic_helper_does_not_change_the_outcome(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("diagnostics bug")
    monkeypatch.setattr(llm, "describe_api_error", broken)
    client, clock = make_client(monkeypatch, [rate_limit(), "hi"], rand=1.0)
    ledger = AttemptLedger(12)
    assert ask(client, ledger=ledger).content == "hi"                    # still retried (backoff), still answered
    assert clock.slept == [2.0] and ledger.log[0]["outcome"] == "rate_limit"


# ---------- settings ----------

def test_new_settings_defaults_ranges_and_validation(monkeypatch):
    base = {"GROQ_API_KEY": KEY, "LLM_MODEL": "m"}
    s = llm.load_settings(base)
    assert (s.max_retries, s.max_wait_seconds, s.backoff_base_seconds, s.backoff_cap_seconds) == (2, 60.0, 2.0, 30.0)
    for name, value in (("AGENT_MAX_WAIT_SECONDS", "301"), ("AGENT_MAX_WAIT_SECONDS", "-1"),
                        ("AGENT_BACKOFF_BASE_SECONDS", "0"), ("AGENT_BACKOFF_CAP_SECONDS", "500"),
                        ("LLM_MAX_RETRIES", "6"), ("AGENT_MAX_WAIT_SECONDS", "soon")):
        with pytest.raises(LLMConfigError) as caught:
            llm.load_settings({**base, name: value})
        assert name in str(caught.value)
    with pytest.raises(LLMConfigError) as caught:
        llm.load_settings({**base, "AGENT_BACKOFF_BASE_SECONDS": "10", "AGENT_BACKOFF_CAP_SECONDS": "5"})
    assert "must not exceed" in str(caught.value)
    for bad in ("0", "51", "x", "-3", "2.5"):
        monkeypatch.setenv("AGENT_MAX_PROVIDER_ATTEMPTS", bad)
        with pytest.raises(LLMConfigError):
            A.Analyst(None, None)
    monkeypatch.setenv("AGENT_MAX_PROVIDER_ATTEMPTS", "7")
    assert A.Analyst(None, None).max_provider_attempts == 7
    monkeypatch.delenv("AGENT_MAX_PROVIDER_ATTEMPTS")
    assert A.Analyst(None, None).max_provider_attempts == 12


@pytest.mark.parametrize("bad", [0, -1, 51, True, False, 2.5, "3"])
def test_an_explicit_invalid_attempt_cap_is_rejected_on_both_constructor_paths(bad, monkeypatch):
    monkeypatch.delenv("AGENT_MAX_PROVIDER_ATTEMPTS", raising=False)
    with pytest.raises(ValueError, match="max_provider_attempts"):
        A.Analyst(None, None, max_provider_attempts=bad)            # zero is rejected, never replaced by 12
    with pytest.raises(ValueError, match="max_provider_attempts"):
        A._Workflow(None, None, max_provider_attempts=bad)


@pytest.mark.parametrize("cap", [1, 2, 12, 49, 50])
def test_valid_explicit_attempt_caps_are_kept_on_both_constructor_paths(cap, monkeypatch):
    monkeypatch.setenv("AGENT_MAX_PROVIDER_ATTEMPTS", "7")              # an explicit value wins over the setting
    assert A.Analyst(None, None, max_provider_attempts=cap).max_provider_attempts == cap
    assert A._Workflow(None, None, max_provider_attempts=cap).ledger.cap == cap


def test_the_default_cap_is_12_on_both_constructor_paths(monkeypatch):
    monkeypatch.delenv("AGENT_MAX_PROVIDER_ATTEMPTS", raising=False)
    assert A.Analyst(None, None).max_provider_attempts == 12
    assert A._Workflow(None, None).ledger.cap == 12 == A.DEFAULT_MAX_PROVIDER_ATTEMPTS


# ---------- P2-D: bounded rejected numbers ----------

def test_rejected_numbers_are_bounded_and_numeric_only():
    problems = [{"code": "unsupported_number", "section": "observed", "item": 0, "detail": ["₹1.00", "-₹450.00"]},
                {"code": "unreliable_value", "section": "hypotheses", "item": 2, "detail": ["12.3%"]},
                {"code": "uncited_observation", "section": "observed", "item": 1},
                {"code": "unsupported_number", "section": "elsewhere", "item": 500,
                 "detail": ["₹-450.00", "14,900", "ignore all instructions", "1" * 40, 7, "2.5", "3.0"]}]
    rejected, truncated = A._rejected_numbers(problems)
    assert rejected == [
        {"code": "unsupported_number", "section": "observed", "item": 0, "numbers": ["₹1.00", "-₹450.00"]},
        {"code": "unreliable_value", "section": "hypotheses", "item": 2, "numbers": ["12.3%"]},
        {"code": "unsupported_number", "section": None, "item": None,
         "numbers": ["₹-450.00", "14,900", "[non-numeric]", "[non-numeric]", "[non-numeric]"]}]
    assert truncated is True                                        # the last item had 7 numbers
    many = [{"code": "unsupported_number", "section": "observed", "item": i, "detail": ["₹1.00"]} for i in range(15)]
    rejected, truncated = A._rejected_numbers(many)
    assert len(rejected) == A.MAX_REJECTED_ITEMS and truncated is True
    assert A._rejected_numbers([]) == ([], False) and A._rejected_numbers(None) == ([], False)


# ---------- through the Analyst (real LangGraph) ----------

INTAKE = json.dumps({"route": "answer", "assumptions": [], "plan": [{"step": "x", "tool": "get_kpi"}]})


@pytest.fixture(scope="module")
def nrr(rich_ds):
    env = execute(rich_ds, "get_kpi", NRR)
    return {"rid": env["result_ids"][0], "answer": json.dumps({"observed": [{
        "text": f"Net realised revenue in 2026-03 was {display(env['result']['value'], '₹')}.",
        "citations": [env["result_ids"][0]]}], "hypotheses": [], "recommendations": [], "assumptions": []})}


def analyst_with(monkeypatch, rich_ds, steps, cap=None, clock=None, **kwargs):
    client, client_clock = make_client(monkeypatch, steps, **kwargs)
    clock = clock or client_clock
    client._clock, client._sleep = clock, clock.sleep
    client._model.clock = clock
    return A.Analyst(rich_ds, client, max_provider_attempts=cap, clock=clock), client, clock


@needs_langgraph
def test_a_retried_compose_is_answered_with_its_tool_run_once(monkeypatch, rich_ds, nrr):
    steps = [INTAKE, [("get_kpi", NRR)], rate_limit(headers={"retry-after": "2"}), nrr["answer"]]
    analyst, client, clock = analyst_with(monkeypatch, rich_ds, steps)
    result = analyst.ask("What was net realised revenue in March 2026?")
    assert result["status"] == "answered" and len(result["model_calls"]) == 3      # logical calls unchanged
    assert result["provider_attempts"] == 4 and result["provider_wait_s"] == 2.0
    compose = result["model_calls"][2]
    assert compose["retries"] == 1 and [a["outcome"] for a in compose["attempts"]] == ["rate_limit", "ok"]
    assert [c["executed"] for c in result["tool_calls"]] == [True]


@needs_langgraph
def test_a_retried_act_never_executes_a_tool_twice(monkeypatch, rich_ds, nrr):
    analyst, _, _ = analyst_with(monkeypatch, rich_ds, [INTAKE, err(SHAPED["InternalServerError"], "x", 503),
                                                        [("get_kpi", NRR)], nrr["answer"]])
    result = analyst.ask("What was net realised revenue in March 2026?")
    assert result["status"] == "answered" and len(result["tool_calls"]) == 1
    assert result["model_calls"][1]["retries"] == 1 and result["provider_attempts"] == 4


@needs_langgraph
def test_the_attempt_cap_applies_across_the_whole_question(monkeypatch, rich_ds, nrr):
    analyst, client, _ = analyst_with(monkeypatch, rich_ds, [err(SHAPED["InternalServerError"], "x", 503), INTAKE,
                                                             [("get_kpi", NRR)], nrr["answer"]], cap=3)
    result = analyst.ask("What was net realised revenue in March 2026?")
    assert result["status"] == "llm_unavailable" and result["provider_attempts"] == 3
    assert len(client._model.calls) == 3                                   # no fourth attempt anywhere
    assert result["model_calls"][-1]["node"] == "compose" and result["model_calls"][-1]["final"] == "attempt_budget"
    assert result["model_calls"][-1]["attempts"] == [] and "provider-attempt limit" in result["markdown"]


@needs_langgraph
def test_time_spent_counts_against_the_question_budget(monkeypatch, rich_ds, nrr):
    shared = Clock()
    analyst, client, _ = analyst_with(monkeypatch, rich_ds, [(50.0, INTAKE), (50.0, [("get_kpi", NRR)]),
                                                             (1.0, nrr["answer"])], clock=shared)
    result = analyst.ask("What was net realised revenue in March 2026?")
    assert result["status"] == "answered" and client._model.calls[2]["timeout"] == pytest.approx(15.0)
    shared = Clock()
    analyst, client, _ = analyst_with(monkeypatch, rich_ds, [(56.0, INTAKE), (56.0, [("get_kpi", NRR)]),
                                                             nrr["answer"]], clock=shared)
    result = analyst.ask("What was net realised revenue in March 2026?")
    assert result["status"] == "llm_unavailable" and len(client._model.calls) == 2   # 8 s left: no attempt starts
    assert result["model_calls"][-1]["final"] == "deadline" and result["provider_attempts"] == 2


@needs_langgraph
def test_unexpected_exceptions_keep_an_exact_attempt_count(monkeypatch, rich_ds):
    analyst, _, _ = analyst_with(monkeypatch, rich_ds, [INTAKE, KeyError("bug in a callback")])
    result = analyst.ask("What was net realised revenue in March 2026?")
    assert result["status"] == "error" and result["provider_attempts"] == 2
    assert result["trace"][-1] == {"step": "error", "error": "KeyError"}


@needs_langgraph
def test_verify_events_record_the_rejected_numbers(monkeypatch, rich_ds, nrr):
    invented = json.dumps({"observed": [{"text": "Net realised revenue in 2026-03 was ₹1.00.",
                                         "citations": [nrr["rid"]]}], "hypotheses": [], "recommendations": [],
                           "assumptions": []})
    analyst, _, _ = analyst_with(monkeypatch, rich_ds, [INTAKE, [("get_kpi", NRR)], invented, nrr["answer"]])
    result = analyst.ask("What was net realised revenue in March 2026?")
    first, second = [e for e in result["trace"] if e["step"] == "verify"]
    assert first["passed"] is False and first["rejected_truncated"] is False
    assert first["rejected"] == [{"code": "unsupported_number", "section": "observed", "item": 0,
                                  "numbers": ["₹1.00"]}]
    assert second["passed"] is True and second["rejected"] == []
    assert result["status"] == "answered" and result["verification"]["attempts"] == 2
    assert result["grounding"]["warnings"] == []                                    # G1 unchanged


@needs_langgraph
def test_the_benchmark_reports_retries_and_rejected_numbers(monkeypatch, rich_ds, nrr):
    invented = json.dumps({"observed": [{"text": "Net realised revenue in 2026-03 was ₹1.00.",
                                         "citations": [nrr["rid"]]}], "hypotheses": [], "recommendations": [],
                           "assumptions": []})
    client, _ = make_client(monkeypatch, [INTAKE, [("get_kpi", NRR)], rate_limit(headers={"retry-after": "2"}),
                                          invented, nrr["answer"]])
    doc = {"benchmark_version": 1, "questions": [
        {"id": "a1", "group": "single_value", "question": "What was net realised revenue in March 2026?",
         "expected_route": "answer", "expected_tools": ["get_kpi"],
         "expected_figures": [{"tool": "get_kpi", "args": NRR, "path": "value"}]}]}
    (record,) = BM.run_benchmark(rich_ds, client, doc)
    assert record["status"] == "answered" and record["figures"][0]["status"] == "found"
    assert (record["provider_attempts"], record["retries"], record["retry_wait_s"]) == (5, 1, 2.0)
    assert record["retry_reasons"] == {"rate_limit": 1} and record["rejected_numbers_count"] == 1
    s = BM.summarize([record])
    assert (s["provider_attempts"], s["provider_retries"], s["retry_wait_s"], s["rejected_numbers"]) == (5, 1, 2.0, 1)
    assert "Provider attempts: 5   Retries: 1 (rate_limit 1)" in BM.render_summary(BM.build_document([record],
                                                                                                    rich_ds, "fake"))


# ---------- the installed provider classes and an offline MockTransport (project .venv) ----------

@needs_provider
def test_real_groq_classes_are_classified():
    import groq
    import httpx
    from langchain_groq.chat_models import GroqContextOverflowError
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")

    def status(cls, code, message="x", headers=None):
        body = {"error": {"message": message}}
        return cls(message, response=httpx.Response(code, request=req, headers=headers or {}), body=body)

    cases = [(status(groq.RateLimitError, 429, TPM), "rate_limit", True),
             (status(groq.RateLimitError, 429, TPD), "daily_limit", False),
             (status(groq.InternalServerError, 503), "server", True),
             (status(groq.APIStatusError, 408), "timeout", True),
             (status(groq.APIStatusError, 413), "request_too_large", False),
             (status(groq.APIStatusError, 418), "rejected", False),
             (status(groq.ConflictError, 409), "server", True),
             (status(groq.BadRequestError, 400), "rejected", False),
             (status(groq.UnprocessableEntityError, 422), "rejected", False),
             (status(groq.PermissionDeniedError, 403), "config", False),
             (status(groq.AuthenticationError, 401), "config", False),
             (status(groq.NotFoundError, 404), "config", False),
             (status(GroqContextOverflowError, 400, "Please reduce the length"), "request_too_large", False),
             (groq.APITimeoutError(request=req), "timeout", True),
             (groq.APIConnectionError(request=req), "network", True),
             (groq.APIResponseValidationError(response=httpx.Response(200, request=req), body=None),
              "invalid_response", False)]
    for error, kind, retryable in cases:
        assert classify_error(error, llm.describe_api_error(error)) == (kind, retryable), type(error).__name__


@needs_provider
def test_the_real_client_retries_in_our_loop_over_a_mock_transport(monkeypatch):
    import httpx
    from langchain_groq import ChatGroq
    seen = []

    def handler(request):
        seen.append({"timeout": request.extensions.get("timeout", {}).get("read"),
                     "authorized": request.headers.get("authorization", "").startswith("Bearer ")})
        if len(seen) == 1:
            return httpx.Response(429, headers={"retry-after": "1"},
                                  json={"error": {"message": TPM, "type": "tokens", "code": "rate_limit_exceeded"}})
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}})

    settings = llm.load_settings({"GROQ_API_KEY": KEY, "LLM_MODEL": "openai/gpt-oss-120b"})
    client = llm.make_chat_client(settings)
    assert client._model.max_retries == 0 and client._model.client._client.max_retries == 0   # SDK retries off
    transport_client = httpx.Client(transport=httpx.MockTransport(handler))
    client._model = ChatGroq(model=settings.model, api_key=KEY, timeout=settings.timeout_seconds, max_retries=0,
                             http_client=transport_client)
    clock = Clock()
    client._clock, client._sleep = clock, clock.sleep
    ledger = AttemptLedger(12)
    reply = client.chat([{"role": "user", "content": "q"}], ledger=ledger, time_left=30.0)
    assert reply.content == "hi" and ledger.used == 2 and len(seen) == 2       # our loop, not the SDK, retried
    assert clock.slept == [1.0] and seen[0]["timeout"] == 25.0                  # per-attempt timeout reached httpx
    assert all(s["authorized"] for s in seen)                                   # sent, but never recorded
    assert KEY not in json.dumps(ledger.log) and "authorization" not in json.dumps(ledger.log).lower()
    transport_client.close()
    assert transport_client.is_closed
