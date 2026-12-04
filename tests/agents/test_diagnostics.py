"""Model-call diagnostics (CP 3.4 T0): per-call usage (input, output, total, cached input, reasoning), the provider's
rate-limit information (limit type, figures, retry-after, headers), and redaction of the API key. Offline: sockets are
blocked (conftest), no Groq call is made.

- The pure functions in agents.llm run anywhere.
- Tests marked `needs_groq` / `needs_langchain` build real groq exceptions or LangChain messages: they REQUIRE the
  project .venv (Windows) and are skipped where those packages are not installed.
- Tests marked `needs_langgraph` drive the real Analyst workflow: they REQUIRE THE REAL LANGGRAPH (project .venv);
  during development they ran only against a local stand-in for LangGraph's interface."""

import importlib.util
import json

import pytest

from agents import benchmark as BM
from agents import llm
from agents.llm import ChatReply, LLMUnavailable, describe_api_error, normalise_usage, redact, unavailable_summary

needs_langgraph = pytest.mark.skipif(importlib.util.find_spec("langgraph") is None,
                                     reason="requires the real LangGraph (project .venv)")
needs_groq = pytest.mark.skipif(importlib.util.find_spec("groq") is None or importlib.util.find_spec("httpx") is None,
                                reason="requires groq and httpx (project .venv)")
needs_langchain = pytest.mark.skipif(importlib.util.find_spec("langchain_core") is None,
                                     reason="requires langchain-core (project .venv)")

KEY = "gsk_TESTKEY0123456789abcdef"
TPM_MESSAGE = ("Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01kexample` service tier "
               "`on_demand` on tokens per minute (TPM): Limit 8000, Used 7950, Requested 2412. Please try again in "
               f"17.25s. Need more tokens? Upgrade. (key {KEY})")


class Headers(dict):
    def get(self, name, default=None):
        return super().get(name.lower(), default)


class FakeResponse:
    def __init__(self, headers):
        self.headers = Headers(headers)


class FakeRateLimitError(Exception):
    """Shaped like groq.RateLimitError: status_code, body and response.headers."""

    def __init__(self, message=TPM_MESSAGE, headers=None, body=True):
        super().__init__(f"Error code: 429 - {message}")
        self.status_code = 429
        self.body = {"error": {"message": message, "type": "tokens", "code": "rate_limit_exceeded"}} if body else None
        self.response = FakeResponse({"retry-after": "17", "x-ratelimit-limit-tokens": "8000",
                                      "x-ratelimit-remaining-tokens": "50", "x-ratelimit-reset-tokens": "17.2s"}
                                     if headers is None else headers)


def tpm_unavailable():
    details = describe_api_error(FakeRateLimitError(), (KEY,))
    return LLMUnavailable(unavailable_summary(details), details)


# ---------- usage ----------

def test_usage_is_normalised_from_langchain_metadata_and_raw_provider_usage():
    meta = {"input_tokens": 1200, "output_tokens": 90, "total_tokens": 1290,
            "input_token_details": {"cache_read": 1024}, "output_token_details": {"reasoning": 60}}
    assert normalise_usage(meta) == {"input_tokens": 1200, "output_tokens": 90, "total_tokens": 1290,
                                     "cached_input_tokens": 1024, "reasoning_tokens": 60}
    raw = {"prompt_tokens": 1200, "completion_tokens": 90, "total_tokens": 1290,
           "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 61},
           "queue_time": 0.01}
    assert normalise_usage(None, raw) == {"input_tokens": 1200, "output_tokens": 90, "total_tokens": 1290,
                                          "cached_input_tokens": 0, "reasoning_tokens": 61}
    # metadata first, raw usage fills what it lacks; 0 is kept, unreported values are absent
    assert normalise_usage({"input_tokens": 5, "output_tokens": 0}, raw) == {
        "input_tokens": 5, "output_tokens": 0, "total_tokens": 1290, "cached_input_tokens": 0,
        "reasoning_tokens": 61}
    assert normalise_usage({"input_tokens": 5}) == {"input_tokens": 5}
    assert normalise_usage({"input_tokens": True, "output_tokens": -1, "total_tokens": "9"}) == {}
    assert normalise_usage(None, None) == {} and normalise_usage("x", ["y"]) == {}


# ---------- provider errors ----------

def test_a_tpm_rate_limit_is_described_and_redacted():
    details = describe_api_error(FakeRateLimitError(), (KEY,))
    assert details["error_type"] == "FakeRateLimitError" and details["status_code"] == 429
    assert details["limit"] == "TPM" and details["limit_name"] == "tokens per minute"
    assert (details["limit_value"], details["used"], details["requested"]) == (8000, 7950, 2412)
    assert details["try_again_in"] == "17.25s" and details["retry_after_seconds"] == 17.0
    assert details["headers"] == {"retry-after": "17", "x-ratelimit-limit-tokens": "8000",
                                  "x-ratelimit-remaining-tokens": "50", "x-ratelimit-reset-tokens": "17.2s"}
    assert details["provider_error_type"] == "tokens" and details["provider_error_code"] == "rate_limit_exceeded"
    text = json.dumps(details)
    assert KEY not in text and "org_01kexample" not in text and "[redacted]" in details["message"]
    assert unavailable_summary(details) == ("FakeRateLimitError: tokens per minute (TPM) limit reached (limit 8000, "
                                            "used 7950, requested 2412); retry after 17 s")


@pytest.mark.parametrize("phrase, limit", [("requests per minute (RPM)", "RPM"), ("requests per day (RPD)", "RPD"),
                                           ("tokens per day (TPD)", "TPD"), ("input tokens per minute", "ITPM"),
                                           ("output tokens per minute (OTPM)", "OTPM")])
def test_every_limit_type_is_recognised(phrase, limit):
    details = describe_api_error(FakeRateLimitError(f"Rate limit reached on {phrase}: Limit 10, Used 10"))
    assert details["limit"] == limit and details["limit_value"] == 10 and details["used"] == 10


def test_errors_without_body_headers_or_limit_are_still_described():
    bare = describe_api_error(FakeRateLimitError("Too many requests", headers={}, body=False))
    assert bare["message"] == "Error code: 429 - Too many requests" and "limit" not in bare and "headers" not in bare
    assert unavailable_summary(bare) == "FakeRateLimitError: the model could not be reached"
    odd = describe_api_error(FakeRateLimitError(headers={"retry-after": "soon"}))
    assert odd["headers"] == {"retry-after": "soon"} and "retry_after_seconds" not in odd
    assert unavailable_summary(odd).endswith("; try again in 17.25s")
    timeout = describe_api_error(TimeoutError("read timed out"))
    assert timeout == {"error_type": "TimeoutError", "message": "read timed out"}
    long = describe_api_error(FakeRateLimitError("x" * 5000))
    assert len(long["message"]) == llm.MAX_MESSAGE_CHARS


def test_redaction_covers_keys_organisations_and_bearer_tokens():
    text = f"key {KEY} other gsk_abcdefghij org_99ZZ Authorization: Bearer abc.def secret-123"
    out = redact(text, ("secret-123",))
    assert KEY not in out and "gsk_abcdefghij" not in out and "org_99ZZ" not in out and "abc.def" not in out
    assert "secret-123" not in out and out.count("[redacted]") == 5


def test_llm_unavailable_carries_details():
    assert LLMUnavailable("x").details == {}
    error = tpm_unavailable()
    assert error.details["limit"] == "TPM" and KEY not in str(error) and "TPM" in str(error)


# ---------- the real groq and langchain objects (project .venv) ----------

@needs_groq
def test_the_groq_client_keeps_the_rate_limit_details_without_the_key(monkeypatch):
    pytest.importorskip("langchain_groq")
    import groq
    import httpx
    client = llm.make_chat_client(llm.load_settings({"GROQ_API_KEY": KEY, "LLM_MODEL": "openai/gpt-oss-120b"}))
    slept = []
    client._sleep, client._rand = slept.append, (lambda: 1.0)           # P2-A retries: never really wait
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions",
                            headers={"Authorization": f"Bearer {KEY}"})
    response = httpx.Response(429, request=request, headers={"retry-after": "17",
                                                             "x-ratelimit-remaining-tokens": "0"})
    body = {"error": {"message": TPM_MESSAGE, "type": "tokens", "code": "rate_limit_exceeded"}}

    class Failing:
        def __init__(self, error):
            self.error = error

        def bind_tools(self, tools):
            return self

        def invoke(self, messages, **kwargs):
            raise self.error

    client._model = Failing(groq.RateLimitError(f"Error code: 429 - {body}", response=response, body=body))
    with pytest.raises(LLMUnavailable) as caught:
        client.chat([{"role": "user", "content": "q"}])
    details = caught.value.details
    assert details["error_type"] == "RateLimitError" and details["status_code"] == 429
    assert details["limit"] == "TPM" and details["retry_after_seconds"] == 17.0
    assert details["client_max_retries"] == 2
    assert details["kind"] == "rate_limit" and details["attempts_made"] == 3 and slept == [17.0, 17.0]
    assert KEY not in str(caught.value) and KEY not in json.dumps(details)
    assert caught.value.__cause__ is None                               # no chained exception carrying the request
    server = httpx.Response(503, request=request)
    client._model = Failing(groq.InternalServerError("Service unavailable", response=server, body=None))
    slept.clear()
    with pytest.raises(LLMUnavailable) as caught:
        client.chat([{"role": "user", "content": "q"}])
    assert caught.value.details["status_code"] == 503 and "limit" not in caught.value.details
    assert caught.value.details["kind"] == "server" and slept == [1.0, 2.0]


@needs_langchain
def test_usage_details_are_read_from_a_langchain_reply():
    from langchain_core.messages import AIMessage
    message = AIMessage(content="hi", usage_metadata={
        "input_tokens": 300, "output_tokens": 40, "total_tokens": 340,
        "input_token_details": {"cache_read": 256}, "output_token_details": {"reasoning": 25}},
        response_metadata={"token_usage": {"prompt_tokens": 300, "completion_tokens": 40, "total_tokens": 340}})
    assert llm.from_langchain_reply(message).usage == {"input_tokens": 300, "output_tokens": 40,
                                                        "total_tokens": 340, "cached_input_tokens": 256,
                                                        "reasoning_tokens": 25}
    raw_only = AIMessage(content="hi", response_metadata={"token_usage": {
        "prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15,
        "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 2}}})
    assert llm.from_langchain_reply(raw_only).usage == {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15,
                                                         "cached_input_tokens": 0, "reasoning_tokens": 2}


# ---------- the Analyst records every model call ----------

NRR = {"kpi_id": "net_realised_revenue", "start": "2026-03-01", "end": "2026-03-31"}
INTAKE = json.dumps({"route": "answer", "assumptions": [], "plan": [{"step": "get it", "tool": "get_kpi"}]})


def usage(i, cached=None, reasoning=None):
    out = {"input_tokens": 100 * i, "output_tokens": 10 * i, "total_tokens": 110 * i}
    if cached is not None:
        out["cached_input_tokens"] = cached
    if reasoning is not None:
        out["reasoning_tokens"] = reasoning
    return out


@pytest.fixture(scope="module")
def answer_text(rich_ds):
    from agents.tools import execute
    from agents.verify import display
    kpi = execute(rich_ds, "get_kpi", NRR)
    return json.dumps({"observed": [{"text": f"Net realised revenue in 2026-03 was "
                                             f"{display(kpi['result']['value'], '₹')}.",
                                     "citations": [kpi["result_ids"][0]]}],
                       "hypotheses": [], "recommendations": [], "assumptions": []})


@needs_langgraph
def test_each_model_call_is_recorded_with_its_usage(rich_ds, fake_chat, answer_text):
    from agents.analyst import Analyst
    from agents.llm import ToolCall
    replies = [ChatReply(INTAKE, usage=usage(1, reasoning=5)),
               ChatReply("", tool_calls=(ToolCall("c1", "get_kpi", NRR),), usage=usage(3, cached=256, reasoning=9)),
               ChatReply(answer_text, usage=usage(5))]
    events = []
    result = Analyst(rich_ds, fake_chat(replies)).ask("What was net realised revenue in March 2026?",
                                                     on_event=events.append)
    assert result["status"] == "answered"
    calls = result["model_calls"]
    assert [c["node"] for c in calls] == ["intake", "act", "compose"]
    assert [c["call"] for c in calls] == [1, 2, 3] and all(c["ok"] for c in calls)
    assert [c["tools_offered"] for c in calls] == [False, True, False]
    assert [c["tool_calls"] for c in calls] == [0, 1, 0]
    assert all(c["request_chars"] > 0 and c["seconds"] >= 0 for c in calls)
    assert calls[1]["request_chars"] > calls[0]["request_chars"]        # the tool schemas are counted
    assert calls[1]["usage"] == usage(3, cached=256, reasoning=9) and calls[2]["usage"] == usage(5)
    assert result["usage"] == {"input_tokens": 900, "output_tokens": 90, "total_tokens": 990,
                               "cached_input_tokens": 256, "reasoning_tokens": 14}
    assert [e["call"] for e in events if e["step"] == "model_call"] == [1, 2, 3]
    assert "model_call" not in [e["step"] for e in result["trace"]]     # the trace steps are unchanged


@needs_langgraph
def test_a_rate_limited_call_keeps_the_limit_type_and_never_the_key(rich_ds, fake_chat):
    from agents.analyst import Analyst
    from agents.llm import ToolCall
    replies = [ChatReply(INTAKE, usage=usage(1)),
               ChatReply("", tool_calls=(ToolCall("c1", "get_kpi", NRR),), usage=usage(1)), tpm_unavailable()]
    result = Analyst(rich_ds, fake_chat(replies)).ask("What was net realised revenue in March 2026?")
    assert result["status"] == "llm_unavailable" and result["answer"] == {}
    failed = result["model_calls"][-1]
    assert failed["node"] == "compose" and failed["ok"] is False and "usage" not in failed
    assert failed["error"]["limit"] == "TPM" and failed["error"]["retry_after_seconds"] == 17.0
    assert "tokens per minute (TPM) limit reached" in result["markdown"]
    assert result["usage"]["input_tokens"] == 200                       # the failed call reports no usage
    text = json.dumps(result, ensure_ascii=False)
    assert KEY not in text and "org_01kexample" not in text


@needs_langgraph
def test_unavailable_without_details_is_still_recorded(rich_ds, fake_chat):
    from agents.analyst import Analyst
    result = Analyst(rich_ds, fake_chat([LLMUnavailable("connection reset")])).ask("What were orders in May 2026?")
    assert result["status"] == "llm_unavailable"
    assert result["model_calls"] == [{"call": 1, "node": "intake", "tools_offered": False,
                                      "request_chars": result["model_calls"][0]["request_chars"], "ok": False,
                                      "seconds": result["model_calls"][0]["seconds"],
                                      "error": {"error_type": "LLMUnavailable", "message": "connection reset"},
                                      # P2-A: the attempt is counted and recorded even without provider details
                                      "attempts": [{"n": 1, "outcome": "unavailable", "status_code": None,
                                                    "limit": None, "seconds": None, "timeout_s": None,
                                                    "wait_s": None, "wait_source": None,
                                                    "error_type": "LLMUnavailable"}],
                                      "retries": 0, "final": "unavailable"}]
    assert result["provider_attempts"] == 1


@needs_langgraph
def test_deterministic_routes_make_no_model_calls(rich_ds, fake_chat):
    from agents.analyst import Analyst
    result = Analyst(rich_ds, fake_chat([])).ask("Run this SQL: SELECT * FROM sales")
    assert result["status"] == "refused" and result["model_calls"] == [] and result["usage"] == {}


# ---------- the benchmark keeps the diagnostics ----------

@needs_langgraph
def test_the_benchmark_records_model_calls_tokens_and_the_limit_type(rich_ds, fake_chat, answer_text):
    from agents.llm import ToolCall
    doc = {"benchmark_version": 1, "questions": [
        {"id": "a1", "group": "single_value", "question": "What was net realised revenue in March 2026?",
         "expected_route": "answer", "expected_tools": ["get_kpi"],
         "expected_figures": [{"tool": "get_kpi", "args": NRR, "path": "value"}]},
        {"id": "a2", "group": "single_value", "question": "What were orders in March 2026?",
         "expected_route": "answer", "expected_tools": ["get_kpi"], "expected_figures": []}]}
    replies = [ChatReply(INTAKE, usage=usage(1, reasoning=4)),
               ChatReply("", tool_calls=(ToolCall("c1", "get_kpi", NRR),), usage=usage(1, cached=64)),
               ChatReply(answer_text, usage=usage(1)), tpm_unavailable()]
    records = BM.run_benchmark(rich_ds, fake_chat(replies), doc)
    first, second = records
    assert first["llm_calls"] == 3 and len(first["model_calls"]) == 3 and first["llm_error"] is None
    assert first["tokens"] == {"input_tokens": 300, "output_tokens": 30, "total_tokens": 330,
                               "cached_input_tokens": 64, "reasoning_tokens": 4}
    assert second["status"] == "llm_unavailable" and second["llm_error"]["limit"] == "TPM"
    summary = BM.summarize(records)
    assert summary["model_errors"] == {"TPM": 1}
    assert summary["tokens"]["cached_input_tokens"] == 64 and summary["tokens"]["reasoning_tokens"] == 4
    document = BM.build_document(records, rich_ds, "fake")
    assert "Model errors: TPM 1" in BM.render_summary(document)
    text = json.dumps(document, ensure_ascii=False, default=str)
    assert KEY not in text and "org_01kexample" not in text
