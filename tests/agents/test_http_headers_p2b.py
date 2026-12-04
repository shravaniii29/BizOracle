"""P2-B over the installed groq / langchain-groq / httpx stack and an offline httpx.MockTransport.

These tests REQUIRE THE PROJECT .venv (Windows): they are skipped where groq, httpx, langchain-groq or langchain-core
is missing. No test makes a network call (the transport is httpx.MockTransport; sockets are blocked by conftest) and
none really sleeps (virtual clocks; time.sleep is forbidden).

They check that the managed groq.DefaultHttpxClient and its response hook capture the allowlisted headers on success
and on 429, that the real client's retry loop, block and gate work end to end, that requests reach the transport one
at a time in ticket order, that a second request cannot reach the transport during a 429 wait, that nothing secret is
recorded, and that close() closes the HTTP client."""

import importlib.util
import json
import threading
import time

import pytest

from agents import llm
from agents.llm import AttemptLedger, LLMUnavailable

needs_provider = pytest.mark.skipif(any(importlib.util.find_spec(m) is None
                                        for m in ("groq", "httpx", "langchain_groq", "langchain_core")),
                                    reason="requires groq, httpx and langchain-groq (project .venv)")
pytestmark = needs_provider

KEY = "gsk_P2BHTTPKEY0123456789abcd"
WALL = 1_800_000_000.0
JOIN = 10.0
TPM = "Rate limit reached for model `openai/gpt-oss-120b` on tokens per minute (TPM): Limit 8000, Used 7900."
RATE = {"x-ratelimit-limit-requests": "1000", "x-ratelimit-remaining-requests": "997",
        "x-ratelimit-reset-requests": "4m19.2s", "x-ratelimit-limit-tokens": "8000",
        "x-ratelimit-remaining-tokens": "6800", "x-ratelimit-reset-tokens": "9s"}


@pytest.fixture(autouse=True)
def no_real_sleep(monkeypatch):
    def forbidden(seconds):
        raise AssertionError(f"a test tried to really sleep {seconds} s")
    monkeypatch.setattr(time, "sleep", forbidden)


def completion(text="hi", prompt=40, completion_tokens=8):
    return {"id": "x", "object": "chat.completion", "created": 0, "model": "openai/gpt-oss-120b",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion_tokens,
                      "total_tokens": prompt + completion_tokens}}


def limited(message=TPM, headers=None):
    import httpx
    return httpx.Response(429, headers=headers or {}, json={"error": {"message": message, "type": "tokens",
                                                                      "code": "rate_limit_exceeded"}})


class Clock:
    def __init__(self):
        self.t, self.slept = 0.0, []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.t += seconds


def make(handler, clock, **env):
    import httpx
    settings = llm.load_settings({"GROQ_API_KEY": KEY, "LLM_MODEL": "openai/gpt-oss-120b", **env})
    return llm.GroqChatClient(settings, clock=clock.now, wall_clock=lambda: WALL, sleep=clock.sleep,
                              rand=lambda: 1.0, transport=httpx.MockTransport(handler))


def label_of(request):
    return json.loads(request.content)["messages"][-1]["content"]


# ---------- the managed client ----------

def test_the_client_uses_one_managed_http_client_with_the_hook_and_closes_it():
    import groq
    import httpx
    client = make(lambda request: httpx.Response(200, json=completion()), Clock())
    assert isinstance(client._http, httpx.Client) and isinstance(client._http, groq.DefaultHttpxClient)
    assert client._http.event_hooks["response"] == [client._on_response]
    assert client._model.max_retries == 0 and client._model.client._client._client is client._http
    with client:
        assert not client._http.is_closed
    assert client._http.is_closed and client.closed
    client.close()                                                             # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        client.chat([{"role": "user", "content": "q"}])


def test_make_chat_client_builds_the_governed_client():
    client = llm.make_chat_client(llm.load_settings({"GROQ_API_KEY": KEY, "LLM_MODEL": "openai/gpt-oss-120b",
                                                     "LLM_PACING": "off", "LLM_TPM_LIMIT": "6000"}))
    try:
        assert client._governor.pacing is False and client._governor.tpm_limit == 6000
    finally:
        client.close()


# ---------- headers on success and on 429 ----------

def test_success_headers_are_captured_and_nothing_secret_is_recorded():
    import httpx
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization", ""))
        return httpx.Response(200, headers={**RATE, "x-request-id": KEY, "set-cookie": KEY}, json=completion())

    clock = Clock()
    client = make(handler, clock)
    ledger = AttemptLedger(12)
    reply = client.chat([{"role": "user", "content": "q"}], ledger=ledger, time_left=60.0, purpose="intake")
    (entry,) = reply.meta["attempts"]
    assert reply.content == "hi" and seen[0] == f"Bearer {KEY}"                  # sent, never recorded
    assert entry["headers"]["remaining_tokens"] == 6800 and entry["headers"]["limit_requests"] == 1000
    assert entry["headers"]["reset_tokens_s"] == 9.0 and entry["headers"]["status_code"] == 200
    assert entry["est_reserve"] == 400 and entry["governor"]["source"] == "bucket"
    assert client._governor._level == pytest.approx(6800.0)                     # re-anchored to the header
    text = json.dumps(ledger.log) + json.dumps(client._governor.snapshot())
    assert KEY not in text and "authorization" not in text.lower() and "cookie" not in text.lower()
    client.close()


@pytest.mark.parametrize("headers, wait, source", [({"retry-after": "2"}, 2.0, "retry-after"),
                                                   ({"retry-after": "9", "retry-after-ms": "1500"}, 1.5,
                                                    "retry-after-ms")])
def test_a_429_is_retried_by_our_loop_with_the_exact_provider_wait(headers, wait, source):
    import httpx
    calls = []

    def handler(request):
        calls.append(clock.t)
        return limited(headers=headers) if len(calls) == 1 else httpx.Response(200, headers=RATE, json=completion())

    clock = Clock()
    client = make(handler, clock)
    ledger = AttemptLedger(12)
    reply = client.chat([{"role": "user", "content": "q"}], ledger=ledger, time_left=60.0)
    first, second = reply.meta["attempts"]
    assert reply.content == "hi" and clock.slept == [wait] and calls == [0.0, wait]
    assert (first["outcome"], first["wait_s"], first["wait_source"]) == ("rate_limit", wait, source)
    assert first["headers"]["retry_after_s"] == wait and first["headers"]["status_code"] == 429
    assert second["governor"]["decision"] == "provider_retry" and second["pacing_wait_s"] == 0.0
    assert client._governor._blocked_until == pytest.approx(wait)               # set by the hook, at capture
    client.close()


def test_server_errors_and_timeouts_are_retried_and_release_the_gate():
    import httpx
    calls = []

    def handler(request):
        calls.append(len(calls))
        if len(calls) == 1:
            return httpx.Response(503, json={"error": {"message": "unavailable"}})
        if len(calls) == 2:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, json=completion())

    clock = Clock()
    client = make(handler, clock)
    ledger = AttemptLedger(12)
    reply = client.chat([{"role": "user", "content": "q"}], ledger=ledger, time_left=60.0)
    outcomes = [a["outcome"] for a in reply.meta["attempts"]]
    assert reply.content == "hi" and outcomes == ["server", "timeout", "ok"] and clock.slept == [1.0, 2.0]
    assert reply.meta["attempts"][1]["headers"] is None                          # no response: no headers
    assert client._governor._open == {} and client._governor._head == 4
    client.close()


def test_x_should_retry_false_stops_and_the_block_still_applies():
    import httpx
    calls = []

    def handler(request):
        calls.append(clock.t)
        if len(calls) == 1:
            return limited(headers={"retry-after": "3", "x-should-retry": "false"})
        return httpx.Response(200, json=completion())

    clock = Clock()
    client = make(handler, clock)
    with pytest.raises(LLMUnavailable) as caught:
        client.chat([{"role": "user", "content": "q"}], ledger=AttemptLedger(12), time_left=60.0)
    assert caught.value.details["kind"] == "rate_limit" and caught.value.details["attempts_made"] == 1
    reply = client.chat([{"role": "user", "content": "again"}], ledger=AttemptLedger(12), time_left=60.0)
    assert reply.content == "hi" and calls == [0.0, 3.0] and clock.slept == [3.0]   # paced, not retried
    client.close()


# ---------- arrival order and the 429 block, threads over the real stack ----------

class Probe:
    def __init__(self):
        self.cv, self.events = threading.Condition(), []

    def note(self, event):
        with self.cv:
            self.events.append(event)
            self.cv.notify_all()

    def count(self, event):
        return sum(1 for e in self.events if e == event)

    def wait_for(self, predicate):
        with self.cv:
            assert self.cv.wait_for(predicate, JOIN), "the expected state was never reached"


class Timeline:
    def __init__(self, probe):
        self.t, self.cv, self.probe, self.sleeping = 0.0, threading.Condition(), probe, 0

    def now(self):
        return self.t

    def sleep(self, seconds):
        with self.cv:
            wake = self.t + seconds
            self.sleeping += 1
            self.probe.note(("sleep", round(seconds, 6)))
            woke = self.cv.wait_for(lambda: self.t >= wake - 1e-9, JOIN)
            self.sleeping -= 1
        assert woke

    def advance_to(self, t, governor):
        with self.cv:
            self.t = t
            self.cv.notify_all()
        governor.poke()


def threaded(handler, probe, timeline):
    import httpx
    settings = llm.load_settings({"GROQ_API_KEY": KEY, "LLM_MODEL": "openai/gpt-oss-120b", "LLM_MAX_RETRIES": "1"})
    client = llm.GroqChatClient(settings, clock=timeline.now, wall_clock=lambda: WALL, sleep=timeline.sleep,
                                rand=lambda: 1.0, transport=httpx.MockTransport(handler))

    def waiter(cv, timeout):
        probe.note(("wait", threading.current_thread().name))
        cv.wait()

    client._governor._waiter = waiter
    client._governor._after_assign = lambda ticket: probe.note(("ticket", ticket.id))
    return client


def run(client, label, results):
    def go():
        try:
            results[label] = client.chat([{"role": "user", "content": label}], ledger=AttemptLedger(12))
        except BaseException as error:              # noqa: BLE001
            results[label] = error
    thread = threading.Thread(target=go, name=label)
    thread.start()
    return thread


def test_requests_reach_the_mock_transport_in_ticket_order_and_never_during_a_429_wait():
    import httpx
    probe = Probe()
    timeline = Timeline(probe)
    arrivals, inflight, hold = [], [0], threading.Event()
    lock = threading.Lock()

    def handler(request):
        label = label_of(request)
        with lock:
            inflight[0] += 1
            assert inflight[0] == 1, "two requests in flight"
            arrivals.append((label, timeline.t))
        probe.note(("arrive", label))
        first_a = label == "A" and sum(1 for name, _ in arrivals if name == "A") == 1
        if first_a:
            assert hold.wait(JOIN)
        with lock:
            inflight[0] -= 1
        return limited(headers={"retry-after": "2"}) if first_a else httpx.Response(200, json=completion(label))

    client = threaded(handler, probe, timeline)
    results = {}
    a = run(client, "A", results)
    probe.wait_for(lambda: probe.count(("arrive", "A")) == 1)
    b = run(client, "B", results)
    probe.wait_for(lambda: probe.count(("wait", "B")) >= 1)                    # queued behind A
    assert arrivals == [("A", 0.0)]
    hold.set()                                                                 # A gets its 429
    probe.wait_for(lambda: timeline.sleeping == 2)
    timeline.advance_to(1.999, client._governor)
    assert arrivals == [("A", 0.0)]                                            # nothing during the provider's wait
    timeline.advance_to(2.0, client._governor)
    a.join(JOIN)
    b.join(JOIN)
    assert not a.is_alive() and not b.is_alive()
    assert arrivals == [("A", 0.0), ("B", 2.0), ("A", 2.0)]
    assert results["A"].content == "A" and results["B"].content == "B"
    client.close()


def test_an_earlier_ticket_paused_before_sending_is_not_overtaken():
    import httpx
    probe = Probe()
    timeline = Timeline(probe)
    arrivals = []

    def handler(request):
        arrivals.append(label_of(request))
        return httpx.Response(200, json=completion(label_of(request)))

    client = threaded(handler, probe, timeline)
    gate = threading.Event()
    original = client._governor.mark_sent

    def paused(ticket, *, timeout_s):
        if ticket.id == 1:
            probe.note("paused")
            assert gate.wait(JOIN)
        return original(ticket, timeout_s=timeout_s)

    client._governor.mark_sent = paused
    results = {}
    a = run(client, "A", results)
    probe.wait_for(lambda: probe.count("paused") == 1)
    b = run(client, "B", results)
    probe.wait_for(lambda: probe.count(("wait", "B")) >= 1)
    assert arrivals == []
    gate.set()
    a.join(JOIN)
    b.join(JOIN)
    assert arrivals == ["A", "B"]
    client.close()
