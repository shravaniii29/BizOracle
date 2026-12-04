"""P2-B: request order, HTTP 429 shared blocking and cleanup through the real GroqChatClient.chat loop. Offline.

The real retry loop, governor and response hook run here; only the transport is a stand-in: TransportModel.invoke
records each request's arrival (label, virtual time, requests in flight) and then calls the client's real response
hook with the scripted status and headers, exactly where httpx would (before groq raises for a 4xx), and raises or
answers. The same scenarios over the installed groq client and a real httpx.MockTransport are in
test_http_headers_p2b.py (project .venv).

Determinism: the clock is a virtual Timeline; an injected sleep blocks until the test advances it; the governor's
waits use an injected waiter woken only by notifications; a Probe tells the test when threads reach a waiting point.
No assertion depends on real timing (thread joins have a hang guard only), and time.sleep is forbidden."""

import importlib.util
import json
import threading
import time
import types

import pytest

from agents import benchmark as BM
from agents import llm
from agents import rate_governor as RG
from agents.llm import AttemptLedger, LLMConfigError, LLMUnavailable
from agents.rate_governor import RateGovernor

needs_langgraph = pytest.mark.skipif(importlib.util.find_spec("langgraph") is None,
                                     reason="requires the real LangGraph (project .venv)")

KEY = "gsk_P2BGATEKEY0123456789abcd"
WALL = 1_800_000_000.0
JOIN = 10.0
TPM = ("Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01p2bgate` on tokens per minute "
       "(TPM): Limit 8000, Used 7900, Requested 2400. Please try again in 3.5s.")
TPM_NO_HINT = "Rate limit reached for model `openai/gpt-oss-120b` on tokens per minute (TPM): Limit 8000, Used 7900."
RPD = "Rate limit reached for model `openai/gpt-oss-120b` on requests per day (RPD): Limit 1000, Used 1000."


@pytest.fixture(autouse=True)
def no_real_sleep(monkeypatch):
    def forbidden(seconds):
        raise AssertionError(f"a test tried to really sleep {seconds} s")
    monkeypatch.setattr(time, "sleep", forbidden)


# ---------- shaped provider errors (same names and module as groq's, as in test_retries_p2a) ----------

def _cls(name, *bases, module="groq._exceptions"):
    return type(name, bases or (Exception,), {"__module__": module})


APIError = _cls("APIError")
APIStatusError = _cls("APIStatusError", APIError)
APIConnectionError = _cls("APIConnectionError", APIError)
RateLimitError = _cls("RateLimitError", APIStatusError)


class _Headers(dict):
    def get(self, name, default=None):
        return super().get(name.lower(), default)


def rate_limit(message=TPM, headers=None):
    error = RateLimitError(message)
    error.status_code, error.body = 429, {"error": {"message": message}}
    error.response = types.SimpleNamespace(headers=_Headers(headers or {}))
    return error


# ---------- virtual time, probe and the transport stand-in ----------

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
    """Virtual monotonic time. sleep(d) blocks until the test advances the time to at least now + d."""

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
        assert woke, "a virtual sleep was never woken"

    def advance_to(self, t, governor=None):
        with self.cv:
            self.t = t
            self.cv.notify_all()
        if governor is not None:
            governor.poke()


class TransportModel:
    """Stands in for ChatGroq: records arrivals, then calls the real response hook and answers or raises."""

    def __init__(self, client, probe, timeline, scripts):
        self.client, self.probe, self.timeline = client, probe, timeline
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.lock, self.inflight, self.max_inflight, self.arrivals, self.lock_held = threading.Lock(), 0, 0, [], []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages, **kwargs):
        label = messages[-1]["content"][:12]
        self.lock_held.append(self.client._governor.holds_lock())
        with self.lock:
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
            self.arrivals.append((label, self.timeline.t))
            step = self.scripts[label].pop(0)
        self.probe.note(("arrive", label))
        if step.get("hold") is not None:
            assert step["hold"].wait(JOIN)
        with self.lock:
            self.inflight -= 1                    # the response headers arrive: the request is complete
        self.client._on_response(types.SimpleNamespace(status_code=step.get("status", 200),
                                                       headers=_Headers(step.get("headers") or {})))
        if step.get("after_hook") is not None:            # pause between the response and the error
            self.probe.note(("hooked", label))
            assert step["after_hook"].wait(JOIN)
        if step.get("raise") is not None:
            raise step["raise"]
        usage = step.get("usage", {"input_tokens": 50, "output_tokens": 10, "total_tokens": 60})
        return types.SimpleNamespace(content=step.get("content", "ok"), tool_calls=[], usage_metadata=usage,
                                     response_metadata={})


def governed(monkeypatch, probe, timeline, scripts, retries=0, **governor_options):
    monkeypatch.setattr(llm, "to_langchain_messages", lambda messages: messages)
    client = object.__new__(llm.GroqChatClient)
    client.settings = llm.LLMSettings(provider="groq", model="m", api_key=KEY, max_retries=retries)
    client._clock, client._wall, client._sleep, client._rand = timeline.now, (lambda: WALL), timeline.sleep, (
        lambda: 1.0)
    client._closed, client._hook_errors, client._local = False, 0, threading.local()

    def waiter(cv, timeout):
        probe.note(("wait", threading.current_thread().name))
        cv.wait()

    client._governor = RateGovernor(clock=lambda: client._clock(), waiter=waiter, fallback_block_s=2.0,
                                    **governor_options)
    client._governor._after_assign = lambda ticket: probe.note(("ticket", ticket.id))
    client._model = TransportModel(client, probe, timeline, scripts)
    return client


class Run:
    """A thread asking one labelled question; keeps the reply or the exception and its ledger."""

    def __init__(self, client, label, ledger=None, time_left=None):
        self.label, self.ledger, self.reply, self.error = label, ledger or AttemptLedger(12), None, None
        self.thread = threading.Thread(target=self._go, args=(client, time_left), name=label)

    def _go(self, client, time_left):
        try:
            self.reply = client.chat([{"role": "user", "content": self.label}], ledger=self.ledger,
                                     time_left=time_left)
        except BaseException as error:            # noqa: BLE001 - kept for the assertions
            self.error = error

    def start(self):
        self.thread.start()
        return self

    def join(self):
        self.thread.join(JOIN)
        assert not self.thread.is_alive(), f"{self.label} did not finish"
        return self

    def attempts(self):
        return [e for e in self.ledger.log if e["type"] == "attempt"]


@pytest.fixture
def env():
    probe = Probe()
    return probe, Timeline(probe)


def tickets_of(run):
    return [a["governor"]["ticket"] for a in run.attempts()]


# ---------- request order ----------

def test_simultaneous_requests_arrive_in_ticket_order_one_at_a_time(monkeypatch, env):
    probe, timeline = env
    labels = ["A", "B", "C", "D"]
    client = governed(monkeypatch, probe, timeline, {name: [{}] for name in labels})
    barrier = threading.Barrier(len(labels))
    runs = [Run(client, name) for name in labels]
    for run in runs:
        original = run._go
        run.thread = threading.Thread(target=lambda r=run, o=original: (barrier.wait(JOIN), o(client, None)),
                                      name=run.label)
        run.start()
    for run in runs:
        run.join()
    assert all(r.error is None for r in runs)
    by_ticket = sorted(runs, key=lambda r: tickets_of(r)[0])
    assert [label for label, _ in client._model.arrivals] == [r.label for r in by_ticket]
    assert client._model.max_inflight == 1 and client._model.lock_held == [False] * 4
    assert client._governor._open == {}


def test_an_earlier_ticket_delayed_after_its_turn_still_goes_first(monkeypatch, env):
    probe, timeline = env
    client = governed(monkeypatch, probe, timeline, {"A": [{}], "B": [{}]})
    hold = threading.Event()

    class HoldLedger(AttemptLedger):                 # pauses A after wait_turn, before it is marked sent
        def begin(self, n, timeout_s=None):
            probe.note("A held")
            assert hold.wait(JOIN)
            return super().begin(n, timeout_s)

    a = Run(client, "A", ledger=HoldLedger(12)).start()
    probe.wait_for(lambda: probe.count("A held") == 1)
    b = Run(client, "B").start()
    probe.wait_for(lambda: probe.count(("ticket", 2)) == 1 and probe.count(("wait", "B")) >= 1)
    assert client._model.arrivals == []                                            # B cannot overtake
    hold.set()
    a.join()
    b.join()
    assert [label for label, _ in client._model.arrivals] == ["A", "B"]
    assert (tickets_of(a), tickets_of(b)) == ([1], [2])


def test_a_delayed_sleeper_keeps_its_place(monkeypatch, env):
    probe, timeline = env
    client = governed(monkeypatch, probe, timeline, {"A": [{}], "B": [{}]})
    client._governor._blocked_until = 5.0                                          # as if after an earlier 429
    a = Run(client, "A").start()
    probe.wait_for(lambda: probe.count(("sleep", 5.0)) == 1)
    b = Run(client, "B").start()
    probe.wait_for(lambda: probe.count(("wait", "B")) >= 1)
    timeline.advance_to(4.999, client._governor)
    assert client._model.arrivals == []
    timeline.advance_to(5.0, client._governor)
    a.join()
    b.join()
    assert client._model.arrivals == [("A", 5.0), ("B", 5.0)]
    assert a.attempts()[0]["pacing_wait_s"] == 5.0 and a.attempts()[0]["wait_reasons"] == ["blocked_429"]


@pytest.mark.parametrize("failure", ["connection", "pre_send", "unexpected"])
def test_a_failing_ticket_always_frees_the_gate(monkeypatch, env, failure):
    probe, timeline = env
    hold = threading.Event()
    a_step = {"hold": hold}
    if failure == "connection":
        a_step["raise"], a_step["status"] = APIConnectionError("reset"), None
    elif failure == "unexpected":
        a_step["raise"] = KeyError("a bug")
    client = governed(monkeypatch, probe, timeline, {"A": [a_step], "B": [{}]})
    if failure == "connection":                      # no response at all: the hook never runs
        original = client._model.invoke

        def no_hook(messages, **kwargs):
            client._on_response = lambda response: None
            try:
                return original(messages, **kwargs)
            finally:
                del client._on_response
        client._model.invoke = no_hook

    class Broken(AttemptLedger):
        def begin(self, n, timeout_s=None):
            assert hold.wait(JOIN)
            raise RuntimeError("failed before sending")

    a = Run(client, "A", ledger=Broken(12) if failure == "pre_send" else None).start()
    probe.wait_for(lambda: probe.count(("ticket", 1)) == 1)
    b = Run(client, "B").start()
    probe.wait_for(lambda: probe.count(("wait", "B")) >= 1)
    hold.set()
    a.join()
    b.join()
    assert b.error is None and b.reply.content == "ok"
    expected = {"connection": LLMUnavailable, "pre_send": RuntimeError, "unexpected": KeyError}[failure]
    assert isinstance(a.error, expected)
    labels = [label for label, _ in client._model.arrivals]
    assert labels == (["B"] if failure == "pre_send" else ["A", "B"])
    assert client._governor._open == {} and client._governor._head == 3


# ---------- HTTP 429: the shared block ----------

def _two_runs_with_a_429(monkeypatch, env, a_first, a_retry=None, retries=1, b_steps=None):
    probe, timeline = env
    hold = threading.Event()
    steps = [{**a_first, "hold": hold, "status": 429}] + ([a_retry or {}] if retries else [])
    client = governed(monkeypatch, probe, timeline, {"A": steps, "B": b_steps or [{}]}, retries=retries)
    a = Run(client, "A").start()
    probe.wait_for(lambda: probe.count(("arrive", "A")) == 1)
    b = Run(client, "B").start()
    probe.wait_for(lambda: probe.count(("wait", "B")) >= 1)                        # B is queued behind A
    hold.set()
    return probe, timeline, client, a, b


def test_a_429_with_retry_after_blocks_everyone_for_exactly_that_long(monkeypatch, env):
    headers = {"retry-after": "7"}
    probe, timeline, client, a, b = _two_runs_with_a_429(
        monkeypatch, env, {"headers": headers, "raise": rate_limit(TPM_NO_HINT, headers)})
    probe.wait_for(lambda: timeline.sleeping == 2)                                 # A's P2-A wait, B's block
    assert client._model.arrivals == [("A", 0.0)]
    timeline.advance_to(6.999, client._governor)
    assert client._model.arrivals == [("A", 0.0)]                                  # nothing reaches the transport
    timeline.advance_to(7.0, client._governor)
    a.join()
    b.join()
    assert client._model.arrivals == [("A", 0.0), ("B", 7.0), ("A", 7.0)]
    assert a.reply.content == "ok" and b.reply.content == "ok"
    first, retry = a.attempts()
    assert (first["outcome"], first["wait_s"], first["wait_source"]) == ("rate_limit", 7.0, "retry-after")
    assert first["governor"]["limit_hint"] == "unknown" and first["headers"]["retry_after_s"] == 7.0
    assert retry["pacing_wait_s"] == 0.0 and retry["governor"]["decision"] == "provider_retry"
    assert (a.ledger.wait_s, a.ledger.pacing_s) == (7.0, 0.0)                     # no second wait for the owner
    (only,) = b.attempts()
    assert only["pacing_wait_s"] == 7.0 and "blocked_429" in only["wait_reasons"] and only["wait_s"] is None
    assert (b.ledger.wait_s, b.ledger.pacing_s) == (0.0, 7.0)                     # each interval counted once


def test_a_tpm_429_also_empties_the_bucket_so_the_others_then_wait_for_capacity(monkeypatch, env):
    headers = {"retry-after": "7", "x-ratelimit-remaining-tokens": "0"}
    probe, timeline, client, a, b = _two_runs_with_a_429(
        monkeypatch, env, {"headers": headers, "raise": rate_limit(TPM_NO_HINT, headers)})
    probe.wait_for(lambda: timeline.sleeping == 2)
    timeline.advance_to(7.0, client._governor)                                     # the block ends ...
    probe.wait_for(lambda: sum(1 for e in probe.events if isinstance(e, tuple) and e[0] == "sleep") == 3)
    assert len(client._model.arrivals) == 1                                        # ... B now sleeps for capacity
    timeline.advance_to(30.0, client._governor)
    a.join()
    b.join()
    assert [label for label, _ in client._model.arrivals] == ["A", "B", "A"]       # A's retry keeps its queue place
    (only,) = b.attempts()
    assert only["wait_reasons"][-2:] == ["blocked_429", "capacity"] and only["pacing_wait_s"] > 7.0
    assert a.attempts()[0]["governor"]["limit_hint"] == "TPM"


def test_retry_after_ms_wins_and_is_used_exactly(monkeypatch, env):
    headers = {"retry-after": "9", "retry-after-ms": "1500"}
    probe, timeline, client, a, b = _two_runs_with_a_429(
        monkeypatch, env, {"headers": headers, "raise": rate_limit(TPM_NO_HINT, headers)})
    probe.wait_for(lambda: timeline.sleeping == 2)
    timeline.advance_to(1.499, client._governor)
    assert len(client._model.arrivals) == 1
    timeline.advance_to(1.5, client._governor)
    a.join()
    b.join()
    assert client._model.arrivals == [("A", 0.0), ("B", 1.5), ("A", 1.5)]
    assert a.attempts()[0]["wait_source"] == "retry-after-ms"


def test_without_a_retry_header_b_waits_for_a_s_own_classification(monkeypatch, env):
    classify = threading.Event()
    probe, timeline, client, a, b = _two_runs_with_a_429(
        monkeypatch, env, {"headers": {}, "raise": rate_limit(TPM), "after_hook": classify})
    probe.wait_for(lambda: probe.count(("hooked", "A")) == 1)
    probe.wait_for(lambda: probe.count(("wait", "B")) >= 2)                       # queued, then the pending block
    assert client._governor._pending is not None and len(client._model.arrivals) == 1 and timeline.sleeping == 0
    classify.set()                                                                 # A classifies: try again in 3.5 s
    probe.wait_for(lambda: timeline.sleeping == 2)                                 # pending resolved: 3.5 s each
    assert client._governor.stats["pending_429"] == 1 and client._governor._pending is None
    timeline.advance_to(3.499, client._governor)
    assert len(client._model.arrivals) == 1
    timeline.advance_to(3.5, client._governor)
    a.join()
    b.join()
    assert client._model.arrivals == [("A", 0.0), ("B", 3.5), ("A", 3.5)]
    assert a.attempts()[0]["wait_source"] == "try-again" and "pending_429" in b.attempts()[0]["wait_reasons"]


def test_if_the_owner_fails_before_classification_the_fallback_block_applies(monkeypatch, env):
    probe, timeline, client, a, b = _two_runs_with_a_429(
        monkeypatch, env, {"headers": {}, "raise": KeyError("a bug after the response")}, retries=0)
    probe.wait_for(lambda: timeline.sleeping == 1)                                 # B: captured + 2 s fallback
    assert isinstance(a.join().error, KeyError)
    assert client._governor.stats["pending_fallback"] == 1
    timeline.advance_to(1.999, client._governor)
    assert len(client._model.arrivals) == 1
    timeline.advance_to(2.0, client._governor)
    b.join()
    assert client._model.arrivals == [("A", 0.0), ("B", 2.0)]


def test_a_daily_limit_429_stops_the_others_without_sending(monkeypatch, env):
    headers = {"x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "5m"}
    _probe, _timeline, client, a, b = _two_runs_with_a_429(
        monkeypatch, env, {"headers": headers, "raise": rate_limit(RPD, headers)}, retries=0)
    a.join()
    b.join()
    assert a.error.details["kind"] == "daily_limit" and a.attempts()[0]["governor"]["limit_hint"] == "RPD"
    assert isinstance(b.error, LLMUnavailable) and b.error.details["kind"] == "daily_limit"
    assert b.error.details["error_type"] == "RateGovernor" and b.ledger.used == 0
    assert "daily request limit" in str(b.error) and client._model.arrivals == [("A", 0.0)]
    assert client._governor._daily_until == 300.0


def test_a_failing_hook_on_a_429_still_blocks(monkeypatch, env):
    def broken(*args, **kwargs):
        raise RuntimeError("parser bug")
    monkeypatch.setattr(RG, "parse_rate_headers", broken)
    headers = {"retry-after": "4"}
    probe, timeline, client, a, b = _two_runs_with_a_429(
        monkeypatch, env, {"headers": headers, "raise": rate_limit(TPM_NO_HINT, headers)})
    probe.wait_for(lambda: timeline.sleeping == 2)
    assert client._hook_errors == 1 and client._governor.stats["pending_429"] == 1
    timeline.advance_to(3.999, client._governor)
    assert len(client._model.arrivals) == 1
    timeline.advance_to(4.0, client._governor)
    a.join()
    b.join()
    assert client._model.arrivals == [("A", 0.0), ("B", 4.0), ("A", 4.0)]


# ---------- P2-A is preserved ----------

class Clock:
    def __init__(self):
        self.t, self.slept = 0.0, []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.t += seconds


def single(monkeypatch, scripts, retries=2, **options):
    clock, probe = Clock(), Probe()
    client = governed(monkeypatch, probe, clock, scripts, retries=retries, **options)
    client._clock, client._sleep = clock.now, clock.sleep
    return client, clock


@pytest.mark.parametrize("seconds", [0.25, 1.0, 3.5, 7.0, 17.75, 59.0])
def test_the_provider_wait_is_used_exactly_and_never_repeated(monkeypatch, seconds):
    headers = {"retry-after": f"{seconds:g}", "x-ratelimit-remaining-tokens": "0"}
    client, clock = single(monkeypatch, {"A": [{"status": 429, "headers": headers,
                                                "raise": rate_limit(TPM_NO_HINT, headers)}, {}]})
    ledger = AttemptLedger(12)
    reply = client.chat([{"role": "user", "content": "A"}], ledger=ledger)
    assert reply.content == "ok" and clock.slept == [seconds] and ledger.used == 2
    assert client._model.arrivals == [("A", 0.0), ("A", seconds)] and ledger.pacing_s == 0.0


def test_a_provider_wait_above_the_maximum_stops_and_the_block_still_holds_for_others(monkeypatch):
    headers = {"retry-after": "61"}
    client, clock = single(monkeypatch, {"A": [{"status": 429, "headers": headers,
                                                "raise": rate_limit(TPM_NO_HINT, headers)}], "B": []})
    with pytest.raises(LLMUnavailable) as caught:
        client.chat([{"role": "user", "content": "A"}], ledger=AttemptLedger(12))
    assert caught.value.details["kind"] == "wait_exceeds_budget" and clock.slept == []
    with pytest.raises(LLMUnavailable) as later:                                  # the provider said 61 s
        client.chat([{"role": "user", "content": "B"}], ledger=AttemptLedger(12))
    assert later.value.details["kind"] == "pacing_exceeds_budget" and "not sent" in str(later.value)
    assert len(client._model.arrivals) == 1


def test_a_request_above_the_limit_is_refused_without_an_attempt(monkeypatch):
    client, _clock = single(monkeypatch, {"A": []})
    ledger = AttemptLedger(12)
    with pytest.raises(LLMUnavailable) as caught:
        client.chat([{"role": "user", "content": "A" + "x" * 30000}], ledger=ledger)
    details = caught.value.details
    assert details["kind"] == "exceeds_rate_capacity" and details["attempts_made"] == 0 and ledger.used == 0
    assert details["effective_limit"] == 8000 and details["need"] > 8000 and "not sent" in str(caught.value)
    assert ledger.log[-1]["type"] == "stop" and ledger.log[-1]["stop"] == "exceeds_rate_capacity"
    assert client._model.arrivals == [] and client._governor._next_id == 0


def test_estimate_and_governor_fields_are_recorded_per_attempt(monkeypatch):
    headers = {"x-ratelimit-remaining-tokens": "7000", "x-ratelimit-limit-tokens": "8000",
               "x-ratelimit-remaining-requests": "990"}
    client, _clock = single(monkeypatch, {"A": [{"headers": headers, "usage": {"input_tokens": 20, "output_tokens": 5,
                                                                               "total_tokens": 25}}]})
    ledger = AttemptLedger(12)
    reply = client.chat([{"role": "user", "content": "A"}], ledger=ledger, purpose="compose")
    (entry,) = reply.meta["attempts"]
    assert entry["est_reserve"] == 1500 and entry["est_input"] == 13 and entry["est_features"]["messages"] == 1
    assert entry["headers"]["remaining_tokens"] == 7000 and entry["governor"]["model"] == "assumed-bucket-v1"
    assert entry["governor"]["decision"] == "admit" and (entry["pacing_wait_s"], entry["gate_wait_s"]) == (0.0, 0.0)
    assert client._governor._level == pytest.approx(7000.0)                        # re-anchored, not settled twice


def test_no_secret_reaches_any_recorded_field(monkeypatch):
    headers = {"retry-after": KEY, "x-request-id": KEY, "authorization": f"Bearer {KEY}",
               "x-ratelimit-remaining-tokens": f"Bearer {KEY}"}
    client, _clock = single(monkeypatch, {"A": [{"status": 429, "headers": headers,
                                                "raise": rate_limit(TPM_NO_HINT + " " + KEY, headers)}]},
                           retries=0)
    ledger = AttemptLedger(12)
    with pytest.raises(LLMUnavailable) as caught:
        client.chat([{"role": "user", "content": "A"}], ledger=ledger)
    text = json.dumps(ledger.log) + json.dumps(caught.value.details) + json.dumps(client._governor.snapshot())
    assert KEY not in text and "authorization" not in text.lower()


def test_pacing_off_never_waits_but_the_gate_still_orders(monkeypatch, env):
    probe, timeline = env
    client = governed(monkeypatch, probe, timeline, {"A": [{}], "B": [{}]}, pacing=False)
    with client._governor._locked():
        client._governor._refill(0.0, 8000)
        client._governor._level = 0.0                                              # no capacity at all
    a, b = Run(client, "A").start(), Run(client, "B").start()
    a.join()
    b.join()
    assert len(client._model.arrivals) == 2 and timeline.sleeping == 0
    assert client._model.max_inflight == 1
    order = sorted([a, b], key=lambda r: tickets_of(r)[0])
    assert [label for label, _ in client._model.arrivals] == [r.label for r in order]


# ---------- client lifecycle ----------

class FakeHttp:
    def __init__(self):
        self.is_closed, self.closes = False, 0

    def close(self):
        self.closes += 1
        self.is_closed = True


def test_close_is_idempotent_and_chat_after_close_makes_no_ticket(monkeypatch, env):
    probe, timeline = env
    client = governed(monkeypatch, probe, timeline, {"A": [{}]})
    client._http = FakeHttp()
    with client as same:
        assert same is client and not client.closed
    assert client.closed and client._http.closes == 1
    client.close()
    assert client._http.closes == 1
    with pytest.raises(RuntimeError, match="closed"):
        client.chat([{"role": "user", "content": "A"}])
    assert client._governor._next_id == 0 and client._model.arrivals == []


class Closable:
    def __init__(self, replies=()):
        self.closed, self.replies = 0, list(replies)

    def close(self):
        self.closed += 1

    def chat(self, messages, tools=None, *, time_left=None, ledger=None, purpose=None):
        if ledger is not None:
            ledger.begin(1)["outcome"] = "unexpected"
        raise LLMConfigError("rejected key")


def _patch_factory(monkeypatch, made):
    monkeypatch.setattr(llm, "load_settings", lambda env=None: llm.LLMSettings(provider="groq", model="m",
                                                                                 api_key=KEY))
    monkeypatch.setattr(llm, "make_chat_client", lambda settings: made)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)


@needs_langgraph
def test_the_command_line_closes_the_client_it_made_and_not_an_injected_one(monkeypatch, rich_ds):
    from agents import analyst as A
    made = Closable()
    _patch_factory(monkeypatch, made)
    assert A.main(["What was net realised revenue in March 2026?"], ds=rich_ds) == 1
    assert made.closed == 1
    injected = Closable()
    assert A.main(["What was net realised revenue in March 2026?"], ds=rich_ds, client=injected) == 1
    assert injected.closed == 0


def test_the_benchmark_closes_the_client_it_made_and_not_an_injected_one(monkeypatch, rich_ds, tmp_path):
    made = Closable()
    _patch_factory(monkeypatch, made)
    monkeypatch.setattr(BM, "run_benchmark", lambda *a, **k: (_ for _ in ()).throw(LLMConfigError("rejected")))
    assert BM.main(["--live", "--only", "q01", "--out", str(tmp_path / "r.json"), "--pause", "0"], ds=rich_ds) == 1
    assert made.closed == 1
    monkeypatch.setattr(BM, "run_benchmark", lambda *a, **k: (_ for _ in ()).throw(KeyError("bug")))
    with pytest.raises(KeyError):
        BM.main(["--live", "--only", "q01", "--out", str(tmp_path / "r.json"), "--pause", "0"], ds=rich_ds)
    assert made.closed == 2                                                        # closed on any exception
    injected = Closable()
    with pytest.raises(KeyError):
        BM.main(["--live", "--only", "q01", "--out", str(tmp_path / "r.json"), "--pause", "0"], ds=rich_ds,
                client=injected, model="m")
    assert injected.closed == 0


# ---------- the Analyst and the benchmark ----------

@needs_langgraph
def test_the_analyst_passes_the_node_as_purpose_and_reports_pacing(rich_ds, fake_chat):
    from agents.analyst import Analyst
    from agents.tools import execute
    from agents.verify import display
    nrr = {"kpi_id": "net_realised_revenue", "start": "2026-03-01", "end": "2026-03-31"}
    kpi = execute(rich_ds, "get_kpi", nrr)
    answer = json.dumps({"observed": [{"text": f"Net realised revenue in 2026-03 was "
                                               f"{display(kpi['result']['value'], '₹')}.",
                                       "citations": [kpi["result_ids"][0]]}], "hypotheses": [], "recommendations": [],
                         "assumptions": []})
    intake = json.dumps({"route": "answer", "assumptions": [], "plan": [{"step": "get it", "tool": "get_kpi"}]})
    client = fake_chat([intake, [("get_kpi", nrr)], answer])
    result = Analyst(rich_ds, client).ask("What was net realised revenue in March 2026?")
    assert result["status"] == "answered" and client.purposes == ["intake", "act", "compose"]
    assert result["provider_pacing_s"] == 0.0


def _call(node, est, actual_in, actual_out, cached=0, headers=True, decision="admit", pacing=0.0, gate=0.0):
    attempt = {"n": 1, "outcome": "ok", "est_input": est, "est_reserve": 400, "pacing_wait_s": pacing,
               "gate_wait_s": gate, "governor": {"decision": decision, "model": "assumed-bucket-v1"},
               "headers": {"remaining_tokens": 5000} if headers else None}
    usage = {"input_tokens": actual_in, "output_tokens": actual_out}
    if cached:
        usage["cached_input_tokens"] = cached
    return {"node": node, "usage": usage, "attempts": [attempt], "retries": 0, "final": "ok"}


def test_benchmark_governor_metrics_and_summary():
    calls = [_call("intake", 900, 800, 150), _call("act", 3000, 3300, 90, cached=200, headers=False,
                                                   decision="wait", pacing=1.25, gate=0.5),
             {"node": "compose", "ok": False, "attempts": [{"n": 1, "outcome": "rate_limit"}],
              "stop": {"stop": "pacing_exceeds_budget"}}]
    metrics = BM._governor_metrics({}, calls)
    assert metrics["pacing_wait_s"] == 1.25 and metrics["gate_wait_s"] == 0.5
    assert (metrics["governed_attempts"], metrics["headers_seen"]) == (2, 1)
    assert metrics["governor_decisions"] == {"admit": 1, "wait": 1}
    assert metrics["estimates"] == [
        {"node": "intake", "est_input": 900, "actual_input": 800, "est_reserve": 400, "actual_output": 150},
        {"node": "act", "est_input": 3000, "actual_input": 3100, "est_reserve": 400, "actual_output": 90}]
    assert metrics["stop_reasons"] == {"pacing_exceeds_budget": 1}
    assert metrics["accounting_model"] == "assumed-bucket-v1"
    old = {"id": "q0", "stop_reasons": {}}                                         # a resumed pre-P2-B record
    g = BM._governor_summary([{**metrics}, old])
    assert g["governed_questions"] == 1 and g["header_share"] == 0.5
    assert g["estimation"]["input"]["n"] == 2 and g["estimation"]["input"]["max_under_pct"] == pytest.approx(3.23)
    line = BM._governor_line(g)
    assert line.startswith("Pacing wait: 1.25 s   Queue wait: 0.5 s   Rate headers: 50.0%")
    assert "Accounting: assumed-bucket-v1 (assumed)" in line
    assert BM._governor_line(BM._governor_summary([old])) == "Rate governor: no data   Stops: none"
    assert BM._governor_metrics({}, [{"node": "intake", "attempts": [{"n": 1, "outcome": "ok"}]}]) == {
        "stop_reasons": {}}                                                         # no governor data: missing
