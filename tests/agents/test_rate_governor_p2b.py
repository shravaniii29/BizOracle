"""P2-B: the rate governor on its own, with an injected monotonic clock and sleep (no real waiting, no network).

Covers header parsing and freshness, safety applied once, the size bands (L = 8000, safety 0.9: P = 7200, H = 800),
the bucket, requests per minute, the daily block, clocks, ticket cleanup and atomic ticket registration. The
client-level ordering and 429 tests are in test_admission_gate_p2b.py."""

import math
import threading
import time

import pytest

from agents import rate_governor as RG
from agents.rate_governor import RateGovernor, RateHeaders, Refused, parse_rate_headers

KEY = "gsk_P2BTESTKEY0123456789abcd"
JOIN = 10.0                                   # hang guard for threads only; no assertion depends on timing


@pytest.fixture(autouse=True)
def no_real_sleep(monkeypatch):
    def forbidden(seconds):
        raise AssertionError(f"a test tried to really sleep {seconds} s")
    monkeypatch.setattr(time, "sleep", forbidden)


class Clock:
    def __init__(self, t=100.0):
        self.t, self.slept = t, []

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.slept.append(round(seconds, 6))
        self.t += seconds


def gov(clock, **kw):
    kw.setdefault("waiter", lambda cv, timeout: cv.wait())
    return RateGovernor(clock=clock, **kw)


def snap(clock, **fields):
    return RateHeaders(captured_mono=clock(), captured_wall=1_800_000_000.0, **fields)


def send(g, ticket, timeout=60.0):
    g.wait_turn(ticket, sleep=g._clock.sleep if hasattr(g._clock, "sleep") else None)
    g.mark_sent(ticket, timeout_s=timeout)


def state(g):
    return (g._next_id, dict(g._open), g._level, g._since_capture, g._head, g._last_start)


# ---------- header parsing ----------

ALL = {"x-ratelimit-limit-requests": "1000", "x-ratelimit-remaining-requests": "998",
       "x-ratelimit-reset-requests": "2m52.8s", "x-ratelimit-limit-tokens": "8000",
       "x-ratelimit-remaining-tokens": "6100", "x-ratelimit-reset-tokens": "14.25s", "retry-after": "7",
       "retry-after-ms": "6500"}


def test_all_eight_headers_are_parsed_as_numbers():
    h = parse_rate_headers(ALL, mono=5.0, wall_now=lambda: 1_800_000_000.0, status_code=429)
    assert (h.limit_requests, h.remaining_requests, h.reset_requests_s) == (1000, 998, pytest.approx(172.8))
    assert (h.limit_tokens, h.remaining_tokens, h.reset_tokens_s) == (8000, 6100, 14.25)
    assert (h.retry_after_s, h.retry_after_source) == (6.5, "retry-after-ms")      # ms wins over seconds
    assert h.captured_mono == 5.0 and h.status_code == 429
    record = h.to_record(now=7.5)
    assert record["age_s"] == 2.5 and record["captured_wall"].startswith("2027-01-15T")
    assert all(isinstance(v, (int, float)) or k in ("retry_after_source", "captured_wall") for k, v in record.items())


@pytest.mark.parametrize("name", list(ALL))
def test_each_header_may_be_missing(name):
    h = parse_rate_headers({k: v for k, v in ALL.items() if k != name}, mono=0.0, wall_now=lambda: 0.0)
    assert h is not None
    if name == "retry-after-ms":
        assert (h.retry_after_s, h.retry_after_source) == (7.0, "retry-after")


@pytest.mark.parametrize("value", ["abc", "-5", "1000000001", "7.66", "12e3", " ", "0x10", "1" * 70, KEY,
                                   "Bearer " + KEY])
def test_malformed_values_are_dropped(value):
    h = parse_rate_headers({"x-ratelimit-remaining-tokens": value, "x-ratelimit-reset-tokens": value},
                           mono=0.0, wall_now=lambda: 0.0)
    assert h is None or (h.remaining_tokens is None and h.reset_tokens_s is None)
    if value not in ("7.66",):                                   # 7.66 is a valid retry value (7.66 ms or 7.66 s)
        r = parse_rate_headers({"retry-after": value, "retry-after-ms": value}, mono=0.0, wall_now=lambda: 0.0)
        assert r is None or r.retry_after_s is None
    assert h is None or KEY not in repr(h)


def test_http_date_retry_after_uses_the_injected_wall_clock():
    wall = 1_800_000_000.0
    date = time.strftime("%a, %d %b %Y %H:%M:%S GMT", time.gmtime(wall + 30))
    h = parse_rate_headers({"retry-after": date}, mono=0.0, wall_now=lambda: wall)
    assert (h.retry_after_s, h.retry_after_source) == (30.0, "retry-after")
    later = parse_rate_headers({"retry-after": date}, mono=0.0, wall_now=lambda: wall + 100)
    assert later.retry_after_s == 0.0


def test_header_names_are_case_insensitive_and_others_are_ignored():
    h = parse_rate_headers({"X-RateLimit-Remaining-Tokens": "42", "Authorization": f"Bearer {KEY}",
                            "x-request-id": KEY, "set-cookie": KEY}, mono=0.0, wall_now=lambda: 0.0)
    assert h.remaining_tokens == 42 and KEY not in repr(h) and KEY not in repr(h.to_record())
    assert parse_rate_headers({"x-request-id": "1"}, mono=0.0, wall_now=lambda: 0.0) is None


def test_parsing_never_raises():
    class Broken:
        def get(self, name):
            raise RuntimeError("boom")
    assert parse_rate_headers(Broken(), mono=0.0, wall_now=lambda: 0.0) is None
    assert parse_rate_headers(None, mono=0.0, wall_now=lambda: 0.0) is None
    assert parse_rate_headers({"retry-after": "Mon, 99 Foo"}, mono=0.0, wall_now=lambda: 0.0) is None


# ---------- freshness and the raw source ----------

def test_fresh_stale_by_age_and_stale_by_reset():
    clock = Clock()
    g = gov(clock)
    with g._locked():
        assert g._raw(clock(), 8000) == (8000.0, "bucket")                     # no snapshot
    g.on_response(None, snap(clock, remaining_tokens=5000, reset_tokens_s=30.0))
    with g._locked():
        assert g._raw(clock(), 8000) == (5000.0, "header")
    clock.t += 3.0                                                               # fresh: refill 3 s * 8000/60
    with g._locked():
        assert g._raw(clock(), 8000) == (pytest.approx(5400.0), "header")
    clock.t += 7.5                                                               # 10.5 s > 10 s maximum age
    with g._locked():
        assert g._raw(clock(), 8000)[1] == "bucket"
    g.on_response(None, snap(clock, remaining_tokens=5000, reset_tokens_s=2.0))
    clock.t += 2.5                                                               # the reset time has passed
    with g._locked():
        assert g._raw(clock(), 8000)[1] == "bucket"
    g.on_response(None, snap(clock, limit_tokens=8000))                          # no remaining tokens: bucket
    with g._locked():
        assert g._raw(clock(), 8000)[1] == "bucket"


# ---------- safety is applied once ----------

def test_the_header_and_bucket_paths_give_the_same_usable_capacity():
    c1, c2 = Clock(), Clock()
    bucket, header = gov(c1), gov(c2)
    with bucket._locked():
        bucket._refill(c1(), 8000)
        bucket._level = 5000.0
    header.on_response(None, snap(c2, remaining_tokens=5000))
    a, b = bucket.open_ticket(100), header.open_ticket(100)
    assert (a.source, b.source) == ("bucket", "header")
    assert a.raw == b.raw == 5000 and a.usable == b.usable == 4200                  # raw - H, H = 800, once


def test_safety_one_means_usable_equals_raw_and_the_headroom_ignores_the_estimator(monkeypatch):
    clock = Clock()
    full = gov(clock, safety=1.0)
    t = full.open_ticket(100)
    assert t.usable == t.raw and t.plan == t.limit == 8000
    monkeypatch.setattr("agents.token_estimate.TEXT_CHARS_PER_TOKEN", 1.5)       # doubling estimates changes need,
    t2 = gov(Clock()).open_ticket(200)                                           # never the headroom term
    assert t2.raw - t2.usable == pytest.approx(800)


# ---------- size bands ----------

def test_band_boundaries():
    clock = Clock()
    g = gov(clock)
    assert g.open_ticket(7200).band == "normal"
    g2 = gov(Clock())
    assert g2.open_ticket(7201).band == "oversize"
    g3 = gov(Clock())
    t = g3.open_ticket(8000)
    assert t.band == "oversize" and t.decision == "oversize_admit"               # a completely full window
    g4 = gov(Clock())
    before = state(g4)
    with pytest.raises(Refused) as refused:
        g4.open_ticket(8001)
    assert refused.value.kind == "exceeds_rate_capacity" and refused.value.numbers == {"need": 8001,
                                                                                         "effective_limit": 8000}
    assert state(g4) == before and g4._next_id == 0                              # refusals change nothing


@pytest.mark.parametrize("need, level, wait", [(7200, 8000.0, 0.0), (7200, 7999.0, 0.0075), (7500, 7500.0, 0.0),
                                               (7500, 7499.0, 0.0075), (8000, 8000.0, 0.0),
                                               (8000, 7999.0, 0.0075)])
def test_exact_waits_at_the_boundaries(need, level, wait):
    clock = Clock()
    g = gov(clock)
    with g._locked():
        g._refill(clock(), 8000)
        g._level = level
    t = g.open_ticket(need)
    assert t.start_at - clock() == pytest.approx(wait)
    g.wait_turn(t, sleep=clock.sleep)
    assert clock.slept == ([] if wait == 0 else [pytest.approx(wait)])


def test_an_oversized_ticket_waits_while_any_other_ticket_is_open_and_never_stacks():
    clock = Clock()
    g = gov(clock, max_pacing_wait_s=120.0)        # a second oversized ticket needs about 50 s of refill
    small = g.open_ticket(100)
    g.wait_turn(small, sleep=clock.sleep)
    g.mark_sent(small, timeout_s=60)
    big1 = g.open_ticket(7300)
    g.on_response(small, None, status_code=200)                                   # small leaves the gate, still open
    with g._locked():
        assert g._turn_check(big1, clock()) == ("oversize_others", None)
    g.close_ticket(small)
    with g._locked():
        g._level = 8000.0 - 7300                                                  # only big1's reservation left
    big2 = g.open_ticket(7300)
    g.wait_turn(big1, sleep=clock.sleep)
    assert g._oversize_active == big1.id
    g.mark_sent(big1, timeout_s=60)
    g.on_response(big1, None, status_code=200)
    with g._locked():
        assert g._turn_check(big2, clock()) == ("oversize_others", None)          # never two at once
        assert g._oversize_active == big1.id
    normal = g.open_ticket(500)
    g.close_ticket(big1)
    assert g._oversize_active is None
    with g._locked():
        reason, wait = g._turn_check(big2, clock())
    assert reason == "capacity" and wait > 0                                       # big1's tokens still count
    assert normal.id == big2.id + 1


def test_a_normal_ticket_behind_an_active_oversized_one_waits_for_capacity():
    clock = Clock()
    g = gov(clock)
    big = g.open_ticket(7500)
    g.wait_turn(big, sleep=clock.sleep)
    g.mark_sent(big, timeout_s=60)
    small = g.open_ticket(1000)
    g.on_response(big, None, status_code=200)
    with g._locked():
        reason, wait = g._turn_check(small, clock())
    assert reason == "capacity" and wait == pytest.approx((1000 + 800 - 500) * 60 / 8000)


def test_with_safety_one_there_is_no_oversized_band_and_pacing_off_sends_anyway():
    assert gov(Clock(), safety=1.0).open_ticket(8000).band == "normal"
    off = gov(Clock(), pacing=False)
    t = off.open_ticket(9000)
    assert t.band == "over_limit" and t.decision == "would_reject_over_limit"
    clock = Clock()
    off2 = gov(clock, pacing=False)
    with off2._locked():
        off2._refill(clock(), 8000)
        off2._level = 0.0
    t2 = off2.open_ticket(5000)
    off2.wait_turn(t2, sleep=clock.sleep)
    assert clock.slept == [] and t2.decision == "admit"                          # no pacing wait when off


# ---------- the bucket ----------

def test_refill_resync_and_settlement():
    clock = Clock()
    g = gov(clock)
    t = g.open_ticket(1000)
    assert g._level == 7000.0
    clock.t += 6.0
    with g._locked():
        g._refill(clock(), 8000)
    assert g._level == pytest.approx(7800.0)                                     # +6 s * 8000/60 = +800
    g.wait_turn(t, sleep=clock.sleep)
    g.mark_sent(t, timeout_s=60)
    t.usage = 1500
    g.close_ticket(t)                                                            # used 500 more than reserved
    assert g._level == pytest.approx(7300.0)
    queued = g.open_ticket(400)
    g.on_response(None, snap(clock, remaining_tokens=5000))                      # re-anchored to the header
    assert g._level == pytest.approx(5000 - 400) and g._since_capture == 400
    g.close_ticket(queued)                                                       # never sent: refunded
    assert g._level == pytest.approx(5000.0) and g._since_capture == 0


def test_a_failed_attempt_keeps_its_charge_and_a_header_settled_one_is_not_settled_twice():
    clock = Clock()
    g = gov(clock)
    failed = g.open_ticket(1000)
    g.wait_turn(failed, sleep=clock.sleep)
    g.mark_sent(failed, timeout_s=60)
    g.close_ticket(failed)                                                       # no usage: estimate kept
    assert g._level == 7000.0
    t = g.open_ticket(1000)
    g.wait_turn(t, sleep=clock.sleep)
    g.mark_sent(t, timeout_s=60)
    g.on_response(t, snap(clock, remaining_tokens=6500), status_code=200)
    t.usage = 300
    g.close_ticket(t)
    assert g._level == 6500.0                                                    # the header already counted it


def test_limit_mismatch_and_header_conflict():
    clock = Clock()
    g = gov(clock)
    g.on_response(None, snap(clock, limit_tokens=6000, remaining_tokens=6000))
    t = g.open_ticket(100)
    assert t.limit == 6000 and "limit_mismatch" in t.flags and g.stats["limit_mismatch"] == 1
    g2 = gov(clock)
    g2.on_response(None, snap(clock, limit_tokens=30000, remaining_tokens=30000))
    t2 = g2.open_ticket(100)
    assert t2.limit == 8000 and t2.raw == 8000 and "limit_mismatch" in t2.flags   # never a higher limit
    g3 = gov(clock)
    g3.open_ticket(100)
    g3.on_response(None, snap(clock, remaining_tokens=1000))                      # far below the local bucket
    assert g3.stats["header_conflicts"] == 1


# ---------- requests per minute and the daily limit ----------

def test_the_requests_per_minute_plan():
    clock = Clock()
    g = gov(clock)
    assert g._rpm_plan() == 27                                                   # floor(0.9 * 30), once
    for _ in range(27):
        t = g.open_ticket(10)
        g.wait_turn(t, sleep=clock.sleep)
        g.mark_sent(t, timeout_s=60)
        t.usage = 10
        g.close_ticket(t)
    with pytest.raises(Refused) as refused:                                      # 60 s > the 30 s maximum wait
        g.open_ticket(10)
    assert refused.value.kind == "pacing_exceeds_budget" and refused.value.numbers["wait_needed"] == 60.0
    g.max_pacing_wait_s = 120.0
    t = g.open_ticket(10)
    assert t.start_at - clock() == pytest.approx(60.0)
    waits = g.wait_turn(t, sleep=clock.sleep)
    assert clock.slept == [60.0] and waits["reasons"] == ["rpm"]


def test_no_daily_requests_left_refuses_without_a_ticket():
    clock = Clock()
    g = gov(clock)
    g.on_response(None, snap(clock, remaining_requests=0, reset_requests_s=300.0))
    before = state(g)
    with pytest.raises(Refused) as refused:
        g.open_ticket(100)
    assert refused.value.kind == "daily_limit" and refused.value.numbers == {"reset_requests_s": 300.0}
    assert state(g) == before and clock.slept == []


# ---------- deadlines ----------

def test_a_wait_past_the_deadline_is_refused_at_admission_and_at_the_turn():
    clock = Clock()
    g = gov(clock)
    with g._locked():
        g._refill(clock(), 8000)
        g._level = 0.0
    with pytest.raises(Refused) as refused:
        g.open_ticket(1000, latest_start=clock() + 5.0)                          # needs 13.5 s of refill
    assert refused.value.kind == "pacing_exceeds_budget" and refused.value.numbers["wait_needed"] == 13.5
    g2 = gov(clock, max_pacing_wait_s=0.0)
    with g2._locked():
        g2._refill(clock(), 8000)
        g2._level = 0.0
    with pytest.raises(Refused):
        g2.open_ticket(1000)
    assert g2._next_id == 0


# ---------- clocks ----------

def test_the_wall_clock_never_changes_a_pacing_wait():
    clock, wall = Clock(), [1_800_000_000.0]
    g = gov(clock)
    with g._locked():
        g._refill(clock(), 8000)
        g._level = 7000.0
    t = g.open_ticket(7200)
    wait_before = t.start_at - clock()
    wall[0] += 86_400 * 365                                                      # a wall-clock jump
    g.wait_turn(t, sleep=clock.sleep)
    assert clock.slept == [pytest.approx(wait_before)] == [pytest.approx(1000 * 60 / 8000)]


# ---------- cleanup ----------

def test_cleanup_paths():
    clock = Clock()
    g = gov(clock)
    with pytest.raises(KeyboardInterrupt), g.open_ticket(1000) as t:
        raise KeyboardInterrupt                                                  # BaseException inside the with
    assert t.closed and t.finished and g._level == 8000.0 and g._open == {} and g._head == 2
    t.governor.close_ticket(t)                                                   # idempotent
    assert g._head == 2 and g._level == 8000.0
    a, b, c = g.open_ticket(10), g.open_ticket(10), g.open_ticket(10)
    g.close_ticket(b)                                                            # out of order
    assert g._head == a.id
    g.close_ticket(a)
    assert g._head == c.id                                                       # skips the finished b
    g.close_ticket(c)
    assert g._open == {} and g._head == c.id + 1


def test_an_expired_head_ticket_is_abandoned_so_the_queue_moves():
    clock = Clock()
    g = gov(clock)
    dead = g.open_ticket(10, latest_start=clock() + 10)                          # its thread never comes back
    nxt = g.open_ticket(10)
    result = {}

    def later():
        result["waits"] = g.wait_turn(nxt, sleep=clock.sleep)

    worker = threading.Thread(target=later)
    worker.start()
    clock.t += 11.0
    g.poke()
    worker.join(JOIN)
    assert not worker.is_alive() and "waits" in result
    assert dead.abandoned and g.stats["gate_abandoned"] == 1 and dead.record()["abandoned"] is True
    with pytest.raises(Refused):
        g.wait_turn(dead, sleep=clock.sleep)                                     # the abandoned ticket cannot send
    g.close_ticket(dead)
    assert dead.closed


def test_a_sent_ticket_is_only_abandoned_after_its_timeout_and_grace():
    clock = Clock()
    g = gov(clock)
    t = g.open_ticket(10, latest_start=clock() + 1)
    g.wait_turn(t, sleep=clock.sleep)
    g.mark_sent(t, timeout_s=20)
    clock.t += 2.0                                                               # past latest_start, in flight
    with g._locked():
        g._abandon_expired(clock())
    assert not t.abandoned
    clock.t += 20.0 + RG.SENT_GRACE_SECONDS
    with g._locked():
        g._abandon_expired(clock())
    assert t.abandoned


# ---------- atomic registration ----------

def test_ticket_assignment_and_gate_registration_are_atomic():
    clock = Clock()
    g = gov(clock)
    paused, resume, b_started = threading.Event(), threading.Event(), threading.Event()
    seen = {}

    def pause(ticket):
        if ticket.id == 1:
            seen["registered_while_paused"] = dict(g._open)
            paused.set()
            resume.wait(JOIN)                                                    # holds the governor lock

    g._after_assign = pause
    tickets = {}

    def thread_a():
        tickets["A"] = g.open_ticket(10)

    def thread_b():
        b_started.set()
        tickets["B"] = g.open_ticket(10)

    a = threading.Thread(target=thread_a)
    a.start()
    assert paused.wait(JOIN)
    b = threading.Thread(target=thread_b)
    b.start()
    assert b_started.wait(JOIN)
    assert "B" not in tickets and g._next_id == 1 and g._open == {}              # B cannot interleave
    assert seen["registered_while_paused"] == {}
    resume.set()
    a.join(JOIN)
    b.join(JOIN)
    assert (tickets["A"].id, tickets["B"].id) == (1, 2)
    assert g._head == 1 and set(g._open) == {1, 2}
    order = []

    def go(name):
        t = tickets[name]
        g.wait_turn(t, sleep=clock.sleep)
        order.append(name)
        g.mark_sent(t, timeout_s=60)
        g.on_response(t, None, status_code=200)
        g.close_ticket(t)

    tb = threading.Thread(target=go, args=("B",))
    tb.start()
    ta = threading.Thread(target=go, args=("A",))
    ta.start()
    ta.join(JOIN)
    tb.join(JOIN)
    assert order == ["A", "B"]                                                   # B started first, still second


def test_an_exception_while_preparing_changes_nothing(monkeypatch):
    clock = Clock()
    g = gov(clock)
    g.open_ticket(100)
    before = state(g)

    def boom(now, limit):
        raise RuntimeError("prepare failed")

    monkeypatch.setattr(g, "_raw", boom)
    with pytest.raises(RuntimeError):
        g.open_ticket(100)
    assert state(g) == before and g._owner is None                               # and the lock is free
    with g._locked():
        pass


# ---------- lock rules ----------

def test_the_hook_never_re_enters_the_lock():
    clock = Clock()
    g = gov(clock)
    t = g.open_ticket(100)
    with g._locked():
        g.on_response(t, snap(clock, remaining_tokens=1), status_code=429)       # as if called under the lock
    assert g.stats["hook_reentry"] == 1 and g._snap is None and not t.saw_429


def test_no_sleep_happens_while_holding_the_lock():
    clock = Clock()
    g = gov(clock)
    held = []

    def sleep(seconds):
        held.append(g.holds_lock())
        clock.sleep(seconds)

    with g._locked():
        g._refill(clock(), 8000)
        g._level = 0.0
    t = g.open_ticket(1000)
    g.wait_turn(t, sleep=sleep)
    assert held == [False]


def test_validation():
    for bad in ({"tpm_limit": 0}, {"tpm_limit": True}, {"rpm_limit": 2.5}, {"safety": 0.4}, {"safety": 1.1}):
        with pytest.raises(ValueError):
            RateGovernor(clock=Clock(), **bad)
    with pytest.raises(ValueError):
        RateGovernor(clock=Clock()).open_ticket(0)
    assert math.isinf(RateGovernor(clock=Clock())._blocked_until)
