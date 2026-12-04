"""Rate governor, admission gate and response-header snapshots for Groq requests (CP 3.4 P2-B).

What Groq documents: limits per organisation (RPM, RPD, TPM, TPD; ITPM/OTPM for some organisations), the headers
x-ratelimit-{limit,remaining,reset}-requests (requests per DAY) and x-ratelimit-{limit,remaining,reset}-tokens (tokens
per MINUTE), retry-after only with a 429, and that cached tokens do not count. What it does not document: whether TPM
sums input and output, whether max_tokens is reserved, and how capacity refills. Everything below that depends on
those is an ASSUMPTION, recorded as accounting_model "assumed-bucket-v1": capacity refills continuously at L/60 tokens
per second up to L, and a header's remaining tokens refill the same way. A 429 and its retry-after always override.

Planning (one GroqChatClient owns one governor; the Analyst's requests and every benchmark question share it):
- L = min(LLM_TPM_LIMIT, the header's limit-tokens); P = safety * L; H = L - P. Safety is applied once: usable = raw
  - H for tokens, floor(safety * rpm) for requests per minute (a local log; there is no RPM header).
- raw: from a fresh header snapshot (age <= min(max age, reset-tokens)) as min(L, remaining + age * L/60) minus the
  tokens reserved since; otherwise the local bucket (capacity L, re-anchored to every fresh snapshot).
- Size bands: normal (need <= P) waits for usable >= need; oversized (P < need <= L) waits for raw >= need with no
  other ticket open and no other oversized ticket active (it alone may use the headroom, and can never take the window
  above L); above the limit (need > L) is refused without sending.

Concurrency: ONE lock (a Condition) guards all governor and gate state. Ticket assignment, reservation and gate
registration happen in one critical section, prepared before anything is changed (refusals change nothing). Rules:
R1 no sleep, network I/O, model call, logging or callback while holding the lock; R2 no other lock is taken while
holding it; R3 the response hook takes it only on the sending thread, which never holds it during the request (a
re-entrant hook is recorded and ignored); R4 waiting uses Condition.wait, which releases it.

The admission gate sends one request at a time, in ticket order: a ticket may send only as the lowest unfinished
ticket, and holds the gate until its response headers arrive (the response hook) or its attempt ends (close_ticket,
always run by the Ticket context manager). A head ticket whose expiry passed (an unsent ticket's latest start, a sent
ticket's timeout plus a grace period) is abandoned so the queue cannot stall.

HTTP 429: the hook sets the shared block (captured time + retry-after-ms or retry-after, never shorter) or, with no
usable retry value, a pending block, BEFORE releasing the gate; waiting tickets re-check it before sending. The P2-A
retry loop keeps its classification and its full wait; on_classified only resolves a pending block from P2-A's own
wait (or records a daily block) and never extends a block set from retry-after. The owner's retry is credited with the
wait it already made (no second wait) and is not paced again for capacity: P2-A's wait is the provider-authorised
retry time. The governor reacts only to responses it observed through the hook.
"""

import email.utils
import math
import re
import threading
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone

ACCOUNTING_MODEL = "assumed-bucket-v1"
HEADER_NAMES = ("x-ratelimit-limit-requests", "x-ratelimit-remaining-requests", "x-ratelimit-reset-requests",
                "x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens", "x-ratelimit-reset-tokens",
                "retry-after", "retry-after-ms")
MAX_COUNT = 10 ** 9
MAX_HEADER_SECONDS = 86_400.0
MAX_HEADER_CHARS = 64
SENT_GRACE_SECONDS = 5.0        # a sent ticket may hold the gate for its timeout plus this, then it is abandoned
CONFLICT_SHARE = 0.10           # a header differing from the local bucket by more than 10% of L is a conflict
_DIGITS = re.compile(r"^\d{1,10}$")
_NUMBER = re.compile(r"^\d{1,10}(?:\.\d{1,6})?$")


# ---------- response-header snapshots ----------

@dataclass(frozen=True)
class RateHeaders:
    """The allowlisted rate-limit headers of one response, as validated numbers (absent when missing or invalid)."""
    captured_mono: float
    captured_wall: float
    status_code: int | None = None
    limit_tokens: int | None = None
    remaining_tokens: int | None = None
    reset_tokens_s: float | None = None
    limit_requests: int | None = None
    remaining_requests: int | None = None
    reset_requests_s: float | None = None
    retry_after_s: float | None = None
    retry_after_source: str | None = None

    def to_record(self, now=None) -> dict:
        """Numbers only, the wall-clock capture time (UTC, ISO) and the snapshot's age when `now` is given."""
        record = {k: getattr(self, k) for k in ("status_code", "limit_tokens", "remaining_tokens", "reset_tokens_s",
                                                "limit_requests", "remaining_requests", "reset_requests_s",
                                                "retry_after_s", "retry_after_source") if getattr(self, k) is not None}
        try:
            record["captured_wall"] = datetime.fromtimestamp(self.captured_wall, timezone.utc).isoformat(
                timespec="milliseconds")
        except (OverflowError, OSError, ValueError):
            pass
        if now is not None:
            record["age_s"] = round(max(0.0, now - self.captured_mono), 3)
        return record


def _header(headers, name):
    try:
        value = headers.get(name)
        if value is None and isinstance(headers, dict):
            value = next((v for k, v in headers.items() if str(k).lower() == name), None)
        return value
    except Exception:                                    # noqa: BLE001 - a header source must never break a request
        return None


def parse_rate_headers(headers, *, mono: float, wall_now, status_code=None):
    """A RateHeaders from a response's headers, or None if no allowlisted header holds a valid value. Reads only
    HEADER_NAMES; integers must be plain digits (0 to 10^9), durations Groq-style ("7.66s", "2m59.56s") from 0 to
    86,400 s; retry-after-ms wins over retry-after (seconds or an HTTP date, converted with the wall clock
    `wall_now`). Never raises and never keeps a raw header string."""
    try:
        from agents.llm import parse_duration
        values = {}
        for name in HEADER_NAMES:
            value = _header(headers, name)
            if value is None:
                continue
            value = str(value).strip()
            if value and len(value) <= MAX_HEADER_CHARS:
                values[name] = value

        def count(name):
            value = values.get(name)
            return int(value) if value and _DIGITS.match(value) and int(value) <= MAX_COUNT else None

        def duration(name):
            seconds = parse_duration(values.get(name))
            return seconds if seconds is not None and 0.0 <= seconds <= MAX_HEADER_SECONDS else None

        retry, source = None, None
        ms = values.get("retry-after-ms")
        if ms and _NUMBER.match(ms) and float(ms) / 1000.0 <= MAX_HEADER_SECONDS:
            retry, source = float(ms) / 1000.0, "retry-after-ms"
        if retry is None and values.get("retry-after"):
            raw = values["retry-after"]
            if _NUMBER.match(raw):
                if float(raw) <= MAX_HEADER_SECONDS:
                    retry, source = float(raw), "retry-after"
            else:
                parsed = email.utils.parsedate_tz(raw)
                if parsed is not None:
                    seconds = max(0.0, float(email.utils.mktime_tz(parsed) - wall_now()))
                    if seconds <= MAX_HEADER_SECONDS:
                        retry, source = seconds, "retry-after"
        fields = {"limit_tokens": count("x-ratelimit-limit-tokens"),
                  "remaining_tokens": count("x-ratelimit-remaining-tokens"),
                  "reset_tokens_s": duration("x-ratelimit-reset-tokens"),
                  "limit_requests": count("x-ratelimit-limit-requests"),
                  "remaining_requests": count("x-ratelimit-remaining-requests"),
                  "reset_requests_s": duration("x-ratelimit-reset-requests"),
                  "retry_after_s": retry, "retry_after_source": source}
        if all(v is None for v in fields.values()):
            return None
        status = status_code if isinstance(status_code, int) and not isinstance(status_code, bool) else None
        return RateHeaders(captured_mono=float(mono), captured_wall=float(wall_now()), status_code=status, **fields)
    except Exception:                                    # noqa: BLE001
        return None


# ---------- tickets ----------

class Refused(Exception):
    """The governor will not send this attempt: kind is daily_limit, exceeds_rate_capacity or pacing_exceeds_budget.
    No provider attempt was made."""

    def __init__(self, kind: str, **numbers):
        super().__init__(kind)
        self.kind, self.numbers = kind, numbers


class Ticket:
    """One provider attempt's place in the queue. Use it as a context manager: leaving it always closes the ticket
    (refund if never sent, settle if usage is known, gate release, pending-block resolution)."""

    def __init__(self, governor, ticket_id, need, band, decision, source, raw, usable, limit, plan, start_at,
                 latest_start, waited_until, provider_retry, flags):
        self.governor, self.id, self.need, self.band, self.decision = governor, ticket_id, need, band, decision
        self.source, self.raw, self.usable, self.limit, self.plan = source, raw, usable, limit, plan
        self.start_at, self.latest_start, self.expires = start_at, latest_start, latest_start
        self.waited_until, self.provider_retry, self.flags = waited_until, provider_retry, list(flags)
        self.cleared = self.sent = self.closed = self.finished = self.abandoned = False
        self.sent_at = None
        self.saw_429 = self.resynced = False
        self.limit_hint = None
        self.headers = None             # the response's RateHeaders record, set by the hook
        self.usage = None               # tokens counted against the limit, set by the client on success

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.governor.close_ticket(self)
        return False

    def record(self) -> dict:
        """The governor's decision for this attempt (numbers only)."""
        out = {"ticket": self.id, "band": self.band, "decision": self.decision, "source": self.source,
               "raw": round(self.raw), "usable": round(self.usable), "effective_limit": self.limit,
               "plan_limit": round(self.plan), "model": ACCOUNTING_MODEL}
        if self.flags:
            out["flags"] = list(self.flags)
        if self.limit_hint:
            out["limit_hint"] = self.limit_hint
        if self.abandoned:
            out["abandoned"] = True
        return out


# ---------- the governor ----------

def _default_waiter(cv, timeout):
    cv.wait(None if timeout is None else max(0.001, min(timeout, 60.0)))


class RateGovernor:
    """Token and request pacing, the admission gate and HTTP 429 blocking for one client. All methods are thread-safe.
    `clock` is the monotonic clock (late-bound by the client); waits that sleep use the sleep the caller passes."""

    def __init__(self, *, clock, tpm_limit=8000, rpm_limit=30, safety=0.9, header_max_age_s=10.0, pacing=True,
                 max_pacing_wait_s=30.0, fallback_block_s=2.0, waiter=None):
        for name, value, low, high in (("tpm_limit", tpm_limit, 1, 10 ** 7), ("rpm_limit", rpm_limit, 1, 10 ** 5)):
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f"{name} must be an integer from {low} to {high}")
        if not 0.5 <= float(safety) <= 1.0:
            raise ValueError("safety must be from 0.5 to 1.0")
        self._clock = clock
        self.tpm_limit, self.rpm_limit, self.safety = tpm_limit, rpm_limit, float(safety)
        self.header_max_age_s, self.pacing = float(header_max_age_s), bool(pacing)
        self.max_pacing_wait_s, self.fallback_block_s = float(max_pacing_wait_s), float(fallback_block_s)
        self._cv = threading.Condition(threading.Lock())
        self._owner = None
        self._waiter = waiter or _default_waiter
        self._after_assign = None       # test hook: runs inside the commit, after the id is assigned
        self._level, self._level_at = None, None
        self._snap, self._since_capture = None, 0.0
        self._rpm_log = deque()
        self._blocked_until = -math.inf
        self._pending, self._pending_since = None, None
        self._daily_until = None
        self._oversize_active = None
        self._next_id, self._head, self._done = 0, 1, set()
        self._open = {}
        self._last_start = -math.inf
        self.stats = {"tickets": 0, "refused": 0, "rate_limited_429": 0, "pending_429": 0, "pending_fallback": 0,
                      "daily_blocks": 0, "gate_abandoned": 0, "hook_reentry": 0, "header_conflicts": 0,
                      "limit_mismatch": 0, "snapshots": 0}

    # ----- locking -----

    @contextmanager
    def _locked(self):
        with self._cv:
            self._owner = threading.get_ident()
            try:
                yield
            finally:
                self._owner = None

    def _wait(self, timeout):
        self._owner = None
        try:
            self._waiter(self._cv, timeout)
        finally:
            self._owner = threading.get_ident()

    def holds_lock(self) -> bool:
        """True if the calling thread holds the governor lock (diagnostics and tests)."""
        return self._owner == threading.get_ident()

    def poke(self):
        """Wake every waiting ticket to re-check (tests advance a virtual clock and call this)."""
        with self._locked():
            self._cv.notify_all()

    # ----- capacity (lock held) -----

    def _limit(self) -> int:
        snap = self._snap
        if snap is not None and snap.limit_tokens:
            return min(self.tpm_limit, snap.limit_tokens)
        return self.tpm_limit

    def _refill(self, now, limit):
        if self._level is None:
            self._level, self._level_at = float(limit), now
            return
        if now > self._level_at:
            self._level = min(float(limit), self._level + (now - self._level_at) * limit / 60.0)
            self._level_at = now
        self._level = min(self._level, float(limit))

    def _header_raw(self, now, limit):
        snap = self._snap
        if snap is None or snap.remaining_tokens is None:
            return None
        age = max(0.0, now - snap.captured_mono)
        max_age = self.header_max_age_s if snap.reset_tokens_s is None else min(self.header_max_age_s,
                                                                                 snap.reset_tokens_s)
        if age > max_age:
            return None
        return min(float(limit), snap.remaining_tokens + age * limit / 60.0) - self._since_capture

    def _raw(self, now, limit):
        self._refill(now, limit)
        header = self._header_raw(now, limit)
        return (header, "header") if header is not None else (self._level, "bucket")

    def _requests_exhausted(self, now) -> bool:
        snap = self._snap
        return (snap is not None and snap.remaining_requests == 0
                and now - snap.captured_mono <= self.header_max_age_s)

    def _rpm_plan(self) -> int:
        return max(1, math.floor(self.safety * self.rpm_limit))

    def _rpm_wait(self, now) -> float:
        while self._rpm_log and self._rpm_log[0] <= now - 60.0:
            self._rpm_log.popleft()
        plan = self._rpm_plan()
        if len(self._rpm_log) < plan:
            return 0.0
        return max(0.0, self._rpm_log[len(self._rpm_log) - plan] + 60.0 - now)

    def _block_wait(self, now, credit) -> float:
        if self._blocked_until <= now or (credit is not None and self._blocked_until <= credit):
            return 0.0
        return self._blocked_until - now

    def _unsent_from(self, ticket_id) -> float:
        return sum(t.need for t in self._open.values() if not t.sent and t.id >= ticket_id)

    # ----- the gate (lock held) -----

    def _finish(self, ticket):
        if ticket.finished:
            return
        ticket.finished = True
        self._done.add(ticket.id)
        while self._head in self._done:
            self._done.discard(self._head)
            self._head += 1
        self._cv.notify_all()

    def _resolve_pending(self, ticket, now):
        if self._pending == ticket.id:
            start = self._pending_since if self._pending_since is not None else now
            self._blocked_until = max(self._blocked_until, start + self.fallback_block_s)
            self._pending, self._pending_since = None, None
            self.stats["pending_fallback"] += 1

    def _abandon_expired(self, now):
        while True:
            head = self._open.get(self._head)
            if head is None or head.finished or head.expires is None or now <= head.expires:
                return
            head.abandoned = True
            self.stats["gate_abandoned"] += 1
            self._resolve_pending(head, now)
            if self._oversize_active == head.id:
                self._oversize_active = None
            self._finish(head)

    # ----- public API -----

    def open_ticket(self, need, *, latest_start=None, waited_until=None, provider_retry=False) -> Ticket:
        """Reserve `need` tokens and take the next place in the queue, atomically. Raises Refused (changing nothing)
        for a daily block, a request above the limit, or a wait longer than allowed or than `latest_start`."""
        need = math.ceil(need)
        if need < 1:
            raise ValueError("need must be a positive number of tokens")
        with self._locked():
            now = self._clock()
            # prepare: no state changes until every check has passed
            limit = self._limit()
            plan = self.safety * limit
            headroom = limit - plan
            flags = []
            if self._snap is not None and self._snap.limit_tokens and self._snap.limit_tokens != self.tpm_limit:
                flags.append("limit_mismatch")
            if self._daily_until is not None and now < self._daily_until:
                self.stats["refused"] += 1
                raise Refused("daily_limit", blocked_s=round(self._daily_until - now, 3)
                              if math.isfinite(self._daily_until) else None)
            if self.pacing and self._requests_exhausted(now):
                self.stats["refused"] += 1
                raise Refused("daily_limit", reset_requests_s=self._snap.reset_requests_s)
            band = "normal" if need <= plan else ("oversize" if need <= limit else "over_limit")
            if band == "over_limit" and self.pacing:
                self.stats["refused"] += 1
                raise Refused("exceeds_rate_capacity", need=need, effective_limit=limit)
            raw, source = self._raw(now, limit)
            waits = [self._block_wait(now, waited_until)]
            if self.pacing:
                if band != "over_limit" and not provider_retry:
                    target = need + headroom if band == "normal" else need
                    waits.append(max(0.0, target - raw) * 60.0 / limit)
                waits.append(self._rpm_wait(now))
            start_at = max(now + max(waits), self._last_start)
            wait = start_at - now
            if wait > 1e-9 and (wait > self.max_pacing_wait_s or (latest_start is not None
                                                                  and start_at > latest_start)):
                self.stats["refused"] += 1
                raise Refused("pacing_exceeds_budget", wait_needed=round(wait, 3),
                              max_wait=self.max_pacing_wait_s,
                              time_left=None if latest_start is None else round(max(0.0, latest_start - now), 3))
            if band == "over_limit":
                decision = "would_reject_over_limit"
            elif provider_retry:
                decision = "provider_retry"
            elif band == "oversize":
                decision = "oversize_wait" if wait > 1e-9 else "oversize_admit"
            else:
                decision = "wait" if wait > 1e-9 else "admit"
            # commit: simple assignments only
            self._next_id += 1
            ticket = Ticket(self, self._next_id, need, band, decision, source, raw, raw - headroom, limit, plan,
                            start_at, latest_start, waited_until, provider_retry, flags)
            if self._after_assign is not None:
                self._after_assign(ticket)
            self._open[ticket.id] = ticket
            self._level -= need
            self._since_capture += need
            self._last_start = start_at
            self.stats["tickets"] += 1
            return ticket

    def _turn_check(self, ticket, now):
        """(reason, wait) for the head ticket: (None, None) when it may send; wait None means wait for an event."""
        if self._daily_until is not None and now < self._daily_until:
            return "daily", None
        if self._pending is not None and self._pending != ticket.id:
            return "pending_429", None
        block = self._block_wait(now, ticket.waited_until)
        if block > 0:
            return "blocked_429", block
        if not self.pacing:
            return None, None
        if self._requests_exhausted(now):
            return "daily", None
        if ticket.band == "oversize" and (self._oversize_active not in (None, ticket.id)
                                          or any(i < ticket.id for i in self._open)):
            return "oversize_others", None
        if ticket.band in ("normal", "oversize") and not ticket.provider_retry:
            limit = self._limit()
            raw, _ = self._raw(now, limit)
            available = raw + self._unsent_from(ticket.id)
            target = ticket.need + (limit - self.safety * limit) if ticket.band == "normal" else ticket.need
            if available < target - 1e-9:
                return "capacity", (target - available) * 60.0 / limit
        rpm = self._rpm_wait(now)
        if rpm > 0:
            return "rpm", rpm
        return None, None

    def wait_turn(self, ticket, *, sleep, latest_start=None) -> dict:
        """Wait until the ticket is the queue's head and may send: no 429 block or pending block, capacity and the
        requests-per-minute plan allow it. Timed waits sleep with `sleep` outside the lock (still head, so nobody
        overtakes); event waits use the Condition. Raises Refused(pacing_exceeds_budget) past the deadline, or
        Refused(daily_limit). Returns {"pacing_s", "gate_s", "reasons"}."""
        out = {"pacing_s": 0.0, "gate_s": 0.0, "reasons": []}

        def note(reason):
            if reason not in out["reasons"]:
                out["reasons"].append(reason)

        while True:
            nap = None
            with self._locked():
                now = self._clock()
                if ticket.abandoned or ticket.closed:
                    raise Refused("pacing_exceeds_budget", reason="abandoned")
                self._abandon_expired(now)
                if ticket.id != self._head:
                    if latest_start is not None and now >= latest_start:
                        raise Refused("pacing_exceeds_budget", reason="queue", time_left=0.0)
                    head = self._open.get(self._head)
                    ends = [x for x in (latest_start, head.expires if head is not None else None) if x is not None]
                    note("queue")
                    self._wait(min(ends) - now if ends else None)
                    out["gate_s"] += max(0.0, self._clock() - now)
                    continue
                reason, wait = self._turn_check(ticket, now)
                if reason is None:
                    ticket.cleared = True
                    if ticket.band == "oversize":
                        self._oversize_active = ticket.id
                    return out
                note(reason)
                if reason == "daily":
                    raise Refused("daily_limit", reason="daily")
                if wait is None:
                    if latest_start is not None and now >= latest_start:
                        raise Refused("pacing_exceeds_budget", reason=reason, time_left=0.0)
                    self._wait(None if latest_start is None else latest_start - now)
                    out["pacing_s"] += max(0.0, self._clock() - now)
                    continue
                if wait > self.max_pacing_wait_s or (latest_start is not None and now + wait > latest_start):
                    raise Refused("pacing_exceeds_budget", reason=reason, wait_needed=round(wait, 3),
                                  max_wait=self.max_pacing_wait_s,
                                  time_left=None if latest_start is None else round(max(0.0, latest_start - now), 3))
                nap = wait
            sleep(nap)                                   # R1: outside the lock
            out["pacing_s"] += nap

    def mark_sent(self, ticket, *, timeout_s):
        """The ticket's request is about to be sent: it holds the gate until its response or close."""
        with self._locked():
            if ticket.abandoned or ticket.closed or not ticket.cleared:
                raise Refused("pacing_exceeds_budget", reason="abandoned")
            now = self._clock()
            ticket.sent, ticket.sent_at = True, now
            ticket.expires = now + float(timeout_s) + SENT_GRACE_SECONDS
            self._rpm_log.append(now)

    def _observe(self, snap, now):
        self._snap = snap
        self.stats["snapshots"] += 1
        if snap.limit_tokens and snap.limit_tokens != self.tpm_limit:
            self.stats["limit_mismatch"] += 1
        if snap.remaining_tokens is not None:
            limit = self._limit()
            self._refill(now, limit)
            queued = sum(t.need for t in self._open.values() if not t.sent)
            level = min(float(limit), float(snap.remaining_tokens)) - queued
            if abs(self._level - level) > CONFLICT_SHARE * limit:
                self.stats["header_conflicts"] += 1
            self._level, self._level_at = level, now
            self._since_capture = queued
            return True
        return False

    def on_response(self, ticket, snap, *, status_code=None):
        """The response hook: record the snapshot; on a 429 set the shared block (or a pending block) and then
        release the gate, in one critical section."""
        if self.holds_lock():                           # R3: never re-enter
            self.stats["hook_reentry"] += 1
            return
        with self._locked():
            now = self._clock()
            resynced = self._observe(snap, now) if snap is not None else False
            if ticket is not None:
                ticket.headers = snap.to_record(now) if snap is not None else None
                ticket.resynced = ticket.resynced or resynced
            if status_code == 429:
                self.stats["rate_limited_429"] += 1
                retry = snap.retry_after_s if snap is not None else None
                if retry is not None:
                    self._blocked_until = max(self._blocked_until, snap.captured_mono + retry)
                elif ticket is not None:
                    self._pending, self._pending_since = ticket.id, now
                    self.stats["pending_429"] += 1
                else:
                    self._blocked_until = max(self._blocked_until, now + self.fallback_block_s)
                hint = "unknown"
                if snap is not None and snap.remaining_requests == 0:
                    hint = "RPD"
                elif snap is not None and snap.remaining_tokens is not None and (
                        snap.remaining_tokens == 0 or (ticket is not None and snap.remaining_tokens < ticket.need)):
                    hint = "TPM"
                    self._refill(now, self._limit())
                    self._level = min(self._level, 0.0)
                if ticket is not None:
                    ticket.saw_429, ticket.limit_hint = True, hint
            if ticket is not None and ticket.sent:
                self._finish(ticket)
            self._cv.notify_all()

    def on_429_without_snapshot(self, ticket):
        """The hook failed while handling a 429: block conservatively (pending) and release the gate."""
        with self._locked():
            self.stats["rate_limited_429"] += 1
            if ticket is not None:
                ticket.saw_429 = True
                if self._pending is None:
                    self._pending, self._pending_since = ticket.id, self._clock()
                    self.stats["pending_429"] += 1
                if ticket.sent:
                    self._finish(ticket)
            else:
                self._blocked_until = max(self._blocked_until, self._clock() + self.fallback_block_s)
            self._cv.notify_all()

    def on_classified(self, ticket, kind, limit=None, wait_end=None):
        """P2-A's classification of the ticket's failure. Acts only on a 429 the hook observed: a daily limit sets the
        daily block; a pending block takes P2-A's own wait (never shortening anything); a block set from retry-after
        is left as it is."""
        with self._locked():
            if not ticket.saw_429:
                return
            now = self._clock()
            if kind == "daily_limit":
                snap = self._snap
                reset = snap.reset_requests_s if (limit == "RPD" and snap is not None) else None
                self._daily_until = max(self._daily_until or -math.inf,
                                        now + reset if reset is not None else math.inf)
                self.stats["daily_blocks"] += 1
                if self._pending == ticket.id:
                    self._pending, self._pending_since = None, None
            elif self._pending == ticket.id:
                end = wait_end if (isinstance(wait_end, (int, float)) and math.isfinite(wait_end)) else None
                if end is None:
                    end = now + self.fallback_block_s
                end = min(end, now + MAX_HEADER_SECONDS)
                self._blocked_until = max(self._blocked_until, end)
                self._pending, self._pending_since = None, None
            self._cv.notify_all()

    def close_ticket(self, ticket):
        """Always runs when the attempt ends (Ticket.__exit__): refund an unsent ticket, settle a sent one when its
        usage is known (unless a header from its own response already re-anchored the bucket), release the gate,
        clear the oversized flag and resolve a pending block it still owns. Idempotent."""
        with self._locked():
            if ticket.closed:
                return
            ticket.closed = True
            now = self._clock()
            if not ticket.sent:
                if self._level is not None:
                    self._level += ticket.need
                self._since_capture = max(0.0, self._since_capture - ticket.need)
            elif ticket.usage is not None and not ticket.resynced and self._level is not None:
                self._level = min(float(self._limit()), self._level + ticket.need - ticket.usage)
            self._resolve_pending(ticket, now)
            if self._oversize_active == ticket.id:
                self._oversize_active = None
            self._open.pop(ticket.id, None)
            self._finish(ticket)
            self._cv.notify_all()

    def snapshot(self) -> dict:
        """The governor's state for diagnostics (numbers only)."""
        with self._locked():
            now = self._clock()
            limit = self._limit()
            raw, source = self._raw(now, limit)
            return {"model": ACCOUNTING_MODEL, "effective_limit": limit, "plan_limit": round(self.safety * limit),
                    "raw": round(raw), "source": source, "pacing": self.pacing,
                    "blocked_s": round(max(0.0, self._blocked_until - now), 3) if math.isfinite(
                        self._blocked_until) else 0.0,
                    "pending_429": self._pending is not None, "daily_block": self._daily_until is not None
                    and now < self._daily_until, "open_tickets": len(self._open), "head": self._head,
                    "stats": dict(self.stats)}
