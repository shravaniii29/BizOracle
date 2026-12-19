"""Public-demo usage limits for the Analyst: the sliding-window limiter, the client-address rule behind proxies, the
settings, and the 429 through the API (the HTTP part REQUIRES FASTAPI, SQLALCHEMY AND HTTPX; skipped without them).
Offline: no network, no live model."""

import importlib.util

import pytest

from backend.app.config import Settings, SettingsError, load_settings
from backend.app.errors import ApiError
from backend.app.services.analyst import DAY_SECONDS, HOUR_SECONDS, UsageLimiter, client_address


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_per_client_limit_blocks_then_recovers_after_an_hour():
    clock = Clock()
    limiter = UsageLimiter(per_client_hourly=2, daily=0, clock=clock)
    limiter.acquire("a")
    limiter.acquire("a")
    with pytest.raises(ApiError) as blocked:
        limiter.acquire("a")
    assert blocked.value.status == 429 and blocked.value.type == "rate_limited"
    assert "2 Analyst questions per hour" in blocked.value.message
    limiter.acquire("b")                                          # another client is not affected
    clock.now += HOUR_SECONDS
    limiter.acquire("a")                                          # the window has moved on


def test_daily_limit_covers_the_whole_site():
    clock = Clock()
    limiter = UsageLimiter(per_client_hourly=0, daily=3, clock=clock)
    for client in ("a", "b", "c"):
        limiter.acquire(client)
    with pytest.raises(ApiError) as blocked:
        limiter.acquire("d")
    assert blocked.value.status == 429 and "per day" in blocked.value.message
    clock.now += DAY_SECONDS
    limiter.acquire("d")


def test_a_refused_question_is_not_counted():
    clock = Clock()
    limiter = UsageLimiter(per_client_hourly=1, daily=2, clock=clock)
    limiter.acquire("a")
    for _ in range(5):
        with pytest.raises(ApiError):
            limiter.acquire("a")
    limiter.acquire("b")                                          # the refusals did not use the daily budget


def test_zero_means_no_limit():
    limiter = UsageLimiter(per_client_hourly=0, daily=0, clock=Clock())
    for _ in range(500):
        limiter.acquire("a")


@pytest.mark.parametrize("direct, forwarded, hops, expected", [
    ("10.0.0.1", None, 0, "10.0.0.1"),                                        # no proxy: the connection
    ("10.0.0.1", "203.0.113.5", 0, "10.0.0.1"),                               # header ignored without trust
    ("10.0.0.1", "203.0.113.5", 1, "203.0.113.5"),                            # added by the trusted proxy
    ("10.0.0.1", "1.2.3.4, 203.0.113.5", 1, "203.0.113.5"),                   # a forged left entry is ignored
    ("10.0.0.1", "1.2.3.4, 203.0.113.5, 198.51.100.7", 2, "203.0.113.5"),     # two trusted proxies
    ("10.0.0.1", "203.0.113.5", 2, "10.0.0.1"),                               # too few entries: the connection
    ("10.0.0.1", "not-an-ip", 1, "10.0.0.1"),                                 # malformed: the connection
    ("10.0.0.1", " 2001:db8::1 ", 1, "2001:db8::1"),
    (None, None, 0, "unknown"),
])
def test_client_address_trusts_only_proxy_added_entries(direct, forwarded, hops, expected):
    assert client_address(direct, forwarded, hops) == expected


def test_settings_defaults_and_validation():
    settings = load_settings({})
    assert (settings.analyst_hourly_limit_per_client, settings.analyst_daily_limit,
            settings.trusted_proxy_hops) == (10, 60, 0)
    custom = load_settings({"ANALYST_HOURLY_LIMIT_PER_CLIENT": "3", "ANALYST_DAILY_LIMIT": "0",
                            "TRUSTED_PROXY_HOPS": "1"})
    assert (custom.analyst_hourly_limit_per_client, custom.analyst_daily_limit, custom.trusted_proxy_hops) == (3, 0, 1)
    for name, value in (("ANALYST_HOURLY_LIMIT_PER_CLIENT", "-1"), ("ANALYST_DAILY_LIMIT", "lots"),
                        ("TRUSTED_PROXY_HOPS", "9")):
        with pytest.raises(SettingsError, match=name):
            load_settings({name: value})


needs_http = pytest.mark.skipif(any(importlib.util.find_spec(m) is None for m in ("fastapi", "sqlalchemy", "httpx",
                                                                                     "langgraph")),
                                reason="requires FastAPI, SQLAlchemy, httpx and LangGraph (project .venv)")


@needs_http
def test_the_chat_endpoint_returns_429_after_the_hourly_limit(rich_ds, fake_chat, answered_script):
    from fastapi.testclient import TestClient

    from backend.app.db.session import Database
    from backend.app.main import create_app
    from tests.backend.conftest import QUESTION

    settings = Settings(database_url="sqlite://", analyst_hourly_limit_per_client=1, analyst_daily_limit=10)
    app = create_app(settings, dataset=rich_ds, database=Database("sqlite://"),
                     chat_client_factory=lambda: fake_chat(answered_script()), load_data=False)
    headers = {"X-Session-Id": "session-limit-0001"}
    with TestClient(app) as client:
        first = client.post("/api/analyst/chat", json={"question": QUESTION}, headers=headers)
        assert first.status_code == 200, first.text
        second = client.post("/api/analyst/chat", json={"question": QUESTION}, headers=headers)
        assert second.status_code == 429
        body = second.json()
        assert body["ok"] is False and body["error"]["type"] == "rate_limited"
        assert client.get("/api/health").status_code == 200                  # only the Analyst is limited
