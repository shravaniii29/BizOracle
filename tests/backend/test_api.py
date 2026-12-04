"""S1: the HTTP API through FastAPI's TestClient, with the small test dataset, SQLite in memory and the scripted
fake model. REQUIRES FASTAPI, SQLALCHEMY AND HTTPX (project .venv); the Analyst chat tests also REQUIRE LANGGRAPH.
Skipped where those are missing. No network, no live model."""

import importlib.util
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy.exc import OperationalError  # noqa: E402

from agents.llm import LLMConfigError, LLMUnavailable  # noqa: E402
from backend.app.config import Settings  # noqa: E402
from backend.app.db.session import Database  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.services.dashboard import DashboardService  # noqa: E402
from tests.backend.conftest import CLARIFY, QUESTION  # noqa: E402

needs_langgraph = pytest.mark.skipif(importlib.util.find_spec("langgraph") is None,
                                     reason="requires the real LangGraph (project .venv)")
SESSION = {"X-Session-Id": "session-aaaa-1111"}
OTHER = {"X-Session-Id": "session-bbbb-2222"}
KEY = "gsk_S1APITESTKEY0123456789abcd"
ORIGIN = "http://localhost:5173"


def build(dataset, client=None, *, factory=None, database=None, settings=None, load_data=False):
    settings = settings or Settings(database_url="sqlite://", cors_origins=(ORIGIN,))
    return create_app(settings, dataset=dataset, database=database or Database("sqlite://"),
                      chat_client_factory=factory or (lambda: client), load_data=load_data)


def as_json(value):
    return json.loads(json.dumps(value))


@pytest.fixture(scope="module")
def svc(rich_ds):
    return DashboardService(rich_ds)


@pytest.fixture
def api(rich_ds, fake_chat):
    with TestClient(build(rich_ds, fake_chat([]))) as client:
        yield client


# ---------- startup, health, documentation ----------

def test_health_reports_every_part(api):
    response = api.get("/api/health")
    body = response.json()
    assert response.status_code == 200 and body["ok"] is True
    data = body["data"]
    assert data["status"] == "ok" and data["data"]["loaded"] is True and data["data"]["gate"]
    assert data["database"] == {"ok": True, "backend": "sqlite", "development_fallback": False}
    assert data["analyst"] == {"available": True, "configured": True}


def test_without_data_the_api_starts_and_reports_503(fake_chat):
    with TestClient(build(None, fake_chat([]))) as client:
        health = client.get("/api/health")
        assert health.status_code == 503 and health.json()["data"]["data"]["loaded"] is False
        meta = client.get("/api/meta")
        assert meta.status_code == 503 and meta.json()["error"]["type"] == "data_unavailable"
        chat = client.post("/api/analyst/chat", json={"question": QUESTION}, headers=SESSION)
        assert chat.status_code == 503 and chat.json()["error"]["type"] == "analyst_unavailable"


def test_a_dataset_that_fails_to_load_is_reported_not_raised(fake_chat, monkeypatch):
    from analytics import data
    monkeypatch.setattr(data, "load_dataset", lambda *a, **k: (_ for _ in ()).throw(
        data.AnalyticsInputError("the processed data has not been validated")))
    with TestClient(build(None, fake_chat([]), load_data=True)) as client:
        health = client.get("/api/health").json()
        assert "not been validated" in health["data"]["data"]["error"]


def test_a_database_that_cannot_start_disables_only_the_analyst(rich_ds, fake_chat):
    class Broken:
        backend = "postgresql"

        def create_tables(self):
            raise OperationalError("connect", None, Exception("could not connect to server"))

        def ping(self):
            return False

        def dispose(self):
            pass

    with TestClient(build(rich_ds, fake_chat([]), database=Broken())) as client:
        health = client.get("/api/health")
        assert health.status_code == 503 and health.json()["data"]["database"]["ok"] is False
        assert "could not connect" not in health.text                              # no internal detail
        assert client.get("/api/meta").status_code == 200
        assert client.post("/api/analyst/chat", json={"question": QUESTION}, headers=SESSION).status_code == 503


def test_openapi_and_swagger(api):
    schema = api.get("/openapi.json").json()
    for path in ("/api/health", "/api/meta", "/api/kpis/{kpi_id}", "/api/dashboard/summary",
                 "/api/dashboard/trends", "/api/analyst/chat", "/api/analyst/conversations/{conversation_id}"):
        assert path in schema["paths"]
    assert api.get("/docs").status_code == 200


def test_cors_allows_the_frontend_origin_only(api):
    allowed = api.options("/api/meta", headers={"Origin": ORIGIN, "Access-Control-Request-Method": "GET",
                                                "Access-Control-Request-Headers": "X-Session-Id"})
    assert allowed.status_code == 200 and allowed.headers["access-control-allow-origin"] == ORIGIN
    other = api.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in other.headers


def test_no_secret_is_returned(rich_ds, fake_chat, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    settings = Settings(database_url="postgresql+psycopg://bizoracle:s3cret@localhost/bizoracle",
                        cors_origins=(ORIGIN,))
    with TestClient(build(rich_ds, fake_chat([]), settings=settings)) as client:
        text = client.get("/api/health").text + client.get("/api/meta").text + client.get("/openapi.json").text
    assert KEY not in text and "s3cret" not in text and '"backend":"postgresql"' in text.replace(" ", "")


# ---------- dashboard endpoints equal the tools ----------

MARCH = {"start": "2026-03-01", "end": "2026-03-31"}


@pytest.mark.parametrize("path, params, expected", [
    ("/api/meta", {}, lambda s: s.meta()),
    ("/api/kpis", {}, lambda s: s.tool("list_kpis", {})),
    ("/api/kpis/orders", MARCH, lambda s: s.kpi("orders", "2026-03-01", "2026-03-31")),
    ("/api/kpis/net_sales", {**MARCH, "channel": "online"},
     lambda s: s.kpi("net_sales", "2026-03-01", "2026-03-31", {"channel": "online"})),
    ("/api/dashboard/summary", MARCH, lambda s: s.summary("2026-03-01", "2026-03-31")),
    ("/api/dashboard/trends", {**MARCH, "kpi": "orders", "granularity": "day"},
     lambda s: s.trends("orders", "day", "2026-03-01", "2026-03-31")),
    ("/api/dashboard/categories", MARCH, lambda s: s.categories("net_sales", "2026-03-01", "2026-03-31")),
    ("/api/dashboard/products", {**MARCH, "top_n": 3, "order": "asc"},
     lambda s: s.products("net_sales", 3, "asc", "2026-03-01", "2026-03-31")),
    ("/api/dashboard/customers", MARCH, lambda s: s.customers("2026-03-01", "2026-03-31")),
    ("/api/dashboard/inventory", {"end": "2026-05-31", "category": "Tops"},
     lambda s: s.inventory(None, "2026-05-31", {"category": "Tops"})),
    ("/api/dashboard/returns", MARCH, lambda s: s.returns("2026-03-01", "2026-03-31")),
    ("/api/dashboard/expenses", {"month": "2026-03"}, lambda s: s.expenses("2026-03")),
    ("/api/dashboard/marketing", MARCH, lambda s: s.marketing("2026-03-01", "2026-03-31")),
    ("/api/dashboard/data-quality", {}, lambda s: s.data_quality())])
def test_dashboard_endpoints_equal_the_service_and_tools(api, svc, path, params, expected):
    response = api.get(path, params=params)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ok"] is True and body["data"] == as_json(expected(svc))


@pytest.mark.parametrize("path, params, status, kind, parameter", [
    ("/api/kpis/orders", {"start": "2025-01-01", "end": "2026-01-31"}, 422, "invalid_parameter", "start"),
    ("/api/kpis/nope", {}, 404, "unknown_kpi", "kpi_id"),
    ("/api/dashboard/summary", {"category": "Nope"}, 422, "invalid_parameter", "filters"),
    ("/api/dashboard/trends", {"granularity": "year"}, 422, "invalid_parameter", "granularity"),
    ("/api/dashboard/products", {"top_n": "many"}, 422, "invalid_request", "top_n"),
    ("/api/dashboard/products", {"top_n": 99}, 422, "invalid_parameter", "top_n"),
    ("/api/dashboard/expenses", {"month": "March"}, 422, "invalid_parameter", "month"),
    ("/api/dashboard/summary", {"start": "x" * 11}, 422, "invalid_request", "start"),
    ("/api/no-such-route", {}, 404, "not_found", None)])
def test_invalid_requests_get_clear_errors(api, path, params, status, kind, parameter):
    response = api.get(path, params=params)
    body = response.json()
    assert response.status_code == status and body["ok"] is False and body["error"]["type"] == kind
    assert body["error"]["message"]
    if parameter:
        assert body["error"]["parameter"] == parameter


def test_wrong_method_and_internal_errors_use_the_envelope(rich_ds, fake_chat, monkeypatch):
    with TestClient(build(rich_ds, fake_chat([])), raise_server_exceptions=False) as client:
        wrong = client.post("/api/meta")
        assert wrong.status_code == 405 and wrong.json()["error"]["type"] == "method_not_allowed"
        monkeypatch.setattr(DashboardService, "meta", lambda self: (_ for _ in ()).throw(
            RuntimeError("internal detail that must not leak")))
        broken = client.get("/api/meta")
        assert broken.status_code == 500 and broken.json() == {"ok": False, "error": {
            "type": "internal_error", "message": "Internal server error"}}
        assert "must not leak" not in broken.text


# ---------- the Analyst ----------

def chat(client, question=QUESTION, headers=SESSION, **body):
    return client.post("/api/analyst/chat", json={"question": question, **body}, headers=headers)


@needs_langgraph
def test_chat_answers_stores_and_lists_conversations(rich_ds, fake_chat, answered_script):
    fake = fake_chat(answered_script() + [CLARIFY])
    with TestClient(build(rich_ds, fake)) as client:
        first = chat(client)
        assert first.status_code == 200, first.text
        data = first.json()["data"]
        cid, turn = data["conversation_id"], data["turn"]
        assert turn["status"] == "answered" and turn["answer"]["answer"]["observed"]
        assert turn["answer"]["citations"] and turn["answer"]["grounding"]["numbers"]
        follow = chat(client, "And how does that compare?", conversation_id=cid)
        assert follow.status_code == 200 and follow.json()["data"]["conversation_id"] == cid
        assert QUESTION in json.dumps(fake.requests[-1]["messages"])               # its own history
        listed = client.get("/api/analyst/conversations", headers=SESSION).json()["data"]
        assert [c["id"] for c in listed] == [cid] and listed[0]["title"] == QUESTION[:80]
        detail = client.get(f"/api/analyst/conversations/{cid}", headers=SESSION).json()["data"]
        assert [t["status"] for t in detail["turns"]] == ["answered", "clarification_needed"]


@needs_langgraph
def test_conversations_are_isolated_between_sessions(rich_ds, fake_chat, answered_script):
    with TestClient(build(rich_ds, fake_chat(answered_script()))) as client:
        cid = chat(client).json()["data"]["conversation_id"]
        assert client.get(f"/api/analyst/conversations/{cid}", headers=OTHER).status_code == 404
        assert client.get("/api/analyst/conversations", headers=OTHER).json()["data"] == []
        stolen = chat(client, "And in April?", headers=OTHER, conversation_id=cid)
        assert stolen.status_code == 404 and stolen.json()["error"]["type"] == "not_found"


@pytest.mark.parametrize("headers", [{}, {"X-Session-Id": "short"}, {"X-Session-Id": "bad id with spaces!!"}])
def test_a_valid_session_header_is_required(api, headers):
    for response in (api.post("/api/analyst/chat", json={"question": QUESTION}, headers=headers),
                     api.get("/api/analyst/conversations", headers=headers)):
        assert response.status_code == 400 and response.json()["error"]["type"] == "invalid_session"


@needs_langgraph
def test_chat_validation_and_unknown_conversations(api):
    empty = chat(api, "")
    assert empty.status_code == 422 and empty.json()["error"]["parameter"] == "question"
    blank = chat(api, "   ")
    assert blank.status_code == 422 and blank.json()["error"]["type"] == "invalid_parameter"
    too_long = chat(api, "x" * 2001)
    assert too_long.status_code == 422
    unknown = chat(api, conversation_id="00000000-0000-0000-0000-000000000000")
    assert unknown.status_code == 404


@needs_langgraph
def test_a_provider_failure_is_503_with_the_stored_turn(rich_ds, fake_chat):
    fake = fake_chat([LLMUnavailable("RateLimitError: tokens per minute (TPM) limit reached")])
    with TestClient(build(rich_ds, fake)) as client:
        response = chat(client)
        body = response.json()
        assert response.status_code == 503 and body["error"]["type"] == "analyst_unavailable"
        assert body["data"]["turn"]["status"] == "llm_unavailable" and "unavailable" in body["error"]["message"]
        cid = body["data"]["conversation_id"]
        assert client.get(f"/api/analyst/conversations/{cid}", headers=SESSION).json()["data"]["turns"]


@needs_langgraph
def test_an_internal_analyst_error_is_500_without_details(rich_ds, fake_chat):
    with TestClient(build(rich_ds, fake_chat([KeyError("a bug with internal detail")])),
                    raise_server_exceptions=False) as client:
        response = chat(client)
        assert response.status_code == 500 and response.json()["error"]["type"] == "analyst_error"
        assert "internal detail" not in response.json()["error"]["message"]


def test_an_unconfigured_analyst_is_503(rich_ds):
    def factory():
        raise LLMConfigError("GROQ_API_KEY is not set (add it to .env)")

    with TestClient(build(rich_ds, factory=factory)) as client:
        response = chat(client)
        assert response.status_code == 503 and response.json()["error"]["type"] == "analyst_not_configured"
        assert client.get("/api/health").json()["data"]["analyst"] == {"available": True, "configured": False}
        assert client.get("/api/analyst/conversations", headers=SESSION).json()["data"] == []


def test_a_database_error_during_a_request_is_503(rich_ds, fake_chat, monkeypatch):
    from backend.app.db.store import SqlConversationStore
    monkeypatch.setattr(SqlConversationStore, "list_conversations", lambda *a, **k: (_ for _ in ()).throw(
        OperationalError("select", None, Exception("server closed the connection"))))
    with TestClient(build(rich_ds, fake_chat([]))) as client:
        response = client.get("/api/analyst/conversations", headers=SESSION)
        assert response.status_code == 503 and response.json()["error"]["type"] == "database_unavailable"
        assert "server closed" not in response.text


def test_shutdown_closes_the_shared_chat_client(rich_ds, fake_chat):
    closed = []
    fake = fake_chat([])
    fake.close = lambda: closed.append(1)
    with TestClient(build(rich_ds, fake)) as client:
        assert client.get("/api/health").json()["data"]["analyst"]["configured"] is True
    assert closed == [1]
