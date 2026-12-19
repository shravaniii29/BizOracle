"""Analyst endpoints. Every request carries X-Session-Id (a random id the frontend keeps); conversations belong to
that session only. Analyst outcomes that are valid answers (answered, fallback, clarification, refusal, step limit)
are 200 with their status; a model that cannot be reached is 503 and an internal Analyst error 500, both with the
stored turn in `data`. Questions are subject to the public-demo usage limits (429 rate_limited), counted per client
address and for the whole site (backend.app.services.analyst.UsageLimiter)."""

import re
import threading
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import JSONResponse

from backend.app.errors import ApiError, ok
from backend.app.routes import analyst_service
from backend.app.schemas.analyst import ChatRequest
from backend.app.schemas.common import ERROR_RESPONSES, OkResponse
from backend.app.services.analyst import (
    ERROR_STATUSES,
    UNAVAILABLE_STATUSES,
    AnalystService,
    UsageLimiter,
    client_address,
)

router = APIRouter(prefix="/analyst", tags=["analyst"], responses=ERROR_RESPONSES)
_SESSION = re.compile(r"^[A-Za-z0-9-]{8,64}$")
_LIMITER_LOCK = threading.Lock()


def session_id(x_session_id: Annotated[str | None, Header(description="the caller's session id (8-64 letters, "
                                                                        "digits or hyphens)")] = None) -> str:
    if not x_session_id or not _SESSION.match(x_session_id):
        raise ApiError(400, "invalid_session", "the X-Session-Id header must be 8-64 letters, digits or hyphens",
                       "X-Session-Id")
    return x_session_id


Service = Annotated[AnalystService, Depends(analyst_service)]
Session = Annotated[str, Depends(session_id)]


def _limiter(request: Request) -> UsageLimiter:
    """One limiter per app, created on first use from the app's settings."""
    with _LIMITER_LOCK:
        limiter = getattr(request.app.state, "analyst_limiter", None)
        if limiter is None:
            settings = request.app.state.bizoracle.settings
            limiter = UsageLimiter(settings.analyst_hourly_limit_per_client, settings.analyst_daily_limit)
            request.app.state.analyst_limiter = limiter
        return limiter


def _client(request: Request) -> str:
    settings = request.app.state.bizoracle.settings
    direct = request.client.host if request.client else None
    return client_address(direct, request.headers.get("x-forwarded-for"), settings.trusted_proxy_hops)


@router.post("/chat", response_model=OkResponse, summary="Ask the Analyst (new or existing conversation)")
def chat(body: ChatRequest, service: Service, session: Session, request: Request):
    _limiter(request).acquire(_client(request))
    out = service.ask(session, body.question, body.conversation_id)
    status = out["turn"]["status"]
    if status in UNAVAILABLE_STATUSES:
        notice = (out["turn"].get("answer") or {}).get("notice") or "The language model is unavailable."
        error = ApiError(503, "analyst_unavailable", notice, data=out)
        return JSONResponse(status_code=503, content=error.envelope())
    if status in ERROR_STATUSES:
        error = ApiError(500, "analyst_error", "The Analyst stopped with an internal error. No answer was produced.",
                         data=out)
        return JSONResponse(status_code=500, content=error.envelope())
    return ok(out)


@router.get("/conversations", response_model=OkResponse, summary="The caller's conversations, newest first")
def conversations(service: Service, session: Session,
                  limit: Annotated[int, Query(ge=1, le=200)] = 50):
    return ok(service.conversations(session, limit))


@router.get("/conversations/{conversation_id}", response_model=OkResponse, summary="One conversation and its turns")
def conversation(conversation_id: str, service: Service, session: Session):
    return ok(service.conversation(session, conversation_id))
