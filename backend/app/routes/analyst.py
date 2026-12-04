"""Analyst endpoints. Every request carries X-Session-Id (a random id the frontend keeps); conversations belong to
that session only. Analyst outcomes that are valid answers (answered, fallback, clarification, refusal, step limit)
are 200 with their status; a model that cannot be reached is 503 and an internal Analyst error 500, both with the
stored turn in `data`."""

import re
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Query
from fastapi.responses import JSONResponse

from backend.app.errors import ApiError, ok
from backend.app.routes import analyst_service
from backend.app.schemas.analyst import ChatRequest
from backend.app.schemas.common import ERROR_RESPONSES, OkResponse
from backend.app.services.analyst import ERROR_STATUSES, UNAVAILABLE_STATUSES, AnalystService

router = APIRouter(prefix="/analyst", tags=["analyst"], responses=ERROR_RESPONSES)
_SESSION = re.compile(r"^[A-Za-z0-9-]{8,64}$")


def session_id(x_session_id: Annotated[str | None, Header(description="the caller's session id (8-64 letters, "
                                                                        "digits or hyphens)")] = None) -> str:
    if not x_session_id or not _SESSION.match(x_session_id):
        raise ApiError(400, "invalid_session", "the X-Session-Id header must be 8-64 letters, digits or hyphens",
                       "X-Session-Id")
    return x_session_id


Service = Annotated[AnalystService, Depends(analyst_service)]
Session = Annotated[str, Depends(session_id)]


@router.post("/chat", response_model=OkResponse, summary="Ask the Analyst (new or existing conversation)")
def chat(body: ChatRequest, service: Service, session: Session):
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
