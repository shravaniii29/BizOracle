"""The CP 3.4 Analyst behind the API: one Analyst instance per conversation, scoped to the caller's session.

- Isolation: every conversation belongs to one session id (sent by the frontend as X-Session-Id); a conversation of
  another session is "not found". Each conversation has its own agents.analyst.Analyst instance (the Analyst keeps
  its history in the instance and must never be shared, see its docstring). Instances live in a bounded in-memory
  registry; an evicted or restarted conversation gets a new instance whose history is rebuilt from the stored turns
  (the last HISTORY_TURNS answered ones), so follow-ups keep working.
- One question at a time per conversation: a second concurrent question gets 409 (conversation_busy).
- The Analyst is used exactly as it is (grounding, verification, fallback, the 120 s budget, retries and the rate
  governor). One chat client is shared by all conversations of the process (it holds no conversation data); it is
  created lazily and closed on shutdown.
- Every turn is stored, including clarification, refusal and provider failures.

The store is any object with create_conversation, get_conversation, list_conversations, add_turn and history (the
SQLAlchemy store in backend.app.db.store; tests may use an in-memory one). No FastAPI or database import here.
"""

import json
import threading
import time
from collections import OrderedDict

from agents.analyst import ANSWERED, FALLBACK, HISTORY_TURNS, Analyst
from agents.llm import LLMConfigError
from backend.app.errors import ApiError

MAX_QUESTION_CHARS = 2000
TITLE_CHARS = 80
UNAVAILABLE_STATUSES = ("llm_unavailable",)
ERROR_STATUSES = ("error",)


def json_safe(value):
    """A JSON round trip (tuples become lists; anything unusual becomes a string), as the database stores it."""
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _tool_call(call) -> dict:
    if not isinstance(call, dict):
        return {}
    out = {k: call.get(k) for k in ("name", "args", "ok", "executed") if k in call}
    error = call.get("error")
    if error:
        out["error"] = (error.get("message") if isinstance(error, dict) else str(error))[:300]
    return out


def public_result(result: dict) -> dict:
    """What the API returns for one Analyst answer: the answer (observed facts with citations, hypotheses,
    recommendations), the rendered markdown, citations and data notes, grounding, verification and token usage. No
    trace, prompts or model internals."""
    status = result.get("status")
    out = {"status": status, "markdown": result.get("markdown", ""),
           "answer": result.get("answer") or {}, "citations": result.get("citations") or {},
           "data_notes": result.get("data_notes") or [], "assumptions": result.get("assumptions") or [],
           "grounding": result.get("grounding") or {}, "verification": result.get("verification") or {},
           "tool_calls": [_tool_call(c) for c in result.get("tool_calls") or []],
           "usage": result.get("usage") or {}, "provider_attempts": result.get("provider_attempts")}
    if status not in (ANSWERED, FALLBACK):
        out["notice"] = (result.get("markdown") or "").strip()
    return json_safe(out)


class AnalystService:
    def __init__(self, ds, store, client_factory, *, max_live: int = 200, clock=time.monotonic):
        self.ds, self.store, self._client_factory, self._clock = ds, store, client_factory, clock
        self._max_live = max_live
        self._lock = threading.Lock()
        self._client, self._live, self._busy = None, OrderedDict(), set()

    # ----- the shared chat client -----

    def _get_client(self):
        with self._lock:
            if self._client is not None:
                return self._client
        try:
            client = self._client_factory()
        except LLMConfigError as error:
            raise ApiError(503, "analyst_not_configured", f"The Analyst is not configured: {error}") from None
        with self._lock:
            if self._client is None:
                self._client = client
            elif client is not self._client and hasattr(client, "close"):
                client.close()
            return self._client

    def configured(self) -> bool:
        try:
            self._get_client()
            return True
        except ApiError:
            return False

    def close(self):
        with self._lock:
            client, self._client = self._client, None
            self._live.clear()
        if client is not None and hasattr(client, "close"):
            client.close()

    # ----- conversations -----

    def _analyst_for(self, conversation_id: str, client) -> Analyst:
        with self._lock:
            analyst = self._live.get(conversation_id)
            if analyst is not None:
                self._live.move_to_end(conversation_id)
                return analyst
        analyst = Analyst(self.ds, client)
        analyst.history = list(self.store.history(conversation_id, HISTORY_TURNS))[-HISTORY_TURNS:]
        with self._lock:
            self._live[conversation_id] = analyst
            while len(self._live) > self._max_live:
                self._live.popitem(last=False)
        return analyst

    def forget_live(self):
        """Drop every in-memory Analyst (they are rebuilt from the store when needed)."""
        with self._lock:
            self._live.clear()

    def ask(self, session_id: str, question: str, conversation_id=None) -> dict:
        """Ask in a new conversation (conversation_id None) or continue one. Returns {conversation_id, turn}."""
        question = (question or "").strip()
        if not question:
            raise ApiError(422, "invalid_parameter", "question must not be empty", "question")
        if len(question) > MAX_QUESTION_CHARS:
            raise ApiError(422, "invalid_parameter", f"question must be at most {MAX_QUESTION_CHARS} characters",
                           "question")
        client = self._get_client()
        if conversation_id:
            conversation = self.store.get_conversation(session_id, conversation_id)
            if conversation is None:
                raise ApiError(404, "not_found", "conversation not found", "conversation_id")
        else:
            conversation = self.store.create_conversation(session_id, question[:TITLE_CHARS])
        cid = conversation["id"]
        with self._lock:
            if cid in self._busy:
                raise ApiError(409, "conversation_busy", "this conversation is still answering a question")
            self._busy.add(cid)
        try:
            analyst = self._analyst_for(cid, client)
            started = self._clock()
            try:
                result = analyst.ask(question)
            except LLMConfigError as error:
                raise ApiError(503, "analyst_not_configured", f"The Analyst is not configured: {error}") from None
            seconds = round(self._clock() - started, 3)
            entry = analyst.history[-1] if result.get("status") in (ANSWERED, FALLBACK) and analyst.history else None
            public = public_result(result)
            turn = self.store.add_turn(cid, question=question, status=public["status"],
                                       markdown=public["markdown"], answer=public,
                                       history_entry=json_safe(entry) if entry is not None else None,
                                       seconds=seconds, tokens=public["usage"])
        finally:
            with self._lock:
                self._busy.discard(cid)
        return {"conversation_id": cid, "turn": turn}

    def conversations(self, session_id: str, limit: int = 50) -> list:
        return self.store.list_conversations(session_id, limit)

    def conversation(self, session_id: str, conversation_id: str) -> dict:
        conversation = self.store.get_conversation(session_id, conversation_id)
        if conversation is None:
            raise ApiError(404, "not_found", "conversation not found", "conversation_id")
        return conversation
