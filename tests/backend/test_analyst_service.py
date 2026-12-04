"""S1: the Analyst service (conversation registry) with the scripted fake model and an in-memory store implementing
the same interface as the SQLAlchemy store. The Analyst workflow itself is unchanged and runs for real, so these
tests REQUIRE LANGGRAPH (project .venv); they are skipped where it is missing."""

import importlib.util
import itertools
import json
import threading

import pytest

from agents.llm import LLMConfigError, LLMUnavailable
from backend.app.errors import ApiError
from tests.backend.conftest import CLARIFY, QUESTION, REFUSE

needs_langgraph = pytest.mark.skipif(importlib.util.find_spec("langgraph") is None,
                                     reason="requires the real LangGraph (project .venv)")
pytestmark = needs_langgraph
JOIN = 10.0


class MemoryStore:
    """The store interface of backend.app.db.store.SqlConversationStore, in memory, with JSON round trips."""

    def __init__(self):
        self.conversations, self.turns, self._ids = {}, [], itertools.count(1)

    def create_conversation(self, session_id, title):
        cid = f"c{next(self._ids)}"
        self.conversations[cid] = {"id": cid, "session_id": session_id, "title": title}
        return {"id": cid, "title": title}

    def get_conversation(self, session_id, conversation_id):
        c = self.conversations.get(conversation_id)
        if c is None or c["session_id"] != session_id:
            return None
        return {"id": c["id"], "title": c["title"],
                "turns": [t["public"] for t in self.turns if t["cid"] == conversation_id]}

    def list_conversations(self, session_id, limit=50):
        return [{"id": c["id"], "title": c["title"]} for c in self.conversations.values()
                if c["session_id"] == session_id][:limit]

    def add_turn(self, conversation_id, *, question, status, markdown, answer, history_entry=None, seconds=None,
                 tokens=None):
        public = {"id": len(self.turns) + 1, "question": question, "status": status, "markdown": markdown,
                  "answer": json.loads(json.dumps(answer))}
        self.turns.append({"cid": conversation_id, "public": public,
                           "history": json.loads(json.dumps(history_entry)) if history_entry is not None else None})
        return public

    def history(self, conversation_id, limit):
        return [t["history"] for t in self.turns if t["cid"] == conversation_id and t["history"]][-limit:]


def service(rich_ds, client, store=None, **kwargs):
    from backend.app.services.analyst import AnalystService
    return AnalystService(rich_ds, store or MemoryStore(), lambda: client, **kwargs)


def test_an_answered_question_is_returned_and_stored(rich_ds, fake_chat, answered_script):
    client = fake_chat(answered_script())
    svc = service(rich_ds, client)
    out = svc.ask("session-aaaa", QUESTION)
    turn = out["turn"]
    assert turn["status"] == "answered" and turn["question"] == QUESTION
    answer = turn["answer"]
    assert answer["answer"]["observed"][0]["citations"] and answer["citations"]
    assert answer["grounding"]["numbers"] and answer["verification"]["passed"] is True
    assert answer["tool_calls"][0]["name"] == "get_kpi" and "notice" not in answer
    assert "trace" not in answer and "model_calls" not in answer                    # no internals
    assert svc.store.history(out["conversation_id"], 5)[0]["question"] == QUESTION
    assert client.purposes == ["intake", "act", "compose"]


@pytest.mark.parametrize("reply, status", [(CLARIFY, "clarification_needed"), (REFUSE, "refused")])
def test_clarification_and_refusal_are_stored_with_a_notice(rich_ds, fake_chat, reply, status):
    svc = service(rich_ds, fake_chat([reply]))
    out = svc.ask("session-aaaa", "How are we doing?")
    assert out["turn"]["status"] == status and out["turn"]["answer"]["notice"]
    assert svc.store.history(out["conversation_id"], 5) == []                      # not cited by follow-ups


def test_provider_failures_are_returned_as_llm_unavailable(rich_ds, fake_chat):
    svc = service(rich_ds, fake_chat([LLMUnavailable("RateLimitError: tokens per minute (TPM) limit reached")]))
    out = svc.ask("session-aaaa", QUESTION)
    assert out["turn"]["status"] == "llm_unavailable" and "unavailable" in out["turn"]["answer"]["notice"]


def test_conversations_are_isolated_between_sessions(rich_ds, fake_chat, answered_script):
    svc = service(rich_ds, fake_chat(answered_script() + answered_script()))
    mine = svc.ask("session-aaaa", QUESTION)["conversation_id"]
    for call in (lambda: svc.ask("session-bbbb", "And in April?", conversation_id=mine),
                 lambda: svc.conversation("session-bbbb", mine)):
        with pytest.raises(ApiError) as caught:
            call()
        assert caught.value.status == 404 and caught.value.type == "not_found"
    assert svc.conversations("session-bbbb") == [] and len(svc.conversations("session-aaaa")) == 1
    assert len(svc.conversation("session-aaaa", mine)["turns"]) == 1


def test_each_conversation_has_its_own_analyst_and_history(rich_ds, fake_chat, answered_script):
    client = fake_chat(answered_script() + answered_script() + [CLARIFY])
    svc = service(rich_ds, client)
    first = svc.ask("session-aaaa", QUESTION)["conversation_id"]
    second = svc.ask("session-aaaa", QUESTION)["conversation_id"]
    assert first != second and svc._live[first] is not svc._live[second]
    svc.ask("session-aaaa", "And then?", conversation_id=first)
    third_request = client.requests[-1]["messages"]
    text = json.dumps(third_request)
    assert QUESTION in text                                                        # its own earlier turn
    assert len(svc._live[first].history) == 1 and len(svc._live[second].history) == 1


def test_history_is_rebuilt_from_the_store_after_eviction_or_restart(rich_ds, fake_chat, answered_script):
    store = MemoryStore()
    svc = service(rich_ds, fake_chat(answered_script()), store)
    cid = svc.ask("session-aaaa", QUESTION)["conversation_id"]
    restarted = service(rich_ds, fake_chat([CLARIFY]), store)                     # a new process, same database
    restarted.ask("session-aaaa", "And in April?", conversation_id=cid)
    analyst = restarted._live[cid]
    assert [h["question"] for h in analyst.history] == [QUESTION]
    assert analyst.history[0]["results"]                                           # results a follow-up can cite


def test_the_registry_is_bounded(rich_ds, fake_chat):
    svc = service(rich_ds, fake_chat([CLARIFY] * 3), max_live=2)
    for _ in range(3):
        svc.ask("session-aaaa", "How are we doing?")
    assert len(svc._live) == 2


def test_a_second_question_in_the_same_conversation_is_refused_while_busy(rich_ds, fake_chat):
    entered, release = threading.Event(), threading.Event()

    class Slow:
        def __init__(self):
            self.replies = [CLARIFY, CLARIFY]

        def chat(self, messages, tools=None, *, time_left=None, ledger=None, purpose=None):
            from agents.llm import ChatReply
            if ledger is not None:
                ledger.begin(1)["outcome"] = "ok"
            entered.set()
            assert release.wait(JOIN)
            return ChatReply(content=self.replies.pop(0))

    svc = service(rich_ds, Slow())
    store = svc.store
    cid = store.create_conversation("session-aaaa", "t")["id"]
    results = {}
    worker = threading.Thread(target=lambda: results.update(first=svc.ask("session-aaaa", "Q1?",
                                                                           conversation_id=cid)))
    worker.start()
    assert entered.wait(JOIN)
    with pytest.raises(ApiError) as caught:
        svc.ask("session-aaaa", "Q2?", conversation_id=cid)
    assert caught.value.status == 409 and caught.value.type == "conversation_busy"
    release.set()
    worker.join(JOIN)
    assert results["first"]["turn"]["status"] == "clarification_needed"
    assert svc.ask("session-aaaa", "Q3?", conversation_id=cid)["turn"]["status"] == "clarification_needed"


def test_a_missing_configuration_is_503_and_creates_no_conversation(rich_ds):
    from backend.app.services.analyst import AnalystService

    def factory():
        raise LLMConfigError("GROQ_API_KEY is not set (add it to .env)")

    svc = AnalystService(rich_ds, MemoryStore(), factory)
    with pytest.raises(ApiError) as caught:
        svc.ask("session-aaaa", QUESTION)
    assert caught.value.status == 503 and caught.value.type == "analyst_not_configured"
    assert svc.store.conversations == {} and svc.configured() is False


@pytest.mark.parametrize("question", ["", "   ", "x" * 2001])
def test_invalid_questions_are_422(rich_ds, fake_chat, question):
    svc = service(rich_ds, fake_chat([]))
    with pytest.raises(ApiError) as caught:
        svc.ask("session-aaaa", question)
    assert caught.value.status == 422 and caught.value.parameter == "question"


def test_close_closes_the_shared_client_once(rich_ds, fake_chat):
    closed = []
    client = fake_chat([CLARIFY])
    client.close = lambda: closed.append(1)
    svc = service(rich_ds, client)
    svc.ask("session-aaaa", "How are we doing?")
    svc.close()
    svc.close()
    assert closed == [1] and svc._live == {}
