"""The conversation store used by AnalystService, over SQLAlchemy. Every method opens its own short session and
returns plain dicts (never ORM objects), so nothing is shared between requests."""

import uuid
from datetime import datetime, timezone

from sqlalchemy import select

from backend.app.db.models import Conversation, Turn


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value) -> str | None:
    return value.isoformat() if value is not None else None


def conversation_dict(c: Conversation) -> dict:
    return {"id": c.id, "title": c.title, "created_at": _iso(c.created_at), "updated_at": _iso(c.updated_at)}


def turn_dict(t: Turn) -> dict:
    return {"id": t.id, "question": t.question, "status": t.status, "markdown": t.markdown, "answer": t.answer,
            "seconds": t.seconds, "created_at": _iso(t.created_at)}


class SqlConversationStore:
    def __init__(self, database):
        self.db = database

    def create_conversation(self, session_id: str, title: str) -> dict:
        now = _now()
        conversation = Conversation(id=str(uuid.uuid4()), session_id=session_id, title=title or "Conversation",
                                    created_at=now, updated_at=now)
        with self.db.sessions() as session, session.begin():
            session.add(conversation)
        return conversation_dict(conversation)

    def get_conversation(self, session_id: str, conversation_id: str) -> dict | None:
        """The conversation with its turns, or None if it does not exist or belongs to another session."""
        with self.db.sessions() as session:
            conversation = session.get(Conversation, conversation_id)
            if conversation is None or conversation.session_id != session_id:
                return None
            turns = session.scalars(select(Turn).where(Turn.conversation_id == conversation_id)
                                    .order_by(Turn.id)).all()
            return {**conversation_dict(conversation), "turns": [turn_dict(t) for t in turns]}

    def list_conversations(self, session_id: str, limit: int = 50) -> list:
        with self.db.sessions() as session:
            rows = session.scalars(select(Conversation).where(Conversation.session_id == session_id)
                                   .order_by(Conversation.updated_at.desc()).limit(limit)).all()
            return [conversation_dict(c) for c in rows]

    def add_turn(self, conversation_id: str, *, question: str, status: str, markdown: str, answer: dict,
                 history_entry=None, seconds=None, tokens=None) -> dict:
        now = _now()
        with self.db.sessions() as session, session.begin():
            turn = Turn(conversation_id=conversation_id, question=question, status=status, markdown=markdown or "",
                        answer=answer, history_entry=history_entry, seconds=seconds, tokens=tokens or None,
                        created_at=now)
            session.add(turn)
            conversation = session.get(Conversation, conversation_id)
            if conversation is not None:
                conversation.updated_at = now
            session.flush()
            result = turn_dict(turn)
        return result

    def history(self, conversation_id: str, limit: int) -> list:
        """The Analyst history entries of the last `limit` answered turns, oldest first."""
        with self.db.sessions() as session:
            rows = session.scalars(select(Turn.history_entry)
                                   .where(Turn.conversation_id == conversation_id, Turn.history_entry.is_not(None))
                                   .order_by(Turn.id.desc()).limit(limit)).all()
            return [r for r in reversed(rows) if r is not None]
