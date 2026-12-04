"""S1: the conversation store on a real PostgreSQL server. Opt-in: runs only when TEST_DATABASE_URL is set (for
example postgresql://bizoracle:<password>@localhost:5432/bizoracle_test) and SQLAlchemy and psycopg are installed.
It creates the two application tables if needed and deletes only the conversation it created."""

import os
import uuid

import pytest

URL = os.environ.get("TEST_DATABASE_URL", "").strip()
pytestmark = pytest.mark.skipif(not URL, reason="set TEST_DATABASE_URL to run the PostgreSQL integration test")


def test_store_round_trip_on_postgresql():
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg")
    from backend.app.config import normalise_database_url
    from backend.app.db.models import Conversation
    from backend.app.db.session import Database
    from backend.app.db.store import SqlConversationStore
    database = Database(normalise_database_url(URL))
    database.create_tables()
    store = SqlConversationStore(database)
    session = f"test-{uuid.uuid4()}"
    cid = store.create_conversation(session, "integration")["id"]
    try:
        store.add_turn(cid, question="q", status="answered", markdown="m", answer={"value": "₹1.00"},
                       history_entry={"question": "q", "markdown": "m", "results": []})
        store.add_turn(cid, question="r", status="refused", markdown="n", answer={})
        got = store.get_conversation(session, cid)
        assert [t["question"] for t in got["turns"]] == ["q", "r"] and got["turns"][0]["answer"]["value"] == "₹1.00"
        assert [h["question"] for h in store.history(cid, 5)] == ["q"]
        assert store.get_conversation("someone-else", cid) is None and database.ping()
    finally:
        with database.sessions() as s, s.begin():
            conversation = s.get(Conversation, cid)
            if conversation is not None:
                s.delete(conversation)
        database.dispose()
