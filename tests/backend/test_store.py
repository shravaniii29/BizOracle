"""S1: the SQLAlchemy conversation store on SQLite in memory. REQUIRES SQLALCHEMY (project .venv); skipped where it
is missing."""

import pytest

pytest.importorskip("sqlalchemy")

from backend.app.db.session import Database  # noqa: E402
from backend.app.db.store import SqlConversationStore  # noqa: E402


@pytest.fixture
def store():
    database = Database("sqlite://")
    database.create_tables()
    yield SqlConversationStore(database)
    database.dispose()


def add(store, cid, question, status="answered", entry=None):
    return store.add_turn(cid, question=question, status=status, markdown=f"**{question}**",
                          answer={"status": status, "markdown": "₹1,234.50"}, history_entry=entry, seconds=1.5,
                          tokens={"input_tokens": 10})


def test_conversations_are_created_listed_and_scoped_to_their_session(store):
    a = store.create_conversation("session-a", "Revenue in March")
    b = store.create_conversation("session-a", "Orders")
    store.create_conversation("session-b", "Someone else")
    assert len(a["id"]) == 36 and a["title"] == "Revenue in March" and a["created_at"]
    add(store, a["id"], "q1")                                                      # a is now the newest
    assert [c["id"] for c in store.list_conversations("session-a")] == [a["id"], b["id"]]
    assert store.list_conversations("session-a", limit=1)[0]["id"] == a["id"]
    assert store.get_conversation("session-b", a["id"]) is None                    # another session
    assert store.get_conversation("session-a", "no-such-id") is None


def test_turns_round_trip_as_json(store):
    cid = store.create_conversation("session-a", "t")["id"]
    first = add(store, cid, "q1", entry={"question": "q1", "markdown": "m", "results": [{"result_ids": ["kpi:1"]}]})
    second = add(store, cid, "q2", status="clarification_needed")
    assert second["id"] > first["id"] and first["answer"] == {"status": "answered", "markdown": "₹1,234.50"}
    got = store.get_conversation("session-a", cid)
    assert [t["question"] for t in got["turns"]] == ["q1", "q2"]
    assert got["turns"][0]["seconds"] == 1.5 and got["turns"][1]["status"] == "clarification_needed"


def test_history_has_only_answered_turns_oldest_first_and_bounded(store):
    cid = store.create_conversation("session-a", "t")["id"]
    for i in range(7):
        add(store, cid, f"q{i}", entry={"question": f"q{i}", "markdown": "m", "results": []} if i != 3 else None)
    history = store.history(cid, 5)
    assert [h["question"] for h in history] == ["q1", "q2", "q4", "q5", "q6"]       # q3 had no entry
    other = store.create_conversation("session-a", "u")["id"]
    assert store.history(other, 5) == []


def test_ping_and_a_file_database_creates_its_folder(tmp_path):
    path = tmp_path / "nested" / "app.db"
    database = Database(f"sqlite:///{path.as_posix()}")
    database.create_tables()
    assert database.ping() and path.exists() and database.backend == "sqlite"
    database.dispose()
