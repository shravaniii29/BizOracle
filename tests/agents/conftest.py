"""Fixtures for the Analyst agent tests (CP 3.4). Everything is offline.

- Sockets are blocked for every agent test: no test can reach Groq or any other network service.
- rich_ds: the small hand-made dataset (tests.analytics.conftest.rich_tables) loaded through the verified
  analytics.data.load_dataset, once per module.
- FakeChatClient: a scripted stand-in for the chat model (same interface as agents.llm.GroqChatClient).
"""

import socket

import pytest

from agents.llm import ChatReply, LLMUnavailable, ToolCall
from analytics.data import load_dataset
from pipeline.quality import clean_log as L
from tests.analytics.conftest import B, rich_tables, write_dataset


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("network access is blocked in the agent tests")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(scope="module")
def rich_ds(tmp_path_factory):
    data_dir = write_dataset(tmp_path_factory.mktemp("agent") / "data", rich_tables())
    return load_dataset(B, data_dir, L.PickleTableFormat())


class FakeChatClient:
    """Returns scripted replies in order and records every request. A reply can be a ChatReply, a string (plain
    content), a list of (tool name, arguments) pairs (tool calls), or an exception instance to raise.

    Like the real client (P2-A), it accepts `time_left` and `ledger` and counts each call as one provider attempt in
    the ledger before answering (it never retries). P2-B: it accepts `purpose` (the node) and records it in
    `purposes`; it has no rate governor."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.purposes = []

    def chat(self, messages, tools=None, *, time_left=None, ledger=None, purpose=None):
        self.purposes.append(purpose)
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools, "time_left": time_left})
        if not self.replies:
            raise AssertionError("the fake model ran out of scripted replies")
        entry = ledger.begin(1) if ledger is not None else {}
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            entry.update(outcome="unavailable" if isinstance(reply, LLMUnavailable) else "unexpected",
                         error_type=type(reply).__name__)
            raise reply
        entry["outcome"] = "ok"
        if isinstance(reply, str):
            return ChatReply(content=reply)
        if isinstance(reply, list):
            return ChatReply(content="", tool_calls=tuple(ToolCall(id=f"call_{len(self.requests)}_{i}", name=n,
                                                                    args=a) for i, (n, a) in enumerate(reply)))
        return reply


@pytest.fixture
def fake_chat():
    return FakeChatClient
