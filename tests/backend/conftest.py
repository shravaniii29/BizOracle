"""Fixtures for the backend tests (S1). Everything is offline: every connection outside this machine's loopback
interface is blocked, the dataset is the small hand-made one used by the analytics and agent tests, the database
is SQLite in memory, and the Analyst talks to the scripted FakeChatClient. No live model call, no PostgreSQL
server needed (one opt-in integration test only)."""

import ipaddress
import json
import socket

import pytest

from analytics.data import load_dataset
from pipeline.quality import clean_log as L
from tests.agents.conftest import FakeChatClient
from tests.analytics.conftest import B, rich_tables, write_dataset

NRR = {"kpi_id": "net_realised_revenue", "start": "2026-03-01", "end": "2026-03-31"}
QUESTION = "What was net realised revenue in March 2026?"
INTAKE = json.dumps({"route": "answer", "assumptions": [], "plan": [{"step": "get it", "tool": "get_kpi"}]})
CLARIFY = json.dumps({"route": "clarify", "assumptions": [], "question": "Which period do you mean?"})
REFUSE = json.dumps({"route": "refuse", "assumptions": [], "reason": "out of scope"})


BLOCKED = "external network access is blocked in the backend tests"


def is_local(address) -> bool:
    """True for a loopback IP (127.0.0.0/8, ::1) or a local Unix socket path; False for anything else, including
    host names (a name is never resolved here, so it cannot reach the network)."""
    if isinstance(address, (str, bytes)):                  # AF_UNIX path
        return True
    if isinstance(address, tuple) and address:
        try:
            return ipaddress.ip_address(str(address[0]).split("%", 1)[0]).is_loopback
        except ValueError:
            return False
    return False


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Blocks every connection and datagram except to this machine's loopback interface (connect, connect_ex,
    create_connection, sendto and, where Python has it, sendmsg). Loopback must stay open: on Windows,
    asyncio's event loop (started by FastAPI's TestClient through AnyIO) creates its internal wake-up pipe with
    socket.socketpair(), which Windows emulates by connecting two TCP sockets over 127.0.0.1."""
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    real_create_connection = socket.create_connection

    def connect(self, address, *args, **kwargs):
        if not is_local(address):
            raise OSError(BLOCKED)
        return real_connect(self, address, *args, **kwargs)

    def connect_ex(self, address, *args, **kwargs):
        if not is_local(address):
            raise OSError(BLOCKED)
        return real_connect_ex(self, address, *args, **kwargs)

    def create_connection(address, *args, **kwargs):
        if not is_local(address):
            raise OSError(BLOCKED)
        return real_create_connection(address, *args, **kwargs)

    real_sendto = socket.socket.sendto

    def sendto(self, data, *args):
        # sendto(data, address) or sendto(data, flags, address): the address is the last argument (UDP needs no
        # connect, so this is the path a datagram to an external address would take)
        if not args or not is_local(args[-1]):
            raise OSError(BLOCKED)
        return real_sendto(self, data, *args)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "create_connection", create_connection)
    monkeypatch.setattr(socket.socket, "sendto", sendto)
    if hasattr(socket.socket, "sendmsg"):                    # not available on Windows
        real_sendmsg = socket.socket.sendmsg

        def sendmsg(self, buffers, *args):
            # sendmsg(buffers[, ancdata[, flags[, address]]]), positional only like the real method: without an
            # address the socket is already connected (through the guarded connect); with one, it must be local
            address = args[2] if len(args) > 2 else None
            if address is not None and not is_local(address):
                raise OSError(BLOCKED)
            return real_sendmsg(self, buffers, *args)

        monkeypatch.setattr(socket.socket, "sendmsg", sendmsg)


@pytest.fixture(scope="module")
def rich_ds(tmp_path_factory):
    data_dir = write_dataset(tmp_path_factory.mktemp("backend") / "data", rich_tables())
    return load_dataset(B, data_dir, L.PickleTableFormat())


@pytest.fixture(scope="module")
def answer_text(rich_ds):
    """A verifiable answer to QUESTION, built from the tool result (as the agent tests do)."""
    from agents.tools import execute
    from agents.verify import display
    kpi = execute(rich_ds, "get_kpi", NRR)
    return json.dumps({"observed": [{"text": f"Net realised revenue in 2026-03 was "
                                             f"{display(kpi['result']['value'], '₹')}.",
                                     "citations": [kpi["result_ids"][0]]}],
                       "hypotheses": [], "recommendations": [], "assumptions": []})


@pytest.fixture
def answered_script(answer_text):
    """The scripted model replies for one answered question (intake, one tool call, the answer)."""
    return lambda: [INTAKE, [("get_kpi", NRR)], answer_text]


@pytest.fixture
def fake_chat():
    return FakeChatClient
