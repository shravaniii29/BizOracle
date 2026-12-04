"""S1: the backend tests' network guard (tests/backend/conftest.py). External connections must stay blocked, while
the loopback connections that asyncio and FastAPI's TestClient need on Windows must work.

On Windows, socket.socketpair() is emulated by connecting two TCP sockets over 127.0.0.1, and asyncio's event loop
uses it for its internal wake-up pipe; a guard that refused every connect() made TestClient fail to start there.
The fallback emulation is called directly below where Python exposes it (3.12+), so the Windows path is exercised
on every platform there; on Python 3.11 the test uses socket.socketpair, which is the emulation on Windows. UDP needs
no connect, so sendto and sendmsg are guarded and tested as well (sendmsg does not exist on Windows)."""

import asyncio
import socket

import pytest

from tests.backend.conftest import BLOCKED, is_local


@pytest.mark.parametrize("address", [("93.184.216.34", 80), ("8.8.8.8", 53), ("2606:4700::1111", 443),
                                     ("example.com", 443), ("localhost", 80), ("10.0.0.1", 5432)])
def test_external_connections_are_blocked(address):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)      # refused before any real connect is tried
    try:
        for attempt in (lambda: sock.connect(address), lambda: sock.connect_ex(address),
                        lambda: socket.create_connection(address, timeout=1)):
            with pytest.raises(OSError, match=BLOCKED):
                attempt()
    finally:
        sock.close()
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)       # UDP needs no connect: sendto is guarded too
    try:
        for attempt in (lambda: udp.sendto(b"x", address), lambda: udp.sendto(b"x", 0, address)):
            with pytest.raises(OSError, match=BLOCKED):
                attempt()
    finally:
        udp.close()


needs_sendmsg = pytest.mark.skipif(not hasattr(socket.socket, "sendmsg"),
                                   reason="socket.sendmsg is not available on this platform (Windows)")


@needs_sendmsg
def test_sendmsg_to_external_addresses_is_blocked():
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for address in (("93.184.216.34", 80), ("8.8.8.8", 53), ("example.com", 53), ("10.0.0.1", 5432)):
            with pytest.raises(OSError, match=BLOCKED):
                udp.sendmsg([b"x"], [], 0, address)
    finally:
        udp.close()


def udp_pair():
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("127.0.0.1", 0))
    receiver.settimeout(5)
    return receiver, socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def test_udp_sendto_over_loopback_works():
    receiver, sender = udp_pair()
    try:
        sender.sendto(b"one", receiver.getsockname())
        sender.sendto(b"two", 0, receiver.getsockname())
        assert [receiver.recv(16), receiver.recv(16)] == [b"one", b"two"]
    finally:
        receiver.close()
        sender.close()


@needs_sendmsg
def test_udp_sendmsg_over_loopback_works():
    receiver, sender = udp_pair()
    try:
        sender.sendmsg([b"one"], [], 0, receiver.getsockname())
        sender.connect(receiver.getsockname())                     # connected: no address needed
        sender.sendmsg([b"two"])
        assert [receiver.recv(16) for _ in range(2)] == [b"one", b"two"]
    finally:
        receiver.close()
        sender.close()


def test_only_loopback_addresses_count_as_local():
    assert is_local(("127.0.0.1", 1)) and is_local(("127.5.6.7", 1)) and is_local(("::1", 1, 0, 0))
    assert is_local("/tmp/some.sock")                                              # AF_UNIX path
    assert not is_local(("192.168.1.10", 1)) and not is_local(("localhost", 1)) and not is_local(None)


def test_the_windows_socketpair_emulation_works_over_loopback():
    # Python 3.12+ exposes the emulation as socket._fallback_socketpair on every platform; on Python 3.11 for
    # Windows, socket.socketpair itself is the emulation (Windows has no native socketpair). Either way, on Windows
    # this exercises the loopback connect that the guard must allow.
    pair = getattr(socket, "_fallback_socketpair", None) or socket.socketpair
    a, b = pair()
    try:
        a.sendall(b"ping")
        assert b.recv(4) == b"ping"
    finally:
        a.close()
        b.close()


def test_a_loopback_server_can_be_reached():
    server = socket.create_server(("127.0.0.1", 0))
    try:
        client = socket.create_connection(server.getsockname(), timeout=5)
        conn, _ = server.accept()
        client.sendall(b"ok")
        assert conn.recv(2) == b"ok"
        client.close()
        conn.close()
    finally:
        server.close()


def test_an_asyncio_event_loop_starts_and_closes():
    async def answer():
        await asyncio.sleep(0)
        return 42
    assert asyncio.run(answer()) == 42


def test_fastapi_testclient_starts_with_the_guard_active():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    app = FastAPI(telemetry={"logs": False})        # as in backend/app/main.py (FastAPI 0.165.1 / OpenTelemetry 1.46)

    @app.get("/ping")
    def ping():
        return {"pong": True}

    with TestClient(app) as client:
        assert client.get("/ping").json() == {"pong": True}
