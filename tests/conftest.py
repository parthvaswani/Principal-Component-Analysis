"""Tests never touch the network. Any attempt to open an outbound connection fails loudly."""
import socket

import pytest


class NetworkBlocked(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def guard(self, address, *a, **k):
        host = address[0] if isinstance(address, tuple) else address
        if host in ("127.0.0.1", "::1", "localhost") or isinstance(address, str):  # local / unix sockets
            return _real_connect(self, address, *a, **k)
        raise NetworkBlocked(f"test tried to connect to {address}")
    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket, "create_connection",
                        lambda *a, **k: (_ for _ in ()).throw(NetworkBlocked(f"create_connection {a}")))


_real_connect = socket.socket.connect
