"""Test-wide guards: no test may reach the network or the developer's page cache."""
import socket

import pytest


@pytest.fixture(autouse=True)
def _no_network(monkeypatch, tmp_path):
    def refuse(self, address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) else address
        if host in ("127.0.0.1", "::1", "localhost"):
            return real_connect(self, address, *args, **kwargs)
        raise AssertionError(f"test tried to open a network connection to {address!r}")

    real_connect = socket.socket.connect
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setenv("EVIDENCE_CACHE_PATH", str(tmp_path / "evidence-cache.sqlite"))
    monkeypatch.setattr("app.evidence.fetch._default", None)
