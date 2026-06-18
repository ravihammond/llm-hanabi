from __future__ import annotations

import pytest

from hanabi_live import ngrok


def test_ngrok_reachability_verifies_http_and_websocket(monkeypatch) -> None:
    checked: list[str] = []

    def http_reachable(url: str) -> bool:
        checked.append(url)
        return True

    def websocket_reachable(url: str) -> bool:
        checked.append(url)
        return True

    monkeypatch.setattr(ngrok, "_http_reachable", http_reachable)
    monkeypatch.setattr(ngrok, "_websocket_reachable", websocket_reachable)

    ngrok.verify_ngrok_reachability("https://research.ngrok-free.app")

    assert checked == [
        "https://research.ngrok-free.app/health",
        "wss://research.ngrok-free.app/ws/health",
    ]


def test_ngrok_reachability_fails_on_websocket_failure(monkeypatch) -> None:
    monkeypatch.setattr(ngrok, "_http_reachable", lambda url: True)
    monkeypatch.setattr(ngrok, "_websocket_reachable", lambda url: False)

    with pytest.raises(ngrok.NgrokError, match="WebSocket reachability check failed"):
        ngrok.verify_ngrok_reachability("https://research.ngrok-free.app")
