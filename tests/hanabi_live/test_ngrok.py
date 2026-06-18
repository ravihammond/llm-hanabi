from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from hanabi_live import ngrok


def test_public_join_proxy_exposes_join_routes_without_research_api() -> None:
    forwarded: list[tuple[str, str, bytes]] = []

    def forward(method: str, path: str, body: bytes = b"") -> tuple[int, bytes, str]:
        forwarded.append((method, path, body))
        return 200, b'{"view":"game"}', "application/json"

    client = TestClient(ngrok.create_public_join_proxy_app(forward_request=forward))

    health_response = client.get("/health")
    join_response = client.get("/join/player-token")
    action_response = client.post("/join/player-token/actions", json={"action": "play"})
    research_response = client.post("/research/single-game", json={})

    assert health_response.json() == {"status": "ok"}
    assert join_response.json() == {"view": "game"}
    assert action_response.json() == {"view": "game"}
    assert research_response.status_code == 404
    assert forwarded == [
        ("GET", "/join/player-token", b""),
        ("POST", "/join/player-token/actions", b'{"action":"play"}'),
    ]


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
