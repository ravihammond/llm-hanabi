import json

import pytest

from willflame_interface import client
from willflame_interface.client import WillFlameAdapterError, WillFlameClient


class _FakeConnection:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))

    def recv(self, timeout: float) -> str:
        request_type = self.sent[-1]["type"]
        if request_type == "game-start":
            return json.dumps({"type": "game-started"})
        if request_type == "action-request":
            return json.dumps({"type": "action", "action": {"type": 2, "target": 1, "value": 0}})
        if request_type == "action-notify":
            return json.dumps({"type": "action-applied"})
        raise AssertionError(f"Unexpected request type {request_type}")

    def close(self) -> None:
        pass


def test_client_uses_hyphenated_protocol_message_types(monkeypatch) -> None:
    fake_connection = _FakeConnection()
    monkeypatch.setattr(client, "connect", lambda *args, **kwargs: fake_connection)

    with WillFlameClient("ws://127.0.0.1:12345") as willflame_client:
        willflame_client.start_game(
            deck=[],
            players=["Alice", "Bob"],
            bot_seat=0,
            convention="HGroup",
            level=1,
        )
        willflame_client.request_action()
        willflame_client.notify_action(actor=0, action={"type": 2, "target": 1, "value": 0})

    assert [payload["type"] for payload in fake_connection.sent] == [
        "game-start",
        "action-request",
        "action-notify",
    ]


def test_client_raises_adapter_error_for_error_response(monkeypatch) -> None:
    class ErrorConnection(_FakeConnection):
        def recv(self, timeout: float) -> str:
            return json.dumps({"type": "error", "error": "bot engine crashed"})

    monkeypatch.setattr(client, "connect", lambda *args, **kwargs: ErrorConnection())

    with WillFlameClient("ws://127.0.0.1:12345") as willflame_client:
        with pytest.raises(WillFlameAdapterError, match="bot engine crashed"):
            willflame_client.request_action()
