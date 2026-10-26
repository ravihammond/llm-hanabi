"""Minimal blocking WebSocket client for the WillFlame adapter."""

from __future__ import annotations

import json
from typing import Any

from websockets.sync.client import ClientConnection, connect


class WillFlameAdapterError(RuntimeError):
    """An error response returned by the WillFlame adapter."""


class WillFlameClient:
    """Small request/response client for the local WillFlame adapter."""

    def __init__(self, url: str, *, timeout: float = 10.0) -> None:
        self.url = url
        self.timeout = timeout
        self._connection: ClientConnection | None = None

    def __enter__(self) -> "WillFlameClient":
        self.connect()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def connect(self) -> None:
        """Open the WebSocket connection."""

        if self._connection is not None:
            raise RuntimeError("WillFlameClient is already connected.")
        self._connection = connect(
            self.url,
            open_timeout=self.timeout,
            ping_interval=None,
        )

    def close(self) -> None:
        """Close the WebSocket connection if it is open."""

        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def start_game(
        self,
        *,
        deck: list[dict[str, int]],
        players: list[str],
        bot_seat: int,
        convention: str,
        level: int,
    ) -> dict[str, Any]:
        """Start a bot-seat game view in the adapter."""

        return self._request(
            {
                "type": "game-start",
                "deck": deck,
                "players": players,
                "botSeat": bot_seat,
                "convention": convention,
                "level": level,
            }
        )

    def request_action(self) -> dict[str, int]:
        """Ask the adapter for the bot's chosen perform action."""

        response = self._request({"type": "action-request"})
        if response.get("type") != "action":
            raise RuntimeError(f"Expected action response, got {response}.")
        return {
            "type": int(response["action"]["type"]),
            "target": int(response["action"]["target"]),
            "value": int(response["action"].get("value", 0)),
        }

    def notify_action(self, *, actor: int, action: dict[str, int]) -> dict[str, Any]:
        """Notify the adapter that either player applied ``action``."""

        return self._request(
            {
                "type": "action-notify",
                "actor": actor,
                "action": action,
            }
        )

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._connection is None:
            raise RuntimeError("Call connect() before sending requests.")
        self._connection.send(json.dumps(payload))
        raw = self._connection.recv(timeout=self.timeout)
        response = json.loads(raw)
        if response.get("type") == "error":
            raise WillFlameAdapterError(response.get("error", "WillFlame adapter error"))
        return response
