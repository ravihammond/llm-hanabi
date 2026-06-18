from __future__ import annotations

import json
import select
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, TextIO


class BotProtocolError(RuntimeError):
    """Raised when a subprocess bot violates the JSON protocol."""


@dataclass
class SubprocessBotBridge:
    """JSON-lines subprocess bridge for one bot Roster Player."""

    roster_player_id: str
    process: subprocess.Popen[str]
    timeout_seconds: float = 5.0

    @classmethod
    def from_model_path(
        cls, *, roster_player_id: str, model_path: str
    ) -> "SubprocessBotBridge":
        """Start a bot subprocess for a configured Bot Model Path."""

        if model_path != "builtin://random":
            raise BotProtocolError(
                "Only builtin://random Bot Model Path is supported in this slice."
            )
        process = subprocess.Popen(
            [sys.executable, "-m", "hanabi_live.random_bot"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        bridge = cls(roster_player_id=roster_player_id, process=process)
        ready = bridge._read_message()
        if ready.get("type") != "ready":
            raise BotProtocolError(f"Bot {roster_player_id} did not become ready.")
        return bridge

    def start_game(self, payload: dict[str, Any]) -> None:
        """Send the explicit game-start boundary to the bot."""

        self._write_message({"type": "start_game", **payload})
        response = self._read_message()
        if response.get("type") != "started":
            raise BotProtocolError(f"Bot {self.roster_player_id} rejected start_game.")

    def send_public_event(self, event: dict[str, Any]) -> None:
        """Send one Canonical Public Event to the bot."""

        self._write_message({"type": "public_event", "event": event})
        response = self._read_message()
        if response.get("type") != "event_received":
            raise BotProtocolError(
                f"Bot {self.roster_player_id} rejected Canonical Public Event."
            )

    def request_action(self, legal_actions: list[str]) -> str:
        """Ask the bot to select one legal action."""

        self._write_message(
            {
                "type": "action_request",
                "legal_actions": legal_actions,
            }
        )
        response = self._read_message()
        if response.get("type") != "action_response":
            raise BotProtocolError(f"Bot {self.roster_player_id} did not return action.")
        action = response.get("action")
        if action not in legal_actions:
            raise BotProtocolError(
                f"Bot {self.roster_player_id} selected illegal action {action!r}."
            )
        return str(action)

    def end_game(self, payload: dict[str, Any]) -> None:
        """Send the explicit game-end boundary to the bot."""

        self._write_message({"type": "end_game", **payload})
        response = self._read_message()
        if response.get("type") != "ended":
            raise BotProtocolError(f"Bot {self.roster_player_id} rejected end_game.")

    def shutdown(self) -> None:
        """Terminate the bot subprocess after the game boundary is closed."""

        if self.process.poll() is not None:
            return
        try:
            self._write_message({"type": "shutdown"})
            self.process.wait(timeout=self.timeout_seconds)
        except (BotProtocolError, subprocess.TimeoutExpired, BrokenPipeError):
            self.process.terminate()
            try:
                self.process.wait(timeout=self.timeout_seconds)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=self.timeout_seconds)

    def _write_message(self, message: dict[str, Any]) -> None:
        stdin = self.process.stdin
        if stdin is None:
            raise BotProtocolError(f"Bot {self.roster_player_id} stdin is closed.")
        stdin.write(json.dumps(message, sort_keys=True) + "\n")
        stdin.flush()

    def _read_message(self) -> dict[str, Any]:
        stdout = self.process.stdout
        if stdout is None:
            raise BotProtocolError(f"Bot {self.roster_player_id} stdout is closed.")
        line = _readline_with_timeout(stdout, self.timeout_seconds)
        if not line:
            stderr = self.process.stderr.read() if self.process.stderr else ""
            raise BotProtocolError(
                f"Bot {self.roster_player_id} closed stdout. stderr: {stderr}"
            )
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            raise BotProtocolError(
                f"Bot {self.roster_player_id} returned invalid JSON: {line!r}"
            ) from exc
        if not isinstance(message, dict):
            raise BotProtocolError(f"Bot {self.roster_player_id} returned non-object.")
        return message


def _readline_with_timeout(stream: TextIO, timeout_seconds: float) -> str:
    ready, _, _ = select.select([stream], [], [], timeout_seconds)
    if not ready:
        raise BotProtocolError("Timed out waiting for bot response.")
    return stream.readline()
