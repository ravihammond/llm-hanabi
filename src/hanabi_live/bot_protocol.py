from __future__ import annotations

import json
from pathlib import Path
import select
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, TextIO

from hanabi_live import timing

DEFAULT_ACTION_TIMEOUT_SECONDS = 5.0
DEFAULT_STARTUP_TIMEOUT_SECONDS = 60.0


class BotProtocolError(RuntimeError):
    """Raised when a subprocess bot violates the JSON protocol."""

    def __init__(self, message: str, *, stderr_excerpt: str | None = None) -> None:
        super().__init__(message)
        self.stderr_excerpt = stderr_excerpt


class BotFailureError(RuntimeError):
    """Raised when a bot failure must stop the current game."""

    def __init__(self, message: str, *, report: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.report = report or {"failure_type": "bot_failure", "message": message}


@dataclass
class SubprocessBotBridge:
    """JSON-lines subprocess bridge for one bot Roster Player."""

    roster_player_id: str
    process: subprocess.Popen[str]
    timeout_seconds: float = DEFAULT_ACTION_TIMEOUT_SECONDS
    _action_request_count: int = field(default=0, init=False)

    @classmethod
    def from_model_path(
        cls,
        *,
        roster_player_id: str,
        model_path: str,
        startup_timeout_seconds: float = DEFAULT_STARTUP_TIMEOUT_SECONDS,
    ) -> "SubprocessBotBridge":
        """Start a bot subprocess for a configured Bot Model Path."""

        command = _command_for_model_path(model_path)
        cwd = Path.cwd()
        with timing.span(f"bot.{roster_player_id}.start_process"):
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        bridge = cls(roster_player_id=roster_player_id, process=process)
        try:
            with timing.span(f"bot.{roster_player_id}.wait_ready"):
                try:
                    ready = bridge._read_message(
                        timeout_seconds=startup_timeout_seconds
                    )
                except BotProtocolError as exc:
                    failure_type = (
                        "readiness_timeout"
                        if "Timed out waiting for bot response" in str(exc)
                        else "startup_failure"
                    )
                    raise BotFailureError(
                        f"Bot {roster_player_id} startup failed: {exc}",
                        report=_startup_failure_report(
                            failure_type=failure_type,
                            roster_player_id=roster_player_id,
                            command=command,
                            cwd=cwd,
                            process=process,
                            message=str(exc),
                            stderr_excerpt=exc.stderr_excerpt,
                        ),
                    ) from exc
                if ready.get("type") != "ready":
                    raise BotFailureError(
                        f"Bot {roster_player_id} startup failed: did not become ready.",
                        report=_startup_failure_report(
                            failure_type="startup_failure",
                            roster_player_id=roster_player_id,
                            command=command,
                            cwd=cwd,
                            process=process,
                            message="did not become ready",
                            response=ready,
                        ),
                    )
        except BotFailureError:
            _terminate_process(process, timeout_seconds=bridge.timeout_seconds)
            raise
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

    def send_policy_observation(
        self,
        *,
        observation: Any,
        legal_action_mask: Any,
    ) -> None:
        """Advance a trained bot's policy state without requesting an action."""

        self._write_message(
            {
                "type": "policy_observation",
                "observation": observation,
                "legal_action_mask": legal_action_mask,
            }
        )
        response = self._read_message()
        if response.get("type") != "policy_observed":
            raise BotProtocolError(
                f"Bot {self.roster_player_id} rejected policy_observation."
            )

    def request_action(
        self,
        legal_actions: list[str],
        *,
        observation: Any | None = None,
        legal_action_mask: Any | None = None,
    ) -> str:
        """Ask the bot to select one legal action."""

        self._action_request_count += 1
        request = {
            "type": "action_request",
            "request_id": (
                f"{self.roster_player_id}-action-{self._action_request_count}"
            ),
            "timeout": {"seconds": self.timeout_seconds},
            "legal_actions": legal_actions,
        }
        if observation is not None:
            request["observation"] = observation
        if legal_action_mask is not None:
            request["legal_action_mask"] = legal_action_mask
        self._write_message(request)
        try:
            response = self._read_message()
        except BotProtocolError as exc:
            failure_type = (
                "action_timeout"
                if "Timed out waiting for bot response" in str(exc)
                else "invalid_action"
            )
            report = {
                "failure_type": failure_type,
                "roster_player_id": self.roster_player_id,
                "action_request": request,
                "action_response": None,
                "message": str(exc),
            }
            if exc.stderr_excerpt is not None:
                report["stderr_excerpt"] = exc.stderr_excerpt
            raise BotFailureError(
                f"Bot {self.roster_player_id} action request failed: {exc}",
                report=report,
            ) from exc
        if response.get("type") != "action_response":
            raise BotFailureError(
                f"Bot {self.roster_player_id} did not return action.",
                report={
                    "failure_type": "invalid_action",
                    "roster_player_id": self.roster_player_id,
                    "action_request": request,
                    "action_response": response,
                },
            )
        if response.get("request_id") != request["request_id"]:
            raise BotFailureError(
                f"Bot {self.roster_player_id} returned mismatched action request ID.",
                report={
                    "failure_type": "invalid_action",
                    "roster_player_id": self.roster_player_id,
                    "action_request": request,
                    "action_response": response,
                },
            )
        action = response.get("action")
        if action not in legal_actions:
            raise BotFailureError(
                f"Bot {self.roster_player_id} selected illegal action {action!r}.",
                report={
                    "failure_type": "invalid_action",
                    "roster_player_id": self.roster_player_id,
                    "action_request": request,
                    "action_response": response,
                },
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

    def _read_message(self, *, timeout_seconds: float | None = None) -> dict[str, Any]:
        stdout = self.process.stdout
        if stdout is None:
            raise BotProtocolError(f"Bot {self.roster_player_id} stdout is closed.")
        line = _readline_with_timeout(
            stdout,
            self.timeout_seconds if timeout_seconds is None else timeout_seconds,
        )
        if not line:
            stderr = self.process.stderr.read() if self.process.stderr else ""
            raise BotProtocolError(
                f"Bot {self.roster_player_id} closed stdout. stderr: {stderr}",
                stderr_excerpt=stderr,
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


def _command_for_model_path(model_path: str) -> list[str]:
    if model_path == "builtin://random":
        return [sys.executable, "-m", "hanabi_live.random_bot"]
    return [
        sys.executable,
        "-m",
        "hanabi_live.trained_bot",
        "--model-path",
        model_path,
    ]


def _terminate_process(
    process: subprocess.Popen[str], *, timeout_seconds: float
) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=timeout_seconds)


def _startup_failure_report(
    *,
    failure_type: str,
    roster_player_id: str,
    command: list[str],
    cwd: Path,
    process: subprocess.Popen[str],
    message: str,
    response: dict[str, Any] | None = None,
    stderr_excerpt: str | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "failure_type": failure_type,
        "roster_player_id": roster_player_id,
        "command": command,
        "cwd": str(cwd),
        "exit_code": process.poll(),
        "stderr_excerpt": (
            stderr_excerpt[:4000]
            if stderr_excerpt is not None
            else _stderr_excerpt(process)
        ),
        "message": message,
    }
    if response is not None:
        report["response"] = response
    return report


def _stderr_excerpt(process: subprocess.Popen[str], *, limit: int = 4000) -> str:
    if process.poll() is None or process.stderr is None:
        return ""
    return process.stderr.read()[:limit]
