from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import sys
from typing import Any, Protocol, Sequence, TextIO

from hanabi_live.adapters.obl_model import load_model_adapter


class TrainedBotAdapter(Protocol):
    """Adapter API owned by the trained-model subprocess."""

    def start_game(self, payload: dict[str, Any]) -> None:
        """Reset model state for one Seed-Resolved Game."""

    def observe_public_event(self, event: dict[str, Any]) -> None:
        """Apply one Canonical Public Event."""

    def observe_policy_state(self, request: dict[str, Any]) -> None:
        """Advance recurrent policy state without returning an action."""

    def choose_action(self, request: dict[str, Any]) -> str:
        """Return one canonical action from a legal action request."""

    def end_game(self, payload: dict[str, Any]) -> None:
        """Flush terminal game metadata."""


def run_json_protocol(
    *,
    adapter: TrainedBotAdapter,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
) -> None:
    """Run the trained bot JSON-lines protocol."""

    _write(stdout, {"type": "ready"})
    for line in stdin:
        message = json.loads(line)
        message_type = message.get("type")
        if message_type == "start_game":
            adapter.start_game(_without_type(message))
            _write(stdout, {"type": "started"})
        elif message_type == "public_event":
            adapter.observe_public_event(message["event"])
            _write(stdout, {"type": "event_received"})
        elif message_type == "policy_observation":
            adapter.observe_policy_state(
                {
                    "observation": message.get("observation"),
                    "legal_action_mask": message.get("legal_action_mask"),
                }
            )
            _write(stdout, {"type": "policy_observed"})
        elif message_type == "action_request":
            request = {
                "request_id": message.get("request_id"),
                "timeout": message.get("timeout"),
                "legal_actions": message.get("legal_actions"),
            }
            for key in ("observation", "legal_action_mask"):
                if key in message:
                    request[key] = message[key]
            action = adapter.choose_action(request)
            _write(
                stdout,
                {
                    "type": "action_response",
                    "request_id": request["request_id"],
                    "action": action,
                },
            )
        elif message_type == "end_game":
            adapter.end_game(_without_type(message))
            _write(stdout, {"type": "ended"})
        elif message_type == "shutdown":
            break
        else:
            _write(
                stdout,
                {"type": "error", "message": f"unknown message type {message_type}"},
            )


def main(argv: Sequence[str] | None = None) -> int:
    """Run a trained model over the subprocess JSON protocol."""

    parser = argparse.ArgumentParser(prog="python -m hanabi_live.trained_bot")
    parser.add_argument("--model-path", required=True)
    args = parser.parse_args(argv)
    try:
        with redirect_stdout(sys.stderr):
            adapter = load_model_adapter(args.model_path)
        run_json_protocol(adapter=adapter, stdin=sys.stdin, stdout=sys.stdout)
    except Exception as exc:
        print(f"trained bot failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _without_type(message: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in message.items() if key != "type"}


def _write(stdout: TextIO, message: dict[str, Any]) -> None:
    stdout.write(json.dumps(message, sort_keys=True) + "\n")
    stdout.flush()


if __name__ == "__main__":
    raise SystemExit(main())
