from __future__ import annotations

import json
import random
import sys
from typing import Any


def main() -> None:
    """Run a random legal bot over the subprocess JSON protocol."""

    rng = random.Random()
    _write({"type": "ready"})
    for line in sys.stdin:
        message = json.loads(line)
        message_type = message.get("type")
        if message_type == "start_game":
            rng.seed(int(message["game_seed"]) + int(message["roster_index"]))
            _write({"type": "started"})
        elif message_type == "public_event":
            _write({"type": "event_received"})
        elif message_type == "action_request":
            legal_actions = message.get("legal_actions")
            if not isinstance(legal_actions, list) or not legal_actions:
                _write({"type": "error", "message": "legal_actions must be non-empty"})
                continue
            _write(
                {
                    "type": "action_response",
                    "request_id": message.get("request_id"),
                    "action": rng.choice(legal_actions),
                }
            )
        elif message_type == "end_game":
            _write({"type": "ended"})
        elif message_type == "shutdown":
            break
        else:
            _write(
                {"type": "error", "message": f"unknown message type {message_type}"}
            )


def _write(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message, sort_keys=True) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
