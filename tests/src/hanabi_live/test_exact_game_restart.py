"""Exercise exact-game imports through the persistent session control boundary."""

import copy
import json
from pathlib import Path

import pytest

from hanabi_live.config import attach_layout
from hanabi_live.control_api import CreatedSingleGame
from hanabi_live.layout import SeededInitialLayout
from hanabi_live.single_game import run_persistent_single_game


class SessionControl:
    """Supply authority responses and record accepted replacement requests."""

    def __init__(self, statuses: list[dict]) -> None:
        """Keep the scripted remote responses separate from outgoing requests.

        Args:
            statuses: Authority responses in polling order.
        """
        # The session consumes each remote event once before being interrupted.
        self.statuses = iter(statuses)
        self.restarts: list[tuple[str, dict]] = []

    def get_session_status(self, game_id: str) -> dict:
        """Return the next authority response or end this finite session.

        Args:
            game_id: Persistent session being polled.

        Returns:
            The next scripted authority response.
        """
        # Every replacement must continue polling the original session link.
        assert game_id == "single_game_102"
        try:
            return next(self.statuses)
        except StopIteration:
            raise KeyboardInterrupt from None

    def restart_single_game(self, game_id: str, payload: dict) -> dict:
        """Record the replacement crossing the authority API boundary.

        Args:
            game_id: Persistent session receiving the replacement.
            payload: Resolved layout and native action prefix to apply.

        Returns:
            The accepted replacement's public seed and index.
        """
        # Copy transport data so later attempts cannot rewrite the evidence.
        self.restarts.append((game_id, copy.deepcopy(payload)))
        return {
            "game_seed": payload["game_seed"],
            "current_game_index": payload["game_index"],
        }


def seeded_layout(seed: int, *, num_players: int) -> SeededInitialLayout:
    """Supply a deterministic layout at the external seed-resolution boundary.

    Args:
        seed: Requested public game seed.
        num_players: Number of seats retained by the live session.

    Returns:
        A complete standard deck with a seed-dependent seat order.
    """
    # Distinct seat orders make reusing an earlier game's layout observable.
    seats = list(range(num_players))
    if seed % 2:
        seats.reverse()
    return SeededInitialLayout(
        deck_order=[
            (color, rank)
            for color in range(5)
            for rank, count in enumerate((3, 2, 2, 2, 1))
            for _ in range(count)
        ],
        seat_order=seats,
        roster_player_to_seat_id={
            player: f"seat_{seat}" for seat, player in enumerate(seats)
        },
    )


def session_payload() -> dict:
    """Describe a five-player session with an existing startup prefix.

    Returns:
        Resolved session configuration before an exact import.
    """
    # Start away from index zero so an import must reset both run coordinates.
    payload = {
        "mode": "single_game",
        "game": {"seed": 100, "game_index": 2, "game_seed": 102},
        "roster_players": [
            {
                "roster_index": seat,
                "roster_player_id": f"player_{seat}",
                "type": "human",
                "display_name": f"Player {seat}",
            }
            for seat in range(5)
        ],
        "initial_actions": [{"type": 3, "target": 1, "value": 5}],
    }
    return attach_layout(payload, seeded_layout(102, num_players=5))


def run_session(client: SessionControl, payload: dict, replay_dir: Path) -> None:
    """Run the public session API until the scripted authority disconnects.

    Args:
        client: Authority transport for this scenario.
        payload: Starting game configuration.
        replay_dir: Destination for any completed attempt replays.
    """
    # Use the real orchestration loop while replacing only external authority data.
    created = CreatedSingleGame(
        game_id="single_game_102",
        mode="single_game",
        game_seed=102,
        layout_source="payload",
        seat_order=list(range(5)),
        join_links={},
        table_id=7,
    )
    with pytest.raises(KeyboardInterrupt):
        run_persistent_single_game(
            created_game=created,
            payload=payload,
            replay_dir=replay_dir,
            control_client=client,
            layout_resolver=seeded_layout,
            poll_interval_seconds=0,
        )


def test_exact_import_uses_current_roster_and_translates_prefix(tmp_path: Path) -> None:
    """Import seed zero and a canonical prefix through the existing session.

    Args:
        tmp_path: Private directory for session artifacts.
    """
    # Request a new seed without supplying any replacement roster or settings.
    payload = session_payload()
    original = copy.deepcopy(payload)
    client = SessionControl(
        [
            {
                "restart_request": {
                    "request_id": 1,
                    "kind": "exact_game",
                    "game_seed": 0,
                    "preset_actions": [28, 7, 9],
                }
            }
        ]
    )
    run_session(client, payload, tmp_path)

    # These literal native moves follow the existing five-player command geometry.
    game_id, replacement = client.restarts[0]
    assert game_id == "single_game_102"
    assert replacement["game_seed"] == 0
    assert replacement["game_index"] == 0
    assert replacement["initial_actions"] == [
        {"type": 3, "target": 1, "value": 1},
        {"type": 0, "target": 7, "value": 0},
        {"type": 2, "target": 3, "value": 1},
    ]
    assert len(replacement["controller_seat_assignments"]) == 5
    assert replacement["seeded_initial_layout"]["seat_order"] == [0, 1, 2, 3, 4]
    assert payload == original


@pytest.mark.parametrize("prefix", [None, []])
def test_exact_seed_without_actions_starts_at_beginning(tmp_path: Path, prefix) -> None:
    """Treat both omitted and explicit empty prefixes as a fresh opening.

    Args:
        tmp_path: Private directory for session artifacts.
        prefix: An omitted or explicitly empty action history.
    """
    # The authority may omit an empty prefix when serializing the pending target.
    request = {"request_id": 1, "kind": "exact_game", "game_seed": 4294967295}
    if prefix is not None:
        request["preset_actions"] = prefix
    client = SessionControl([{"restart_request": request}])
    run_session(client, session_payload(), tmp_path)

    # A prior command-line prefix must never leak into the new opening.
    replacement = client.restarts[0][1]
    assert replacement["game_seed"] == 4294967295
    assert replacement["game_index"] == 0
    assert replacement["initial_actions"] == []


def restart_status(request_id: int, kind: str, *, finished: bool = True) -> dict:
    """Describe one authority transition in a completed-game sequence.

    Args:
        request_id: Immutable identifier of the pending replacement.
        kind: Existing restart choice or an exact import.
        finished: Whether to save this attempt before replacing it.

    Returns:
        Public authority status carrying the pending restart.
    """
    # Seed-only exact requests exercise the ordinary opening after each import.
    request = {"request_id": request_id, "kind": kind}
    if kind == "exact_game":
        request["game_seed"] = 0
    return {"game_finished": finished, "actions": [], "restart_request": request}


def test_import_changes_sequence_and_preserves_unique_replays(tmp_path: Path) -> None:
    """Continue from the imported seed and retain every completed attempt.

    Args:
        tmp_path: Private directory for the completed-game replays.
    """
    # Import, retry, advance, and import again through the same public session.
    client = SessionControl(
        [
            restart_status(1, "exact_game", finished=False),
            restart_status(2, "same_seed"),
            restart_status(3, "next_game"),
            restart_status(4, "exact_game"),
            {"game_finished": True, "actions": []},
        ]
    )
    run_session(client, session_payload(), tmp_path)

    # Existing choices must use the new base seed and clear any imported prefix.
    replacements = [payload for _, payload in client.restarts]
    assert [payload["game_seed"] for payload in replacements] == [0, 0, 1, 0]
    assert [payload["game_index"] for payload in replacements] == [0, 0, 1, 0]
    assert all("initial_actions" not in payload for payload in replacements[1:3])
    assert replacements[2]["seeded_initial_layout"]["seat_order"] == [4, 3, 2, 1, 0]

    # Repeated index-zero imports keep increasing attempt numbers in Saved Replays.
    paths = sorted(tmp_path.glob("*.json"))
    assert [path.name for path in paths] == [
        "single_game_102_game_0000_attempt_0001.json",
        "single_game_102_game_0000_attempt_0002.json",
        "single_game_102_game_0000_attempt_0003.json",
        "single_game_102_game_0001_attempt_0001.json",
    ]
    replays = [json.loads(path.read_text()) for path in paths]
    assert [replay["seed"] for replay in replays] == [0, 0, 0, 0]
    assert [replay["game_seed"] for replay in replays] == [0, 0, 0, 1]
    assert all(len(replay["players_by_seat"]) == 5 for replay in replays)
