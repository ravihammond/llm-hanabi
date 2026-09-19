from __future__ import annotations

import json
from pathlib import Path

from hanabi_live import cli
from hanabi_live.control_api import ControlApiError
from hanabi_live.layout import CARD_COUNTS_BY_RANK, NUM_COLORS


def _valid_deck() -> list[dict[str, int]]:
    """Build a standard deck for replay authority boundary tests.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the valid deck behavior used by this scenario.
    deck = []
    for color in range(NUM_COLORS):
        for rank, count in enumerate(CARD_COUNTS_BY_RANK):
            deck.extend({"color": color, "rank": rank} for _ in range(count))
    return deck


def _saved_replay() -> dict:
    """Describe an existing replay independently of live layout generation.

    Returns:
        The value expected by this scenario's caller.
    """
    # Supply the deterministic response expected at this test boundary.
    return {
        "game_id": "single_game_407",
        "seed": 400,
        "game_index": 7,
        "game_seed": 407,
        "game_seed_contract_version": 1,
        "seeded_initial_layout": {
            "deck_order": _valid_deck(),
            "seat_order": [1, 0],
            "roster_player_to_seat_id": {"0": "seat_1", "1": "seat_0"},
        },
        "players_by_seat": [
            {"seat_id": "seat_0", "roster_player_id": "roster_player_1", "type": "bot"},
            {
                "seat_id": "seat_1",
                "roster_player_id": "roster_player_0",
                "type": "human",
            },
        ],
        "actions": [
            {
                "turn_index": 0,
                "roster_player_id": "roster_player_1",
                "seat_id": "seat_0",
                "legal_actions": ["discard_slot_0"],
                "action": "discard_slot_0",
            }
        ],
        "final_score": 1,
        "terminal_reason": "completed",
    }


def test_replay_open_imports_saved_replay_and_prints_local_url(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Import the saved layout and open the replay URL returned by the authority.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the replay open imports saved replay and prints local url scenario and check
    # its observable outcome.
    replay_path = tmp_path / "replay.json"
    replay_path.write_text(json.dumps(_saved_replay()), encoding="utf-8")
    started: list[object] = []
    imported_replays: list[dict] = []
    opened_urls: list[str] = []

    def fail_if_recomputed(*_args, **_kwargs):
        """Reject layout regeneration when the replay already records its layout.

        Args:
            _args: Scenario value for args.
            _kwargs: Scenario value for kwargs.
        """
        # Reproduce the boundary failure that the caller must handle.
        raise AssertionError("replay open must not recompute layout from Game Seed")

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            """Check the ordinary local stack configuration.

            Args:
                compose_file: Scenario value for compose file.
                control_port: Scenario value for control port.
            """
            # Keep the scenario state on this double for later observations.
            assert compose_file == Path("docker-compose.hanabi-live.yml")
            assert control_port == 8081

        def start(self) -> None:
            """Record local stack startup through its external boundary."""
            # Preserve the start behavior used by this scenario.
            started.append(self)

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            """Check the authority destination and authentication token.

            Args:
                base_url: Scenario value for base url.
                admin_token: Scenario value for admin token.
            """
            # Keep the scenario state on this double for later observations.
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def open_replay(self, replay: dict) -> object:
            """Record the imported replay and return the authority's viewer URL.

            Args:
                replay: Scenario value for replay.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the open replay behavior used by this scenario.
            imported_replays.append(replay)
            return cli.OpenedReplay(
                game_id="single_game_407",
                replay_url="http://127.0.0.1:8081/replay/single_game_407",
                layout_source="saved_replay",
                seat_order=[1, 0],
            )

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fail_if_recomputed)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened_urls.append(url))

    exit_code = cli.main(["replay", "open", str(replay_path)])

    assert exit_code == 0
    assert len(started) == 1
    assert imported_replays == [_saved_replay()]
    assert opened_urls == ["http://127.0.0.1:8081/replay/single_game_407"]
    assert (
        "replay url: http://127.0.0.1:8081/replay/single_game_407"
        in capsys.readouterr().out
    )


def test_replay_open_reports_missing_file(capsys) -> None:
    """Report the missing Saved Replay path before opening a game.

    Args:
        capsys: Fixture capturing the command output.
    """
    # Exercise the replay open reports missing file scenario and check its observable
    # outcome.
    exit_code = cli.main(["replay", "open", "/missing/replay.json"])

    assert exit_code == 2
    assert (
        "Saved Replay file not found: /missing/replay.json" in capsys.readouterr().err
    )


def test_replay_open_reports_malformed_replay_before_stack_start(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Reject malformed replay JSON without changing the file or starting a stack.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the replay open reports malformed replay before stack start scenario and
    # check its observable outcome.
    replay_path = tmp_path / "replay.json"
    original_text = '{"game_id": "broken",'
    replay_path.write_text(original_text, encoding="utf-8")

    class FailingStack:
        def __init__(self, **_kwargs):
            """Reject stack startup for invalid replay input.

            Args:
                _kwargs: Scenario value for kwargs.
            """
            # Reproduce the boundary failure that the caller must handle.
            raise AssertionError("malformed replay should not start the stack")

    monkeypatch.setattr(cli, "DockerComposeStack", FailingStack)

    exit_code = cli.main(["replay", "open", str(replay_path)])

    assert exit_code == 2
    assert replay_path.read_text(encoding="utf-8") == original_text
    assert "Saved Replay is malformed JSON" in capsys.readouterr().err


def test_replay_open_reports_missing_seeded_initial_layout_before_stack_start(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Require the saved initial layout before contacting the authority.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the replay open reports missing seeded initial layout before stack start
    # scenario and check its observable outcome.
    replay_path = tmp_path / "replay.json"
    original_text = json.dumps(
        {
            "game_id": "broken",
            "seed": 400,
            "game_index": 7,
            "game_seed": 407,
            "game_seed_contract_version": 1,
            "players_by_seat": [
                {"seat_id": "seat_0", "roster_player_id": "roster_player_0"},
                {"seat_id": "seat_1", "roster_player_id": "roster_player_1"},
            ],
            "actions": [],
            "final_score": 0,
        }
    )
    replay_path.write_text(original_text, encoding="utf-8")

    class FailingStack:
        def __init__(self, **_kwargs):
            """Reject stack startup for invalid replay input.

            Args:
                _kwargs: Scenario value for kwargs.
            """
            # Reproduce the boundary failure that the caller must handle.
            raise AssertionError("invalid replay should not start the stack")

    monkeypatch.setattr(cli, "DockerComposeStack", FailingStack)

    exit_code = cli.main(["replay", "open", str(replay_path)])

    assert exit_code == 2
    assert replay_path.read_text(encoding="utf-8") == original_text
    assert "Saved Replay must include seeded_initial_layout" in capsys.readouterr().err


def test_replay_open_reports_missing_game_seed_metadata_before_stack_start(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Require recorded Game Seed metadata before contacting the authority.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the replay open reports missing game seed metadata before stack start
    # scenario and check its observable outcome.
    replay_path = tmp_path / "replay.json"
    replay = _saved_replay()
    del replay["game_seed"]
    original_text = json.dumps(replay)
    replay_path.write_text(original_text, encoding="utf-8")

    class FailingStack:
        def __init__(self, **_kwargs):
            """Reject stack startup for invalid replay input.

            Args:
                _kwargs: Scenario value for kwargs.
            """
            # Reproduce the boundary failure that the caller must handle.
            raise AssertionError("invalid replay should not start the stack")

    monkeypatch.setattr(cli, "DockerComposeStack", FailingStack)

    exit_code = cli.main(["replay", "open", str(replay_path)])

    assert exit_code == 2
    assert replay_path.read_text(encoding="utf-8") == original_text
    assert "Saved Replay must include game_seed" in capsys.readouterr().err


def test_replay_open_reports_missing_game_seed_contract_version(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Require the replay's seed contract version before starting a stack.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the replay open reports missing game seed contract version scenario and check
    # its observable outcome.
    replay_path = tmp_path / "replay.json"
    replay = _saved_replay()
    del replay["game_seed_contract_version"]
    replay_path.write_text(json.dumps(replay), encoding="utf-8")

    monkeypatch.setattr(
        cli,
        "DockerComposeStack",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("invalid replay should not start the stack")
        ),
    )

    assert cli.main(["replay", "open", str(replay_path)]) == 2
    assert (
        "Saved Replay must include game_seed_contract_version"
        in capsys.readouterr().err
    )


def test_replay_open_reports_import_failure_without_mutating_replay_file(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Preserve the authority's rejection and leave the Saved Replay untouched.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the replay open reports import failure without mutating replay file scenario
    # and check its observable outcome.
    replay_path = tmp_path / "replay.json"
    original_text = json.dumps(_saved_replay())
    replay_path.write_text(original_text, encoding="utf-8")
    opened_urls: list[str] = []

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, **_kwargs):
            """Accept the configured stack constructor arguments.

            Args:
                _kwargs: Scenario value for kwargs.
            """
            # Keep the scenario state on this double for later observations.
            pass

        def start(self) -> None:
            """Represent successful external stack startup."""
            # Preserve the start behavior used by this scenario.
            pass

    class RejectingClient:
        def __init__(self, **_kwargs):
            """Accept the configured authority client arguments.

            Args:
                _kwargs: Scenario value for kwargs.
            """
            # Keep the scenario state on this double for later observations.
            pass

        def open_replay(self, _replay: dict) -> object:
            """Return the authority's specific replay rejection.

            Args:
                _replay: Scenario value for replay.
            """
            # Reproduce the boundary failure that the caller must handle.
            raise ControlApiError("Control API rejected replay open: invalid state")

    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", RejectingClient)
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened_urls.append(url))

    exit_code = cli.main(["replay", "open", str(replay_path)])

    assert exit_code == 1
    assert replay_path.read_text(encoding="utf-8") == original_text
    assert opened_urls == []
    assert "Control API rejected replay open: invalid state" in capsys.readouterr().err


def test_replay_open_requires_token_for_already_running_stack(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Require credentials before reusing an already running authority.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the replay open requires token for already running stack scenario and check
    # its observable outcome.
    replay_path = tmp_path / "replay.json"
    replay_path.write_text(json.dumps(_saved_replay()), encoding="utf-8")
    created_clients: list[object] = []

    class AlreadyRunningStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, **_kwargs):
            """Accept the configured stack constructor arguments.

            Args:
                _kwargs: Scenario value for kwargs.
            """
            # Keep the scenario state on this double for later observations.
            pass

        def is_control_api_running(self) -> bool:
            """Report the external stack as already running.

            Returns:
                The fixed response expected by this scenario's caller.
            """
            # Supply the deterministic response expected at this test boundary.
            return True

        def start(self) -> None:
            """Reject replacement of the already running stack."""
            # Reproduce the boundary failure that the caller must handle.
            raise AssertionError("already-running stack should not be restarted")

    class FailingClient:
        def __init__(self, **_kwargs):
            """Record any premature attempt to construct an unauthenticated client.

            Args:
                _kwargs: Scenario value for kwargs.
            """
            # Keep the scenario state on this double for later observations.
            created_clients.append(self)

    monkeypatch.delenv("HANABI_LIVE_ADMIN_TOKEN", raising=False)
    monkeypatch.setattr(cli, "DockerComposeStack", AlreadyRunningStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FailingClient)

    exit_code = cli.main(["replay", "open", str(replay_path)])

    assert exit_code == 1
    assert created_clients == []
    assert "HANABI_LIVE_ADMIN_TOKEN" in capsys.readouterr().err
