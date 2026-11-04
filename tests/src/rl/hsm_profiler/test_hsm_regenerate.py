"""Regenerate one saved game using temporary storage and an inert producer."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from rl.hsm_profiler import command, output
from rl.hsm_profiler.configuration import parse_args


@pytest.fixture
def saved_game(tmp_path, monkeypatch):
    """Create a matching game and unrelated games outside repository storage.

    Args:
        tmp_path: Isolated directory owned by this test.
        monkeypatch: Redirect approved-game discovery to that directory.

    Returns:
        The matching path, whose name deliberately contains no game coordinates.
    """
    approved = tmp_path / "approved"
    monkeypatch.setattr(output, "APPROVED_DIRECTORY", approved)
    directory = approved / "games"
    directory.mkdir(parents=True)
    for name, seed, players in (
        ("reviewed.json", 9, 5),
        ("other-seed.json", 10, 5),
        ("other-players.json", 9, 3),
    ):
        (directory / name).write_text(
            json.dumps(
                {
                    "game_seed": seed,
                    "num_players": players,
                    "actions": [28, 7, 9],
                    "boundaries": "obsolete evidence",
                    "deck_order": ["obsolete layout"],
                }
            )
        )
    return directory / "reviewed.json"


@pytest.fixture
def capture_calls(monkeypatch):
    """Record saved inputs without importing the semantic runtime.

    Args:
        monkeypatch: Replace computation and its producer at their module seams.

    Returns:
        Configurations received by the inert producer.
    """
    calls = []

    def capture(config, *, runtimes=None):
        """Return fresh data from only the supplied replay inputs.

        Args:
            config: Game coordinates and complete saved action history.
            runtimes: Runtime cache supplied by the shared regeneration loop.

        Returns:
            A fresh document with no stored evidence copied into it.
        """
        calls.append(config)
        return {
            "game_seed": config.seed,
            "num_players": config.num_players,
            "actions": list(config.preset_actions),
            "boundaries": [{"fresh": True}] * (config.turn + 1),
        }

    monkeypatch.setitem(
        sys.modules, "rl.hsm_profiler.capture", SimpleNamespace(capture_game=capture)
    )
    monkeypatch.setitem(
        sys.modules,
        "rl.hsm_profiler.computation",
        SimpleNamespace(computation=nullcontext),
    )
    return calls


@pytest.mark.parametrize(
    "options", [[], ["--regenerate"], ["--all"], ["--all", "--regenerate"]]
)
def test_regeneration_flags(options):
    """Keep ordinary capture distinct and make all imply regeneration.

    Args:
        options: Optional modifiers to the capture workload.
    """
    config = parse_args(["--capture-game", *options])
    assert config.regenerate is bool(options)
    assert config.capture_all is ("--all" in options)


@pytest.mark.parametrize(
    "mode", [[], ["--inspect-boundary"], ["--time-rollout"], ["--serve"]]
)
def test_regeneration_requires_capture(mode, capsys):
    """Reject regeneration outside the explicit capture workload.

    Args:
        mode: An absent or incompatible workload selector.
        capsys: Captured parser explanation.
    """
    with pytest.raises(SystemExit) as failure:
        parse_args(["--regenerate", *mode])
    assert failure.value.code == 2
    assert "--regenerate requires --capture-game" in capsys.readouterr().err


@pytest.mark.parametrize(
    "override",
    [
        ["--preset-actions", ""],
        ["--turn", "0"],
        ["--num-games", "10"],
        ["--json-output", "new.json"],
    ],
)
def test_regeneration_rejects_saved_input_overrides(override, capsys):
    """Reject even explicit defaults that would override saved replay inputs.

    Args:
        override: An incompatible option and its explicit value.
        capsys: Captured parser explanation.
    """
    with pytest.raises(SystemExit) as failure:
        parse_args(["--capture-game", "--regenerate", *override])
    assert failure.value.code == 2
    assert (
        f"--regenerate cannot be combined with {override[0]}" in capsys.readouterr().err
    )


@pytest.mark.parametrize(("seed", "game_index"), [(9, 0), (7, 2)])
@pytest.mark.parametrize("actions", [[28, 7, 9], []])
def test_regeneration_uses_saved_actions_and_preserves_other_games(
    saved_game, capture_calls, monkeypatch, capsys, seed, game_index, actions
):
    """Confirm before replacing only the matching file through shared capture.

    Args:
        saved_game: Matching file with an arbitrary name in temporary storage.
        capture_calls: Requests received by the inert producer.
        monkeypatch: Supply confirmation at the terminal input boundary.
        capsys: Captured filenames listed before confirmation.
        seed: Requested base seed.
        game_index: Offset included in the requested resolved seed.
        actions: Saved complete history, including an opening with no actions.
    """
    document = json.loads(saved_game.read_text())
    document["actions"] = actions
    saved_game.write_text(json.dumps(document))
    before = {path: path.read_bytes() for path in saved_game.parent.iterdir()}
    prompts = []

    def confirm(prompt):
        """Approve the listed replacement before computation starts.

        Args:
            prompt: Message requesting overwrite permission.

        Returns:
            An explicit affirmative response.
        """
        assert capture_calls == []
        assert saved_game.read_bytes() == before[saved_game]
        assert str(saved_game) in capsys.readouterr().out
        prompts.append(prompt)
        return "yes"

    monkeypatch.setattr("builtins.input", confirm)
    assert (
        command.main(
            [
                "--capture-game",
                "--regenerate",
                "--seed",
                str(seed),
                "--game-index",
                str(game_index),
                "--num-players",
                "5",
            ]
        )
        == 0
    )
    assert len(prompts) == len(capture_calls) == 1
    captured = capture_calls[0]
    assert (captured.seed, captured.game_index, captured.num_players) == (9, 0, 5)
    assert (captured.turn, captured.preset_actions) == (len(actions), tuple(actions))
    assert json.loads(saved_game.read_text()) == {
        "game_seed": 9,
        "num_players": 5,
        "actions": actions,
        "boundaries": [{"fresh": True}] * (len(actions) + 1),
    }
    assert set(saved_game.parent.iterdir()) == set(before)
    assert all(
        path.read_bytes() == data for path, data in before.items() if path != saved_game
    )


@pytest.mark.parametrize("answer", ["no", "", EOFError, KeyboardInterrupt])
def test_regeneration_cancellation_keeps_files_unchanged(
    saved_game, monkeypatch, answer
):
    """Cancel before loading computation or writing any document.

    Args:
        saved_game: Matching file in isolated storage.
        monkeypatch: Refuse confirmation and prohibit computation imports.
        answer: Negative input or a disconnected terminal exception.
    """
    before = {path: path.read_bytes() for path in saved_game.parent.iterdir()}

    def decline(prompt):
        """Decline or interrupt replacement confirmation.

        Args:
            prompt: Message requesting replacement permission.

        Returns:
            A negative response when the terminal remains connected.

        Raises:
            EOFError: The terminal closes without approval.
            KeyboardInterrupt: The user interrupts confirmation.
        """
        if isinstance(answer, type):
            raise answer()
        return answer

    monkeypatch.setattr("builtins.input", decline)
    monkeypatch.setitem(sys.modules, "rl.hsm_profiler.computation", None)
    assert command.main(["--capture-game", "--regenerate", "--seed", "9"]) == 0
    assert {path: path.read_bytes() for path in saved_game.parent.iterdir()} == before


@pytest.mark.parametrize("ambiguous", [False, True])
def test_regeneration_requires_a_unique_match(
    saved_game, monkeypatch, capsys, ambiguous
):
    """Fail clearly before confirmation when selection has zero or two matches.

    Args:
        saved_game: Temporary file matching seed nine and five players.
        monkeypatch: Prohibit loading the semantic computation module.
        capsys: Captured selection error.
        ambiguous: Whether another file describes the same seed and topology.
    """
    duplicate = saved_game.with_name("second-prefix.json")
    if ambiguous:
        document = json.loads(saved_game.read_text())
        document["actions"] = [28]
        duplicate.write_text(json.dumps(document))
    else:
        saved_game.unlink()
    before = {path: path.read_bytes() for path in saved_game.parent.iterdir()}
    monkeypatch.setitem(sys.modules, "rl.hsm_profiler.computation", None)
    assert command.main(["--capture-game", "--regenerate", "--seed", "9"]) == 1
    error = capsys.readouterr().err
    assert (
        "Ambiguous approved games" if ambiguous else "No approved game matches"
    ) in error
    assert "seed 9 and 5 players" in error
    if ambiguous:
        assert str(saved_game) in error and str(duplicate) in error
    assert {path: path.read_bytes() for path in saved_game.parent.iterdir()} == before


@pytest.mark.parametrize("failure_stage", ["capture", "replace"])
def test_failed_regeneration_preserves_saved_bytes(
    saved_game, capture_calls, monkeypatch, capsys, failure_stage
):
    """Leave the original files intact when generation or publication fails.

    Args:
        saved_game: Matching game in isolated storage.
        capture_calls: Inert producer used unless generation itself fails.
        monkeypatch: Approve replacement and inject the requested failure.
        capsys: Captured failure identifying the saved path.
        failure_stage: Whether to fail generation or atomic file replacement.
    """
    before = {path: path.read_bytes() for path in saved_game.parent.iterdir()}

    def fail(*args, **kwargs):
        """Simulate a failure at the selected generation or publication seam.

        Args:
            *args: Arguments accepted by the replaced operation.
            **kwargs: Optional producer runtime cache.

        Raises:
            RuntimeError: The selected operation cannot finish.
        """
        raise RuntimeError("regeneration failed")

    monkeypatch.setattr("builtins.input", lambda prompt: "yes")
    if failure_stage == "capture":
        monkeypatch.setattr(
            sys.modules["rl.hsm_profiler.capture"], "capture_game", fail
        )
    else:
        monkeypatch.setattr(Path, "replace", fail)
    assert command.main(["--capture-game", "--regenerate", "--seed", "9"]) == 1
    error = capsys.readouterr().err
    assert saved_game.name in error and "regeneration failed" in error
    assert {path: path.read_bytes() for path in saved_game.parent.iterdir()} == before
