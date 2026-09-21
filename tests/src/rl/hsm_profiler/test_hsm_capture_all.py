"""Regenerate saved games through the capture CLI using isolated storage."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rl.hsm_profiler import command, output


@pytest.fixture
def saved_games(tmp_path, monkeypatch):
    """Create independent saved inputs outside real approved storage.

    Args:
        tmp_path: Temporary workspace for capture documents.
        monkeypatch: Redirect the production approved-directory lookup.

    Returns:
        Saved paths and their original decoded documents.
    """
    # Different names and topologies prevent assumptions about filename metadata.
    approved = tmp_path / "approved"
    monkeypatch.setattr(output, "APPROVED_DIRECTORY", approved)
    directory = approved / "games"
    directory.mkdir(parents=True)
    documents = {
        directory
        / "b-reviewed.json": {
            "game_seed": 20,
            "num_players": 3,
            "actions": [18, 18],
            "obsolete": True,
        },
        directory
        / "a-reviewed.json": {
            "game_seed": 12,
            "num_players": 5,
            "actions": [28, 7, 9],
            "obsolete": True,
        },
    }
    for path, document in documents.items():
        path.write_text(json.dumps(document))
    return documents


@pytest.fixture
def capture_calls(monkeypatch):
    """Record requests at the agreed semantic-producer seam.

    Args:
        monkeypatch: Replace expensive calculation with independent fresh data.

    Returns:
        Configurations passed to the capture producer.
    """
    # The real command and writer still control prompting, selection, and saving.
    calls = []

    def capture(config, *, runtimes=None):
        """Return complete fresh values for a requested saved game.

        Args:
            config: Game coordinates reconstructed by the command.
            runtimes: Optional batch-owned compiled runtime collection.

        Returns:
            A fresh document without any obsolete saved evidence.
        """
        # Only the supplied inputs enter the regenerated document.
        calls.append(config)
        return {
            "game_seed": config.seed,
            "num_players": config.num_players,
            "actions": list(config.preset_actions),
            "boundaries": [{"fresh": True}],
        }

    monkeypatch.setitem(
        sys.modules, "rl.hsm_profiler.capture", SimpleNamespace(capture_game=capture)
    )
    return calls


def test_all_lists_games_and_confirms_once_before_generation(
    saved_games, capture_calls, monkeypatch, capsys
):
    """List sorted saved paths and ask once before regenerating any game.

    Args:
        saved_games: Temporary approved documents.
        capture_calls: Requests made to the substituted semantic producer.
        monkeypatch: Supply the user's confirmation at the terminal boundary.
        capsys: Capture the list printed before the prompt.
    """
    # Confirmation must see every selected file before calculation starts.
    prompts = []

    def confirm(prompt):
        """Approve the listed batch before its first calculation.

        Args:
            prompt: Confirmation message naming the batch size.

        Returns:
            The user's affirmative response.
        """
        # Seeing calls here would mean prompting happened too late or too often.
        assert capture_calls == []
        listed = capsys.readouterr().out
        assert listed.index("a-reviewed.json") < listed.index("b-reviewed.json")
        assert "2" in prompt
        prompts.append(prompt)
        return "yes"

    monkeypatch.setattr("builtins.input", confirm)
    assert command.main(["--capture-game", "--all"]) == 0
    assert len(prompts) == 1
    assert len(capture_calls) == 2
    assert "2 saved; 0 failed" in capsys.readouterr().out


@pytest.mark.parametrize("empty", [False, True])
def test_all_cancellation_and_empty_storage_never_load_computation(
    saved_games, monkeypatch, empty
):
    """Avoid all generation and writes when there is no approved work.

    Args:
        saved_games: Temporary files that can be removed for the empty case.
        monkeypatch: Supply refusal and prohibit loading the semantic producer.
        empty: Whether the approved directory contains no games.
    """
    # Empty discovery must not prompt; rejecting a nonempty batch must not read it.
    directory = next(iter(saved_games)).parent
    if empty:
        for path in saved_games:
            path.unlink()
    before = {path: path.read_bytes() for path in directory.iterdir()}

    def decline(prompt):
        """Decline work only when a nonempty batch requires confirmation.

        Args:
            prompt: Confirmation for the discovered games.

        Returns:
            A negative answer preserving all files.
        """
        # An empty batch has nothing to approve.
        assert not empty
        return "no"

    monkeypatch.setattr("builtins.input", decline)
    monkeypatch.setitem(sys.modules, "rl.hsm_profiler.capture", None)
    assert command.main(["--capture-game", "--all"]) == 0
    assert {path: path.read_bytes() for path in directory.iterdir()} == before


def _accept_batch(prompt):
    """Approve the whole batch at the terminal boundary.

    Args:
        prompt: The command's confirmation message.

    Returns:
        An affirmative answer for this test's selected files.
    """
    # Keep approval in the test rather than adding a production bypass switch.
    return "yes"


def test_all_uses_saved_coordinates_and_complete_history(
    saved_games, capture_calls, monkeypatch
):
    """Use saved replay inputs regardless of filenames and old evidence.

    Args:
        saved_games: Temporary files with unrelated names and game coordinates.
        capture_calls: Configurations received by the producer.
        monkeypatch: Approve regeneration through terminal input.
    """
    # Saved evidence may be obsolete; only the three replay inputs are needed.
    for path, document in saved_games.items():
        path.write_text(
            json.dumps(
                {
                    **document,
                    "boundaries": "old schema",
                    "deck_order": ["old"],
                    "seat_order": ["old"],
                }
            )
        )
    monkeypatch.setattr("builtins.input", _accept_batch)
    assert command.main(["--capture-game", "--all"]) == 0

    # Resolved seeds must not acquire a second game index during regeneration.
    assert [
        (
            item.seed,
            item.game_index,
            item.num_players,
            item.turn,
            item.preset_actions,
            item.json_output,
            item.capture_all,
        )
        for item in capture_calls
    ] == [
        (12, 0, 5, 3, (28, 7, 9), None, False),
        (20, 0, 3, 2, (18, 18), None, False),
    ]


def test_all_replaces_complete_documents_at_original_paths(
    saved_games, capture_calls, monkeypatch
):
    """Preserve every selected filename while replacing all its JSON values.

    Args:
        saved_games: Original files whose noncanonical names must survive.
        capture_calls: Fake producer providing independent fresh documents.
        monkeypatch: Accept batch confirmation.
    """
    # The same filenames must now hold fresh output with no obsolete fields.
    monkeypatch.setattr("builtins.input", _accept_batch)
    assert command.main(["--capture-game", "--all"]) == 0
    directory = next(iter(saved_games)).parent
    assert set(directory.iterdir()) == set(saved_games)
    assert json.loads((directory / "a-reviewed.json").read_text()) == {
        "game_seed": 12,
        "num_players": 5,
        "actions": [28, 7, 9],
        "boundaries": [{"fresh": True}],
    }
    assert json.loads((directory / "b-reviewed.json").read_text()) == {
        "game_seed": 20,
        "num_players": 3,
        "actions": [18, 18],
        "boundaries": [{"fresh": True}],
    }


def test_all_keeps_overlapping_saved_prefixes(saved_games, capture_calls, monkeypatch):
    """Regenerate each saved file without applying single-capture retirement.

    Args:
        saved_games: Two temporary approved files.
        capture_calls: Producer requests in batch execution order.
        monkeypatch: Supply batch confirmation.
    """
    # Make the second file a shorter history of the same seeded game.
    directory = next(iter(saved_games)).parent
    shorter = directory / "b-reviewed.json"
    shorter.write_text(
        json.dumps(
            {
                "game_seed": 12,
                "num_players": 5,
                "actions": [28, 7],
            }
        )
    )
    monkeypatch.setattr("builtins.input", _accept_batch)
    assert command.main(["--capture-game", "--all"]) == 0

    # Both selected paths remain even though one history covers the other.
    assert set(directory.iterdir()) == set(saved_games)
    assert [item.preset_actions for item in capture_calls] == [(28, 7, 9), (28, 7)]
    assert json.loads(shorter.read_text())["boundaries"] == [{"fresh": True}]


def test_all_continues_after_failed_regeneration(
    saved_games, capture_calls, monkeypatch, capsys
):
    """Preserve a failed game while saving successful games on either side.

    Args:
        saved_games: Valid games before and after the failing filename.
        capture_calls: Requests received by the ordinary fake producer.
        monkeypatch: Approve capture and fail one semantic calculation.
        capsys: Captured error identifying the failed file.
    """
    # Put the failing file between two valid names to expose premature stopping.
    directory = next(iter(saved_games)).parent
    failed = directory / "aa-failed.json"
    failed.write_text(
        json.dumps(
            {
                "game_seed": 99,
                "num_players": 5,
                "actions": [3],
                "old": True,
            }
        )
    )
    before = failed.read_bytes()
    original_capture = sys.modules["rl.hsm_profiler.capture"].capture_game

    def capture(config, *, runtimes=None):
        """Fail one saved game and preserve the ordinary producer for others.

        Args:
            config: Requested replay inputs.
            runtimes: Batch-owned runtime collection.

        Returns:
            Fresh values for successful games.

        Raises:
            RuntimeError: The selected game's replay cannot finish.
        """
        # Failure belongs to this game and must not prevent the next calculation.
        if config.seed == 99:
            raise RuntimeError("replay failed")
        return original_capture(config, runtimes=runtimes)

    monkeypatch.setattr(sys.modules["rl.hsm_profiler.capture"], "capture_game", capture)
    monkeypatch.setattr("builtins.input", _accept_batch)
    assert command.main(["--capture-game", "--all"]) == 1
    assert failed.read_bytes() == before
    assert [item.seed for item in capture_calls] == [12, 20]
    assert all("obsolete" not in json.loads(path.read_text()) for path in saved_games)
    report = capsys.readouterr()
    assert "aa-failed.json" in report.err and "replay failed" in report.err
    assert "2 saved; 1 failed" in report.out


@pytest.mark.parametrize(
    ("invalid", "message"),
    [
        ("{", "Expecting property name"),
        ("[]", "Invalid saved game"),
        ('{"num_players": 5, "actions": []}', "Invalid game_seed"),
        ('{"game_seed": true, "num_players": 5, "actions": []}', "Invalid game_seed"),
        ('{"game_seed": 0, "num_players": 6, "actions": []}', "Invalid num_players"),
        ('{"game_seed": 0, "num_players": 5, "actions": [true]}', "Invalid actions"),
    ],
)
def test_all_continues_after_unreadable_game_inputs(
    saved_games, capture_calls, monkeypatch, capsys, invalid, message
):
    """Report malformed saved inputs and continue with every valid game.

    Args:
        saved_games: Valid files surrounding the malformed game.
        capture_calls: Configurations received by the semantic producer.
        monkeypatch: Supply batch confirmation.
        capsys: Capture the failed filename, explanation, and totals.
        invalid: Original malformed document bytes represented as text.
        message: Expected explanation for the invalid replay inputs.
    """
    # Loading this middle file must fail before its semantic calculation starts.
    failed = next(iter(saved_games)).parent / "aa-invalid.json"
    failed.write_text(invalid)
    monkeypatch.setattr("builtins.input", _accept_batch)
    assert command.main(["--capture-game", "--all"]) == 1
    assert failed.read_text() == invalid
    assert [item.seed for item in capture_calls] == [12, 20]
    report = capsys.readouterr()
    assert "aa-invalid.json" in report.err and message in report.err
    assert "2 saved; 1 failed" in report.out


def test_all_continues_after_failed_replacement(
    saved_games, capture_calls, monkeypatch, capsys
):
    """Keep a failed replacement intact while saving the following game.

    Args:
        saved_games: Original approved files in temporary storage.
        capture_calls: Successfully generated candidate documents.
        monkeypatch: Inject failure at the filesystem replacement boundary.
        capsys: Captured file error and final counts.
    """
    # Fail only publication of the first game's already calculated document.
    failed = min(saved_games)
    before = failed.read_bytes()
    original_replace = Path.replace

    def replace(path, destination):
        """Fail one final file replacement without disrupting other writes.

        Args:
            path: Fully written temporary file.
            destination: Existing capture selected for replacement.

        Returns:
            The published path for successful replacements.

        Raises:
            OSError: The selected existing file cannot be replaced.
        """
        # The original remains in place when publishing its successor fails.
        if destination == failed:
            raise OSError("replacement failed")
        return original_replace(path, destination)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr("builtins.input", _accept_batch)
    assert command.main(["--capture-game", "--all"]) == 1
    assert failed.read_bytes() == before
    assert [item.seed for item in capture_calls] == [12, 20]
    assert "obsolete" not in json.loads(max(saved_games).read_text())
    assert set(failed.parent.iterdir()) == set(saved_games)
    report = capsys.readouterr()
    assert failed.name in report.err and "replacement failed" in report.err
    assert "1 saved; 1 failed" in report.out
