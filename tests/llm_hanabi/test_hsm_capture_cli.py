"""Exercise explicit game capture through the lightweight installed command."""

import json
import sys
from types import SimpleNamespace

import pytest

from obl.obl_train.hsm_profiler import command, output
from obl.obl_train.hsm_profiler.configuration import parse_args


def test_capture_mode_accepts_one_exact_requested_prefix(tmp_path) -> None:
    """Select capture without changing the completed action prefix.

    Args:
        tmp_path: Explicit destination directory owned by this test.
    """
    # A reviewed command fixes the game coordinates, action order, and boundary.
    destination = tmp_path / "capture.json"
    config = parse_args(
        [
            "--capture-game",
            "--num-players",
            "3",
            "--seed",
            "12",
            "--preset-actions",
            "18,5",
            "--turn",
            "2",
            "--json-output",
            str(destination),
        ]
    )

    # Parsing records the explicit request without creating a report file.
    assert config.capture_game is True
    assert config.inspect_boundary is False
    assert config.serve is False
    assert config.num_players == 3
    assert config.seed == 12
    assert config.preset_actions == (18, 5)
    assert config.turn == 2
    assert config.json_output == str(destination)
    assert not destination.exists()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--turn", "0", "--preset-actions", "18"], "--turn must equal"),
        (["--turn", "1", "--json-output", "capture.json"], "--turn must equal"),
        (["--disable-hsm", "--json-output", "capture.json"], "requires HSM"),
        (["--inspect-boundary"], "not allowed with argument"),
        (["--time-rollout"], "not allowed with argument"),
        (["--serve"], "not allowed with argument"),
    ],
)
def test_capture_rejects_incomplete_or_conflicting_requests(arguments, message, capsys):
    """Reject capture requests that cannot describe the requested semantic prefix.

    Args:
        arguments: Invalid arguments appended to capture mode.
        message: Useful explanation required from the parser.
        capsys: Captured parser diagnostics.
    """
    # Reject invalid requests before importing or running the semantic engine.
    with pytest.raises(SystemExit) as failure:
        parse_args(["--capture-game", *arguments])
    assert failure.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("export", [False, True])
def test_capture_bypasses_worker_and_writes_only_the_requested_json(
    tmp_path, monkeypatch, export
):
    """Run explicit capture independently of an available live profiler worker.

    Args:
        tmp_path: Destination directory owned by this test.
        monkeypatch: Substitute capture at its production module boundary.
        export: Whether to use an explicit export instead of approved storage.
    """
    # The semantic producer remains independent of socket and display output.
    document = {
        "game_seed": 14,
        "num_players": 3,
        "actions": [18, 18],
        "boundaries": [{}, {}, {}],
    }
    observed = []

    def capture_game(config):
        """Return this test's completed document through the capture interface.

        Args:
            config: Explicit CLI capture settings.

        Returns:
            Independently supplied semantic game data.
        """
        # Record the requested coordinates without writing from the calculation.
        observed.append(config)
        return document

    monkeypatch.setitem(
        sys.modules,
        "obl.obl_train.conventions.h_group.profiler.capture",
        SimpleNamespace(capture_game=capture_game),
    )
    monkeypatch.setitem(
        sys.modules,
        "obl.obl_train.conventions.h_group.profiler.command",
        SimpleNamespace(run=_unexpected_workload),
    )
    monkeypatch.setenv("HSM_PROFILER_SOCKET", str(tmp_path / "missing.sock"))
    monkeypatch.setattr(output, "APPROVED_DIRECTORY", tmp_path / "approved")
    destination = (
        tmp_path / "capture.json"
        if export
        else tmp_path / "approved/games/14-3-18-18.json"
    )
    arguments = (
        "--capture-game --seed 12 --game-index 2 --num-players 3 --preset-actions 18,18"
    ).split()
    if export:
        arguments.extend(["--json-output", str(destination)])
    status = command.main(arguments)

    # Only the caller's explicit output path is populated, with canonical values.
    assert status == 0
    assert len(observed) == 1
    assert observed[0].seed == 12
    assert observed[0].game_index == 2
    assert observed[0].preset_actions == (18, 18)
    assert observed[0].turn == 2
    assert json.loads(destination.read_text()) == document
    assert list(tmp_path.rglob("*.json")) == [destination]


def _unexpected_workload(config):
    """Reject accidental dispatch to a timing or inspection workload.

    Args:
        config: Configuration wrongly sent to the ordinary workload.

    Raises:
        AssertionError: Capture must use its dedicated workload.
    """
    # A dispatch regression should fail immediately without loading JAX.
    raise AssertionError(f"Capture reached an unrelated workload: {config}")


def test_capture_writer_never_overwrites_an_existing_file(tmp_path) -> None:
    """Preserve existing JSON even when a capture caller names that path again.

    Args:
        tmp_path: Temporary location containing a previous document.
    """
    # A second capture request cannot silently replace an earlier result.
    destination = tmp_path / "existing.json"
    destination.write_text("previous reviewed values\n")
    with pytest.raises(FileExistsError):
        output.write_capture({"changed": True}, str(destination))
    assert destination.read_text() == "previous reviewed values\n"


def test_capture_export_refuses_approved_storage(tmp_path, monkeypatch) -> None:
    """Require approved saves to use the canonical prefix handling.

    Args:
        tmp_path: Temporary stand-in for the protected approval directory.
        monkeypatch: Point path protection at this test's isolated directory.
    """
    # An explicit path cannot bypass canonical naming and prefix comparison.
    approved = tmp_path / "approved"
    approved.mkdir()
    monkeypatch.setattr(output, "APPROVED_DIRECTORY", approved)
    with pytest.raises(ValueError, match="approved"):
        output.write_capture({"changed": True}, str(approved / "game.json"))
    assert list(approved.iterdir()) == []


def test_capture_defaults_to_an_empty_reviewed_prefix() -> None:
    """Keep empty histories intact when no output or boundary is supplied."""
    # Capture infers boundary zero without changing other workload defaults.
    config = parse_args(["--capture-game", "--preset-actions", ""])
    assert config.turn == 0
    assert config.preset_actions == ()
    assert config.json_output is None
    assert parse_args([]).turn == 0
    assert parse_args(["--inspect-boundary"]).turn == 0


def test_failed_capture_creates_no_approved_files(tmp_path, monkeypatch) -> None:
    """Leave storage untouched when semantic generation fails.

    Args:
        tmp_path: Temporary location for approved storage.
        monkeypatch: Replace the semantic producer with a failing calculation.
    """
    # Fail at the producer boundary before output receives a document.
    monkeypatch.setattr(output, "APPROVED_DIRECTORY", tmp_path / "approved")
    monkeypatch.setitem(
        sys.modules,
        "obl.obl_train.conventions.h_group.profiler.capture",
        SimpleNamespace(capture_game=_unexpected_workload),
    )
    with pytest.raises(AssertionError, match="unrelated workload"):
        command.main(["--capture-game"])
    assert list(tmp_path.iterdir()) == []
