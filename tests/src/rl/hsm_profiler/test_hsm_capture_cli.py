"""Exercise explicit game capture through the lightweight installed command."""

import json
import sys
from types import SimpleNamespace

import pytest

from rl.hsm_profiler import command, output
from rl.hsm_profiler.configuration import parse_args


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
        "rl.hsm_profiler.capture",
        SimpleNamespace(capture_game=capture_game),
    )
    monkeypatch.setattr("rl.hsm_profiler.command.run", _unexpected_workload)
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


@pytest.mark.parametrize("answers", [("y",), (" YES ",), ("maybe", "yes")])
@pytest.mark.parametrize("direct", [False, True])
def test_existing_capture_confirms_before_generation(
    existing_capture, monkeypatch, answers, direct
):
    """Replace an existing capture only after the user accepts its prompt.

    Args:
        existing_capture: Existing file and the command selecting it.
        monkeypatch: Substitute terminal input and semantic generation.
        answers: User responses, including an invalid answer before accepting.
        direct: Whether the caller uses the direct command API.
    """
    # Start with a saved opening whose path must survive the replacement.
    path, arguments = existing_capture
    original = {
        "game_seed": 0,
        "num_players": 5,
        "actions": [],
        "value": "old",
        "obsolete": True,
    }
    path.write_text(json.dumps(original))
    events = []
    responses = iter(answers)

    def confirm(prompt):
        """Accept the replacement before generation starts.

        Args:
            prompt: Message identifying the existing capture.

        Returns:
            The user's affirmative answer.
        """
        # Recording input makes ordering visible at the command's public seam.
        assert str(path) in prompt
        events.append("confirm")
        return next(responses)

    def capture(config):
        """Return freshly calculated values after confirmation.

        Args:
            config: The command's validated game settings.

        Returns:
            The independent replacement document.
        """
        # Generation must not begin while the original approval is unconfirmed.
        assert events == ["confirm"] * len(answers)
        events.append("capture")
        return {
            "game_seed": 0,
            "num_players": 5,
            "actions": [],
            "value": "new",
            "added": ["G1"],
        }

    monkeypatch.setattr("builtins.input", confirm)
    monkeypatch.setitem(
        sys.modules, "rl.hsm_profiler.capture", SimpleNamespace(capture_game=capture)
    )
    status = command.run(parse_args(arguments)) if direct else command.main(arguments)
    assert status == 0
    assert events == ["confirm"] * len(answers) + ["capture"]
    assert json.loads(path.read_text()) == {
        "game_seed": 0,
        "num_players": 5,
        "actions": [],
        "value": "new",
        "added": ["G1"],
    }


@pytest.mark.parametrize("alias", [False, True])
def test_capture_export_refuses_approved_storage(tmp_path, monkeypatch, capsys, alias):
    """Require approved saves to use the canonical prefix handling.

    Args:
        tmp_path: Temporary stand-in for the protected approval directory.
        monkeypatch: Point path protection at this test's isolated directory.
        capsys: Captured rejection message.
        alias: Whether the destination reaches approved storage through a symlink.
    """
    # An explicit path cannot bypass canonical naming and prefix comparison.
    approved = tmp_path / "approved"
    approved.mkdir()
    monkeypatch.setattr(output, "APPROVED_DIRECTORY", approved)
    directory = approved
    if alias:
        directory = tmp_path / "alias"
        directory.symlink_to(approved, target_is_directory=True)
    monkeypatch.setitem(sys.modules, "rl.hsm_profiler.capture", None)
    assert (
        command.main(
            [
                "--capture-game",
                "--json-output",
                str(directory / "game.json"),
            ]
        )
        == 1
    )
    assert "cannot write into approved storage" in capsys.readouterr().err
    assert list(approved.iterdir()) == []


@pytest.fixture(params=[False, True])
def existing_capture(tmp_path, monkeypatch, request):
    """Prepare an existing approved capture or custom export.

    Args:
        tmp_path: Temporary storage for all generated files.
        monkeypatch: Redirect approved storage away from reviewed games.
        request: Whether this case uses a custom output path.

    Returns:
        The existing path and arguments selecting it.
    """
    # Both destinations exercise the same command and confirmation boundary.
    approved = tmp_path / "approved"
    monkeypatch.setattr(output, "APPROVED_DIRECTORY", approved)
    path = tmp_path / "custom.json" if request.param else approved / "games/0-5.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"game_seed": 0, "num_players": 5, "actions": []}))
    arguments = ["--capture-game"]
    if request.param:
        arguments.extend(["--json-output", str(path)])
    return path, arguments


@pytest.mark.parametrize("answer", ["n", " NO ", "", EOFError, KeyboardInterrupt])
def test_cancelled_capture_never_loads_computation(
    existing_capture, monkeypatch, tmp_path, answer
):
    """Leave every file untouched when the user declines or interrupts.

    Args:
        existing_capture: Existing file and the arguments selecting it.
        monkeypatch: Substitute terminal input and prevent producer imports.
        tmp_path: Temporary tree whose files must remain unchanged.
        answer: Negative input or a terminal interruption exception.
    """
    # Keep exact bytes and directory entries to detect even temporary writes.
    path, arguments = existing_capture
    before = path.read_bytes(), list(tmp_path.rglob("*"))

    def respond(prompt):
        """Return the user's answer or reproduce a disconnected terminal.

        Args:
            prompt: Confirmation message presented to the user.

        Returns:
            The negative response when input is available.

        Raises:
            EOFError: The terminal closes before answering.
            KeyboardInterrupt: The user interrupts confirmation.
        """
        # A closed or interrupted terminal never grants replacement permission.
        if isinstance(answer, type):
            raise answer()
        return answer

    monkeypatch.setattr("builtins.input", respond)
    monkeypatch.setitem(sys.modules, "rl.hsm_profiler.capture", None)
    assert command.main(arguments) == 0
    assert (path.read_bytes(), list(tmp_path.rglob("*"))) == before


def test_capture_defaults_to_an_empty_reviewed_prefix() -> None:
    """Keep empty histories intact when no output or boundary is supplied."""
    # Capture infers boundary zero without changing other workload defaults.
    config = parse_args(["--capture-game", "--preset-actions", ""])
    assert config.turn == 0
    assert config.preset_actions == ()
    assert config.json_output is None
    assert parse_args([]).turn == 0
    assert parse_args(["--inspect-boundary"]).turn == 0


def test_shorter_capture_reports_covering_file_before_generation(
    tmp_path, monkeypatch, capsys
):
    """Reject a covered prefix with a concise error and no computation.

    Args:
        tmp_path: Isolated approved storage.
        monkeypatch: Redirect storage and prevent producer imports.
        capsys: Captured command output.
    """
    # The longer reviewed game already contains every requested action.
    approved = tmp_path / "approved"
    monkeypatch.setattr(output, "APPROVED_DIRECTORY", approved)
    path = approved / "games/0-5-28-7-9.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "game_seed": 0,
                "num_players": 5,
                "actions": [28, 7, 9],
            }
        )
    )
    before = path.read_bytes()
    monkeypatch.setitem(sys.modules, "rl.hsm_profiler.capture", None)

    # Refusal identifies the covering file without changing any existing bytes.
    assert command.main(["--capture-game", "--preset-actions", "28,7"]) == 1
    error = capsys.readouterr().err
    assert str(path) in error and "already contains" in error
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]


def test_failed_capture_creates_no_approved_files(tmp_path, monkeypatch, capsys):
    """Leave storage untouched when semantic generation fails.

    Args:
        tmp_path: Temporary location for approved storage.
        monkeypatch: Replace the semantic producer with a failing calculation.
        capsys: Captured failure explanation.
    """
    # Fail at the producer boundary before output receives a document.
    monkeypatch.setattr(output, "APPROVED_DIRECTORY", tmp_path / "approved")
    monkeypatch.setitem(
        sys.modules,
        "rl.hsm_profiler.capture",
        SimpleNamespace(capture_game=_unexpected_workload),
    )
    assert command.main(["--capture-game"]) == 1
    assert "unrelated workload" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_failed_regeneration_preserves_existing_capture(
    existing_capture, monkeypatch, capsys
):
    """Keep the old approval when a confirmed regeneration fails.

    Args:
        existing_capture: Existing file and the command selecting it.
        monkeypatch: Supply confirmation and a failing semantic producer.
        capsys: Captured command error.
    """
    # Grant replacement permission, then fail before any new document exists.
    path, arguments = existing_capture
    before = path.read_bytes()
    monkeypatch.setattr("builtins.input", _accept_replacement)
    monkeypatch.setitem(
        sys.modules,
        "rl.hsm_profiler.capture",
        SimpleNamespace(capture_game=_unexpected_workload),
    )
    assert command.main(arguments) == 1
    assert "unrelated workload" in capsys.readouterr().err
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]


def _accept_replacement(prompt):
    """Accept a replacement at the real terminal-input boundary.

    Args:
        prompt: Confirmation message from the command.

    Returns:
        An affirmative answer allowing regeneration.
    """
    # Permission is supplied by the test rather than a production bypass flag.
    return "yes"


@pytest.mark.parametrize(
    "arguments",
    [
        ["--all"],
        ["--all", "--inspect-boundary"],
        ["--all", "--time-rollout"],
        ["--all", "--serve", "--socket", "worker.sock"],
        ["--capture-game", "--all", "--seed", "0"],
        ["--capture-game", "--all", "--seed=0"],
        ["--capture-game", "--all", "--num-players", "5"],
        ["--capture-game", "--all", "--game-index", "0"],
        ["--capture-game", "--all", "--turn", "0"],
        ["--capture-game", "--all", "--preset-actions", ""],
        ["--capture-game", "--all", "--num-games", "10"],
        ["--capture-game", "--all", "--json-output", "new.json"],
    ],
)
def test_all_rejects_other_modes_and_explicit_selectors(arguments, capsys):
    """Reject ambiguous batch requests even when a selector equals its default.

    Args:
        arguments: Batch arguments combined with an incompatible option.
        capsys: Captured parser explanation.
    """
    # Explicit coordinates cannot silently narrow or override all saved games.
    with pytest.raises(SystemExit) as failure:
        parse_args(arguments)
    assert failure.value.code == 2
    assert "--all" in capsys.readouterr().err
