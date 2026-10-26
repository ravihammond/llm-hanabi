"""Keep approved comparison reports concise without hiding changed values."""

import io
import json
from copy import deepcopy
from pathlib import Path

import pytest


def test_suite_identifies_each_game_with_status_metadata_and_filename(
    tmp_path, monkeypatch
):
    """Identify failed and passing games before presenting their evidence.

    Args:
        tmp_path: Isolated virtual corpus directory.
        monkeypatch: Scoped filesystem and replay-boundary substitutions.
    """
    from rl.hgroup_verifier.command import run_suite
    from tests.src.rl.hgroup_verifier import approved_verifier_test_support as cases

    # Keep one changed game and one healthy game visible in a real suite report.
    cases.install_memory_game_files(monkeypatch, tmp_path)
    cases.install_fake_replay(monkeypatch)
    failed = cases.write_game(tmp_path)
    document = json.loads(failed.read_text())
    document["boundaries"][0]["hands"][0]["cards"][0]["grounded"] = ["Y2"]
    failed.write_text(json.dumps(document))
    cases.write_game(tmp_path, seed=1)

    output = io.StringIO()
    assert run_suite(tmp_path, stream=output) == 1

    # Literal headings identify both outcomes without burying either filename.
    text = output.getvalue()
    assert "FAIL · seed 0 · 2 players · 1 difference\n0-2.json\n" in text
    assert "PASS · seed 1 · 2 players · 0 differences\n1-2.json\n" in text


def test_suite_separates_games_and_turns_with_the_agreed_dividers(
    tmp_path, monkeypatch
):
    """Separate game and turn context without indenting the replay command.

    Args:
        tmp_path: Isolated virtual corpus directory.
        monkeypatch: Scoped filesystem and replay-boundary substitutions.
    """
    from rl.hgroup_verifier.command import run_suite
    from tests.src.rl.hgroup_verifier import approved_verifier_test_support as cases

    # A late five-player boundary gives Emily the next turn in the live interface.
    document = {
        **cases.game_identity(cases.FakeRuntime(5, 0)),
        "actions": [5] * 39,
        "boundaries": [cases.boundary(number, 5) for number in range(40)],
    }
    document["boundaries"][39]["hands"][0]["cards"][0]["grounded"] = ["Y2"]
    memory_corpus(monkeypatch, tmp_path, {"late.json": json.dumps(document)})
    cases.install_fake_replay(monkeypatch)

    output = io.StringIO()
    assert run_suite(tmp_path, stream=output) == 1

    # Literal separators and spacing distinguish the game from its changed turn.
    text = output.getvalue()
    assert text.startswith(
        "────────────────────────────────────────────────────────────────────────────────\n"
        "FAIL · seed 0 · 5 players · 1 difference\nlate.json\n"
    )
    assert (
        "\n────────────────────────────────────────\n"
        "Turn 40 (boundary 39), Emily’s turn\n\n"
        "uv run hanabi-live --hsm-profiler --unified --num-players 5 --seed 0 "
        "--preset-actions '5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5'\n\n"
    ) in text


def test_suite_finishes_with_one_concise_summary_without_a_banner(
    tmp_path, monkeypatch
):
    """Summarize six games and nine differences without an extra category footer.

    Args:
        tmp_path: Isolated virtual corpus directory.
        monkeypatch: Scoped filesystem and replay-boundary substitutions.
    """
    from rl.hgroup_verifier.command import run_suite
    from tests.src.rl.hgroup_verifier import approved_verifier_test_support as cases

    # Nine extra literal expectations make one game fail while five others pass.
    cases.install_memory_game_files(monkeypatch, tmp_path)
    cases.install_fake_replay(monkeypatch)
    failed = cases.write_game(tmp_path)
    document = json.loads(failed.read_text())
    document.update({f"retired_fact_{number}": True for number in range(9)})
    failed.write_text(json.dumps(document))
    for seed in range(1, 6):
        cases.write_game(tmp_path, seed=seed)

    output = io.StringIO()
    assert run_suite(tmp_path, stream=output) == 1

    # The only footer is the requested outcome with complete game and error totals.
    text = output.getvalue()
    assert text.splitlines()[-1] == (
        "FAIL  5 games passed · 1 failed · 9 differences · 0 replay errors"
    )
    assert "H-Group verification" not in text
    assert "0 added ·" not in text
    assert text.count("PASS · seed") == 5


def test_cli_exposes_one_report_format_and_rejects_the_removed_option(capsys):
    """Keep standard help without offering or accepting the old verbose option.

    Args:
        capsys: Capture argparse help and unsupported-option diagnostics.
    """
    from rl.hgroup_verifier.command import main

    # Help advertises only the supported entry point and exits without replaying.
    with pytest.raises(SystemExit) as help_exit:
        main(["--help"])
    assert help_exit.value.code == 0
    help_text = capsys.readouterr().out
    assert "--verbose" not in help_text
    assert "--ignore-fields FIELD [FIELD ...]" in help_text

    # An obsolete flag receives argparse's ordinary unsupported-argument response.
    with pytest.raises(SystemExit) as invalid_exit:
        main(["--verbose"])
    assert invalid_exit.value.code == 2
    assert "unrecognized arguments: --verbose" in capsys.readouterr().err

    # A field exclusion needs a name; a bare flag must not silently do nothing.
    with pytest.raises(SystemExit) as empty_exit:
        main(["--ignore-fields"])
    assert empty_exit.value.code == 2
    assert "expected at least one argument" in capsys.readouterr().err


@pytest.mark.parametrize("scenario", ["ignored", "repeated", "unignored", "error"])
def test_cli_excludes_fields_from_reports_and_verdicts(
    tmp_path, monkeypatch, capsys, scenario
):
    """Ignore selected facts while keeping other failures visible through the CLI.

    Args:
        tmp_path: Isolated virtual corpus directory.
        monkeypatch: Scoped filesystem and replay substitutions.
        capsys: Captured command output.
        scenario: Exclusions alone, repeated flags, another difference, or replay error.
    """
    from rl.hgroup_verifier import command
    from tests.src.rl.hgroup_verifier import approved_verifier_test_support as cases

    # Give the real command a virtual game with three deliberately different fields.
    cases.install_memory_game_files(monkeypatch, tmp_path)
    cases.install_fake_replay(monkeypatch)
    monkeypatch.setattr(command, "GAMES_DIRECTORY", tmp_path)
    path = cases.write_game(tmp_path, actions=(98 if scenario == "error" else 5,))
    document = json.loads(path.read_text())
    card = document["boundaries"][0]["hands"][0]["cards"][0]
    card["meanings"].update(trash=["W2"], duplicated=["W2"])
    card["note_identities"] = []
    if scenario == "unignored":
        card["grounded"] = ["Y2"]
    path.write_text(json.dumps(document))
    original = path.read_bytes()

    # The ordinary command stays strict; exclusions affect both output and status.
    assert command.main([]) == 1
    assert "Note identities:" in capsys.readouterr().out
    flags = ["--ignore-fields", "trash", "duplicated", "note_identities"]
    if scenario == "repeated":
        flags.insert(2, "--ignore-fields")
    assert command.main(flags) == (scenario in ("unignored", "error"))
    text = capsys.readouterr().out
    assert ("1 difference" if scenario == "unignored" else "0 differences") in text
    assert ("1 replay errors" if scenario == "error" else "0 replay errors") in text
    assert ("1 games passed" in text) == (scenario in ("ignored", "repeated"))
    assert "Trash:" not in text
    assert "Duplicated:" not in text
    assert "Note identities:" not in text
    assert ("Alice card 0" in text) == (scenario == "unignored")
    assert path.read_bytes() == original


def _action_report_result(action_ids, num_players=5):
    """Build comparison evidence without replaying or writing an approved game.

    Args:
        action_ids: Canonical IDs in their original catalogue array order.
        num_players: Number of players determining the action geometry.

    Returns:
        A result containing one changed verdict for each candidate action.
    """
    from rl.hgroup_verifier.command import Diagnostic, GameResult
    from rl.hgroup_verifier.comparison import compare_value

    # Keep array positions separate from IDs so ordering cannot rewrite paths.
    approved = {
        "observer_seat": 1,
        "actions": [
            {"action_id": action_id, "legal": False, "follows": False}
            for action_id in action_ids
        ],
    }
    current = deepcopy(approved)
    for action in current["actions"]:
        action["follows"] = True

    # Supply ordinary report inputs, with comparison performed by the real comparator.
    return GameResult(
        name="ordering.json",
        game={
            "num_players": num_players,
            "game_seed": 0,
            "actions": [0],
            "boundaries": [{}, approved],
        },
        current_boundaries={1: current},
        differences=[
            Diagnostic(mismatch, boundary=1, observer=1, context=current)
            for mismatch in compare_value(approved, current, "boundaries[1]")
        ],
    )


def test_compact_report_places_the_command_beneath_its_boundary_heading():
    """Open the differing boundary without playing an inspected candidate."""
    from rl.hgroup_verifier.report import print_compact

    # Two changed candidates share one boundary after the first recorded action.
    result = _action_report_result([14, 25])
    result.game.update(game_seed=13, actions=[28, 7, 9])
    original = deepcopy(result)
    output = io.StringIO()
    print_compact(result, output)

    # The command follows its boundary heading and uses the recorded metadata.
    command = (
        "uv run hanabi-live --hsm-profiler --unified --num-players 5 "
        "--seed 13 --preset-actions '28'"
    )
    text = output.getvalue()
    assert text.splitlines()[1:6] == [
        "────────────────────────────────────────",
        "Turn 2 (boundary 1), Bob’s turn",
        "",
        command,
        "",
    ]
    assert text.count("uv run hanabi-live") == 1
    assert text.count("  Follows: no → yes") == 2
    assert result == original


@pytest.mark.parametrize("destination", ["terminal", "redirected", "no_color"])
def test_live_replay_commands_are_light_blue_on_terminals(destination, monkeypatch):
    """Highlight live commands while preserving plain output when requested.

    Args:
        destination: Terminal, redirected output, or a terminal with NO_COLOR set.
        monkeypatch: Scoped environment changes controlling terminal styling.
    """
    from rl.hgroup_verifier.report import print_compact

    # Use the same boundary for each destination so only its presentation changes.
    monkeypatch.delenv("NO_COLOR", raising=False)
    if destination == "no_color":
        monkeypatch.setenv("NO_COLOR", "1")
    output = io.StringIO() if destination == "redirected" else TerminalStream()
    result = _action_report_result([14])
    print_compact(result, output)

    # Light blue surrounds the complete command without changing its copyable text.
    command = (
        "uv run hanabi-live --hsm-profiler --unified --num-players 5 "
        "--seed 0 --preset-actions '0'"
    )
    expected = f"\033[94m{command}\033[0m" if destination == "terminal" else command
    lines = output.getvalue().splitlines()
    assert [line for line in lines if "uv run hanabi-live" in line] == [expected]


def test_compact_report_groups_clues_in_recipient_turn_order():
    """Keep each recipient's colour and rank clues together by canonical action."""
    from rl.hgroup_verifier.report import print_compact

    # Bob's Donald and Alice clues reproduce the reported ordering problem.
    result = _action_report_result([14, 25, 33, 43])
    original = deepcopy(result)
    output = io.StringIO()
    print_compact(result, output)

    # Assert literal user-visible labels in the independently worked display order.
    text = output.getvalue()
    headers = [line for line in text.splitlines() if line.startswith("Clue ")]
    assert headers == [
        "Clue Yellow to Donald",
        "Clue 1 to Donald",
        "Clue Green to Alice",
        "Clue 1 to Alice",
    ]
    assert text.count("  Follows: no → yes") == 4
    assert result == original


def test_report_does_not_truncate_an_unreproducible_boundary():
    """Explain unavailable history instead of opening the wrong turn."""
    from rl.hgroup_verifier.report import print_compact

    # Boundary one exists in the expectations, but its required action is absent.
    result = _action_report_result([14])
    result.game["actions"] = []
    output = io.StringIO()
    print_compact(result, output)

    # The explanation belongs to its boundary and never invents a shorter prefix.
    text = output.getvalue()
    message = "Reproduction unavailable: boundary exceeds the recorded prefix."
    assert (
        text.index("Turn 2 (boundary 1)") < text.index(message) < text.index("Follows:")
    )
    assert "uv run hanabi-live" not in text
    assert "uv run hsm-profiler" not in text


def test_report_places_each_command_with_its_own_boundary_differences():
    """Keep each prefix beside its differences even when boundaries arrive unsorted."""
    from rl.hgroup_verifier.command import Diagnostic
    from rl.hgroup_verifier.comparison import compare_value
    from rl.hgroup_verifier.report import print_compact

    # List two later differences first, then opening differences and a header fact.
    result = _action_report_result([14, 25])
    result.game["actions"] = [28]
    opening = deepcopy(result.game["boundaries"][1])
    opening["observer_seat"] = 0
    current = deepcopy(result.current_boundaries[1])
    current["observer_seat"] = 0
    result.game["boundaries"][0] = opening
    result.current_boundaries[0] = current
    result.differences.extend(
        Diagnostic(mismatch, boundary=0, observer=0, context=current)
        for mismatch in compare_value(opening, current, "boundaries[0]")
    )
    result.differences.append(Diagnostic(next(compare_value(0, 1, "seat_order[0]"))))
    original = deepcopy(result)

    # Redirected output keeps each complete shell command on its own plain line.
    output = io.StringIO()
    print_compact(result, output)
    lines = output.getvalue().splitlines()
    command = "uv run hanabi-live --hsm-profiler --unified --num-players 5 --seed 0 "
    first_command = lines.index(command + "--preset-actions '28'")
    second_command = lines.index(command + "--preset-actions ''")
    first_heading = next(
        i for i, line in enumerate(lines) if line.startswith("Turn 2 (boundary 1)")
    )
    second_heading = next(
        i for i, line in enumerate(lines) if line.startswith("Turn 1 (boundary 0)")
    )
    differences = [i for i, line in enumerate(lines) if line.startswith("  Follows:")]
    assert first_heading < first_command < differences[0] < second_heading
    assert second_heading < second_command < differences[2]
    assert sum("uv run hanabi-live" in line for line in lines) == 2
    assert result == original


@pytest.mark.parametrize("outcome", ["pass", "error", "header_difference"])
def test_report_omits_commands_without_a_differing_boundary(outcome):
    """Avoid inventing a turn for passes, replay errors, or layout differences.

    Args:
        outcome: Verification outcome without any boundary-specific difference.
    """
    from rl.hgroup_verifier.command import Diagnostic, GameResult
    from rl.hgroup_verifier.comparison import compare_value
    from rl.hgroup_verifier.report import print_compact

    # Missing game metadata is legitimate when verification cannot read a document.
    result = GameResult(name="unavailable.json")
    if outcome == "error":
        result.error = "Invalid JSON"
    elif outcome == "header_difference":
        result.differences = [Diagnostic(next(compare_value(0, 1, "seat_order[0]")))]

    # Only known differing boundaries justify a replay command in the report.
    output = io.StringIO()
    print_compact(result, output)
    text = output.getvalue()
    assert "Replay boundary" not in text
    assert "uv run" not in text
    if outcome == "header_difference":
        assert "Seat order · item 0: 0 → 1" in text


ACTION_ORDER_CASES = [
    (
        2,
        [15, 10, 5, 0],
        ["Discard card 0", "Play card 0", "Clue Red to Alice", "Clue 1 to Alice"],
    ),
    (
        3,
        [25, 20, 15, 10, 5, 0],
        [
            "Discard card 0",
            "Play card 0",
            "Clue Red to Cathy",
            "Clue 1 to Cathy",
            "Clue Red to Alice",
            "Clue 1 to Alice",
        ],
    ),
    (
        4,
        [33, 28, 23, 18, 13, 8, 4, 0],
        [
            "Discard card 0",
            "Play card 0",
            "Clue Red to Cathy",
            "Clue 1 to Cathy",
            "Clue Red to Donald",
            "Clue 1 to Donald",
            "Clue Red to Alice",
            "Clue 1 to Alice",
        ],
    ),
    (
        5,
        [47, 43, 33, 28, 27, 25, 17, 14, 8, 7, 4, 3, 0],
        [
            "Discard card 0",
            "Discard card 3",
            "Play card 0",
            "Play card 3",
            "Clue Red to Cathy",
            "Clue 1 to Cathy",
            "Clue Yellow to Donald",
            "Clue Blue to Donald",
            "Clue 1 to Donald",
            "Clue Green to Alice",
            "Clue Blue to Alice",
            "Clue 1 to Alice",
            "Clue 5 to Alice",
        ],
    ),
]


@pytest.mark.parametrize(
    "num_players, action_ids, expected_headings", ACTION_ORDER_CASES
)
def test_report_orders_card_actions_before_each_recipients_clues(
    num_players, action_ids, expected_headings
):
    """Keep slot, recipient, colour and rank order for every standard game size.

    Args:
        num_players: Standard game size under test.
        action_ids: Deliberately reversed canonical action IDs.
        expected_headings: Worked display order of the canonical action descriptions.
    """
    from rl.hgroup_verifier.report import print_compact

    # Reversed inputs expose every ordering level without relying on snapshot order.
    result = _action_report_result(action_ids, num_players)
    output = io.StringIO()
    print_compact(result, output)

    # Literal expected headings specify discard, play, then recipient clue order.
    assert [
        line
        for line in output.getvalue().splitlines()
        if line.startswith(("Discard ", "Play ", "Clue "))
    ] == expected_headings


def test_report_order_preserves_unavailable_actions_and_boundary_facts():
    """Retain malformed, NOOP and removed records after the boundary facts."""
    from rl.hgroup_verifier.command import Diagnostic
    from rl.hgroup_verifier.comparison import compare_value
    from rl.hgroup_verifier.report import print_compact

    # Mix sortable clues with unavailable identities and a removed current record.
    result = _action_report_result([43, None, 14, 48, 33, 25])
    approved = result.game["boundaries"][1]
    current = result.current_boundaries[1]
    approved["board"] = {"clue_tokens": 7}
    current["board"] = {"clue_tokens": 6}
    current["actions"][2]["legal"] = True
    current["actions"].pop()
    result.differences = [
        Diagnostic(mismatch, boundary=1, observer=1, context=current)
        for mismatch in compare_value(approved, current, "boundaries[1]")
    ]
    result.differences.insert(1, result.differences.pop())
    original_differences = list(result.differences)
    output = io.StringIO()
    print_compact(result, output)

    # Boundary facts precede the action section, whose literal evidence stays complete.
    text = output.getvalue()
    assert [
        line for line in text.splitlines() if line.startswith(("Clue ", "Unavailable"))
    ] == [
        "Clue Yellow to Donald",
        "Unavailable action (None)",
        "Clue 1 to Donald",
        "Unavailable action (48)",
        "Clue Green to Alice",
        "Clue 1 to Alice",
    ]
    assert (
        text.index("Board · Clue tokens")
        < text.index("\nActions\n")
        < text.index("Clue Yellow to Donald")
    )
    assert "Unavailable action (48)" in text
    assert "Clue Green to Alice" in text
    assert "<absent>" in text
    rows = [line for line in text.splitlines() if " → " in line]
    assert len(rows) == 8
    assert "Board · Clue tokens" in rows[0]
    assert "Follows" in rows[1] and "Legal" in rows[2]
    assert result.differences == original_differences


def memory_corpus(monkeypatch, directory, documents):
    """Supply approved source bytes at the filesystem boundary without JSON writes.

    Args:
        monkeypatch: Pytest fixture restoring the controlled filesystem or environment substitutions.
        directory: Directory whose JSON entries are supplied in memory.
        documents: Mapping from virtual filenames to their literal JSON source text.
    """

    # Keep the supplied documents in memory and intercept only their normal read and
    # discovery calls.
    contents = {directory / name: text for name, text in documents.items()}
    original_open, original_glob = Path.open, Path.glob

    def open_source(path, mode="r", *args, **kwargs):
        """Open controlled approvals read-only and pass other filesystem reads through.

        Args:
            path: Path requested through the substituted filesystem method.
            mode: Read mode requested by the caller.
            *args: Additional positional arguments accepted by the substituted interface.
            **kwargs: Additional keyword arguments accepted by the substituted interface.

        Returns:
            Read-only text stream for the requested virtual or real source.
        """

        # Serve controlled approval text from memory and delegate unrelated reads
        # unchanged.
        if path in contents:
            assert mode == "r"
            return io.StringIO(contents[path])
        return original_open(path, mode, *args, **kwargs)

    def discover(path, pattern):
        """Discover the in-memory corpus through the normal directory interface.

        Args:
            path: Path requested through the substituted filesystem method.
            pattern: Discovery pattern passed to the directory interface.

        Returns:
            Iterator over virtual corpus paths or the original directory matches.
        """

        # Expose virtual corpus entries only for the controlled directory.
        return iter(contents) if path == directory else original_glob(path, pattern)

    monkeypatch.setattr(Path, "open", open_source)
    monkeypatch.setattr(Path, "glob", discover)


class TerminalStream(io.StringIO):
    """Capture output while advertising ordinary terminal color support."""

    def isatty(self) -> bool:
        """Identify this stream as a color-capable terminal.

        Returns:
            True so the public reporter exercises its terminal presentation.
        """
        # Only the destination changes; all verification decisions remain real.
        return True


def test_normal_output_preserves_the_end_of_a_changed_deck(tmp_path, monkeypatch):
    """Show every card in a changed Deck Order even in the normal report.

    Args:
        tmp_path: Isolated approved-data stand-in.
        monkeypatch: Supply the read-only corpus at the filesystem boundary.
    """
    from rl.hgroup_verifier import command as verify
    from tests.src.rl.hgroup_verifier import approved_verifier_test_support as cases

    # A long deck mismatch must not hide the last reviewed identity behind ellipses.
    cases.install_memory_game_files(monkeypatch, tmp_path)
    cases.install_fake_replay(monkeypatch)
    path = cases.write_game(tmp_path)
    document = json.loads(path.read_text())
    document["deck_order"] = ["R1"] * 49 + ["B5"]
    document["literal_text"] = 'two  spaces and "quotes" ' * 12
    path.write_text(json.dumps(document))
    output = io.StringIO()
    assert verify.run_suite(tmp_path, stream=output) == 1
    assert json.dumps(document["deck_order"]) in " ".join(output.getvalue().split())
    assert json.dumps(document["literal_text"]) in output.getvalue()
    assert "\033[" not in output.getvalue()
