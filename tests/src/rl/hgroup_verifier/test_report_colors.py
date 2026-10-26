"""Keep changed evidence red without coloring the surrounding report context."""

import io

import pytest

from rl.hgroup_verifier.command import Diagnostic, GameResult
from rl.hgroup_verifier.comparison import compare_value
from rl.hgroup_verifier.report import print_compact
from tests.src.rl.hgroup_verifier.test_approved_verifier_output import TerminalStream
from tests.src.rl.hgroup_verifier.test_complete_report_output import (
    FILENAMES,
    reviewed_transcript_game,
    transcript_boundary,
)

ERROR_LINES = (
    "Alice card 0 (G5)",
    "Good Touch: {Y5,G5} → {G5}",
    "Play meaning: {Y5,G5} → {G5}",
    "Ready to play: {Y5,G5} → {G5}",
    "Clue 5 to Alice",
    "  Meaning: Play identities {Y5,G5} → {G5}",
    "Alice card 0 (G5)",
    "Good Touch: {Y5,G5} → {G5}",
    "Play meaning: {Y5,G5} → {G5}",
    "Ready to play: {Y5,G5} → {G5}",
    "Clue 5 to Bob",
    "  Meaning: Play identities {G5,W5} → {W5}",
    "Clue Yellow to Cathy",
    "  Bad Touch:",
    "    Side: Card 1 (Y1) yes → no",
    "Added fact: <absent> → true",
    "Removed fact: false → <absent>",
    "Typed fact: 0 → null",
)


def changed_report():
    """Provide the requested differences alongside unfamiliar typed fields.

    Returns:
        Literal report evidence compared through the real comparator.
    """
    # Reuse the agreed transcript's evidence without replaying any approved game.
    game = reviewed_transcript_game(FILENAMES[0])
    result = GameResult(name=FILENAMES[0], game=game)
    for boundary in (39, 40):
        current = transcript_boundary(boundary)
        result.current_boundaries[boundary] = current
        result.differences.extend(
            Diagnostic(mismatch, boundary, current["observer_seat"], current)
            for mismatch in compare_value(
                game["boundaries"][boundary], current, f"boundaries[{boundary}]"
            )
        )

    # New fields must receive the same styling without needing their own renderer.
    result.differences.extend(
        Diagnostic(mismatch)
        for mismatch in compare_value(
            {"removed_fact": False, "typed_fact": 0},
            {"added_fact": True, "typed_fact": None},
        )
    )
    return result


@pytest.mark.parametrize("destination", ("terminal", "redirected", "no_color"))
def test_report_colors_all_difference_text_red(destination, monkeypatch):
    """Color changed headings and values while retaining plain surrounding context.

    Args:
        destination: Terminal, redirected output, or explicit color suppression.
        monkeypatch: Scoped environment controlling NO_COLOR.
    """
    # Exercise the real reporter with only its destination and environment varied.
    monkeypatch.delenv("NO_COLOR", raising=False)
    if destination == "no_color":
        monkeypatch.setenv("NO_COLOR", "1")
    output = io.StringIO() if destination == "redirected" else TerminalStream()
    print_compact(changed_report(), output)
    lines = output.getvalue().splitlines()

    # Every changed record and value is red, including unfamiliar difference kinds.
    if destination == "terminal":
        assert [line[5:-4] for line in lines if line.startswith("\033[31m")] == list(
            ERROR_LINES
        )
        assert all(f"\033[31m{line}\033[0m" in lines for line in ERROR_LINES)
        commands = [line for line in lines if "uv run hanabi-live" in line]
        assert len(commands) == 2
        assert all(
            line.startswith("\033[94m") and line.endswith("\033[0m")
            for line in commands
        )
    else:
        assert "\033[" not in output.getvalue()
        assert all(line in lines for line in ERROR_LINES)
    assert "Card Beliefs" in lines and "Actions" in lines
    assert "Turn 40 (boundary 39), Emily’s turn" in lines
    assert "Turn 41 (boundary 40), Alice’s turn" in lines


@pytest.mark.parametrize("destination", ("terminal", "redirected", "no_color"))
def test_suite_colors_replay_error_details_red(destination, tmp_path, monkeypatch):
    """Use the same red styling for operational error headings and their details.

    Args:
        destination: Terminal, redirected output, or explicit color suppression.
        tmp_path: Isolated virtual corpus directory.
        monkeypatch: Scoped filesystem, replay dependency, and environment changes.
    """
    from rl.hgroup_verifier.command import run_suite
    from tests.src.rl.hgroup_verifier import approved_verifier_test_support as cases

    # Trigger an ordinary replay failure through the suite's existing test boundary.
    monkeypatch.delenv("NO_COLOR", raising=False)
    if destination == "no_color":
        monkeypatch.setenv("NO_COLOR", "1")
    cases.install_memory_game_files(monkeypatch, tmp_path)
    cases.install_fake_replay(monkeypatch)
    cases.write_game(tmp_path, actions=(98,))
    output = io.StringIO() if destination == "redirected" else TerminalStream()
    assert run_suite(tmp_path, stream=output) == 1

    # Error context must stay readable and carry the same styling as differences.
    for line in (
        "ERROR  Replay incomplete",
        "Attempted: Alice — Unavailable action (98)",
        "Last completed boundary: 0",
        "RuntimeError at boundary 0: synthetic engine failure",
    ):
        expected = f"\033[31m{line}\033[0m" if destination == "terminal" else line
        assert expected in output.getvalue().splitlines()
    if destination != "terminal":
        assert "\033[" not in output.getvalue()
