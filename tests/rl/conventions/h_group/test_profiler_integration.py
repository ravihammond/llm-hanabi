# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check profiler replay, action reports, and terminal output.

Inspect fixed game histories and compare the resulting actions, explanations,
and timing fields. Exercise the installed command and terminal renderer with
controlled streams and environment settings.
"""

from __future__ import annotations

import dataclasses
import io
import re
import sys

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from rl import game_seed
from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group.profiler import boundary_inspection
from rl.conventions.h_group.profiler import command
from rl.conventions.h_group.profiler import compilation
from rl.conventions.h_group.profiler import configuration
from rl.conventions.h_group.profiler import report_text
from rl.conventions.h_group.profiler import rollout_timing
from rl.conventions.h_group.profiler import terminal
from tests.rl.conventions.h_group import (
    profiler_test_support as profiler_cases,
)


class _FakeTerminal(io.StringIO):
    """Provide an in-memory stream with a chosen terminal flag.

    Store output in a string buffer and report the requested terminal
    capability. Refuse file-descriptor access so rendering tests use the
    fallback terminal width.
    """

    def __init__(self, *, tty: bool) -> None:
        """Initialize the output buffer and terminal flag.

        Create the underlying string buffer and save the chosen terminal
        capability. Let rendering tests select terminal behavior without opening
        a real terminal.

        Args:
            tty: Whether isatty reports that this stream is a terminal.
        """

        # Initialize the captured output before retaining the requested terminal mode.
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        """Return the configured terminal flag.

        Read the flag saved when the fake stream was created. Let the renderer
        use this value when deciding whether terminal formatting is available.

        Returns:
            Whether this stream should be treated as a terminal.
        """

        # Expose the terminal mode selected by this fixture.
        return self._tty

    def fileno(self) -> int:
        """Reject file-descriptor access for the fake terminal.

        Raise an error whenever the renderer asks for a file descriptor.
        Exercise its portable width fallback because the string buffer has no
        terminal descriptor.

        Raises:
            OSError: Always, because this in-memory stream has no file
                descriptor.
        """

        # Reject descriptor access so callers use the fixture’s buffered output.
        raise OSError("no file descriptor")


_TERMINAL_REPORT = """HANABI CONVENTION PROFILER

RUN CONTEXT
───────────
Observer: Alice — seat 0 — Player 2

BELIEF
──────
Hand: Alice
Card 0 (R1):
  Grounded: R1,Y2,G3,W4,B5,R2,Y3,G4,W5,B1,R3,Y4,G5,W1,B2
  Clued ✓

ACTIONS
───────
Actor: Alice

Clue Green to Bob (10)  ✓ FOLLOWS
  Checks: Good Touch ✓, Good Touch Focus ✓, Save Principle ✗

TECHNICAL APPENDIX
──────────────────
HSM catalogue calls: 1
"""


def test_rollout_batch_width_cycles_committed_games_for_scale_checks() -> None:
    """Check that a wider rollout repeats corpus games in order.

    Validate a two-game corpus with a requested batch width of five. Compare
    both the repeated seeds and the repeated action histories to ensure they
    stay paired.
    """

    # Increase the rollout width and compare each repeated game with its original corpus
    # position.
    games = rollout_timing._validate_corpus(
        [[1, 2], [3]], num_players=2, num_games=5
    )

    assert [game["game_seed"] for game in games] == [0, 1, 0, 1, 0]
    assert [game["actions"] for game in games] == [
        [1, 2],
        [3],
        [1, 2],
        [3],
        [1, 2],
    ]


@pytest.mark.parametrize(
    "seed,num_games,expected",
    [(9, 1, [9]), (4, 3, [4, 5, 6]), (9, 3, [9, 0, 1])],
)
def test_rollout_seed_selects_matching_corpus_histories(
    seed: int, num_games: int, expected: list[int]
) -> None:
    """Keep selected seeds paired with their histories, including wraparound.

    Args:
        seed: Starting corpus seed.
        num_games: Requested batch width.
        expected: Expected seeds in batch order.
    """

    # Select a seed and check that wrapped batch entries keep the corresponding action
    # histories.
    document = [[index] for index in range(10)]
    games = rollout_timing._validate_corpus(document, 5, num_games, seed)

    assert games == [
        {"game_seed": index, "actions": document[index]} for index in expected
    ]


@pytest.mark.parametrize("seed", [-1, 10])
def test_rollout_rejects_unavailable_starting_seed(seed: int) -> None:
    """Reject a starting seed instead of silently selecting a different game.

    Args:
        seed: Seed outside the corpus.
    """

    # Request a missing starting seed and require the explicit rejection.
    with pytest.raises(ValueError, match=f"no Game Seed {seed}"):
        rollout_timing._validate_corpus(
            [[index] for index in range(10)], 5, 1, seed
        )


@pytest.mark.jax
def test_seed_zero_names_follow_physical_seats_not_shuffled_roster() -> None:
    """Check physical player names in the opening report.

    Inspect the seed-zero opening and compare its player names, actor seat,
    shuffled roster, and printed hand headings. Require clue targets to use the
    other four physical player names.
    """

    # Inspect the opening report and compare player names with physical seats.
    report = boundary_inspection.inspect_boundary(
        profiler_cases.boundary_config()
    )
    output = report_text.render_boundary(report)

    assert report.player_names_by_seat == (
        "Alice",
        "Bob",
        "Cathy",
        "Donald",
        "Emily",
    )
    assert report.acting_seat == 0
    assert report.acting_roster_player == 2
    assert report.game_state_rows[5::5] == (
        "Alice — Player 2 seat 0 <- current player",
        "Bob — Player 3 seat 1",
        "Cathy — Player 1 seat 2",
        "Donald — Player 0 seat 3",
        "Emily — Player 4 seat 4",
    )
    assert "Perspective: Alice" in output
    clue_targets = {
        action["description"].rsplit(" to ", maxsplit=1)[1]
        for action in report.actions
        if action["description"].startswith("Clue ")
    }
    assert clue_targets == {"Bob", "Cathy", "Donald", "Emily"}


@pytest.mark.jax
def test_boundary_prefix_compiles_selected_step_once_and_reuses_it(
    monkeypatch,
) -> None:
    """Check compiler reuse while replaying a two-action history.

    Wrap selected-step compilation and catalogue evaluation to record calls
    while preserving their results. Inspect actions 28 and 7, then check
    compilation and execution counts, catalogue shapes, and the states passed
    between steps.

    Args:
        monkeypatch: Pytest fixture used to wrap the production compiler entry
            points.
    """

    # Record compilation and execution across both actions before checking reuse.
    compile_count = 0
    execution_count = 0
    catalogue_count = 0
    inputs = []
    outputs = []
    catalogue_shapes = []
    compile_selected_step = compilation.compile_selected_step
    compile_catalogue = boundary_inspection.compile_and_run_catalogue

    def tracked_compile(*args, **kwargs):
        """Count compilation and wrap the resulting selected step.

        Args:
            *args: Positional arguments for the saved compiler.
            **kwargs: Keyword arguments for the saved compiler.

        Returns:
            The real selected step with input/output recording.
        """
        # Preserve compilation and record each use of its resulting executable.
        nonlocal compile_count
        compile_count += 1
        selected_step = compile_selected_step(*args, **kwargs)

        def tracked_step(*step_args, **step_kwargs):
            """Record one selected-step call and return its result.

            Args:
                *step_args: Selected-step inputs, starting with its three states.
                **step_kwargs: Keyword arguments for the compiled step.

            Returns:
                The unchanged result from the compiled selected step.
            """
            # The next call must receive the convention state this one produced.
            nonlocal execution_count
            execution_count += 1
            inputs.append(step_args[:3])
            result = selected_step(*step_args, **step_kwargs)
            outputs.append(result.next_state)
            return result

        return tracked_step

    def tracked_catalogue(*args, **kwargs):
        """Record one catalogue evaluation and its full legality shape.

        Args:
            *args: Catalogue inputs, with authority legality at index three.
            **kwargs: Keyword arguments for the saved catalogue function.

        Returns:
            The unchanged profiled result, timings, and compiled callable.
        """
        # The compiled catalogue now owns its action IDs; only legality crosses.
        nonlocal catalogue_count
        catalogue_count += 1
        catalogue_shapes.append(args[3].shape)
        return compile_catalogue(*args, **kwargs)

    monkeypatch.setattr(compilation, "compile_selected_step", tracked_compile)
    monkeypatch.setattr(
        boundary_inspection, "compile_and_run_catalogue", tracked_catalogue
    )
    report = boundary_inspection.inspect_boundary(
        dataclasses.replace(
            profiler_cases.boundary_config(),
            turn=2,
            preset_actions=(28, 7),
        )
    )

    assert compile_count == 1
    assert execution_count == 2
    assert catalogue_count == 1
    assert catalogue_shapes == [(1, 49)]
    _assert_prefix_transitions(inputs, outputs, report)


@pytest.mark.jax
def test_compiled_prefix_replay_matches_direct_selected_step() -> None:
    """Check that compiled and direct replay produce equal states.

    Reset the same five-player game and replay action 28 with the same runtime
    key through both paths. Compare every array in the returned state trees for
    exact equality.
    """

    # Replay the prefix through both paths and compare the resulting state fields.

    environment = jaxmarl.make("hanabi", num_agents=5)
    _, authority = environment.reset(game_seed.key_from_game_seed(0))
    topology = game_topology.Topology.standard(5)
    machine = h_group.HSM(topology)
    batched_authority = jax.tree.map(lambda value: value[None], authority)
    state = machine.initialize(batched_authority)
    compiled = compilation.compile_selected_step(
        machine, state, batched_authority
    )
    arguments = (
        environment,
        authority,
        state,
        (28,),
        game_seed.runtime_key_from_game_seed(0),
    )
    compiled_result = boundary_inspection.replay_prefix(
        arguments[0], compiled, *arguments[1:]
    )
    direct_result = boundary_inspection.replay_prefix(
        arguments[0], machine.step_selected, *arguments[1:]
    )

    assert all(
        jnp.array_equal(observed, expected)
        for observed, expected in zip(
            jax.tree.leaves(compiled_result), jax.tree.leaves(direct_result)
        )
    )


@pytest.mark.jax
def test_rich_profile_evidence_reduces_to_narrow_headers_in_one_call() -> None:
    """Check action headers against their detailed rule evidence.

    Inspect the opening report and require one catalogue HSM call. Compare each
    action's follow and violation flags with its eight rule flags, and check
    that all detailed evidence fields are present.
    """

    # Request detailed evidence and compare its reduced verdicts with the action
    # headers.
    report = boundary_inspection.inspect_boundary(
        profiler_cases.boundary_config()
    )

    assert report.hsm_call_count == 1
    for action in report.actions:
        rule_follows = action["rule_follows"]
        rule_violations = action["rule_violations"]
        assert len(rule_follows) == 8
        assert len(rule_violations) == 8
        assert action["violations"] is any(rule_violations)
        assert action["follows"] is (
            any(rule_follows) and not any(rule_violations)
        )
        for field in (
            "known_trash",
            "chop",
            "focus_card_id",
            "focus_slot",
            "direct_route",
            "prompt_route",
            "finesse_route",
            "good_touch",
            "save_principle",
            "play_meaning",
            "five_save_meaning",
            "two_save_meaning",
            "critical_save_meaning",
            "capacity_overflow",
        ):
            assert field in action


def _assert_discard_breakdown(actions: dict) -> None:
    """Check the sections and fact labels for discard actions.

    Read the first discard's target and checks and compare their fact labels.
    Require the same two section headings on all four discard actions.

    Args:
        actions: Mapping from legal action IDs to the action reports being
            checked.
    """

    # Inspect each discard explanation for its required sections and fact labels.
    assert tuple(row["heading"] for row in actions[0]["explanations"]) == (
        "Target",
        "Checks",
    )
    assert tuple(
        fact["label"]
        for row in actions[0]["explanations"]
        for fact in row["facts"]
    ) == (
        "Known trash",
        "Chop",
        "Trash before chop",
        "Early game",
        "Actions available",
    )
    assert all(
        tuple(row["heading"] for row in actions[action_id]["explanations"])
        == ("Target", "Checks")
        for action_id in range(4)
    )


@pytest.mark.jax
def test_actions_restore_discard_play_and_clue_breakdowns() -> None:
    """Check explanations for discards, plays, and clues.

    Inspect the boundary after the opening rank-one clue and compare the
    sections on each action kind. Check the clue focus and confirm that the same
    explanations appear in the printed report.
    """

    # Render all action families and inspect the restored explanations for each family.
    report = boundary_inspection.inspect_boundary(
        dataclasses.replace(
            profiler_cases.boundary_config(),
            turn=1,
            preset_actions=(28,),
        )
    )
    actions = {action["action_id"]: action for action in report.actions}
    output = report_text.render_boundary(report)

    _assert_discard_breakdown(actions)
    assert tuple(row["heading"] for row in actions[4]["explanations"]) == (
        "Meaning",
        "Checks",
    )
    assert tuple(
        fact["label"] for fact in actions[4]["explanations"][0]["facts"]
    ) == (
        "Direct",
        "Prompt",
        "Finesse",
        "Good Touch",
    )
    assert all(
        tuple(row["heading"] for row in actions[action_id]["explanations"])
        == ("Meaning", "Checks")
        for action_id in range(4, 8)
    )
    assert tuple(row["heading"] for row in actions[8]["explanations"]) == (
        "Focus",
        "Meaning",
        "Play via",
        "Checks",
    )
    assert actions[8]["explanations"][0]["facts"] == ({"label": "Card 0 (R4)"},)
    _assert_action_breakdown_text(output, report)


@pytest.mark.jax
def test_reset_boundary_unsupported_plays_are_violations() -> None:
    """Check that opening plays lack a convention to follow.

    Inspect the four legal play actions at the seed-zero opening. Require each
    action to have a false follow flag and a true violation flag.
    """

    # Inspect opening play candidates and require violations when no convention supports
    # them.
    report = boundary_inspection.inspect_boundary(
        profiler_cases.boundary_config()
    )
    actions = {action["action_id"]: action for action in report.actions}

    for action_id in range(4, 8):
        assert actions[action_id]["follows"] is False
        assert actions[action_id]["violations"] is True


@pytest.mark.jax
def test_seed_zero_action_29_is_unique_two_save() -> None:
    """Check the opening rank-two clue as a two Save.

    Inspect action 29 and compare its yellow-two focus, Save checks, and overall
    follow result. Require no Play route or overflow, then check the printed
    clue and explanation details.
    """

    # Locate the opening rank-two clue and inspect its unique Save explanation.
    report = boundary_inspection.inspect_boundary(
        profiler_cases.boundary_config()
    )
    action = next(item for item in report.actions if item["action_id"] == 29)

    assert action["focus_slot"] == 0
    assert action["explanations"][0]["facts"] == ({"label": "Card 0 (Y2)"},)
    assert action["play_meaning"] is False
    assert action["direct_route"] is False
    assert action["prompt_route"] is False
    assert action["finesse_route"] is False
    assert action["good_touch"] is True
    assert action["two_save_meaning"] is True
    assert action["save_principle"] is True
    assert action["follows"] is True
    assert action["violations"] is False
    assert action["capacity_overflow"] is False

    output = report_text.render_boundary(report)
    assert "Clue 2 to Bob (29)  ✓ FOLLOWS" in output
    assert "  Meaning: Play ✗, 5 Save ✗, 2 Save ✓, Critical Save ✗" in output
    assert "  Checks: Good Touch ✓, Good Touch Focus ✓, Save Principle ✓" in output


@pytest.mark.jax
def test_following_play_blocks_later_early_game_chop_discard() -> None:
    """Check that the clued play blocks an early chop discard.

    Replay the opening rank-one clue and inspect Bob's first discard. Keep its
    Trash-before-chop check, public phase, and action availability true while
    requiring a violation because a following play is available.
    """

    # Advance to the clued play and check that the later Chop remains blocked.
    config = dataclasses.replace(
        profiler_cases.boundary_config(), turn=1, preset_actions=(28,)
    )
    discard = next(
        action
        for action in boundary_inspection.inspect_boundary(config).actions
        if action["action_id"] == 0
    )
    checks = discard["explanations"][1]["facts"]

    assert {fact["label"]: fact["established"] for fact in checks} == {
        "Trash before chop": True,
        "Early game": True,
        "Actions available": True,
    }
    assert discard["follows"] is False
    assert discard["violations"] is True


@pytest.mark.jax
def test_prompt_clues_require_actor_known_prerequisites() -> None:
    """Check that uncertain prerequisite cards do not enable Prompts.

    Replay the opening rank-one clue and inspect three later clue actions.
    Require their Prompt, Play, and follow flags to remain false and their
    violation flags to be true.
    """

    # Compare Prompt candidates with the actor’s prerequisite knowledge before accepting
    # support.
    config = dataclasses.replace(
        profiler_cases.boundary_config(), turn=1, preset_actions=(28,)
    )
    actions = {
        action["action_id"]: action
        for action in boundary_inspection.inspect_boundary(config).actions
    }

    for action_id in (11, 29, 34):
        action = actions[action_id]
        assert action["prompt_route"] is False
        assert action["play_meaning"] is False
        assert action["follows"] is False
        assert action["violations"] is True


@pytest.mark.jax
def test_actions_are_recipient_major_with_group_separators() -> None:
    """Check action order and blank lines between recipient groups.

    Build the expected legal-action order with discards, plays, then color and
    rank clues for each recipient. Compare the report IDs and require printed
    blank separators exactly where the action group changes.
    """

    # Read the rendered action rows in order and check recipient groups and separators.
    report = boundary_inspection.inspect_boundary(
        profiler_cases.boundary_config()
    )
    action_ids = {action["action_id"] for action in report.actions}
    color_start = 2 * report.hand_size
    rank_start = color_start + 5 * (report.num_players - 1)
    expected = [*range(report.hand_size), *range(report.hand_size, color_start)]
    for recipient in range(report.num_players - 1):
        expected.extend(
            range(
                color_start + 5 * recipient, color_start + 5 * (recipient + 1)
            )
        )
        expected.extend(
            range(rank_start + 5 * recipient, rank_start + 5 * (recipient + 1))
        )
    expected = [action_id for action_id in expected if action_id in action_ids]

    assert [action["action_id"] for action in report.actions] == expected

    lines = report_text.render_boundary(report).splitlines()
    header_indices = [
        index
        for index, line in enumerate(lines)
        if re.match(r"^(?:Discard|Play|Clue) .+ \(\d+\)(?:  .+)?$", line)
    ]

    def group(action_id: int) -> int:
        """Find the display group for a legal action ID.

        Assign the first groups to discards and plays. Convert each color or
        rank clue into the same recipient group so both clue kinds appear
        together in the output.

        Args:
            action_id: Legal environment action ID whose printed group is
                needed.

        Returns:
            Zero for discards, one for plays, or two plus the recipient-group
            index for clues.
        """

        # Search the displayed groups for the requested legal action.
        if action_id < report.hand_size:
            return 0
        if action_id < color_start:
            return 1
        base = color_start if action_id < rank_start else rank_start
        return 2 + (action_id - base) // 5

    for previous, current in zip(
        header_indices[:-1], header_indices[1:], strict=True
    ):
        previous_id = int(re.search(r"\((\d+)\)", lines[previous]).group(1))
        current_id = int(re.search(r"\((\d+)\)", lines[current]).group(1))
        separated = "" in lines[previous + 1 : current]
        assert separated is (group(previous_id) != group(current_id))


@pytest.mark.jax
def test_boundary_text_retains_context_and_compact_appendix() -> None:
    """Check the opening context and technical appendix text.

    Compare the printed seed, game, boundary, observer, actor, and player order
    with the fixed opening report. Check the appendix fields and the order and
    decimal format of its seven timing values.
    """

    # Render the opening boundary and inspect its player context and compact appendix.
    report = boundary_inspection.inspect_boundary(
        profiler_cases.boundary_config()
    )
    output = report_text.render_boundary(report)

    assert (
        "RUN CONTEXT\n"
        "───────────\n"
        "Status: completed successfully\n"
        "Reproducible run number: 0\n"
        "Game number within the run: 0\n"
        "Reproducible game number: 0\n"
        "Played actions: none\n"
        "Inspected state: boundary 0\n"
        "Players: 5\n"
        "Observer: Alice — seat 0 — Player 2\n"
        "Acting now: Alice — seat 0 — Player 2\n"
        "Turn order: Alice → Bob → Cathy → Donald → Emily"
    ) in output
    assert "ACTIONS\n───────\nActor: Alice\n\n" in output
    appendix = output.split(
        "TECHNICAL APPENDIX\n──────────────────\n", maxsplit=1
    )[1]
    assert appendix.splitlines()[:4] == [
        f"HSM state bytes per game: {report.hsm_state_bytes}",
        f"Legal action count: {report.legal_action_count}",
        f"Existing capacity overflow: {report.existing_capacity_overflow}",
        "HSM catalogue calls: 1",
    ]
    assert tuple(
        line.split(":", maxsplit=1)[0] for line in appendix.splitlines()[4:11]
    ) == (
        "Initialization time",
        "Selected-step compilation time",
        "Warm prefix replay time",
        "Catalogue compilation time",
        "Catalogue HSM call time",
        "Host projection time",
        "Rendering time",
    )
    assert all(
        re.fullmatch(r"[^:]+: \d+\.\d{3} ms", line)
        for line in appendix.splitlines()[4:11]
    )


def test_terminal_presents_coloured_panels_and_width_safe_wrapping(
    monkeypatch,
) -> None:
    """Check terminal colors, panels, and wrapped report lines.

    Render a fixed report to a fake terminal with color enabled. Compare panel
    borders and semantic color codes, then strip the codes and check line width
    and the wrapped Grounded text.

    Args:
        monkeypatch: Pytest fixture used to set a normal terminal and remove
            color-disabling variables.
    """

    # Render into the fake terminal and check panel color and line-width boundaries.

    stream = _FakeTerminal(tty=True)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)

    terminal.present(_TERMINAL_REPORT, success=True)
    output = stream.getvalue()
    plain = re.sub(r"\x1b\[[0-9;]*m", "", output)

    assert "\x1b[34m╭─ \x1b[0m\x1b[1;37mRUN CONTEXT\x1b[0m" in output
    assert "\x1b[1;31mR1\x1b[0m" in output
    assert "\x1b[1;33mY2\x1b[0m" in output
    assert "\x1b[1;32mG3\x1b[0m" in output
    assert "\x1b[1;97mW4\x1b[0m" in output
    assert "\x1b[1;34mB5\x1b[0m" in output
    assert "\x1b[32m✓ FOLLOWS\x1b[0m" in output
    assert "\x1b[31m✗\x1b[0m" in output
    assert "\x1b[2;37m  Checks:" in output
    assert "\x1b[2;37m  Grounded:" in output
    assert "\x1b[2;37m  Clued \x1b[0m\x1b[32m✓\x1b[0m" in output
    assert "Clue Green to Bob \x1b[2;37m(10)\x1b[0m" in output
    assert "\x1b[2;37m(R1)\x1b[0m" not in output
    assert "\x1b[34m╰" in output
    assert max(map(len, plain.splitlines())) <= 79
    assert "  Grounded: R1,Y2,G3,W4,B5,R2,Y3,G4,W5,B1,R3,Y4,G5," in plain


@pytest.mark.parametrize(
    ("tty", "term", "environment"),
    (
        (False, "xterm-256color", {}),
        (True, "xterm-256color", {"CI": "1"}),
        (True, "xterm-256color", {"NO_COLOR": "1"}),
        (True, "dumb", {}),
    ),
)
def test_terminal_uses_plain_output_when_colour_is_disabled(
    monkeypatch, tty: bool, term: str, environment: dict[str, str]
) -> None:
    """Check exact plain output when terminal colors are disabled.

    Configure the fake stream and environment for one reason to disable colors.
    Render the fixed report and require the output to match the original text
    byte for byte.

    Args:
        monkeypatch: Pytest fixture used to set terminal and color-control
            environment variables.
        tty: Whether the fake output stream reports terminal support.
        term: TERM value supplied to the renderer.
        environment: Additional environment variables for the CI or NO_COLOR
            test case.
    """

    # Disable terminal color and compare the exact unstyled report text.

    stream = _FakeTerminal(tty=tty)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setenv("TERM", term)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    terminal.present(_TERMINAL_REPORT, success=True)

    assert stream.getvalue() == _TERMINAL_REPORT


@pytest.mark.jax
def test_boundary_command_prints_forward_catalogue_without_search(
    capsys,
) -> None:
    """Check the opening inspection command and its legal actions.

    Run the two-player inspection command and check its headings and one
    catalogue HSM call. Extract the printed action IDs and compare them with the
    legal mask from the matching environment reset.

    Args:
        capsys: Pytest fixture used to capture the command's printed report.
    """

    # Invoke opening inspection and inspect the legal-action catalogue it prints.
    status = command.main(
        [
            "--inspect-boundary",
            "--num-players",
            "2",
            "--seed",
            "0",
            "--turn",
            "0",
        ]
    )
    output = capsys.readouterr().out

    assert status == 0
    for heading in (
        "HANABI CONVENTION PROFILER",
        "RUN CONTEXT",
        "GAME STATE",
        "BELIEF",
        "ACTIONS",
        "TECHNICAL APPENDIX",
    ):
        assert heading in output
    assert "HSM catalogue calls: 1" in output
    assert "HSM SEARCH" not in output
    action_section = output.split("ACTIONS\n───────\n", maxsplit=1)[1].split(
        "\nTECHNICAL APPENDIX", maxsplit=1
    )[0]
    printed_ids = {
        int(match.group(1))
        for line in action_section.splitlines()
        if (match := re.search(r"\((\d+)\)", line)) is not None
    }
    environment = jaxmarl.make("hanabi", num_agents=2)
    _, authority = environment.reset(game_seed.key_from_game_seed(0))
    acting_seat = int(jnp.argmax(authority.cur_player_idx))
    acting_roster = int(authority.seat_order[acting_seat])
    legal = environment.get_legal_moves(authority)[
        environment.agents[acting_roster]
    ].astype(jnp.bool_)
    expected_ids = set(map(int, jnp.nonzero(legal)[0].tolist()))

    assert printed_ids == expected_ids


@pytest.mark.jax
def test_selected_timing_reports_one_hsm_call_per_synchronized_turn() -> None:
    """Check selected-step call counts for a two-game rollout.

    Run the two-player timing path with HSM enabled and compare its schema and
    timing rows. Require one selected HSM call per synchronized turn through the
    longest game history.
    """

    # Time the two-game rollout and compare recorded turns with synchronized HSM calls.
    document = rollout_timing.time_rollout(
        configuration.ProfilerConfig(
            inspect_boundary=False,
            num_games=2,
            num_players=2,
            disable_hsm=False,
            seed=0,
            game_index=0,
            turn=0,
            preset_actions=(),
            json_output=None,
        )
    )
    result = document["result"]

    assert document["schema"] == "hsm-profiler-selected-rollout-v2"
    assert result["hsm_enabled"] is True
    assert result["hsm_call_count"] == len(result["timed_turns"])
    assert result["hsm_call_count"] == max(
        game["action_count"] for game in result["games"]
    )


def _assert_prefix_transitions(inputs, outputs, report) -> None:
    """Check state handoff and timings for the two replay steps.

    Compare the recorded input and output turns and require the second step to
    receive the first step's HSM state. Check the final history, positive replay
    timings, and one catalogue HSM call.

    Args:
        inputs: Recorded first three positional arguments from each
            selected-step call.
        outputs: Recorded next-state results from the selected-step calls.
        report: Boundary report returned after replaying actions 28 and 7.
    """

    # Compare the two replay steps’ state handoff and timing records.
    assert [
        (int(before.turn[0]), int(after.turn[0])) for _, before, after in inputs
    ] == [
        (0, 1),
        (1, 2),
    ]
    assert all(
        jnp.array_equal(observed, expected)
        for observed, expected in zip(
            jax.tree.leaves(inputs[1][0]), jax.tree.leaves(outputs[0])
        )
    )
    assert report.played_actions == (28, 7)
    assert report.replay_boundary == 2
    assert report.timings["selected_step_compilation"] > 0.0
    assert report.timings["prefix_replay"] > 0.0
    assert report.hsm_call_count == 1


def _assert_action_breakdown_text(output, report) -> None:
    """Check printed action facts and the total violation count.

    Require the expected discard, play, clue-focus, and clue-check text
    fragments. Count printed violation labels and compare them with the flags in
    the structured action reports.

    Args:
        output: Rendered boundary report text.
        report: Matching structured report containing the action violation
            flags.
    """

    # Inspect the printed action facts and reconcile their violation total.
    assert "  Target: Known trash " in output
    assert "  Checks: Trash before chop " in output
    assert "  Meaning: Direct " in output
    assert "Early game ✓, Actions available " in output
    assert "Blocked:" not in output
    assert "  Focus: Card 0 (R4)" in output
    assert "  Meaning: Play " in output
    assert "  Play via: Direct " in output
    assert "  Checks: Good Touch " in output
    assert output.count("✗ VIOLATES") == sum(
        action["violations"] for action in report.actions
    )
