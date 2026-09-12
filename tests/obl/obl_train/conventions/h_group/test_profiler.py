"""Installed forward-HSM profiler behavior tests."""

from __future__ import annotations

import io
import re
import sys
from dataclasses import replace

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from llm_hanabi.game_seed import key_from_game_seed, runtime_key_from_game_seed
from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.topology import Topology
from obl.obl_train.conventions.h_group.profiler.command import main
from obl.obl_train.conventions.h_group.profiler.configuration import ProfilerConfig
from obl.obl_train.conventions.h_group.profiler.inspection import inspect_boundary
from obl.obl_train.conventions.h_group.profiler.rollout import (
    _validate_corpus,
    time_rollout,
)
from obl.obl_train.conventions.h_group.profiler.text import render_boundary
from profiler_test_support import _boundary_config
from profiler_test_support import _note  # noqa: F401 - shared test helper re-export


class _FakeTerminal(io.StringIO):
    """In-memory stream with a controllable terminal capability."""

    def __init__(self, *, tty: bool) -> None:
        """Configure the stream capability without a real terminal."""
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        """Return the configured terminal capability."""

        return self._tty

    def fileno(self) -> int:
        """Force the renderer's portable 80-column fallback."""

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

ACTIONS
───────
Actor: Alice

Clue Green to Bob (10)  ✓ FOLLOWS
  Checks: Good Touch ✓, Save Principle ✗

TECHNICAL APPENDIX
──────────────────
HSM catalogue calls: 1
"""


def test_rollout_batch_width_cycles_committed_games_for_scale_checks() -> None:
    """Widths beyond the corpus repeat exact seed/history pairs."""

    games = _validate_corpus([[1, 2], [3]], num_players=2, num_games=5)

    assert [game["game_seed"] for game in games] == [0, 1, 0, 1, 0]
    assert [game["actions"] for game in games] == [[1, 2], [3], [1, 2], [3], [1, 2]]


@pytest.mark.jax
def test_seed_zero_names_follow_physical_seats_not_shuffled_roster() -> None:
    """Unified display names stay physical while legality uses Seat Order."""

    report = inspect_boundary(_boundary_config())
    output = render_boundary(report)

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
    """One compiled selected step advances every action in the real prefix."""

    from obl.obl_train.conventions.h_group.profiler import inspection

    compile_count = 0
    execution_count = 0
    catalogue_count = 0
    inputs = []
    outputs = []
    catalogue_shapes = []
    compile_selected_step = inspection.compile_selected_step
    compile_catalogue = inspection._compile_and_run_catalogue

    def tracked_compile(*args, **kwargs):
        """Record one compiled real-transition operation."""
        nonlocal compile_count
        compile_count += 1
        selected_step = compile_selected_step(*args, **kwargs)

        def tracked_step(*step_args, **step_kwargs):
            """Capture the real transition before forwarding it unchanged."""
            nonlocal execution_count
            execution_count += 1
            inputs.append(step_args[:3])
            result = selected_step(*step_args, **step_kwargs)
            outputs.append(result.next_state)
            return result

        return tracked_step

    def tracked_catalogue(*args, **kwargs):
        """Capture one production catalogue invocation and its shape."""
        nonlocal catalogue_count
        catalogue_count += 1
        catalogue_shapes.append((args[3].shape, args[4].shape))
        return compile_catalogue(*args, **kwargs)

    monkeypatch.setattr(inspection, "compile_selected_step", tracked_compile)
    monkeypatch.setattr(inspection, "_compile_and_run_catalogue", tracked_catalogue)
    report = inspection.inspect_boundary(
        replace(_boundary_config(), turn=2, preset_actions=(28, 7))
    )

    assert compile_count == 1
    assert execution_count == 2
    assert catalogue_count == 1
    assert catalogue_shapes == [((1, 49), (1, 49))]
    _assert_prefix_transitions(inputs, outputs, report)


@pytest.mark.jax
def test_compiled_prefix_replay_matches_direct_selected_step() -> None:
    """Compilation changes scheduling but not the real replay transition."""

    from obl.obl_train.conventions.h_group.profiler.execution import (
        compile_selected_step,
    )
    from obl.obl_train.conventions.h_group.profiler.inspection import _replay_prefix

    environment = jaxmarl.make("hanabi", num_agents=5)
    _, authority = environment.reset(key_from_game_seed(0))
    topology = Topology.standard(5)
    machine = HSM(topology)
    batched_authority = jax.tree.map(lambda value: value[None], authority)
    state = machine.initialize(batched_authority)
    compiled = compile_selected_step(machine, state, batched_authority)
    arguments = (
        environment,
        authority,
        state,
        (28,),
        runtime_key_from_game_seed(0),
    )
    compiled_result = _replay_prefix(arguments[0], compiled, *arguments[1:])
    direct_result = _replay_prefix(arguments[0], machine.step_selected, *arguments[1:])

    assert all(
        jnp.array_equal(observed, expected)
        for observed, expected in zip(
            jax.tree.leaves(compiled_result), jax.tree.leaves(direct_result)
        )
    )


@pytest.mark.jax
def test_rich_profile_evidence_reduces_to_narrow_headers_in_one_call() -> None:
    """Profiler evidence comes from the catalogue call behind each header."""

    report = inspect_boundary(_boundary_config())

    assert report.hsm_call_count == 1
    for action in report.actions:
        rule_follows = action["rule_follows"]
        rule_violations = action["rule_violations"]
        assert len(rule_follows) == 8
        assert len(rule_violations) == 8
        assert action["violations"] is any(rule_violations)
        assert action["follows"] is (any(rule_follows) and not any(rule_violations))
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


@pytest.mark.jax
def test_actions_restore_discard_play_and_clue_breakdowns() -> None:
    """Every action kind exposes the same concise algorithmic evidence."""

    report = inspect_boundary(replace(_boundary_config(), turn=1, preset_actions=(28,)))
    actions = {action["action_id"]: action for action in report.actions}
    output = render_boundary(report)

    assert tuple(row["heading"] for row in actions[0]["explanations"]) == (
        "Target",
        "Checks",
        "Blocked",
    )
    assert tuple(
        fact["label"] for row in actions[0]["explanations"] for fact in row["facts"]
    ) == (
        "Known trash",
        "Chop",
        "Trash before chop",
        "Early game",
        "Finesse",
        "Save",
    )
    assert all(
        tuple(row["heading"] for row in actions[action_id]["explanations"])
        == ("Target", "Checks", "Blocked")
        for action_id in range(4)
    )
    assert tuple(row["heading"] for row in actions[4]["explanations"]) == ("Meaning",)
    assert tuple(fact["label"] for fact in actions[4]["explanations"][0]["facts"]) == (
        "Direct",
        "Prompt",
        "Finesse",
        "Good Touch",
    )
    assert all(
        tuple(row["heading"] for row in actions[action_id]["explanations"])
        == ("Meaning",)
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
    """Every legal play without a convention response is invalid."""

    report = inspect_boundary(_boundary_config())
    actions = {action["action_id"]: action for action in report.actions}

    for action_id in range(4, 8):
        assert actions[action_id]["follows"] is False
        assert actions[action_id]["violations"] is True


@pytest.mark.jax
def test_seed_zero_action_29_is_unique_two_save() -> None:
    """Alice's opening rank-2 clue to Bob is a clean 2 Save."""

    report = inspect_boundary(_boundary_config())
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

    output = render_boundary(report)
    assert "Clue 2 to Bob (29)  ✓ FOLLOWS" in output
    assert "  Meaning: Play ✗, 5 Save ✗, 2 Save ✓, Critical Save ✗" in output
    assert "  Checks: Good Touch ✓, Save Principle ✓" in output


@pytest.mark.jax
def test_following_play_blocks_later_early_game_chop_discard() -> None:
    """Bob must use a following play before making the first chop discard."""

    config = replace(_boundary_config(), turn=1, preset_actions=(28,))
    discard = next(
        action
        for action in inspect_boundary(config).actions
        if action["action_id"] == 0
    )
    checks = discard["explanations"][1]["facts"]

    assert {fact["label"]: fact["established"] for fact in checks} == {
        "Trash before chop": True,
        "Early game": True,
    }
    assert discard["follows"] is False
    assert discard["violations"] is True


@pytest.mark.jax
def test_prompt_clues_require_actor_known_prerequisites() -> None:
    """A hidden card's possible identity is not proof of Prompt support."""

    config = replace(_boundary_config(), turn=1, preset_actions=(28,))
    actions = {
        action["action_id"]: action for action in inspect_boundary(config).actions
    }

    for action_id in (11, 29, 34):
        action = actions[action_id]
        assert action["prompt_route"] is False
        assert action["play_meaning"] is False
        assert action["follows"] is False
        assert action["violations"] is True


@pytest.mark.jax
def test_actions_are_recipient_major_with_group_separators() -> None:
    """Host display groups each recipient's color and rank clues together."""

    report = inspect_boundary(_boundary_config())
    action_ids = {action["action_id"] for action in report.actions}
    color_start = 2 * report.hand_size
    rank_start = color_start + 5 * (report.num_players - 1)
    expected = [*range(report.hand_size), *range(report.hand_size, color_start)]
    for recipient in range(report.num_players - 1):
        expected.extend(
            range(color_start + 5 * recipient, color_start + 5 * (recipient + 1))
        )
        expected.extend(
            range(rank_start + 5 * recipient, rank_start + 5 * (recipient + 1))
        )
    expected = [action_id for action_id in expected if action_id in action_ids]

    assert [action["action_id"] for action in report.actions] == expected

    lines = render_boundary(report).splitlines()
    header_indices = [
        index
        for index, line in enumerate(lines)
        if re.match(r"^(?:Discard|Play|Clue) .+ \(\d+\)(?:  .+)?$", line)
    ]

    def group(action_id: int) -> int:
        """Locate the actor-relative recipient group of one legal action."""
        if action_id < report.hand_size:
            return 0
        if action_id < color_start:
            return 1
        base = color_start if action_id < rank_start else rank_start
        return 2 + (action_id - base) // 5

    for previous, current in zip(header_indices[:-1], header_indices[1:], strict=True):
        previous_id = int(re.search(r"\((\d+)\)", lines[previous]).group(1))
        current_id = int(re.search(r"\((\d+)\)", lines[current]).group(1))
        separated = "" in lines[previous + 1 : current]
        assert separated is (group(previous_id) != group(current_id))


@pytest.mark.jax
def test_boundary_text_restores_full_context_and_keeps_compact_appendix() -> None:
    """Reader coordinates return without changing the new technical appendix."""

    report = inspect_boundary(_boundary_config())
    output = render_boundary(report)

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
    appendix = output.split("TECHNICAL APPENDIX\n──────────────────\n", maxsplit=1)[1]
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
        re.fullmatch(r"[^:]+: \d+\.\d{6} s", line)
        for line in appendix.splitlines()[4:11]
    )


def test_terminal_presents_coloured_panels_and_width_safe_wrapping(
    monkeypatch,
) -> None:
    """Interactive output restores panels, semantic colours, and safe wrapping."""

    from obl.obl_train.conventions.h_group.profiler.terminal import present

    stream = _FakeTerminal(tty=True)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)

    present(_TERMINAL_REPORT, success=True)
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
    """Noninteractive and explicitly disabled output remains byte-for-byte plain."""

    from obl.obl_train.conventions.h_group.profiler.terminal import present

    stream = _FakeTerminal(tty=tty)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setenv("TERM", term)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    present(_TERMINAL_REPORT, success=True)

    assert stream.getvalue() == _TERMINAL_REPORT


@pytest.mark.jax
def test_boundary_command_prints_forward_catalogue_without_search(capsys) -> None:
    """Boundary inspection retains useful sections and removes search output."""

    status = main(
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
    _, authority = environment.reset(key_from_game_seed(0))
    acting_seat = int(jnp.argmax(authority.cur_player_idx))
    acting_roster = int(authority.seat_order[acting_seat])
    legal = environment.get_legal_moves(authority)[
        environment.agents[acting_roster]
    ].astype(jnp.bool_)
    expected_ids = set(map(int, jnp.nonzero(legal)[0].tolist()))

    assert printed_ids == expected_ids


@pytest.mark.jax
def test_selected_timing_reports_one_hsm_call_per_synchronized_turn() -> None:
    """The timed rollout exposes exactly one selected HSM call per turn row."""

    document = time_rollout(
        ProfilerConfig(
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
    """Compiled prefix steps chain the real post-state into the next transition."""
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
    """Detailed explanations survive the ordinary compact note delivery path."""
    assert "  Target: Known trash " in output
    assert "  Checks: Trash before chop " in output
    assert "  Meaning: Direct " in output
    assert "Early game ✗" in output
    assert "  Focus: Card 0 (R4)" in output
    assert "  Meaning: Play " in output
    assert "  Play via: Direct " in output
    assert "  Checks: Good Touch " in output
    assert output.count("✗ VIOLATES") == sum(
        action["violations"] for action in report.actions
    )
