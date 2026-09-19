from __future__ import annotations


import numpy as np

from rl.evaluation import eval_folder
from rl.evaluation import hanabi_render
from rl.evaluation import game_render as eval_utils


from tests.src.rl.evaluation.evaluation_test_support import (
    _clear_eval_color_env,
    _fake_env,
    _fake_state,
)


def test_format_render_action_describes_discard_slot_with_card_identity() -> None:
    """Check format render action describes discard slot with card identity."""

    # Describe the fixture action and check the card or clue identity shown to the player.
    env = _fake_env()
    state = _fake_state()
    state.player_hands[0, 2, 2, 3] = 1

    assert (
        eval_folder.format_render_action(env, state, actor_seat=0, action=2)
        == "Player 0 -> Discard 2 (G4)"
    )


def test_format_render_action_describes_play_slot_with_card_identity() -> None:
    """Check format render action describes play slot with card identity."""

    # Describe the fixture action and check the card or clue identity shown to the player.
    env = _fake_env()
    state = _fake_state()
    state.player_hands[0, 2, 2, 3] = 1

    assert (
        eval_folder.format_render_action(env, state, actor_seat=0, action=7)
        == "Player 0 -> Play 2 (G4)"
    )


def test_format_render_action_can_color_code_card_identity() -> None:
    """Check format render action can color code card identity."""

    # Describe the fixture action and check the card or clue identity shown to the player.
    env = _fake_env()
    state = _fake_state()
    state.player_hands[0, 2, 2, 3] = 1

    styled = eval_folder.format_render_action(
        env,
        state,
        actor_seat=0,
        action=7,
        color=True,
    )

    assert "\033[" in styled
    assert "G4" in styled
    assert "Play" in styled


def test_compact_game_state_renders_complete_authority_snapshot() -> None:
    """Check compact game state renders complete authority snapshot."""

    # Populate the authority snapshot and check that the compact board retains its visible details.
    env = _fake_env()
    state = _fake_state()
    state.seat_order = np.array([1, 0], dtype=np.int32)
    state.player_hands[0, 0, 3, 2] = 1
    state.player_hands[1, 0, 0, 0] = 1
    state.fireworks[0, 0] = 1
    state.discard_pile[0, 4, 4] = 1
    state.num_cards_discarded = np.array(1, dtype=np.int32)

    rows = hanabi_render.format_compact_game_state(
        env,
        state,
        turn=3,
        replay_boundary=3,
        final_round=2,
        player_names=("Alice", "Bob"),
    )

    assert rows[:7] == (
        "Turn 3  •  Replay Boundary 3  •  3 actions completed",
        "Board: score 0/25, clues 8/8, lives 3/3, deck 40",
        "Fireworks: R1 Y0 G0 W0 B0",
        "Discards: B5",
        "Final round: 2 turns remaining",
        "",
        "Hand format: slot actual-card || literal-hints|JAXMARL possibilities",
    )
    assert "Alice — Player 1 seat 0 <- current player" in rows
    assert "  0 W3 || XX|RYGWB12345" in rows
    assert "Bob — Player 0 seat 1" in rows
    assert "  0 R1 || XX|RYGWB12345" in rows


def test_render_result_line_uses_compact_post_action_snapshot() -> None:
    """Check render result line uses compact post action snapshot."""

    # Render the post-action snapshot and check the compact result line.
    env = _fake_env()
    theme = eval_utils._RenderTheme(enabled=False)
    post_snapshot = {
        "score": 12,
        "clues": 6,
        "lives": 2,
        "deck": 33,
    }

    line = eval_utils._format_step_result(env, post_snapshot, 1.0, theme)

    assert line == "reward +1, score 12/25, clues 6/8, lives 2/3, deck 33"
    assert "->" not in line
    assert ";" not in line


def test_render_turn_header_omits_acting_player_suffix() -> None:
    """Check render turn header omits acting player suffix."""

    # Render the fixed turn header and check its established player-label format.
    theme = eval_utils._RenderTheme(enabled=False)

    header = eval_utils._format_turn_header(
        turn=3,
        actor_player=1,
        actor_seat=0,
        theme=theme,
    )

    assert header.endswith("\nTURN 3")
    assert "Acting Player" not in header
    assert "seat" not in header


def test_format_render_action_describes_color_clue() -> None:
    """Check format render action describes color clue."""

    # Describe the fixture action and check the card or clue identity shown to the player.
    env = _fake_env()
    state = _fake_state()

    assert (
        eval_folder.format_render_action(env, state, actor_seat=1, action=10)
        == "Player 1 -> Hint red"
    )


def test_format_render_action_describes_rank_clue() -> None:
    """Check format render action describes rank clue."""

    # Describe the fixture action and check the card or clue identity shown to the player.
    env = _fake_env()
    state = _fake_state()

    assert (
        eval_folder.format_render_action(env, state, actor_seat=0, action=17)
        == "Player 0 -> Hint 3"
    )
