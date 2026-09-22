# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Exercise waiting finesse connections through real profiler transitions."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import report_text
from rl.hsm_profiler.runtime import BoundaryRuntime
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group.waiting_finesse_test_support import (
    established_chain_boundary,
)
from tests.src.rl.hsm_profiler.profiler_test_support import boundary_config


WAITING_FINESSE_PREFIX = (
    28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23,
    31, 6, 2, 7, 29, 7, 5, 2, 13, 0, 20, 7, 2, 32, 1,
)

profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)


@pytest.mark.jax
def test_saved_five_clue_establishes_donalds_waiting_green_four() -> None:
    """Connect Alice's saved G5 through Emily's G3 and Donald's blind G4."""
    # Replay the reported game so every prerequisite comes from actual clues.
    runtime = BoundaryRuntime(boundary_config(), measure=False)
    for action_id in WAITING_FINESSE_PREFIX:
        runtime.advance(action_id)
    before = runtime.inspect()
    original = before.snapshot["hands"][3]["cards"][3]
    assert original["physical_identity"] == "G4"

    # A re-clue earns new value by establishing Donald's original blind card.
    clue = next(row for row in before.actions if row["action_id"] == 47)
    assert clue["follows"] is True
    assert clue["finesse_route"] is True
    assert clue["minimum_value"] is True
    assert runtime.advance(47) == {"follows": True, "violations": False}

    # The accepted clue must retain the duty, rather than merely advertise it.
    after = runtime.snapshot()
    donald = after["hands"][3]["cards"][3]
    assert donald["card_id"] == original["card_id"]
    assert donald["meanings"]["finesse"] == ["G4"]
    assert donald["ready"]["finesse"] == []


def _find_card(snapshot: dict, card_id: int) -> dict:
    """Find an original card after ordinary hand compaction.

    Args:
        snapshot: Current production snapshot with all occupied hands.
        card_id: Stable reference captured before the waiting turns.

    Returns:
        The original card in its current hand slot.
    """
    # Search by physical continuity rather than assuming the slot stayed fixed.
    return next(
        card for hand in snapshot["hands"] for card in hand["cards"]
        if card["card_id"] == card_id
    )


def _advance_other_card(runtime: BoundaryRuntime, protected: set[int]) -> None:
    """Choose a following ordinary action without consuming the green chain.

    Args:
        runtime: Real game whose current actor is allowed to defer the chain.
        protected: Original prerequisite and focus cards to keep in hand.
    """
    # Prefer an established play, then a following discard, using public verdicts.
    report = runtime.inspect()
    hand = report.snapshot["hands"][report.snapshot["observer_seat"]]["cards"]
    choices = [
        action["action_id"] for action in report.actions
        if action["action_id"] < 8 and action["follows"]
        and hand[action["action_id"] % 4]["card_id"] not in protected
    ]
    if choices:
        action_id = min(
            (value for value in choices if value >= 4), default=min(choices)
        )
    else:
        # Full clue tokens can prevent every discard; a separate direct clue
        # passes the turn without creating or changing a blind obligation.
        clues = [
            action["action_id"] for action in report.snapshot["actions"]
            if action["action_id"] >= 8 and action["follows"]
            and action["direct_route"] and not action["finesse_route"]
            and not action["prompt_route"]
            and all(card["card_id"] not in protected for card in action["focus"])
        ]
        assert clues, (report.snapshot["boundary"], report.snapshot["actions"])
        action_id = min(clues)
    assert runtime.advance(action_id) == {"follows": True, "violations": False}


@pytest.mark.jax
def test_waiting_finesse_survives_rotations_until_the_actual_stack_is_ready():
    """Retain Donald's original G4 across turns and require it only after G3."""
    # Establish the reported connection, then let Cathy play her ready W4.
    runtime = BoundaryRuntime(boundary_config(), measure=False)
    for action_id in (*WAITING_FINESSE_PREFIX, 47, 4):
        runtime.advance(action_id)
    snapshot = runtime.snapshot()
    original = snapshot["hands"][3]["cards"][3]["card_id"]
    predecessor = snapshot["hands"][4]["cards"][1]["card_id"]
    focus = snapshot["hands"][0]["cards"][0]["card_id"]
    protected = {original, predecessor, focus}

    # Donald gets three opportunities spanning two complete rotations.
    for rotation in range(3):
        report = runtime.inspect()
        snapshot = report.snapshot
        card = _find_card(snapshot, original)
        assert snapshot["observer_seat"] == 3
        assert snapshot["board"]["fireworks"]["G"] == 2
        assert card["meanings"]["finesse"] == ["G4"]
        assert card["ready"]["finesse"] == []
        assert snapshot["required_finesse_cards"] == []
        assert not any(action["finesse_blocked"] for action in report.actions)
        output = report_text.render_boundary(report)
        assert "Finesse: G4" in output
        assert "Waiting Finesse" not in output
        if rotation < 2:
            for _ in range(5):
                _advance_other_card(runtime, protected)
    assert card["hand_slot"] < 3

    # Emily eventually supplies G3; only the actual successful play releases G4.
    _advance_other_card(runtime, protected)
    predecessor_card = _find_card(runtime.snapshot(), predecessor)
    assert runtime.advance(4 + predecessor_card["hand_slot"])["follows"]
    for _ in range(3):
        _advance_other_card(runtime, protected)
    ready = runtime.inspect()
    card = _find_card(ready.snapshot, original)
    assert card["ready"]["finesse"] == ["G4"]
    assert ready.snapshot["required_finesse_cards"] == [
        {"card_id": original, "seat": 3, "hand_slot": card["hand_slot"]}
    ]
    assert runtime.advance(4 + card["hand_slot"])["follows"]


@pytest.mark.jax
@pytest.mark.parametrize("missing_rank", (2, 3, 4))
def test_one_blind_connector_can_fill_any_established_chain_gap(missing_rank):
    """Accept and retain the one new finesse before, between, or after Plays.

    Args:
        missing_rank: The only green prerequisite without an earlier Play promise.
    """
    # Only the surrounding ordinary plays exist before Alice proposes G5.
    machine, authority, state, clue, original = established_chain_boundary(
        missing_rank
    )
    inspected = profile_actions(
        state, authority, jnp.asarray([[clue]]), jnp.asarray([[True]]),
        machine.topology,
    )
    assert inspected.result.follows.tolist() == [[True]]
    assert inspected.evidence.finesse_route.tolist() == [[True]]
    assert inspected.evidence.prompt_route.tolist() == [[False]]

    # The real clue must create the blind duty on the originally selected card.
    after, accepted = semantic_test_fixtures.selected_turn(
        state, authority, clue, num_players=5
    )
    assert accepted.follows.tolist() == [True]
    assert int(accepted.next_state.hand_card_ids[0, 1, 3]) == original
    response = profile_actions(
        accepted.next_state, after, jnp.asarray([[7]]), jnp.asarray([[True]]),
        machine.topology,
    )
    expected = 1 << (missing_rank + 9)
    assert int(response.evidence.card_note_masks[
        0, 1, 3, hsm_types.CardNoteKind.FINESSE
    ]) == expected
    assert int(response.evidence.ready_masks[0, 1, 3, 2]) == (
        expected if missing_rank == 2 else 0
    )
    assert not bool(jnp.any(response.result.capacity_overflow))


@pytest.mark.jax
@pytest.mark.parametrize("excluded", ("self", "reverse", "multiple", "prompt"))
def test_established_chain_extension_preserves_level_one_exclusions(excluded):
    """Reject new blind duties outside the requested Level-1 extension.

    Args:
        excluded: Unsupported target, second blind gap, or new Prompt combination.
    """
    # Each case keeps G5 useful but removes the permitted single-blind connection.
    machine, authority, state, clue, _ = established_chain_boundary(
        excluded=excluded
    )
    inspected = profile_actions(
        state, authority, jnp.asarray([[clue]]), jnp.asarray([[True]]),
        machine.topology,
    )
    assert inspected.evidence.finesse_route.tolist() == [[False]]
    assert inspected.result.follows.tolist() == [[False]]

    # Even a legally selected rejected clue must not install the blind obligation.
    after, rejected = semantic_test_fixtures.selected_turn(
        state, authority, clue, num_players=5
    )
    assert rejected.follows.tolist() == [False]
    response = profile_actions(
        rejected.next_state, after, jnp.asarray([[0]]), jnp.asarray([[True]]),
        machine.topology,
    )
    assert not bool(jnp.any(
        response.evidence.card_note_masks[..., hsm_types.CardNoteKind.FINESSE]
    ))
    assert not bool(jnp.any(response.result.capacity_overflow))


@pytest.mark.jax
def test_recipient_keeps_ready_alternatives_without_playing_the_waiting_five():
    """Keep Alice's immediate Y5 possibility without prematurely playing G5."""
    # Replay the accepted re-clue without giving Alice the giver's hidden truth.
    runtime = BoundaryRuntime(boundary_config(), measure=False)
    for action_id in (*WAITING_FINESSE_PREFIX, 47):
        runtime.advance(action_id)
    snapshot = runtime.snapshot()
    original = snapshot["hands"][0]["cards"][0]["card_id"]
    protected = {
        original,
        snapshot["hands"][3]["cards"][3]["card_id"],
        snapshot["hands"][4]["cards"][1]["card_id"],
    }
    for _ in range(3):
        _advance_other_card(runtime, protected)

    # Yellow is ready while green still waits for its prerequisites.
    report = runtime.inspect()
    card = _find_card(report.snapshot, original)
    assert report.snapshot["observer_seat"] == 0
    assert report.snapshot["board"]["fireworks"]["G"] == 2
    assert {"Y5", "G5"} <= set(card["meanings"]["play"])
    assert "Y5" in card["ready"]["play"]
    assert "G5" not in card["ready"]["play"]
    play = next(
        action for action in report.actions
        if action["action_id"] == 4 + card["hand_slot"]
    )
    assert play["known_playable"] is False
    assert play["follows"] is False
