# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep Save focus identities and existing clean/Bad-Touch behavior intact."""

import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import semantic_model
from tests.obl.obl_train.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
)


def _assert_two_save_survives(clue, cathy_y2: int) -> None:
    """Check that the accepted Save keeps its original focus and no Good Touch.

    Args:
        clue: Selected-action update after the necessary bad-side-touch Save.
        cathy_y2: Original Stable Card ID of Cathy's yellow-two chop.
    """
    # Save acceptance preserves the focused card while declining Good Touch.
    active_save = (
        (clue.next_state.route_variant_bits[0] != 0)
        & (
            clue.next_state.route_final_kind[0] & hsm_types.ROUTE_KIND_MASK
            == int(hsm_types.RouteKind.SAVE)
        )
        & (clue.next_state.route_final_kind[0] & hsm_types.SAVE_TWO_FLAG != 0)
        & (clue.next_state.route_focus_card_id[0] == cathy_y2)
    )
    assert clue.follows.tolist() == [True]
    assert clue.violations.tolist() == [False]
    assert bool(jnp.any(active_save))
    assert not bool(jnp.any(clue.next_state.good_touch_variant_bits))


@pytest.mark.jax
def test_double_chop_twos_allow_clean_and_side_bad_saves() -> None:
    """Keep both yellow-two focuses and their existing Save classifications."""
    # Compare two rank clues against the unchanged shared worked example.
    machine, authority, state = semantic_cases.double_chop_twos()
    actions = jnp.asarray([[21, 26]], dtype=jnp.int32)
    profiled = semantic_model.evaluate_actions_profiled(
        state,
        authority,
        actions,
        jnp.ones_like(actions, dtype=jnp.bool_),
        machine.topology,
    )

    # Every retained alternative names the same slot-zero focus for each Save.
    assert tuple(
        int(jnp.argmax(authority.player_hands[0, player, 0]))
        for player in (1, 2)
    ) == (6, 6)
    focus_ids = profiled.evidence.focus_card_ids[0].tolist()
    assert [{card for card in ids if card >= 0} for ids in focus_ids] == [
        {5},
        {10},
    ]
    assert [
        jnp.argwhere(state.hand_card_ids[0] == card_id).tolist()
        for card_id in (5, 10)
    ] == [[[1, 0]], [[2, 0]]]
    assert profiled.evidence.two_save_meaning.tolist() == [[True, True]]
    assert profiled.evidence.save_principle.tolist() == [[True, True]]
    assert profiled.evidence.good_touch.tolist() == [[True, False]]
    assert profiled.result.follows.tolist() == [[True, True]]
    assert profiled.result.violations.tolist() == [[False, False]]

    # The necessary bad-side-touch clue still creates a two-Save prescription.
    clue = machine.step_selected(
        state,
        authority,
        semantic_cases.after_clue(authority, next_player=1, target=2, rank=1),
        jnp.asarray([26], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    _assert_two_save_survives(clue, int(state.hand_card_ids[0, 2, 0]))
