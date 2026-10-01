# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep connector uncertainty when an independent meaning explains the clue."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import established_play_test_support
from tests.src.rl.conventions.h_group import semantic_test_fixtures


_profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)
_step_selected = jax.jit(h_group.HSM.step_selected, static_argnums=(0,))


def _independent_clue_boundary(*, has_other_white_two=False):
    """Explain Bob's focus without resolving Cathy's established W2/B2.

    Args:
        has_other_white_two: Give Cathy another known W2 for W3 instead of a B3 Save.

    Returns:
        The HSM, authority boundary, and retained weak positive convention state.
    """
    # Cathy's prior positive two remains available beside either focused clue.
    machine, authority = established_play_test_support._rank_three_supplier_boundary(2)
    supplier_mask = (1 << 16) | (1 << 21)
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 1, 0].set(
            semantic_test_fixtures.card(17 if has_other_white_two else 22)
        ).at[0, 2, 1].set(
            semantic_test_fixtures.card(21 if has_other_white_two else 16)
        ),
        card_knowledge=authority.card_knowledge.at[0, 2, 1].set(
            (hsm_types.IDENTITY_BITS & supplier_mask) != 0
        ),
    )

    # Cathy's other, exactly identified W2 supplies W3 without identifying her
    # ambiguous card. Otherwise, one discarded B3 independently justifies Save.
    if has_other_white_two:
        authority = authority.replace(
            player_hands=authority.player_hands.at[0, 2, 0].set(
                semantic_test_fixtures.card(16)
            ),
            card_knowledge=authority.card_knowledge.at[0, 2, 0].set(
                jax.nn.one_hot(16, 25)
            ),
            colors_revealed=authority.colors_revealed.at[0, 2, 0, 3].set(1),
            ranks_revealed=authority.ranks_revealed.at[0, 2, 0, 1].set(1),
        )
    else:
        authority = authority.replace(
            discard_pile=authority.discard_pile.at[0, 0, 4, 2].set(1)
        )

    # Keep the prior positive fact separate from any new focused-clue meaning.
    state = machine.initialize(authority)
    state = observer_state.insert_good_touch_facts(
        state,
        valid=jnp.asarray([True]),
        card_id=state.hand_card_ids[:, 2, 1],
        identity_mask=jnp.asarray([supplier_mask], jnp.uint32),
        variant_bits=jnp.asarray([7], jnp.uint32),
        requires_useful_copy=False,
    )
    return machine, authority, state


@pytest.mark.jax
def test_visible_blue_three_save_preserves_ambiguous_connector():
    """Let a visible B3 Save leave its observer's established W2/B2 unchanged."""
    # Alice clues Bob's rank three. Cathy can see the focused B3, but cannot
    # infer her own two's color from an independently justified Critical Save.
    machine, authority, state = _independent_clue_boundary()
    after = semantic_test_fixtures.after_clue(authority, target=1, rank=2)
    update = _step_selected(
        machine, state, authority, after,
        jnp.asarray([22]), jnp.asarray([True]), jnp.asarray([False]),
    )
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]

    # Read Cathy's normal projected notes and her own playable-card verdict.
    inspected = after.replace(cur_player_idx=jax.nn.one_hot(2, 3)[None])
    result = _profile_actions(
        update.next_state, inspected, jnp.asarray([[6]]),
        jnp.asarray([[True]]), machine.topology,
    )
    notes = result.evidence.card_note_masks[0]
    assert int(notes[1, 0, hsm_types.CardNoteKind.CRITICAL_SAVE]) == 1 << 22
    supplier = notes[2, 1]
    both_twos = (1 << 16) | (1 << 21)
    assert int(supplier[hsm_types.CardNoteKind.GROUNDED]) == both_twos
    assert int(supplier[hsm_types.CardNoteKind.GOOD_TOUCH]) == both_twos
    assert int(supplier[hsm_types.CardNoteKind.PROMPT]) == 0
    assert int(supplier[hsm_types.CardNoteKind.FINESSE]) == 0
    assert result.result.follows.tolist() == [[True]]
    assert result.result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
def test_known_other_white_two_preserves_ambiguous_connector():
    """Use Cathy's known W2 without identifying her separate ambiguous two."""
    # Cathy's first card independently guarantees the connection to Bob's W3.
    # Her second card can stay W2/B2 because either identity leaves that proof.
    machine, authority, state = _independent_clue_boundary(has_other_white_two=True)
    after = semantic_test_fixtures.after_clue(authority, target=1, rank=2)
    update = _step_selected(
        machine, state, authority, after,
        jnp.asarray([22]), jnp.asarray([True]), jnp.asarray([False]),
    )
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]

    # Observe the retained connection and ambiguity through Cathy's own notes.
    inspected = after.replace(cur_player_idx=jax.nn.one_hot(2, 3)[None])
    result = _profile_actions(
        update.next_state, inspected, jnp.asarray([[6]]),
        jnp.asarray([[True]]), machine.topology,
    )
    notes = result.evidence.card_note_masks[0]
    assert int(notes[1, 0, hsm_types.CardNoteKind.PLAY]) & (1 << 17)
    assert int(notes[2, 0, hsm_types.CardNoteKind.GROUNDED]) == 1 << 16
    supplier = notes[2, 1]
    both_twos = (1 << 16) | (1 << 21)
    assert int(supplier[hsm_types.CardNoteKind.GROUNDED]) == both_twos
    assert int(supplier[hsm_types.CardNoteKind.GOOD_TOUCH]) == both_twos
    assert int(supplier[hsm_types.CardNoteKind.PROMPT]) == 0
    assert int(supplier[hsm_types.CardNoteKind.FINESSE]) == 0
    assert result.result.follows.tolist() == [[True]]
    assert result.result.capacity_overflow.tolist() == [[False]]
