# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain learned dead identities through the production safe projection."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import trash_semantics
from tests.src.rl.conventions.h_group import semantic_test_fixtures


def _mixed_identity_boundary():
    """Arrange a dead alternative beside an independently promised live copy.

    Returns:
        Machine, authority, and state retaining two R1/G2 inferences.
    """
    # R1 has already been played. The actor holds both remaining physical copies,
    # while another player holds one of the two still-useful G2 copies.
    hands = {0: (0, 0, 7, 17, 22), 1: (11, 6, 12, 16, 21)}
    authority = semantic_test_fixtures.authority_boundary(
        2, hands, fireworks=(1, 0, 1, 0, 0)
    )
    identities = jnp.asarray(tuple(hands.values()))
    knowledge = jax.nn.one_hot(identities, hsm_types.NUM_IDENTITIES)
    pair = (jnp.arange(hsm_types.NUM_IDENTITIES) == 0) | (
        jnp.arange(hsm_types.NUM_IDENTITIES) == 11
    )
    knowledge = knowledge.at[0, :2].set(pair.astype(jnp.float32))
    authority = authority.replace(card_knowledge=knowledge[None])
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority)

    # All records are strong, but only live G2 reserves a useful copy. Its
    # separate promise forces both Alice cards to R1; two dead assignments must
    # not compete for the zero-or-one useful-copy capacity.
    for owner, slot, mask in ((0, 0, 1 | (1 << 11)), (0, 1, 1 | (1 << 11)),
                              (1, 0, 1 << 11)):
        state = observer_state.insert_good_touch_facts(
            state,
            valid=jnp.asarray([True]),
            card_id=state.hand_card_ids[:, owner, slot],
            identity_mask=jnp.asarray([mask], dtype=jnp.uint32),
            variant_bits=jnp.asarray([3], dtype=jnp.uint32),
        )
    return machine, authority, state


@pytest.mark.jax
def test_mixed_identity_promise_keeps_dead_support_and_live_copy_guarantee():
    """Project two retained R1s without weakening the separate G2 promise."""
    # Enter through the same safe projection used by production action rules.
    machine, authority, state = _mixed_identity_boundary()
    views, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=2,
    )
    assert not bool(jnp.any(views.capacity_overflow))
    assert bool(views.variant_active[0, 0])
    assert int(views.outer_observer[0, 0]) == 0
    assert int(views.subject_player[0, 0]) == 0

    # Literal copy counts permit either identity. The independent G2 promise
    # leaves only dead R1 in learned support, so canonical discardability is true.
    notes = views.card_notes.masks[0, 0, 0, :2]
    assert notes[:, int(hsm_types.CardNoteKind.GROUNDED)].tolist() == [2049, 2049]
    assert views.semantic_identity_masks[0, 0, 0, :2].tolist() == [1, 1]
    assert int(views.semantic_identity_masks[0, 0, 1, 0]) == 1 << 11
    assert (notes[:, int(hsm_types.CardNoteKind.TRASH)] & 1).tolist() == [1, 1]
    assert trash_semantics.known_trash_for_subject(views)[0, 0, :2].tolist() == [True, True]
