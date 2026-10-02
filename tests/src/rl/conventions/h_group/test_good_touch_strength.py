# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep positive card information separate from useful-copy commitments."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import clue_promises
from rl.conventions.h_group import clue_update
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import promise_ledger
from rl.conventions.h_group import prospective_groups


def _state():
    """Initialize the production record bank for one two-player game.

    Returns:
        Fresh HSM state with stable cards and empty convention records.
    """
    # A real reset supplies the same storage defaults used by selected advancement.
    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(0))
    authority = jax.tree.map(lambda value: value[None], authority)
    return h_group.HSM(game_topology.Topology.standard(2)).initialize(authority)


@pytest.mark.jax
def test_positive_information_does_not_require_a_useful_copy():
    """Preserve equal positive meanings with different observer guarantees."""
    # Three observers learn the same identities, but only the middle one gets
    # a useful-copy commitment. Equal weak records may share memberships.
    state = _state()
    card = state.hand_card_ids[:, 0, 0]
    for membership, strong in ((1, False), (2, True), (4, False)):
        state = observer_state.insert_good_touch_facts(
            state, valid=jnp.asarray([True]), card_id=card,
            identity_mask=jnp.asarray([3], jnp.uint32),
            variant_bits=jnp.asarray([membership], jnp.uint32),
            requires_useful_copy=jnp.asarray([strong]),
        )

    # Storage keeps two strengths separate while the ledger retains every note.
    assert state.good_touch_variant_bits[0, :3].tolist() == [5, 2, 0]
    projected = promise_ledger.prepare_good_touch(state, 3)
    assert projected.local_masks[0, :, 0, 0].tolist() == [3, 3, 3]
    assert projected.promised[0, :, 0, 0].tolist() == [False, True, False]
    good_touch = int(hsm_types.CardNoteKind.GOOD_TOUCH)
    assert projected.reason_masks[0, :, 0, 0, good_touch].tolist() == [3, 3, 3]
    assert not bool(jnp.any(projected.play_ready_masks))


@pytest.mark.jax
def test_unused_and_reclaimed_records_keep_strong_defaults():
    """Initialize, pad, and reclaim rows without weakening direct-array facts."""
    # Existing fixtures populate the original arrays, so unused flags stay strong.
    state = _state()
    assert bool(jnp.all(
        state.good_touch_evidence_kind == int(hsm_types.EvidenceKind.STRONG_POSITIVE)
    ))
    state = observer_state.insert_good_touch_facts(
        state, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, 0, 0],
        identity_mask=jnp.asarray([3], jnp.uint32),
        variant_bits=jnp.asarray([1], jnp.uint32), requires_useful_copy=False,
    )
    bank = grouped_grounding.prepare_query_bank(state, jnp.int32(0), jnp.int32(0))
    assert int(bank.good_touch_evidence_kind[0, 0]) == int(
        hsm_types.EvidenceKind.WEAK_POSITIVE
    )
    assert bool(jnp.all(
        bank.good_touch_evidence_kind[0, 1:] == int(hsm_types.EvidenceKind.STRONG_POSITIVE)
    ))

    # Removing a fact restores the same defaults as reset, then ordinary insertion
    # reuses the row as a strong fact without inheriting its former weak guarantee.
    cleared = observer_state.retain_good_touch_identities(
        state, jnp.zeros_like(state.good_touch_identity_mask)
    )
    assert bool(jnp.all(
        cleared.good_touch_evidence_kind == int(hsm_types.EvidenceKind.STRONG_POSITIVE)
    ))
    reused = observer_state.insert_good_touch_facts(
        cleared, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, 0, 1],
        identity_mask=jnp.asarray([4], jnp.uint32),
        variant_bits=jnp.asarray([1], jnp.uint32),
    )
    assert bool(promise_ledger.prepare_good_touch(reused, 1).promised[0, 0, 0, 1])


@pytest.mark.jax
def test_prospective_and_committed_touches_keep_the_same_guarantees():
    """Carry mixed strengths through the three specified clue-evidence seams."""
    # Two positive cards share an identity, but only the second reserves a copy.
    state = _state()
    cards = state.hand_card_ids[:, 1]
    touches = jnp.asarray([[3, 3, 0, 0, 0]], jnp.uint32)
    strength = jnp.asarray([[False, True, True, True, True]])
    pre = SimpleNamespace(
        target_player=jnp.asarray([1]), focus_card_id=jnp.asarray([-1]),
        view=SimpleNamespace(hand_card_ids=state.hand_card_ids),
    )
    local, promised = clue_promises._target_promise_masks(
        pre, touches[:, None], jnp.zeros((1, 1), jnp.uint32), strength[:, None]
    )
    assert local[0, 0, :2].tolist() == [3, 3]
    assert promised[0, 0].tolist() == [False, True, False, False, False]

    # Temporary matching and real advancement must consume those same facts.
    bank = grouped_grounding.prepare_query_bank(state, jnp.int32(0), jnp.int32(0))
    temporary = prospective_groups._write_touches(bank, cards[0], touches[0], strength[0])
    committed = clue_update._insert_good_touch_facts(
        state, cards, jnp.asarray([True]), jnp.asarray([1], jnp.uint32),
        touches, strength,
    )
    for record_bank in (temporary, committed):
        projection = promise_ledger.prepare_good_touch(record_bank, 1)
        assert projection.local_masks[0, 0, 1, :2].tolist() == [3, 3]
        assert projection.promised[0, 0, 1].tolist() == [False, True, False, False, False]
