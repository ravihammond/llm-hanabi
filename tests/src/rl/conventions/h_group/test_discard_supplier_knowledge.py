# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve every independently known supplier when learning from a discard."""

import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases
from tests.src.rl.conventions.h_group.finesse_connection_test_support import complete_deck
from tests.src.rl.conventions.h_group.discard_test_support import finesse_saved_two_boundary
from tests.src.rl.conventions.h_group.test_discard_inference import (
    _bob_supported_identities,
)


def _independent_supplier_boundary(supplier_knowledge):
    """Arrange an identified supplier beside an unrelated ambiguous positive card.

    Args:
        supplier_knowledge: Literal clues, a retained identity, or actor copy counts.

    Returns:
        Production HSM, physical boundary, convention state, and ambiguous mask.
    """
    # The count case hides Alice's spare R1 among R1/G1, while Bob visibly holds
    # every G1. The other cases identify Bob's spare R1 directly or by retention.
    counted = supplier_knowledge == "counts"
    hands = ({0: (6, 0, 0, 18, 24), 1: (10, 5, 10, 10, 22)} if counted else
             {0: (6, 0, 8, 18, 24), 1: (7, 10, 0, 16, 22)})
    source_owner = 0 if counted else 1
    alternative = 5 if supplier_knowledge == "retained" else 10
    source_mask = 1 if supplier_knowledge == "literal" else 1 | (1 << alternative)
    ambiguous = (1 << 0) | (1 << (5 if counted else 10))
    authority = complete_deck(cases.authority_boundary(
        2, hands, fireworks=(0, 0, 0, 0, 0)
    ), hands)
    masks = jnp.asarray([1, ambiguous, source_mask], jnp.uint32)
    owners, slots = jnp.asarray([0, 1, source_owner]), jnp.asarray([1, 1, 2])
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, owners, slots].set(
            (masks[:, None] & hsm_types.IDENTITY_BITS) != 0
        ),
        ranks_revealed=authority.ranks_revealed.at[0, owners, slots, 0].set(1),
        info_tokens=jnp.zeros_like(authority.info_tokens).at[0, :5].set(1),
        deck=authority.deck.at[0, 10].set(authority.deck[0, 11])
        .at[0, 11].set(authority.deck[0, 10]),
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority).replace(early_game_active=jnp.asarray([False]))

    # Only the target and the ambiguous card have positive convention meaning.
    records = [(0, 1, 1, hsm_types.EvidenceKind.WEAK_POSITIVE),
               (1, 1, ambiguous, hsm_types.EvidenceKind.WEAK_POSITIVE)]
    if supplier_knowledge == "retained":
        records.append((1, 2, 1, hsm_types.EvidenceKind.IDENTITY_ONLY))
    for owner, slot, mask, kind in records:
        state = observer_state.insert_good_touch_facts(
            state, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, owner, slot],
            identity_mask=jnp.asarray([mask], jnp.uint32),
            variant_bits=jnp.asarray([3], jnp.uint32), evidence_kind=kind,
        )
    return machine, authority, state, ambiguous


@pytest.mark.jax
@pytest.mark.parametrize("supplier_knowledge", ["literal", "retained", "counts"])
def test_trusted_discard_keeps_nonpositive_suppliers_and_hidden_ambiguity(supplier_knowledge):
    """Keep an unrelated hidden alternative when an identified copy justifies discard.

    Args:
        supplier_knowledge: How the independent source is already identified.
    """
    # The existing supplier is enough to justify Alice's discard in every case.
    # Bob's ambiguous positive card need not become another R1 supplier.
    machine, authority, state, ambiguous = _independent_supplier_boundary(supplier_knowledge)
    assert _bob_supported_identities(machine, authority, state, 1) == ambiguous

    after, discard = cases.selected_turn(state, authority, 1, num_players=2)
    assert discard.follows.tolist() == [True]
    assert discard.violations.tolist() == [False]
    assert discard.capacity_overflow.tolist() == [False]
    assert int(jnp.argmax(after.player_hands[0, 0, 4].reshape(-1))) == 1
    assert _bob_supported_identities(machine, after, discard.next_state, 1) == ambiguous


@pytest.mark.jax
def test_finesse_blocked_duplicate_discard_does_not_teach_a_hidden_supplier():
    """Preserve hidden Save ambiguity when a required Finesse vetoes discard."""
    # Alice's R2 remains independently duplicated, but she first owes the Y1
    # connecting Bob's Y2. Her refused response cannot identify Bob's saved two.
    machine, authority, state = finesse_saved_two_boundary()
    either_two = (1 << 1) | (1 << 11)
    assert _bob_supported_identities(machine, authority, state, 1) == either_two

    # Public removal still occurs, while the untrusted action adds no premise.
    after, discard = cases.selected_turn(state, authority, 1, num_players=2)
    assert discard.follows.tolist() == [False]
    assert discard.violations.tolist() == [True]
    assert discard.capacity_overflow.tolist() == [False]
    assert _bob_supported_identities(machine, after, discard.next_state, 1) == either_two


