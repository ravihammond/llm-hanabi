"""Preserve independent Saves without speculative giver-owned connections."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import established_play_test_support as fixtures
from tests.src.rl.conventions.h_group import semantic_test_fixtures

_profile = jax.jit(semantic_model.evaluate_actions_profiled, static_argnames=("topology",))


def _giver_save_boundary(save_class):
    """Move an ambiguous established supplier into the giver's own hand.

    Args:
        save_class: Two, five, or critical protection for the focus.

    Returns:
        Machine, authority, action ID, and expected immediate and Save masks.
    """
    # Start from the independently tested recipient-uncertainty arrangements.
    if save_class == "two":
        machine, authority = fixtures._unknown_established_one_boundary()
        rank, immediate, saved = 1, (1 << 6) | (1 << 11), (1 << 1) | (1 << 21)
    else:
        machine, authority, rank, _, immediate, _, saved = (
            fixtures._delayed_save_boundary(save_class)
        )

    # Swap the same physical cards and literal knowledge, preserving the deck.
    changed = {}
    for name in ("player_hands", "card_knowledge", "ranks_revealed", "colors_revealed"):
        values = getattr(authority, name)
        changed[name] = values.at[0, 0, 1].set(values[0, 1, 1]).at[0, 1, 1].set(
            values[0, 0, 1]
        )
    authority = authority.replace(**changed)

    # The physical red focus requires protection, independently of ready colors.
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 1, 0].set(
            semantic_test_fixtures.card(rank)
        )
    )
    return machine, authority, 20 + rank, immediate, saved


@pytest.mark.jax
@pytest.mark.parametrize("save_class", ["two", "five", "critical"])
def test_save_does_not_rescue_a_speculative_giver_connection(save_class):
    """Keep independent immediate and Save alternatives without delayed branches.

    Args:
        save_class: Protection that justifies the actual focus identity.
    """
    # Inspect a real clue whose unplayable physical focus is independently saved.
    machine, authority, action, immediate, saved = _giver_save_boundary(save_class)
    result = _profile(
        machine.initialize(authority), authority, jnp.asarray([[action]]),
        jnp.asarray([[True]]), machine.topology,
    )
    meanings = result.evidence.meaning_identities
    assert result.result.follows.tolist() == [[True]]
    assert result.result.capacity_overflow.tolist() == [[False]]
    assert int(meanings.immediate_play[0, 0]) == immediate
    assert int(meanings.delayed_play[0, 0]) == 0
    assert int(getattr(meanings, f"{save_class}_save")[0, 0]) == saved
    # Each genuine named Save also supplies independent chop protection.
    assert result.evidence.save_principle.tolist() == [[True]]


def _multistage_giver_boundary(known):
    """Put a waiting giver-owned two after two established visible ones.

    Args:
        known: Whether the giver knows the two is red rather than red or blue.

    Returns:
        Machine, authority, and retained state before the rank-three clue.
    """
    # Either color has its one available; only the waiting two's color is hidden.
    authority = semantic_test_fixtures.authority_boundary(
        3, {0: (3, 1, 13, 18, 23), 1: (2, 8, 14, 19, 24),
            2: (0, 20, 12, 17, 22)}, fireworks=(0, 2, 2, 0, 0),
    )
    identities = jnp.asarray([1] if known else [1, 21])
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 1].set(
            jnp.isin(jnp.arange(25), identities)
        ).at[0, 2, :2].set(jax.nn.one_hot(jnp.asarray([0, 20]), 25)),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 1, 1].set(1)
        .at[0, 2, :2, 0].set(1),
        discard_pile=authority.discard_pile.at[0, 0, 0, 2].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    play = int(hsm_types.RouteKind.PLAY)

    # Retain each waiting-two alternative with its own already-known one.
    state = candidate_storage.update(state,
        route_variant_bits=state.route_variant_bits.at[0, :2].set(7),
        route_group_id=state.route_group_id.at[0, :2].set(0),
        route_focus_card_id=state.route_focus_card_id.at[0, :2].set(
            state.hand_card_ids[0, 0, 1]
        ),
        route_identity_mask=state.route_identity_mask.at[0, :2].set(
            jnp.asarray([2, 1 << 21], dtype=jnp.uint32)
        ),
        route_final_kind=state.route_final_kind.at[0, :2].set(play),
        route_prerequisite_count=state.route_prerequisite_count.at[0, :2].set(1),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, :2, 0, 0].set(
            state.hand_card_ids[0, 2, :2]
        ),
        route_candidate_counts=state.route_candidate_counts.at[0, :2, 0].set(1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[
            0, :2, 0
        ].set(jnp.asarray([1, 1 << 20], dtype=jnp.uint32)),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, :2, 0].set(play),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, :2, 0].set(2),
    )
    return machine, authority, state


@pytest.mark.jax
@pytest.mark.parametrize("known", [False, True], ids=["possible-two", "known-two"])
def test_later_prerequisite_requires_its_own_giver_guarantee(known):
    """Do not let a known first stage excuse an uncertain second stage.

    Args:
        known: Whether the second stage is an established red two guarantee.
    """
    # The actual red three is always protected by its independent Critical Save.
    machine, authority, state = _multistage_giver_boundary(known)
    result = _profile(
        state, authority, jnp.asarray([[22]]), jnp.asarray([[True]]), machine.topology,
    )
    assert result.result.follows.tolist() == [[True]]
    assert result.result.capacity_overflow.tolist() == [[False]]
    assert int(result.evidence.meaning_identities.delayed_play[0, 0]) == (4 if known else 0)
    assert int(result.evidence.meaning_identities.critical_save[0, 0]) & 4
