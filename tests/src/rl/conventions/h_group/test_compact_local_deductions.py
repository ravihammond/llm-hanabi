"""Keep local alternatives and evidence exact in concealed-card storage."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import provenance, record_geometry, record_program
from rl.conventions.h_group import records, scope_records, support_lanes
from rl.conventions.h_group.game_topology import Topology


def _local_example():
    """Declare a useful R2 focus competing with an impossible extra R1.

    Returns:
        Original routes, scope words, and fixed physical-copy premises.
    """
    # Two original positions name the same Prompt card. Its alias must receive
    # every restriction, while retaining the original two-position certificate.
    routes = records.empty_play_routes(())
    routes = records.make_play_routes(
        routes.identities.at[:2].set(jnp.asarray([1, 0], jnp.int8)),
        routes.alive.at[:2].set(True),
        routes.stage_identity_masks.at[0, 0].set(1),
        routes.stage_roles.at[0, 0].set(2),
        routes.candidate_ids.at[0, 0, :2].set(1), routes.conditional)
    cards = jnp.arange(6, dtype=jnp.int32)
    words = jnp.asarray([3, 1, 3, 64, 32, 1024], jnp.uint32)
    strong = jnp.asarray([True, True, False, False, False, False])
    hidden = jnp.arange(6) < 4
    capacity = jnp.full(25, 3, jnp.int32).at[:2].set(jnp.asarray([1, 2]))
    return routes, cards, words, strong, hidden, capacity


@pytest.mark.jax
def test_compact_alternatives_publish_one_exact_scope_update():
    """Close four concealed words and preserve every unaffected reader."""
    from rl.conventions.h_group import lane_closure, lane_compact, lane_stages

    # Six current cards contain four concealed cards and two fixed visible
    # premises. The production compact contract carries only those four words.
    routes, cards, words, strong, hidden, capacity = _local_example()
    proof = provenance.card_bits(cards)
    revealed = jnp.full(50, -1, jnp.int32)
    saves = records.empty_save_routes(())
    indices = jnp.arange(4, dtype=jnp.int32)
    lookup = record_geometry.current_positions(cards)
    geometry = record_geometry.prepare_group(
        routes, jnp.int32(0), cards, revealed, lookup)
    stages = lane_stages.prepare(indices, cards)
    closure = lane_closure.prepare(
        indices, cards, words, strong, hidden, capacity, jnp.uint32(0))
    compact = lane_compact.views(
        record_program.prepare(routes), saves, 0, cards, revealed, words,
        jnp.uint32(1), lookup, geometry, stages, closure)
    generic = jax.jit(support_lanes.group_views)(
        routes, saves, 0, cards, revealed, words, proof, strong, hidden,
        capacity, jnp.uint32(0), jnp.uint32(1))

    # The R1 focus would spend the same useful copy as its supplier. Only R2
    # remains viable; ordinary exhaustion removes R1 from the third card.
    np.testing.assert_array_equal(compact.possible, [True] + [False] * 9)
    np.testing.assert_array_equal(compact.possible, generic.possible)
    np.testing.assert_array_equal(compact.certified, generic.certified)
    assert compact.domains.shape == (10, 4)
    assert not bool(compact.certified[0])
    np.testing.assert_array_equal(compact.domains[0], [2, 1, 2, 64])
    np.testing.assert_array_equal(compact.domains[compact.possible],
                                  generic.domains[generic.possible, :4])
    result, evidence = lane_compact.meet(
        compact, words, proof, jnp.asarray([3, 0], jnp.uint32), True, stages)
    np.testing.assert_array_equal(result, [2, 1, 2, 64, 32, 1024])
    np.testing.assert_array_equal(evidence[:, 0], [3, 2, 7, 8, 16, 32])
    np.testing.assert_array_equal(evidence[:, 1], 0)


def _retained_scope():
    """Place the local example in one accepted original clue group.

    Returns:
        A component bank, numerical scope, and owner-shared prepared geometry.
    """
    # This frame supplies six current positions to the local consumer. It does
    # not claim a complete physical deal or public admission of these premises.
    routes, cards, words, strong, hidden, capacity = _local_example()
    proof = provenance.card_bits(cards)
    scope = scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int32), words, words,
        jnp.zeros_like(words), strong, proof, hidden, jnp.arange(6) < 2,
        capacity, jnp.uint32(0), jnp.uint32(1), proof)
    bank = records.empty(1, Topology.standard(2))
    bank = bank.replace(
        count=bank.count.at[0].set(1),
        accepted=bank.accepted.at[0, 0, 0].set(True),
        focus_card_ids=bank.focus_card_ids.at[0, 0, 0].set(0),
        play_routes=jax.tree.map(
            lambda old, value: old.at[0, 0, 0].set(value),
            bank.play_routes, routes))
    geometry = record_geometry.prepare_group(
        routes, jnp.int32(0), cards, scope.revealed,
        record_geometry.current_positions(cards))
    geometry = geometry._replace(program=record_program.prepare(routes))
    geometry = jax.tree.map(
        lambda value: jnp.broadcast_to(value, (1, 1, 64) + value.shape),
        geometry)
    return bank, scope, geometry


@pytest.mark.jax
def test_prepared_scope_preserves_sources_and_owner_projection():
    """Share prepared operands through counts, ordered joins, and roles."""
    # Compare the same production contract with and without its prepared view.
    # A hand-worked support result prevents the comparison becoming circular.
    bank, scope, geometry = _retained_scope()
    arguments = (scope.raw, scope.original_dependencies, bank, 0, 0, scope)
    generic = scope_records.advance(*arguments)
    compact = scope_records.advance(
        *arguments, closure_indices=jnp.arange(4), geometry=geometry)
    np.testing.assert_array_equal(compact[0], [2, 1, 2, 64, 32, 1024])
    for found, wanted in zip(
        jax.tree.leaves(compact), jax.tree.leaves(generic),
    ):
        np.testing.assert_array_equal(found, wanted)

    # Training consumes just one owner's columns. Its projection must agree
    # with selecting those columns from the unchanged full-card output.
    words, proof, sources = compact
    project = jax.jit(scope_records.project_clues)
    full = project(words, proof, sources, bank, 0, 0, scope)
    owner = project(
        words, proof, sources, bank, 0, 0, scope,
        target_indices=jnp.asarray([0, 1]), closure_indices=jnp.arange(4),
        geometry=geometry)
    for found, wanted in zip(owner, full):
        np.testing.assert_array_equal(found, wanted[:2])


@pytest.mark.jax
def test_omitted_visible_conflict_and_padded_index_cannot_publish_a_deduction():
    """Retain failed-lane isolation when the mutable workspace has a hole."""
    from rl.conventions.h_group import lane_closure, lane_compact, lane_stages

    # A fixed visible R1 conflicts with the mandatory concealed R1. The fourth
    # concealed entry is padding, so its writes must not wrap to a real card.
    routes, cards, words, strong, hidden, capacity = _local_example()
    words = words.at[4].set(1)
    strong = strong.at[4].set(True)
    hidden = hidden.at[3].set(False)
    indices = jnp.asarray([0, 1, 2, 6], jnp.int32)
    revealed = jnp.full(50, -1, jnp.int32)
    lookup = record_geometry.current_positions(cards)
    geometry = record_geometry.prepare_group(
        routes, jnp.int32(0), cards, revealed, lookup)
    stages = lane_stages.prepare(indices, cards)
    closure = lane_closure.prepare(
        indices, cards, words, strong, hidden, capacity, jnp.uint32(0))
    local = lane_compact.views(
        record_program.prepare(routes), records.empty_save_routes(()), 0,
        cards, revealed, words, jnp.uint32(1), lookup, geometry,
        stages, closure)
    proof = provenance.card_bits(cards)
    result, evidence = lane_compact.meet(
        local, words, proof, jnp.asarray([3, 0], jnp.uint32), True, stages)

    # Neither an impossible alternative nor an out-of-range workspace slot
    # may narrow a domain or add evidence to a current original card.
    assert not bool(local.possible.any())
    np.testing.assert_array_equal(result, words)
    np.testing.assert_array_equal(evidence, proof)
