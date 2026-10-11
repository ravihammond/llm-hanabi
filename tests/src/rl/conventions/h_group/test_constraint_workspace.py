"""Keep propagation scratch local to a small group of observer variants."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import batching, candidate_storage
from rl.conventions.h_group import (
    constraint_propagation,
    game_topology,
    hsm_types,
)
from rl.conventions.h_group import identity_relationships


def _boundary(players=5):
    """Initialize a real HSM without loading unrelated game environments.

    Args:
        players: Standard player count selecting the retained bank geometry.

    Returns:
        Production state, public literal masks, and visible physical identities.
    """
    # Initialization reads these reset authority fields; no engine turn is needed.
    topology = game_topology.Topology.standard(players)
    machine = h_group.HSM(topology)
    shape = (1, players, topology.hand_size)
    literal = jnp.full(shape, 31, jnp.uint32)
    physical = jnp.ones(shape, jnp.uint32)

    def initialize(knowledge):
        """Compile reset allocation together instead of many eager operations.

        Args:
            knowledge: Reset literal identity indicators for every hand.

        Returns:
            The production initializer's empty convention state.
        """
        # Actual identities do not affect creation of the empty semantic bank.
        authority = SimpleNamespace(
            player_hands=jnp.zeros(shape + (5, 5), jnp.int8),
            card_knowledge=knowledge,
        )
        return machine.initialize(authority)

    state = jax.jit(initialize)(jnp.ones(shape + (25,), jnp.bool_))
    return state, literal, physical


def _equations(graph):
    """Visit compiled trace equations without rendering a large text report.

    Args:
        graph: Closed trace of the public propagation operation.

    Yields:
        Each equation, including nested loops and compiled helper calls.
    """
    # A small traversal stack preserves native shape information for the check.
    pending = [graph]
    while pending:
        item = pending.pop()
        if isinstance(item, jax.core.ClosedJaxpr):
            pending.append(item.jaxpr)
        elif isinstance(item, jax.core.Jaxpr):
            for equation in item.eqns:
                yield equation
                pending.extend(equation.params.values())
        elif isinstance(item, (tuple, list)):
            pending.extend(item)
        elif isinstance(item, dict):
            pending.extend(item.values())


@pytest.mark.jax
def test_propagation_does_not_copy_shared_banks_for_every_variant():
    """Shared relationships and supplier windows expand only for a small tile."""
    state, literal, physical = _boundary()
    graph = jax.make_jaxpr(constraint_propagation.advance)(
        state, literal, physical
    )
    # These full-width products defeat bounded scratch even if solving is tiled.
    full_width_shapes = {
        state.variant_outer.shape + state.relation_words.shape[1:],
        state.variant_outer.shape + state.route_candidate_card_ids.shape[1:],
    }
    expanded = {
        variable.aval.shape
        for equation in _equations(graph)
        for variable in equation.outvars
        if getattr(variable.aval, "shape", ()) in full_width_shapes
    }
    assert not expanded, f"shared banks copied across every variant: {expanded}"


def _late_variant_boundary():
    """Put different games' Prompt meanings in different late observer rows.

    Returns:
        Two games whose only forced supplier belongs to row 17 or row 31.
    """
    # Both rows observe the same hidden hand, but only one owns the Prompt.
    state, literal, physical = _boundary(2)

    def arrange(state):
        """Install original memberships without expanding any production bank.

        Args:
            state: One freshly initialized two-player convention state.

        Returns:
            Two independent states with their Prompt on different variant rows.
        """
        state = jax.tree.map(lambda value: jnp.repeat(value, 2, axis=0), state)
        state = state.replace(
            variant_outer=state.variant_outer.at[:, jnp.asarray([17, 31])].set(
                1
            ),
            variant_guard_masks=state.variant_guard_masks.at[
                :, jnp.asarray([17, 31])
            ].set(hsm_types.FULL_IDENTITY_MASK),
        )
        return candidate_storage.update(
            state,
            route_variant_bits=state.route_variant_bits.at[:, 0].set(
                jnp.asarray([1 << 17, 1 << 31], jnp.uint32)
            ),
            route_group_id=state.route_group_id.at[:, 0].set(0),
            route_focus_card_id=state.route_focus_card_id.at[:, 0].set(0),
            route_identity_mask=state.route_identity_mask.at[:, 0].set(2),
            route_final_kind=state.route_final_kind.at[:, 0].set(
                hsm_types.RouteKind.PLAY
            ),
            route_prerequisite_count=state.route_prerequisite_count.at[
                :, 0
            ].set(1),
            route_candidate_card_ids=state.route_candidate_card_ids.at[
                :, 0, 0, 0
            ].set(5),
            route_candidate_counts=state.route_candidate_counts.at[:, 0, 0].set(
                1
            ),
            route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[
                :, 0, 0
            ].set(
                1
            ),
            route_prerequisite_kinds=state.route_prerequisite_kinds.at[
                :, 0, 0
            ].set(hsm_types.RouteKind.PROMPT),
            route_prerequisite_owners=state.route_prerequisite_owners.at[
                :, 0, 0
            ].set(1),
        )

    state = jax.jit(arrange)(state)
    literal = jnp.full((2,) + literal.shape[1:], 3, jnp.uint32)
    physical = jnp.ones_like(literal).at[:, 0, 0].set(2)
    return state, literal, physical


@pytest.mark.jax
def test_late_variant_tiles_keep_original_membership_and_hide_own_truth():
    """Rows in later tiles keep their own meanings in independent parallel games."""
    state, literal, physical = _late_variant_boundary()
    solve = jax.jit(
        lambda *args: batching.map_games(constraint_propagation.advance, *args)
    )
    result = solve(state, literal, physical)
    # Tile offsets must never reinterpret original bit 17 or bit 31 as bit zero.
    assert result.variant_guard_masks[:, 17, 0].tolist() == [1, 3]
    assert result.variant_guard_masks[:, 31, 0].tolist() == [3, 1]
    changed_truth = solve(state, literal, physical.at[:, 1].set(4))
    assert jnp.array_equal(
        result.variant_guard_masks, changed_truth.variant_guard_masks
    )
    assert jnp.array_equal(result.route_variant_bits, state.route_variant_bits)
    assert jnp.array_equal(result.variant_outer, state.variant_outer)
    # An overflowed neighbour retains its original guards, including late rows.
    overflow = state.replace(capacity_overflow=jnp.asarray([False, True]))
    preserved = solve(overflow, literal, physical)
    assert jnp.array_equal(
        preserved.variant_guard_masks[1], state.variant_guard_masks[1]
    )
    assert jnp.array_equal(
        preserved.variant_guard_masks[0], result.variant_guard_masks[0]
    )


@pytest.mark.jax
def test_tiled_records_and_routes_use_four_simultaneous_rounds():
    """A Route starts a deduction chain, advancing only one link per round."""
    state, literal, physical = _late_variant_boundary()

    def connect(state):
        """Retain a four-link equality chain in both observers' original hands.

        Args:
            state: Two production states with different late Prompt memberships.

        Returns:
            States with equalities joining the five hidden hand positions.
        """
        # The Prompt is the only initial reason to identify any card in the chain.
        for position in range(4):
            sources = jnp.zeros((2, 2, 5), jnp.bool_)
            sources = sources.at[:, 1, position : position + 2].set(True)
            state = identity_relationships.insert_equality(
                state,
                removed_card_id=jnp.full((2,), 40 + position, jnp.int32),
                actor=jnp.zeros((2,), jnp.int32),
                sources=sources,
                enabled=jnp.asarray([[False, True], [False, True]]),
            )
        return state

    state = jax.jit(connect)(state)
    solve = jax.jit(
        lambda *args: batching.map_games(constraint_propagation.advance, *args)
    )
    result = solve(state, literal, physical)
    # Round one identifies card zero. Rounds two through four reach cards 1–3;
    # card four must wait, because both operators read the same previous snapshot.
    assert result.variant_guard_masks[0, 17].tolist() == [1, 1, 1, 1, 3]
    assert result.variant_guard_masks[1, 31].tolist() == [1, 1, 1, 1, 3]
    assert result.variant_guard_masks[0, 31].tolist() == [3, 3, 3, 3, 3]
    assert jnp.array_equal(result.relation_words, state.relation_words)
