# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep selected-boundary Good Touch independent of action-specific preparation."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import action_projection
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import good_touch_semantics
from rl.conventions.h_group import play_semantics
from rl.conventions.h_group import selected_evaluation
from tests.src.rl.conventions.h_group import semantic_test_fixtures as semantic_cases


@jax.jit
def _prepare_boundaries(state, prepared, legal, initial, query_cache=None):
    """Exercise selected boundary preparation inside its production game map.

    Args:
        state: Independent convention states with contrasting observer rows.
        prepared: Matching immutable physical boundaries.
        legal: Enabled games for this query.
        initial: Whether this establishes original rather than refined knowledge.
        query_cache: Optional complete owner results belonging to these games.

    Returns:
        Batched views and caches, with context restored to game/variant row order.
    """
    # Selected preparation is a lane operation. Keep both games in the test and
    # give each lane the same singleton axes it receives from the public HSM.
    def one_game(local_state, local_prepared, enabled, cache):
        """Prepare one independently mapped game's current boundary.

        Args:
            local_state: This game's current convention bank.
            local_prepared: This game's original physical boundary.
            enabled: Whether its requested action is enabled.
            cache: Its previous complete owner results, if supplied.

        Returns:
            Current complete views, context, and cache for this game alone.
        """
        # Restore only the singleton game axis; variants remain independent rows.
        state, prepared, legal, cached = jax.tree.map(
            lambda value: value[None], (local_state, local_prepared, enabled, cache),
        )
        return selected_evaluation.prepare_boundary(state, prepared, legal, initial, cached)

    mapped = jax.vmap(one_game)(state, prepared, legal, query_cache)
    return jax.tree.map(
        lambda value: value.reshape((value.shape[0] * value.shape[1],) + value.shape[2:]),
        mapped,
    )


@jax.jit
def _action_specific_context(state, prepared, legal, initial):
    """Retain the original action-specific construction as an equivalence oracle.

    Args:
        state: Original or guard-refined convention state.
        prepared: Literal boundary containing selected clue or play facts.
        legal: Enabled selected actions by game.
        initial: Whether all active observers establish the original context.

    Returns:
        Good Touch facts from the original selected recipient-grounding path.
    """
    # Keep target-owner selection in the oracle even though context ignores it.
    views, actions = authority_lib.project_prepared_actions(
        state, prepared, all_outer=True, prepared_promises=None
    )
    pre = action_projection.build_pre(views, actions, legal[:, None])
    grounding = action_projection.action_grounding(views, pre, legal[:, None].shape)
    active = jnp.where(initial, views.variant_active.reshape(-1), pre.active)
    view = pre.view.replace(grounding=grounding)
    pre = pre.replace(active=active)
    context = good_touch_semantics.good_touch_context(
        view, pre,
        variant_count=views.variant_active.shape[1],
    )
    # Include the current permission contract on the action-specific geometry.
    # Both paths must agree on these facts as well as the original card fields.
    context = context.replace(established_play_cards=(
        play_semantics.established_play_permissions(view, views.variant_active.shape[1])
    ))
    return context.replace(actor_play_proof_masks=(
        play_semantics.agreed_actor_play_masks(view, pre, context)
    ))


def _uncertain_one_boundary(initial):
    """Prepare contrasting observer alternatives around a protected unknown one.

    Args:
        initial: Whether to retain broad guards or narrow them for refinement.

    Returns:
        HSM, two matching authority games, and their guarded convention states.
    """
    # Every one remains physically possible in the acting player's hidden slot.
    authority = semantic_cases.authority_boundary(
        3, {0: (0, 6, 12, 18, 24), 1: (1, 7, 13, 19, 20), 2: (2, 8, 14, 15, 21)},
        fireworks=(0, 0, 0, 0, 0),
    )
    ones = jnp.arange(25) % 5 == 0
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(ones),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 0, 0].set(1),
    )
    authority = jax.tree.map(lambda value: jnp.concatenate((value, value)), authority)
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    state = state.replace(
        variant_outer=state.variant_outer.at[:, 3].set(0),
        variant_guard_masks=state.variant_guard_masks.at[:, 3].set(
            state.variant_guard_masks[:, 0]
        ),
    )
    if not initial:
        # Both retained actor explanations stay feasible under disjoint own-card guards.
        state = state.replace(variant_guard_masks=state.variant_guard_masks.at[
            :, 0, 0
        ].set(1 << 0).at[:, 3, 0].set(1 << 5))
    return machine, authority, state


@pytest.mark.jax
@pytest.mark.parametrize("initial", [True, False], ids=["original", "refined"])
def test_selected_context_matches_action_specific_grounding(initial):
    """Preserve original and refined context across targets and disabled games.

    Args:
        initial: Whether context uses all live observers or selected-action legality.
    """
    # A clue selects another owner's witness; a play selects the acting owner's.
    machine, authority, state = _uncertain_one_boundary(initial)
    actions = jnp.asarray([[10], [5]], dtype=jnp.int32)
    legal = jnp.asarray([True, False])
    prepared = authority_lib.prepare_action_boundary(
        state, authority, actions, machine.topology
    )
    expected = _action_specific_context(state, prepared, legal, jnp.bool_(initial))
    actual = _prepare_boundaries(
        state, prepared, legal, jnp.bool_(initial)
    ).context.good_touch

    # Compare every context field, including protected counts and proof overflow.
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for observed, wanted in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        assert jnp.array_equal(observed, wanted)
    assert not bool(jnp.any(actual.capacity_overflow))
    assert bool(jnp.any(actual.base_feasible.reshape(2, -1)[1])) is initial


def _reused_boundary(previous, state, prepared, legal):
    """Present a previous projection to the selected boundary reuse seam.

    Args:
        previous: Complete previous query with its retained owner results.
        state: Current observer mapping and restrictions.
        prepared: Immutable physical boundary shared by both queries.
        legal: Current enabled actions by game.

    Returns:
        Newly projected views and context for the current query.
    """
    # Reuse only complete owner queries; every current view and context is rebuilt.
    return _prepare_boundaries(
        state, prepared, legal, False, query_cache=previous.query_cache
    )


@pytest.mark.jax
@pytest.mark.parametrize("changed", [False, True], ids=["remapped", "restricted"])
def test_reused_selected_boundary_rebuilds_current_context(changed):
    """Keep full current views and giver agreement after observer rows change.

    Args:
        changed: Whether one remapped interpretation receives a new restriction.
    """
    # Retain one completed boundary before reordering its two actor explanations.
    machine, authority, state = _uncertain_one_boundary(False)
    actions = jnp.asarray([[10], [5]], dtype=jnp.int32)
    legal = jnp.asarray([True, False])
    prepared = authority_lib.prepare_action_boundary(
        state, authority, actions, machine.topology
    )
    previous = _prepare_boundaries(state, prepared, legal, True)
    order = jnp.arange(state.variant_outer.shape[1]).at[0].set(3).at[3].set(0)
    current = state.replace(
        variant_outer=state.variant_outer[:, order],
        variant_guard_masks=state.variant_guard_masks[:, order],
    )
    if changed:
        # One changed row must be repaired while the unchanged row remains reusable.
        current = current.replace(variant_guard_masks=(
            current.variant_guard_masks.at[:, 3, 0].set(1 << 10)
        ))
    actual = _reused_boundary(previous, current, prepared, legal)
    expected = _prepare_boundaries(current, prepared, legal, False)

    # Global agreement and current query coordinates must be rebuilt after reuse.
    for observed, wanted in zip(
        jax.tree.leaves((actual.views, actual.context)),
        jax.tree.leaves((expected.views, expected.context)),
    ):
        assert jnp.array_equal(observed, wanted)
