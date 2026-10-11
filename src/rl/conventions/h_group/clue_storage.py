# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Use the same bounded insertion for clue admission and committed meanings."""

import functools

import jax
import jax.numpy as jnp

from rl.conventions.h_group import clue_update
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import route_store


def needs_full_views(state):
    """Select tight boundaries that need every observer's storage requirements.

    Args:
        state: Original bounded route, fact, and observer storage.

    Returns:
        One Boolean per game requiring exact prospective insertion.
    """
    # Outside observers need one group; a recipient can need five. When their
    # upper bound does not fit, insertion decides which facts merge or retire.
    live = state.variant_outer >= 0
    count = jnp.sum(live, axis=-1)
    seats = jnp.arange(state.hand_card_ids.shape[1])
    largest = jnp.max(jnp.sum(
        live[..., None] & (state.variant_outer[..., None] == seats), axis=1
    ), axis=-1)
    groups = count + (hsm_types.MAX_CONNECTION_LANES - 1) * largest
    touches = groups * state.hand_card_ids.shape[-1]
    return (
        (jnp.sum(state.good_touch_variant_bits == 0, axis=-1) < touches)
        | (jnp.sum(state.route_variant_bits == 0, axis=-1)
           < (hsm_types.MAX_CONNECTION_LANES + 4) * groups)
        | (jnp.sum(~live, axis=-1) < groups - count)
    )


def select_parent(tree, parents, batch_size, variants):
    """Read one parent interpretation per game without copying the whole bank.

    Args:
        tree: Flattened action facts with one row per game and observer.
        parents: Selected parent indices, one per game.
        batch_size: Number of games.
        variants: Number of observer rows per game.

    Returns:
        The same fact structure containing only the selected parent rows.
    """
    # Restore the game axis only long enough to select the requested parent.
    rows = jnp.arange(batch_size)
    return jax.tree.map(
        lambda value: value.reshape((batch_size, variants) + value.shape[1:])[
            rows, parents
        ], tree,
    )


def _insert_group(index, state, *, insertion, memberships,
                  ordered, follows, group_id):
    """Insert one allocated explanation with its own focus and side promises.

    Args:
        index: Position in the bounded list of allocated explanations.
        state: Storage after preceding explanations have been inserted.
        insertion: Compact validated facts for each original parent.
        memberships: Allocated child memberships by game, parent, and group.
        ordered: Nonempty child coordinates followed by inactive sentinels.
        follows: Following parent flags by game and observer.
        group_id: Shared identifier for this clue's stored explanations.

    Returns:
        Storage with this explanation inserted or explicit capacity overflow.
    """
    # Keep the group's exact masks attached to the parent that validated them.
    batch_size, variants, groups = memberships.shape
    rows = jnp.arange(batch_size)
    candidate = ordered[:, index]
    valid = candidate < variants * groups
    parent = jnp.where(valid, candidate // groups, 0)
    group = jnp.where(valid, candidate % groups, 0)
    selected = select_parent(insertion, parent, batch_size, variants)
    return clue_update.apply_following_clue(
        state, selected, valid & follows[rows, parent],
        memberships[rows, parent, group], group, group_id,
    )


def insert_clue(state, pre, projection, insertion, accepted, follows):
    """Allocate and insert a clue's complete set of validated explanations.

    Args:
        state: Original bounded convention storage.
        pre: Flattened clue facts for all observers of one action per game.
        projection: Exact validated groups and their useful-card promises.
        insertion: Immutable validated meanings prepared with this projection.
        accepted: Flattened authority acceptance flags.
        follows: Flattened following flags established by the giver.

    Returns:
        New bounded storage, including explicit overflow for an incomplete insert.
        The caller owns rollback; admission callers discard the entire result.
    """
    # Literal elimination can free storage before the accepted groups are split.
    batch_size = state.variant_outer.shape[0]
    prepared, memberships, _, _, _ = clue_update.prepare_following_clue_variants(
        state, pre, projection, accepted, follows, batch_size
    )
    flat = memberships.reshape(batch_size, -1)
    candidates = jnp.arange(flat.shape[1])
    ordered = jnp.sort(jnp.where(flat != 0, candidates, flat.shape[1]), axis=1)
    ordered = ordered[:, :hsm_types.MAX_OBSERVER_VARIANTS]
    count = jnp.max(jnp.sum(ordered < flat.shape[1], axis=1))

    # Replacement can temporarily need extra rows until every observer moves.
    working = route_store.extend_routes(prepared, hsm_types.MAX_CONNECTION_LANES + 4)
    insert = functools.partial(
        _insert_group,
        insertion=insertion,
        memberships=memberships, ordered=ordered,
        follows=follows.reshape(batch_size, -1),
        group_id=route_store.available_group_id(prepared),
    )
    updated = jax.lax.fori_loop(0, count, insert, working)
    return route_store.fit_routes(updated, state.route_variant_bits.shape[1])


def capacity_available(state, pre, projection, insertion, action_shape):
    """Check tight storage using precisely the insertion that advancement uses.

    Args:
        state: Original shared bank, never replicated across candidate actions.
        pre: Flattened action facts with all observers enabled on tight games.
        projection: Exact validated groups and useful-card masks.
        insertion: Immutable validated insertion facts on those same rows.
        action_shape: Static game and action counts preceding the observer axis.

    Returns:
        Per-row admission flags from complete prospective insertion.
    """
    # Visit candidates one at a time; only the Boolean result escapes each bank.
    batch_size, action_count = action_shape
    variants = pre.active.size // (batch_size * action_count)
    tight = needs_full_views(state)

    def inspect(action):
        """Try one candidate's complete set of meanings without retaining it.

        Args:
            action: Candidate column to inspect.

        Returns:
            Per-game flags indicating whether all meanings fit together.
        """
        # Restore the observer axis before selecting this candidate's evidence.
        selected = jax.tree.map(
            lambda value: value.reshape(
                action_shape + (variants,) + value.shape[1:]
            )[:, action].reshape((batch_size * variants,) + value.shape[1:]),
            (pre, projection, insertion),
        )
        selected_pre, selected_projection, selected_insertion = selected
        enabled = selected_pre.active & (selected_pre.action_kind >= 2)
        enabled &= jnp.repeat(tight, variants)
        # Match advancement's cleanup before measuring the remaining slots.
        live = selected_pre.view.variant_live.reshape(batch_size, variants)
        original = observer_state.retain_variants(
            state, ~tight[:, None] | live, variants
        )
        return jax.lax.cond(
            jnp.any(enabled),
            lambda: ~insert_clue(
                original, selected_pre, selected_projection, selected_insertion,
                enabled, enabled,
            ).capacity_overflow,
            lambda: ~state.capacity_overflow,
        )

    # Selected actions need no inner loop. Every query preserves prior overflow,
    # even when the bank has enough free space to skip prospective insertion.
    if action_count == 1:
        return jnp.repeat(inspect(jnp.int32(0)), variants)
    fits = jax.lax.cond(
        jnp.any(tight), lambda: jax.lax.map(inspect, jnp.arange(action_count)).T,
        lambda: jnp.broadcast_to(~state.capacity_overflow[:, None], action_shape),
    )
    return jnp.broadcast_to(fits[..., None], action_shape + (variants,)).reshape(-1)


def condition_capacity(state, pre, analysis, projection, insertion, action_shape, enabled=True):
    """Apply complete storage admission after semantic validation has finished.

    Args:
        state: Original bounded storage.
        pre: Flattened candidate and observer facts.
        analysis: Conditioned meanings retaining semantic proof failures.
        projection: Validated groups and their exact masks.
        insertion: The same immutable meanings later used for committed insertion.
        action_shape: Static game and candidate counts.
        enabled: Whether this candidate needs its final storage admission proof.

    Returns:
        Analysis with exact tight-bank admission and preserved proof failures.
    """
    # A storage check cannot rescue an incomplete semantic proof.
    fits = jax.lax.cond(
        enabled,
        lambda: capacity_available(state, pre, projection, insertion, action_shape),
        lambda: jnp.ones_like(analysis.capacity_ok),
    )
    return analysis.replace(capacity_ok=analysis.capacity_ok & fits)
