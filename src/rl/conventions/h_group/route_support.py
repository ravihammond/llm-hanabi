# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Reclaim relationships that no complete current explanation supports."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import group_choices
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import route_state
from rl.conventions.h_group import route_store


def _dependent_groups(bank):
    """Select complete alternative groups containing an unfinished connection.

    Args:
        bank: Scalar observer bank with membership mapped to bit zero.

    Returns:
        Boolean flags for every sibling of an unfinished connection.
    """
    # Save and immediate Play siblings remain alternatives to their connection.
    membership = bank.route_variant_bits != 0
    pending = jnp.any(route_state.remaining_prerequisites(bank), axis=-1)
    keys = group_choices.group_keys(bank)
    dependent = mask_reductions.lookup(
        keys, (membership & pending).astype(jnp.uint32), keys
    )
    return membership[0] & (dependent[0] != 0)


def _observer_support(state, prepared, game, variant):
    """Union complete explanations across one observer's modeled owners.

    Args:
        state: Current shared route and hand bank.
        prepared: Authority facts for the current boundary.
        game: Original game index.
        variant: Original observer membership index.

    Returns:
        Supported focus identities, candidate positions, and traversal overflow.
    """
    # A role can remain valid in another owner's model even when its own
    # owner's displayed notes omit it. Keep every complete explanation.
    bank = grouped_grounding.select_query_bank(state, game, variant)
    outer = state.variant_outer[game, variant]
    forced = _dependent_groups(bank)
    empty = (
        jnp.zeros_like(bank.route_identity_mask[0]),
        jnp.zeros_like(bank.route_candidate_counts[0], dtype=jnp.uint8),
        jnp.asarray(False), jnp.asarray(False),
    )

    def visit(owner, accumulated):
        """Add one owner's complete support without retaining its workspace.

        Args:
            owner: Modeled physical seat.
            accumulated: Focus, candidate, feasibility, and overflow unions.

        Returns:
            The same compact unions including this owner.
        """
        # Slice literal evidence before compiling this owner's promises.
        frame = jax.tree.map(
            lambda value: value[game, outer, owner][None, None, None],
            prepared.literal.frames,
        )
        literal = jax.tree.map(
            lambda value: value[game, outer, owner][None, None, None],
            prepared.literal.grounded,
        )
        support = grouped_grounding.repair_query_frame(
            bank, frame, literal, prepared.physical[game][None],
            prepared.literal.unreachable[game][None], owner,
            forced_routes=forced,
        )
        focus, candidates, feasible, overflow = accumulated
        return (
            focus | support.focus_masks, candidates | support.candidate_bits,
            feasible | support.grounding.feasible, overflow | support.overflow,
        )

    focus, candidates, feasible, overflow = jax.lax.fori_loop(
        0, state.hand_card_ids.shape[1], visit, empty
    )
    # An incomplete or wholly infeasible traversal cannot disprove each
    # independent relationship. Leave that observer's original support intact.
    unknown = overflow | ~feasible
    return (
        jnp.where(unknown, bank.route_identity_mask[0], focus),
        jnp.where(unknown, jnp.uint8(255), candidates), overflow,
    )


def _collect_memberships(state, prepared):
    """Collect surviving memberships without expanding the shared route bank.

    Args:
        state: Current relationships with original observer membership bits.
        prepared: Authority facts for this accepted public boundary.

    Returns:
        Membership, identity, candidate, and overflow arrays on original axes.
    """
    # Only compact support arrays outlive a scalar observer traversal.
    empty = (
        jnp.zeros_like(state.route_variant_bits),
        jnp.zeros_like(state.route_identity_mask),
        jnp.zeros_like(state.route_candidate_counts, dtype=jnp.uint8),
        state.capacity_overflow,
    )
    variants = state.variant_outer.shape[1]

    def visit(index, accumulated):
        """Retain one observer's supported rows in the shared accumulators.

        Args:
            index: Flattened game and observer coordinate.
            accumulated: Compact support arrays from earlier observers.

        Returns:
            Support arrays including this observer, or unchanged if inactive.
        """
        # Failed insertion must not become evidence against the previous state.
        game, variant = index // variants, index % variants
        bit = jnp.left_shift(jnp.uint32(1), variant.astype(jnp.uint32))
        membership = (state.route_variant_bits[game] & bit) != 0
        enabled = (state.variant_outer[game, variant] >= 0) & jnp.any(membership)
        enabled &= ~state.capacity_overflow[game]
        focus, candidates, overflow = jax.lax.cond(
            enabled,
            lambda: _observer_support(state, prepared, game, variant),
            lambda: (state.route_identity_mask[game],
                     jnp.full_like(state.route_candidate_counts[game], 255,
                                   dtype=jnp.uint8), jnp.asarray(False)),
        )
        pending = route_state.remaining_prerequisites(state)[game]
        supported = membership & (focus != 0)
        supported &= jnp.all(~pending | (candidates != 0), axis=-1)
        bits, identities, positions, failures = accumulated
        return (
            bits.at[game].set(bits[game] | jnp.where(supported, bit, 0)),
            identities.at[game].set(identities[game] | jnp.where(supported, focus, 0)),
            positions.at[game].set(
                positions[game] | jnp.where(supported[:, None], candidates, 0)
            ),
            failures.at[game].set(failures[game] | overflow),
        )

    return jax.lax.fori_loop(0, state.variant_outer.size, visit, empty)


def retain_supported_routes(state, prepared):
    """Remove meanings absent from every complete current explanation.

    Args:
        state: State after stable-card and public-literal lifecycle updates.
        prepared: Current authority boundary prepared from that same state.

    Returns:
        State with unsupported memberships and unused candidate slots cleared.
        Shared identities survive if any retained observer still supports them.
    """
    # Reclaim original rows directly; no retirement records or history survive.
    memberships, identities, candidates, overflow = _collect_memberships(state, prepared)
    positions = jnp.arange(state.route_candidate_card_ids.shape[-1], dtype=jnp.uint8)
    bits = jnp.left_shift(jnp.uint8(1), positions)
    retained = (candidates[..., None] & bits) != 0
    pending = route_state.remaining_prerequisites(state)
    cards = jnp.where(
        pending[..., None] & ~retained, -1, state.route_candidate_card_ids
    )
    changed = state.replace(
        route_variant_bits=memberships,
        route_identity_mask=state.route_identity_mask & identities,
        route_candidate_card_ids=cards,
        capacity_overflow=overflow,
    )
    return route_store.clear_route_rows(changed, memberships == 0)
