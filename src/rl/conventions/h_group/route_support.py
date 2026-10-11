# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Reclaim relationships that no complete current explanation supports."""

import functools

import jax
import jax.numpy as jnp

from rl.conventions.h_group import group_choices
from rl.conventions.h_group import conditional_finesse
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import grounding_batches
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import query_frames
from rl.conventions.h_group import route_constraints
from rl.conventions.h_group import route_state
from rl.conventions.h_group import route_store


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
    forced = group_choices.conditional_membership(
        bank, bank.route_variant_bits != 0
    )[0]
    empty = (
        jnp.zeros_like(bank.route_identity_mask[0]),
        jnp.zeros_like(bank.route_candidate_counts[0], dtype=jnp.uint8),
        jnp.asarray(False), jnp.asarray(False),
    )

    def visit(position, accumulated, *, self_hand_size):
        """Add one owner's complete support without retaining its workspace.

        Args:
            position: Owner offset from the original observer's seat.
            accumulated: Focus, candidate, feasibility, and overflow unions.
            self_hand_size: Fixed real-hand width for SELF, or None for foreign.

        Returns:
            The same compact unions including this owner.
        """
        # Keep bank-derived scratch inside this owner's workspace. Pairing the
        # bank with the changing owner prevents invariant preparation arrays
        # from remaining live across every iteration of this loop.
        owner = (outer + position) % state.hand_card_ids.shape[1]
        owner, query_bank = grouped_grounding.optimization_barrier((owner, bank))
        # Slice literal evidence before compiling this owner's promises.
        query = query_frames.select_query(
            prepared.literal.frames, prepared.literal.grounded, (game, outer, owner),
        )
        support = grouped_grounding.repair_query_frame(
            query_bank, query.frame, query.witness, prepared.physical[game][None],
            prepared.literal.unreachable[game][None], owner,
            forced_routes=forced, self_hand_size=self_hand_size,
        )
        focus, candidates, feasible, overflow = accumulated
        return (
            focus | support.focus_masks, candidates | support.candidate_bits,
            feasible | support.grounding.feasible, overflow | support.overflow,
        )

    own = visit(0, empty, self_hand_size=state.hand_card_ids.shape[-1])
    focus, candidates, feasible, overflow = jax.lax.fori_loop(
        1, state.hand_card_ids.shape[1], functools.partial(visit, self_hand_size=None), own,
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
        focus, candidates, overflow = grounding_batches.run_if_needed(
            enabled,
            lambda: _observer_support(state, prepared, game, variant),
            (state.route_identity_mask[game],
             jnp.full_like(state.route_candidate_counts[game], 255,
                           dtype=jnp.uint8), jnp.asarray(False)),
        )
        pending = route_state.evidence_prerequisites(state)[game]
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
        State with unsupported memberships and supplier eligibility removed.
        Original Prompt positions and shared identities remain wherever needed
        by a retained observer's complete explanation.
    """
    # Reclaim original rows directly without allocating replacement records.
    memberships, identities, candidates, overflow = _collect_memberships(state, prepared)
    positions = jnp.arange(state.route_candidate_card_ids.shape[-1], dtype=jnp.uint8)
    bits = jnp.left_shift(jnp.uint8(1), positions)
    retained = (candidates[..., None] & bits) != 0
    pending = route_state.evidence_prerequisites(state)
    # A Prompt position can be a safe earlier attempt without ever supplying
    # the requested identity. Its original position is part of the proof.
    prompt = (
        state.route_prerequisite_kinds & hsm_types.ROUTE_KIND_MASK
    ) == int(hsm_types.RouteKind.PROMPT)
    prompt |= route_constraints.stages(state)
    cards = jnp.where(
        pending[..., None] & ~retained & ~prompt[..., None],
        -1, state.route_candidate_card_ids,
    )
    # Original Prompt positions also describe safe prefixes. Keep their IDs,
    # but only supported suppliers may retain a claim that omission can remove.
    shifts = jnp.arange(hsm_types.MAX_PREREQUISITES, dtype=jnp.uint32) * 5
    eligible = jnp.where(pending, candidates & 31, 31).astype(jnp.uint32)
    eligible = jnp.sum(eligible << shifts, axis=-1, dtype=jnp.uint32)
    changed = state.replace(
        route_variant_bits=memberships,
        route_identity_mask=state.route_identity_mask & identities,
        route_candidate_card_ids=cards,
        route_candidate_eligibility=state.route_candidate_eligibility & eligible,
        capacity_overflow=overflow,
    )
    changed = conditional_finesse.retain_explanations(state, changed)
    return route_store.clear_route_rows(changed, changed.route_variant_bits == 0)
