# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Reclaim equivalent current clue groups without flattening their alternatives."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import group_choices
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import route_store


def _matching_records(state, row):
    """Compare one complete prescription with every stored route.

    Args:
        state: Current bounded route bank.
        row: Route supplying the prescription being compared.

    Returns:
        Flags for equal prescriptions apart from group, membership, and identities.
    """
    # Equal identities alone cannot make different connections interchangeable.
    matching = jnp.ones_like(state.route_variant_bits, dtype=jnp.bool_)
    for name, values in route_store._route_fields(state).items():
        if name not in {"route_group_id", "route_variant_bits", "route_identity_mask"}:
            matching &= route_store._equal_field(values, values[:, row])
    return matching


def _include_alternative(state, keys, bit, identities, row, covered, missing):
    """Compare one incoming alternative against every original group.

    Args:
        state: Immutable route bank used for all comparisons.
        keys: Complete clue-group and focus keys.
        bit: One observer membership per game.
        identities: This observer's incoming alternative identities.
        row: Incoming route index.
        covered: Identities of each route matched by incoming alternatives.
        missing: Flags for groups lacking an incoming identity and prescription.

    Returns:
        Updated matched identity sets and missing-group flags.
    """
    # Compare one row at a time to avoid materializing a route-pair tensor.
    matching = _matching_records(state, row)
    present = (state.route_variant_bits & bit[:, None]) != 0
    matching_identities = jnp.where(matching & present, state.route_identity_mask, 0)
    found = mask_reductions.lookup(keys, matching_identities, keys)
    return (
        covered | jnp.where(matching, identities[:, None], 0),
        missing | ((identities[:, None] & ~found) != 0),
    )


def _equivalent_for_observer(state, keys, incoming, bit):
    """Compare complete alternatives independently of their identity partitions.

    Args:
        state: Immutable route bank containing the incoming group.
        keys: Complete clue-group and focus keys.
        incoming: Flags selecting rows in the incoming group.
        bit: One observer membership per game.

    Returns:
        Equivalent memberships for each stored group's rows.
    """
    # Require both directions: no missing new alternative and no extra old one.
    present = (state.route_variant_bits & bit[:, None]) != 0
    incoming_identities = jnp.where(incoming & present, state.route_identity_mask, 0)
    initial = (jnp.zeros_like(incoming_identities), jnp.zeros_like(present))

    def compare(row, carry):
        """Compare a live incoming alternative with all retained groups.

        Args:
            row: Incoming route index.
            carry: Covered identity sets and missing-group flags.

        Returns:
            Masks incorporating this alternative, or unchanged for empty rows.
        """
        # Skip unused storage and other groups rather than comparing their data.
        identities = incoming_identities[:, row]
        return jax.lax.cond(
            jnp.any(identities != 0),
            lambda: _include_alternative(state, keys, bit, identities, row, *carry),
            lambda: carry,
        )

    covered, missing = jax.lax.fori_loop(0, incoming.shape[1], compare, initial)
    extra = present & ((state.route_identity_mask & ~covered) != 0)
    extra = mask_reductions.lookup(keys, jnp.where(extra, bit[:, None], 0), keys)
    present_bits = mask_reductions.lookup(
        keys, jnp.where(present, bit[:, None], 0), keys
    )
    return present_bits & ~jnp.where(missing, bit[:, None], 0) & ~extra


def _equivalent_memberships(state, keys, incoming, memberships):
    """Collect equivalence without combining different observers' identities.

    Args:
        state: Immutable route bank containing the incoming group.
        keys: Complete clue-group and focus keys.
        incoming: Flags selecting rows in the incoming group.
        memberships: Observer memberships allowed to coalesce.

    Returns:
        Equivalent observer memberships for each stored group's rows.
    """
    # One observer at a time keeps the workspace independent of variant count.
    def compare_observer(carry):
        """Compare the next observer while keeping earlier answers separate.

        Args:
            carry: Remaining observers and accumulated equivalent memberships.

        Returns:
            Remaining observers and equivalences including this observer.
        """
        remaining, equivalent = carry
        bit = remaining & (jnp.uint32(0) - remaining)
        # Identity unions are valid only within the same complete prescription.
        matching = _equivalent_for_observer(state, keys, incoming, bit)
        return remaining & ~bit, equivalent | matching

    initial = (memberships, jnp.zeros_like(state.route_variant_bits))
    return jax.lax.while_loop(
        lambda carry: jnp.any(carry[0] != 0), compare_observer, initial
    )[1]


def coalesce_focus_groups(state, group_id, focus, memberships):
    """Keep one copy of equivalent current prescriptions for an accepted focus.

    Args:
        state: Current records after accepted meanings have been reconciled.
        group_id: Incoming group identifiers, one per game.
        focus: Incoming Stable Card IDs, one per game.
        memberships: Accepted observer memberships eligible for compaction.

    Returns:
        State with equivalent earlier memberships removed and empty rows freed.
    """
    # Keep independent connections whenever their complete alternatives differ.
    same_focus = state.route_focus_card_id == focus[:, None]
    incoming = same_focus & (state.route_group_id == group_id[:, None])
    older = same_focus & ~incoming & (state.route_variant_bits != 0)

    def compact():
        """Reclaim earlier copies only for observers with matching groups.

        Returns:
            State with redundant observer memberships and empty rows removed.
        """
        # Stable group keys keep alternatives separate from independent clues.
        equivalent = _equivalent_memberships(
            state, group_choices.group_keys(state), incoming, memberships
        )
        bits = state.route_variant_bits & ~jnp.where(older, equivalent, 0)
        return route_store.clear_route_rows(
            state.replace(route_variant_bits=bits), bits == 0
        )

    return jax.lax.cond(
        jnp.any(older & ((state.route_variant_bits & memberships[:, None]) != 0)),
        compact, lambda: state,
    )
