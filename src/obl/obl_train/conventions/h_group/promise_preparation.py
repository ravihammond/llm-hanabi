# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Prepare stored promises for repeated checks of the same cards.

Call prepare_promises to calculate the current promises and the versions that
leave out each target card. The other helpers read these saved results instead
of calculating them again. Reuse them only while hands, stored meanings, variant
memberships, and Route cursors stay unchanged; hand guards may change.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import card_notes
from obl.obl_train.conventions.h_group import hsm_types


class PreparedPromises(NamedTuple):
    """Store current promises and versions that omit one target card.

    Keep the ordinary result in current and the card-omission results in
    omitted. Add hand-slot and target-player axes to the omitted results so
    callers can choose a target. Leave out hand guards and let callers check
    whether state has changed before reusing the values.

    Attributes:
        current: Raw constraints compiled from the current retained record bank.
        omitted: Target-omitted constraints with leading slot and target-owner
            axes.
    """

    current: hsm_types.PromiseProjection
    omitted: hsm_types.PromiseProjection


def current_promises(
    state: hsm_types.HSMState,
    variant_limit: int,
    prepared: PreparedPromises | None = None,
) -> hsm_types.PromiseProjection:
    """Return saved current promises or calculate them from state.

    Return prepared.current directly when a saved result is supplied. Otherwise,
    read the state's stored meanings for the requested variants and calculate
    their card restrictions. Use a saved value without checking whether it still
    matches state.

    Args:
        state: Current hands and retained record memberships.
        variant_limit: Number of leading observer rows being projected.
        prepared: Optional bank built with the same hands, memberships, cursors,
            and variant_limit. Only observer guards may have changed since
            capture.

    Returns:
        Raw promises with card fields shaped [games, variants, owners,
        hand_slots]. A supplied bank returns its current projection without
        recompilation.
    """
    return (
        card_notes.compile_promises(state, variant_limit)
        if prepared is None
        else prepared.current
    )


def omitted_slot_promises(
    state: hsm_types.HSMState,
    variant_limit: int,
    slot: jax.Array,
    prepared: PreparedPromises | None = None,
) -> hsm_types.PromiseProjection:
    """Return promises with each player's card at one slot left out.

    Select the requested slot when saved results are supplied. Otherwise,
    calculate one result per player, leaving out that player's card at the slot.
    Keep the target-player axis before the ordinary game and variant axes.

    Args:
        state: Current hands and retained record memberships.
        variant_limit: Number of leading observer rows being projected.
        slot: Scalar hand-slot index, valid for the current topology.
        prepared: Optional bank compatible with state and variant_limit under
            the guard-only reuse contract of PreparedPromises.

    Returns:
        Raw projections with leading target-owner axis, followed by the ordinary
        [games, variants, modeled_owners, hand_slots] card coordinates. Each
        target owner's card at slot has its own meanings omitted; absent cards
        do not select a target.
    """
    if prepared is not None:
        return jax.tree.map(lambda values: values[slot], prepared.omitted)
    compile_target = functools.partial(
        card_notes.compile_promises, state, variant_limit
    )
    return jax.vmap(compile_target, in_axes=1)(state.hand_card_ids[:, :, slot])


def prepare_promises(
    state: hsm_types.HSMState, variant_limit: int
) -> PreparedPromises:
    """Calculate current promises and every single-card omission.

    Visit each hand slot and calculate the promises with each player's card at
    that slot left out. Stack those results by slot, then return them together
    with the ordinary current promises. No hand guards are applied during this
    calculation.

    Args:
        state: Current hands and record bank before any child allocation.
        variant_limit: Number of original observer rows to include.

    Returns:
        A PreparedPromises value containing ordinary constraints and every
        target-omitted projection. Omitted fields prepend [hand_slot,
        target_owner] to ordinary projection coordinates. Reuse requires
        unchanged hands, memberships, Route cursors, and variant_limit; guards
        may change.
    """

    def prepare_slot(
        unused: None, slot: jax.Array
    ) -> tuple[None, hsm_types.PromiseProjection]:
        """Calculate every player's omitted card at the current slot.

        Call omitted_slot_promises using the state and variant count from the
        enclosing function. Return the unused carry unchanged so the scan only
        collects the result for each hand slot.

        Args:
            unused: The scan's None carry, returned unchanged.
            slot: Scalar hand-slot index into the captured state.

        Returns:
            A tuple (None, promises), with target-owner-first omitted
            constraints.
        """
        return unused, omitted_slot_promises(state, variant_limit, slot)

    _, omitted = jax.lax.scan(
        prepare_slot,
        None,
        jnp.arange(state.hand_card_ids.shape[-1], dtype=jnp.int32),
    )
    return PreparedPromises(current_promises(state, variant_limit), omitted)
