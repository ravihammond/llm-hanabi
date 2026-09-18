# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Share promise facts across repeated checks of an unchanged record bank.

Reuse prepared promises only while hands, stored meanings, variant memberships,
and Route cursors stay unchanged. Guard restrictions may change because their
matching constraints are applied after the shared promise facts are derived.
"""

import functools
from typing import NamedTuple

import jax

from obl.obl_train.conventions.h_group import card_notes
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import promise_ledger


class PreparedPromises(NamedTuple):
    """Retain current constraints and the shared facts needed for omissions.

    Attributes:
        current: Ordinary promise projection for the retained record bank.
        ledger: Compact direct meanings and supplier activation, without a
            target-omission axis or any guard-dependent matching result.
    """

    current: hsm_types.PromiseProjection
    ledger: promise_ledger.PromiseLedger


def current_promises(
    state: hsm_types.HSMState,
    variant_limit: int,
    prepared: PreparedPromises | None = None,
) -> hsm_types.PromiseProjection:
    """Read compatible prepared constraints or calculate them from state.

    Args:
        state: Current hands, retained records, memberships, and cursors.
        variant_limit: Number of leading observer variants.
        prepared: Optional compatible bank; only guards may have changed.

    Returns:
        Ordinary promise constraints without applying hand guards.
    """
    # A supplied bank already contains this exact ordinary interpretation.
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
    """Derive each player's single-card omission from shared promise facts.

    Args:
        state: Current hands and retained record bank.
        variant_limit: Number of leading observer variants.
        slot: Hand-slot index shared by every target owner.
        prepared: Optional compatible bank; only guards may have changed.

    Returns:
        Promise projections with a leading target-owner axis. Target -1 retains
        the established absent-slot direct-record and supplier behavior.
    """
    # Only the small target IDs vary; the retained records are read once.
    ledger = (
        promise_ledger.build_ledger(state, variant_limit)
        if prepared is None
        else prepared.ledger
    )
    derive = functools.partial(promise_ledger.derive_promises, ledger)
    return jax.vmap(derive, in_axes=1)(state.hand_card_ids[:, :, slot])


def prepare_promises(state: hsm_types.HSMState, variant_limit: int) -> PreparedPromises:
    """Prepare one normal projection and its compact omission ledger.

    Args:
        state: Hands and retained records before any allocation or cursor change.
        variant_limit: Number of leading observer variants.

    Returns:
        Shared facts reusable across guard-only restrictions of this boundary.
    """
    # Every later omission filters this same ordered supplier interpretation.
    ledger = promise_ledger.build_ledger(state, variant_limit)
    return PreparedPromises(promise_ledger.derive_promises(ledger), ledger)
