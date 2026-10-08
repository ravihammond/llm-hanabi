# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Share promise facts across repeated checks of an unchanged record bank.

Reuse prepared promises only while hands, stored meanings, variant memberships,
and Route cursors stay unchanged. Guard restrictions may change because their
matching constraints are applied after the shared promise facts are derived.
"""

from typing import NamedTuple

from rl.conventions.h_group import card_notes
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import promise_ledger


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


def omission_ledger(
    state: hsm_types.HSMState,
    variant_limit: int,
    prepared: PreparedPromises | None = None,
) -> promise_ledger.PromiseLedger:
    """Share the unchanged record facts while individual cards are omitted.

    Args:
        state: Current hands and retained record bank.
        variant_limit: Number of leading observer variants.
        prepared: Optional compatible bank; only guards may have changed.

    Returns:
        Compact ledger from which each target's original promise projection can
        be derived without retaining projections for every omitted target.
    """
    # Build shared records once; callers consume each omission before the next.
    return (
        promise_ledger.build_ledger(state, variant_limit)
        if prepared is None
        else prepared.ledger
    )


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
