"""Call-scoped raw promises reusable while only observer guards change."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .card_notes import compile_promises
from .types import HSMState, _PromiseProjection


class PreparedPromises(NamedTuple):
    """Original and omitted-target constraints for one unchanged record bank.

    Omitted fields have leading hand-slot and target-owner axes. Hand IDs,
    record memberships and Route cursors must remain unchanged when reused.
    Observer guard masks are deliberately absent from these raw constraints.
    """

    current: _PromiseProjection
    omitted: _PromiseProjection


def current_promises(
    state: HSMState,
    variant_limit: int,
    prepared: PreparedPromises | None = None,
) -> _PromiseProjection:
    """Compile current promises or reuse the same unchanged record bank.

    Args:
        state: Current hands and retained record memberships.
        variant_limit: Number of observer rows being projected.
        prepared: Optional constraints prepared before guard-only changes.

    Returns:
        Ordinary raw promises for every requested observer and modeled hand.
    """

    return (
        compile_promises(state, variant_limit) if prepared is None else prepared.current
    )


def omitted_slot_promises(
    state: HSMState,
    variant_limit: int,
    slot: jax.Array,
    prepared: PreparedPromises | None = None,
) -> _PromiseProjection:
    """Project each owner's omitted target at one fixed hand slot.

    Args:
        state: Current hands and retained record memberships.
        variant_limit: Number of observer rows being projected.
        slot: Hand slot containing each owner's omitted target.
        prepared: Optional constraints prepared before guard-only changes.

    Returns:
        Raw omitted-target promises with the target owner as the leading axis.
    """

    if prepared is not None:
        return jax.tree.map(lambda values: values[slot], prepared.omitted)
    compile_target = partial(compile_promises, state, variant_limit)
    return jax.vmap(compile_target, in_axes=1)(state.hand_card_ids[:, :, slot])


def prepare_promises(state: HSMState, variant_limit: int) -> PreparedPromises:
    """Prepare one ephemeral bank for repeated guard-only semantic checks.

    Args:
        state: Prepared selected-clue state before any child allocation.
        variant_limit: Number of original observer rows being projected.

    Returns:
        Ordinary and omitted-target constraints, preserving the existing fixed
        hand-slot traversal and parallel target-owner compilation geometry.
    """

    def prepare_slot(unused: None, slot: jax.Array) -> tuple[None, _PromiseProjection]:
        """Compile one slot's owner batch without expanding the record axis."""

        return unused, omitted_slot_promises(state, variant_limit, slot)

    _, omitted = jax.lax.scan(
        prepare_slot, None, jnp.arange(state.hand_card_ids.shape[-1], dtype=jnp.int32)
    )
    return PreparedPromises(current_promises(state, variant_limit), omitted)
