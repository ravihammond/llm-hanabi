"""Exact counterfactual support for convention-dependent duplicate Trash."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .card_notes import compile_promises
from .copy_grounding import GroundedDomains, repair_grounding
from .promise_frames import AssignmentFrames, _conditioned_frames
from .types import FULL_IDENTITY_MASK, HSMState


def _paired(values: jax.Array) -> jax.Array:
    """Give an assignment-frame array ordinary and useful comparison lanes."""

    return jnp.broadcast_to(
        values[..., None, :], values.shape[:-1] + (2, values.shape[-1])
    )


def _target_support(
    domains: jax.Array,
    promised: jax.Array,
    target: jax.Array,
    useful_eligible: jax.Array,
    valid: jax.Array,
    capacities: jax.Array,
    promise_capacities: jax.Array,
    minimums: jax.Array,
    feasible: jax.Array,
    matching: jax.Array,
) -> jax.Array:
    """Compare the same target as a physical copy and an additional useful copy."""

    useful_domains = domains & jnp.where(
        target, useful_eligible[..., None], FULL_IDENTITY_MASK
    )
    result = repair_grounding(
        jnp.stack((domains, useful_domains), axis=-2),
        _paired(valid),
        _paired(capacities),
        jnp.broadcast_to(feasible[..., None], feasible.shape + (2,)),
        _paired(matching),
        # Removing a meaning can reopen every card's assignment alternatives.
        max_repairs=domains.shape[-1],
        promised=jnp.stack((promised, promised | target), axis=-2),
        promise_capacities=_paired(promise_capacities),
        promise_minimums=_paired(minimums),
    )
    return jnp.bitwise_or.reduce(
        jnp.where(target[..., None, :], result.identity_masks, jnp.uint32(0)), axis=-1
    )


def project_redundancy(
    state: HSMState,
    grid: AssignmentFrames,
    literal: GroundedDomains,
    physical_domains: jax.Array,
    unreachable: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Project ordinary and useful support without each target's own meaning.

    Args:
        state: Retained convention records and observer variant guards.
        grid: Literal observer/owner assignment frames gathered by variant.
        literal: Literal support and witnesses, before convention restrictions.
        physical_domains: Visible identities used outside each assignment frame.
        unreachable: Publicly played or unreachable identity masks by game.

    Returns:
        Ordinary and useful target masks with batch, variant, owner, and slot
        axes. These comparisons do not determine actual variant survival.
    """

    batch_size, variants, owners, hand_size = grid.owner_cards.shape
    empty = jnp.zeros((batch_size, variants, owners, hand_size, 2), dtype=jnp.uint32)

    def compare_slot(slot: int, masks: jax.Array) -> jax.Array:
        def compare_owner(owner: jax.Array, card_ids: jax.Array) -> jax.Array:
            raw = compile_promises(state, variants, omitted_card_ids=card_ids)
            domains, promised, capacities, minimums, visible = _conditioned_frames(
                state,
                grid,
                literal,
                raw,
                unreachable[:, None, None],
                physical_domains,
                unreachable,
                omitted_card_ids=card_ids,
            )
            # The target belongs inside this owner's frame, not its visible load.
            cards = jnp.concatenate((grid.outer_cards, grid.owner_cards), axis=-1)
            target = (cards[:, :, owner] == card_ids[:, None, None]) & grid.valid[
                :, :, owner
            ]
            eligible = (
                raw.prompt_eligible_masks[:, :, owner, slot] & ~unreachable[:, None]
            )
            feasible = literal.feasible[:, :, owner] & visible[:, :, owner]
            feasible &= state.variant_outer[:, :variants] >= 0
            return _target_support(
                domains[:, :, owner],
                promised[:, :, owner],
                target,
                eligible,
                grid.valid[:, :, owner],
                grid.capacities[:, :, owner],
                capacities[:, :, owner],
                minimums[:, :, owner],
                feasible,
                literal.matching[:, :, owner],
            )

        compared = jax.vmap(compare_owner, in_axes=(0, 1), out_axes=2)(
            jnp.arange(owners), state.hand_card_ids[:, :, slot]
        )
        return masks.at[..., slot, :].set(compared)

    compared = jax.lax.fori_loop(0, hand_size, compare_slot, empty)
    return compared[..., 0], compared[..., 1]
