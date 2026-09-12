"""Exact counterfactual support for convention-dependent duplicate Trash."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from .copy_grounding import GroundedDomains, repair_grounding
from .promise_frames import AssignmentFrames, _conditioned_frames
from .promise_preparation import PreparedPromises, omitted_slot_promises
from .types import HSMState, _PromiseProjection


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
    """Project physical and additional-useful support from one exact matching."""

    # Useful-copy capacities are zero or one. For an unpromised target,
    # compile_promises excludes remaining positive-minimum identities from
    # useful_eligible. Promotion therefore cannot rescue an infeasible ordinary
    # frame; exact nonduplicate support gives the useful counterfactual.
    result = repair_grounding(
        domains,
        valid,
        capacities,
        feasible,
        matching,
        # Removing a meaning can reopen every card's assignment alternatives.
        max_repairs=domains.shape[-1],
        promised=promised,
        promise_capacities=promise_capacities,
        promise_minimums=minimums,
        project_duplicate_trash=True,
    )
    ordinary = jnp.bitwise_or.reduce(
        jnp.where(target, result.identity_masks, jnp.uint32(0)), axis=-1
    )
    useful = (
        jnp.bitwise_or.reduce(
            jnp.where(
                target,
                result.identity_masks & ~result.duplicate_identity_masks,
                jnp.uint32(0),
            ),
            axis=-1,
        )
        & useful_eligible
    )
    return jnp.stack((ordinary, useful), axis=-1)


def _compare_omitted_owner(
    state: HSMState,
    grid: AssignmentFrames,
    literal: GroundedDomains,
    physical_domains: jax.Array,
    unreachable: jax.Array,
    slot: jax.Array,
    owner: jax.Array,
    card_ids: jax.Array,
    raw: _PromiseProjection,
) -> jax.Array:
    """Repair one owner's omitted-target constraints under the current guards.

    Args:
        state: Current observer guards and stable hand identifiers.
        grid: Literal observer/owner assignment frames.
        literal: Original exact physical support and matching witnesses.
        physical_domains: Visible identities outside each assignment frame.
        unreachable: Publicly played or unreachable identity masks.
        slot: Hand slot containing the omitted target.
        owner: Owner whose target is being queried.
        card_ids: Omitted Stable Card ID for each game.
        raw: Raw promises with that target's own meanings omitted.

    Returns:
        Ordinary and useful target support for each game and observer row.
    """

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
    target = (cards[:, :, owner] == card_ids[:, None, None]) & grid.valid[:, :, owner]
    eligible = raw.prompt_eligible_masks[:, :, owner, slot] & ~unreachable[:, None]
    feasible = literal.feasible[:, :, owner] & visible[:, :, owner]
    feasible &= state.variant_outer[:, : grid.owner_cards.shape[1]] >= 0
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


def project_redundancy(
    state: HSMState,
    grid: AssignmentFrames,
    literal: GroundedDomains,
    physical_domains: jax.Array,
    unreachable: jax.Array,
    *,
    prepared_promises: PreparedPromises | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Project ordinary and useful support without each target's own meaning.

    Args:
        state: Retained convention records and observer variant guards.
        grid: Literal observer/owner assignment frames gathered by variant.
        literal: Literal support and witnesses, before convention restrictions.
        physical_domains: Visible identities used outside each assignment frame.
        unreachable: Publicly played or unreachable identity masks by game.
        prepared_promises: Optional raw bank from the same hands and records,
            reusable across guard changes without reusing guarded support.

    Returns:
        Ordinary and useful target masks with batch, variant, owner, and slot
        axes. These comparisons do not determine actual variant survival.
    """

    batch_size, variants, owners, hand_size = grid.owner_cards.shape
    empty = jnp.zeros((batch_size, variants, owners, hand_size, 2), dtype=jnp.uint32)
    compare = partial(
        _compare_omitted_owner, state, grid, literal, physical_domains, unreachable
    )

    def compare_slot(slot: int, masks: jax.Array) -> jax.Array:
        """Project every owner's target using the same raw-promise builder."""

        raw = omitted_slot_promises(state, variants, slot, prepared_promises)
        compared = jax.vmap(partial(compare, slot), in_axes=(0, 1, 0), out_axes=2)(
            jnp.arange(owners), state.hand_card_ids[:, :, slot], raw
        )
        return masks.at[..., slot, :].set(compared)

    compared = jax.lax.fori_loop(0, hand_size, compare_slot, empty)
    return compared[..., 0], compared[..., 1]
