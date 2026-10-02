# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Compare possible card identities to find Convention Trash.

Leave out each card's own convention promises and compare the identities that
remain possible with those that could supply another useful copy. Use the
difference to identify Convention Trash without changing the stored
interpretations. Array shapes use B for games, V for interpretations, P for
owners, and H for hand slots.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_coverage
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import promise_frames
from rl.conventions.h_group import promise_preparation


def _target_masks(identity_masks, duplicate_masks, target, useful_eligible):
    """Select ordinary and useful target support from exact card masks.

    Args:
        identity_masks: Supported identities on joint frame-card coordinates.
        duplicate_masks: Identities unable to supply another useful copy.
        target: Occupied matching positions containing the queried card.
        useful_eligible: Identities this target may supply as useful.

    Returns:
        Packed ordinary and useful masks with a final size-two axis.
    """
    # Target selection and eligibility are identical for repaired and reused support.
    ordinary = mask_reductions.union(jnp.where(target, identity_masks, 0), axis=-1)
    useful = mask_reductions.union(
        jnp.where(target, identity_masks & ~duplicate_masks, 0), axis=-1
    ) & useful_eligible
    return jnp.stack((ordinary, useful), axis=-1)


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
    literal_support_complete: jax.Array | bool = False,
    weak_masks: jax.Array | None = None,
    visible_weak: jax.Array | int = 0,
    publicly_useful_bits: jax.Array | None = None,
) -> jax.Array:
    """Find the target identities that remain possible and useful.

    Find card assignments that fit the copy limits and remaining promises.
    Combine the identities allowed at the target positions. Then remove
    identities that only work as duplicate copies or are not eligible to be
    useful, and return both sets.

    Args:
        domains: Packed candidate identities shaped [..., frame_cards].
        promised: Useful-promise flags on the same frame-card coordinates.
        target: Target positions on the same coordinates, excluding absent
            cards.
        useful_eligible: Packed identities permitted for target promotion,
            [...].
        valid: Present-card flags on frame-card coordinates.
        capacities: Physical-copy bounds shaped [..., 25].
        promise_capacities: Useful-copy upper bounds, each zero or one, [...,
            25].
        minimums: Useful-copy lower bounds shaped [..., 25].
        feasible: Literal witness feasibility per leading frame coordinate.
        matching: Literal matched identities shaped [..., frame_cards].
        literal_support_complete: Optional proof from
            copy_grounding.literal_support_is_complete that these domains
            already have complete ordinary support.
        weak_masks: Optional independent weak-positive identities on card axes.
        visible_weak: Exact visible weak-positive identities on frame axes.
        publicly_useful_bits: Packed public live identities on frame axes; None
            treats every identity as live.

    Returns:
        Uint32 masks shaped [..., 2], ordered ordinary then additional-useful
        support. All target positions are ORed together; failed frames
        contribute zero. useful_eligible must exclude remaining positive-minimum
        identities for an unpromised target, so promotion cannot rescue an
        infeasible frame.
    """
    # Useful-copy capacities are zero or one. For an unpromised target,
    # compile_promises excludes remaining positive-minimum identities from
    # useful_eligible. Promotion therefore cannot rescue an infeasible ordinary
    # frame; exact nonduplicate support gives the useful counterfactual.
    reused = feasible & literal_support_complete
    result = copy_grounding.repair_grounding(
        domains,
        valid,
        capacities,
        feasible & ~reused,
        matching,
        # Removing a meaning can reopen every card's assignment alternatives.
        max_repairs=domains.shape[-1],
        promised=promised,
        promise_capacities=promise_capacities,
        promise_minimums=minimums,
        project_duplicate_trash=True,
        publicly_useful_bits=publicly_useful_bits,
    )
    # Without hidden useful promises, promotion only needs a remaining useful
    # slot. Visible promised copies still close their identities through the caps.
    available_useful = mask_reductions.union(
        jnp.where(promise_capacities > 0, hsm_types.IDENTITY_BITS, 0), axis=-1
    )
    support = jnp.where(reused[..., None], domains, result.identity_masks)
    duplicates = jnp.where(
        reused[..., None], domains & ~available_useful[..., None],
        result.duplicate_identity_masks,
    )
    compared = _target_masks(support, duplicates, target, useful_eligible)
    if weak_masks is not None:
        absence = identity_coverage.refine_absence(
            domains, valid, capacities, promised, promise_capacities, minimums,
            feasible, matching, target, compared[..., 1], weak_masks, visible_weak,
            publicly_useful_bits,
        )
        compared = compared.at[..., 1].set(absence)
    return compared


def _target_comparison_geometry(
    state, grid, literal, raw, unreachable, slot, owner, card_ids, visible,
):
    """Locate an omitted target and determine its frame and useful eligibility.

    Args:
        state: Observer variant occupancy for the original comparison.
        grid: Selected owner frame with a singleton modeled-owner axis.
        literal: Original literal feasibility on the same frame coordinates.
        raw: Positive restrictions compiled after omitting the target.
        unreachable: Publicly unusable identity masks [B].
        slot: Queried hand-slot index.
        owner: Absolute seat of the target's owner.
        card_ids: Target Stable Card IDs [B].
        visible: Whether the frame's visible positive facts are consistent.

    Returns:
        Hidden target positions, useful eligibility, and enabled frame flags.
    """
    # The target belongs inside this owner's frame, not its visible load.
    cards = jnp.concatenate((grid.outer_cards, grid.owner_cards), axis=-1)
    target = (cards[:, :, 0] == card_ids[:, None, None]) & grid.valid[:, :, 0]
    eligible = (
        raw.prompt_eligible_masks[:, :, owner, slot] & ~unreachable[:, None]
    )
    feasible = literal.feasible[:, :, 0] & visible[:, :, 0]
    feasible &= state.variant_outer[:, : grid.owner_cards.shape[1]] >= 0
    return target, eligible, feasible


def _prepare_omitted_owner(
    state: hsm_types.HSMState,
    grid: promise_frames.AssignmentFrames,
    literal: copy_grounding.GroundedDomains,
    physical_domains: jax.Array,
    unreachable: jax.Array,
    slot: jax.Array,
    owner: jax.Array,
    card_ids: jax.Array,
    raw: hsm_types.PromiseProjection,
) -> tuple[jax.Array, ...]:
    """Prepare one card's comparison after leaving out its own promises.

    Apply the remaining promises and observer restrictions to the card
    assignments. Find the target card in its owner's view, exclude identities
    that are already Trash, and compare its possible identities with those that
    could still be useful.

    Args:
        state: Current observer guards and Stable Card IDs.
        grid: Joint assignment frames indexed [B, V, modeled_owner].
        literal: Literal support and matching before convention restrictions.
        physical_domains: Exact physical masks shaped [B, P, H].
        unreachable: Packed public Trash identities shaped [B].
        slot: Scalar hand-slot index of the omitted target.
        owner: Scalar target-owner index, shared across games.
        card_ids: Omitted Stable Card IDs shaped [B].
        raw: PromiseProjection with these targets' own meanings omitted.

    Returns:
        Arguments for the shared target-support calculation, with [B, V]
        leading axes. Keep matching outside the owner mapping so independent
        frames can be repaired together.
    """
    # This comparison needs one modeled frame; all physical hands stay visible.
    grid = jax.tree.map(lambda values: values[:, :, owner, None], grid)
    literal = jax.tree.map(lambda values: values[:, :, owner, None], literal)
    domains, promised, capacities, minimums, visible, _, _ = (
        promise_frames.conditioned_frames(
            state, grid, literal, raw, physical_domains, unreachable,
            omitted_card_ids=card_ids,
            modeled_owners=owner,
        )
    )
    target, eligible, feasible = _target_comparison_geometry(
        state, grid, literal, raw, unreachable, slot, owner, card_ids, visible
    )
    # Reuse only already-proven physical support with no remaining hidden promises.
    literal_support_complete = copy_grounding.literal_support_is_complete(
        domains, promised, minimums, grid.valid, literal.identity_masks
    )
    weak_masks, visible_weak = identity_coverage.weak_sources(
        state, grid, raw, physical_domains, owner
    )
    return (
        domains[:, :, 0],
        promised[:, :, 0],
        target,
        eligible,
        grid.valid[:, :, 0],
        grid.capacities[:, :, 0],
        capacities[:, :, 0],
        minimums[:, :, 0],
        feasible,
        literal.matching[:, :, 0],
        literal_support_complete[:, :, 0],
        weak_masks[:, :, 0],
        visible_weak[:, :, 0],
        jnp.broadcast_to(
            (~unreachable & hsm_types.FULL_IDENTITY_MASK)[:, None], feasible.shape
        ),
    )


def prepare_redundancy_baseline(
    state: hsm_types.HSMState,
    grid: promise_frames.AssignmentFrames,
    literal: copy_grounding.GroundedDomains,
    physical_domains: jax.Array,
    unreachable: jax.Array,
    *,
    prepared_promises: promise_preparation.PreparedPromises | None = None,
) -> jax.Array:
    """Prepare inexpensive possible/useful comparisons before grouped repair.

    Visit each hand slot and leave out the card's own promises for each owner.
    Compare the identities that remain possible with those that could supply
    another useful copy. Collect both results by game, interpretation, owner,
    and slot.

    Args:
        state: Retained convention records and observer guards.
        grid: Joint frames indexed [B, V, modeled_owner], with 2H card
            positions.
        literal: Exact literal support and witnesses before convention promises.
        physical_domains: Exact physical masks shaped [B, P, H].
        unreachable: Packed public Trash identities shaped [B].
        prepared_promises: Optional bank captured with the same hands,
            memberships, Route cursors, and variant width; observer guards may
            have changed.

    Returns:
        Ordinary and useful uint32 masks [B, V, P, H, 2]. Conditional observers
        require complete-group repair before these baselines can establish
        Convention Trash. Comparisons never change actual observer support.
    """
    # Share the original witnesses while omitting each target's own promises.
    batch_size, variants, owners, hand_size = grid.owner_cards.shape
    empty = jnp.zeros(
        (batch_size, variants, owners, hand_size, 2), dtype=jnp.uint32
    )
    prepare = functools.partial(
        _prepare_omitted_owner,
        state,
        grid,
        literal,
        physical_domains,
        unreachable,
    )

    def compare_slot(slot, masks):
        """Fill in the identity comparisons for one hand slot.

        Get the promises with this slot's card left out for each owner. Run the
        owner comparisons together and put their possible and useful identity
        sets into the slot's result entries.

        Args:
            slot: Scalar hand-slot index visited by the fixed-bound loop.
            masks: Accumulated ordinary/useful baseline masks.

        Returns:
            Updated baseline masks with this slot's comparisons filled in.
        """
        # Compare every owner's card with the same slot's own meaning removed.
        raw = promise_preparation.omitted_slot_promises(
            state, variants, slot, prepared_promises
        )
        arguments = jax.vmap(
            functools.partial(prepare, slot), in_axes=(0, 1, 0), out_axes=2
        )(jnp.arange(owners), state.hand_card_ids[:, :, slot], raw)
        # Repair all owners together after assembling their independent frames.
        compared = _target_support(*arguments)
        return masks.at[..., slot, :].set(compared)

    return jax.lax.fori_loop(0, hand_size, compare_slot, empty)
