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
from rl.conventions.h_group import grounding_batches
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_coverage
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import promise_frames
from rl.conventions.h_group import promise_ledger
from rl.conventions.h_group import promise_preparation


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
    independent_support_safe: jax.Array | bool = True,
    independent_sources: jax.Array | int = 0,
    established_positive: jax.Array | bool = False,
    *, self_hand_size: int | None = None,
) -> jax.Array:
    """Find the target identities that remain possible and useful.

    Find card assignments that fit the copy limits and remaining promises.
    Combine the identities allowed at the target positions. Then remove
    identities that only work as duplicate copies or are not eligible to be
    useful, and return both sets.

    Args:
        domains: Packed candidate identities shaped [..., frame_cards].
        promised: Useful-promise flags on the same frame-card coordinates.
        target: One occupied target per query on the same coordinates; ignore
            duplicate SELF padding and absent cards.
        useful_eligible: Raw packed target eligibility [...], before support
            projection. The absence comparison retains only live identities.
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
        independent_support_safe: Positions belonging to the modeled owner's
            hand, excluding borrowed deductions about a different observer.
        independent_sources: Original literal and retained unary source domains.
        established_positive: Qualified same-choice live-role certificates.
        self_hand_size: Static real-hand width for SELF, or None for a foreign frame.

    Returns:
        Uint32 masks shaped [..., 2], ordered ordinary then additional-useful
        support. Failed frames and absent targets contribute zero. Original
        strong flags and useful floors remain in both queries, so an unpromised
        target cannot rescue an existing supplier obligation.
    """
    # Ordinary support can reuse exact literal masks. Absence has its own raw
    # query so neither a projected baseline nor target promotion defines it.
    reused = feasible & literal_support_complete
    # Removing a meaning can reopen every card's assignment alternatives.
    result = copy_grounding.repair_grounding(
        domains, valid, capacities, feasible & ~reused, matching,
        promised=promised,
        promise_capacities=promise_capacities, promise_minimums=minimums,
        publicly_useful_bits=publicly_useful_bits,
        self_hand_size=self_hand_size,
    )
    support = jnp.where(reused[..., None], domains, result.identity_masks)
    ordinary = mask_reductions.union(jnp.where(target & valid, support, 0), axis=-1)
    # Reused frames deliberately skipped the repair above. Their original
    # feasibility still enables the independent absence query.
    absence = identity_coverage.absence_support(
        domains, valid, capacities, promised, promise_capacities, minimums,
        feasible, matching, target, useful_eligible, weak_masks, visible_weak,
        publicly_useful_bits,
        independent_coverage=identity_coverage.independent_source_coverage(
            support, valid, target, capacities, self_frame=independent_support_safe,
            established_positive=established_positive,
            public_trash=0 if publicly_useful_bits is None else ~publicly_useful_bits[..., None],
            source_domains=independent_sources,
            problem=copy_grounding.GroundingProblem(
                domains, valid, capacities, promised, promise_capacities, minimums,
                hsm_types.FULL_IDENTITY_MASK if publicly_useful_bits is None else publicly_useful_bits,
            ),
            matching=jnp.where(reused[..., None], matching, result.matching),
            feasible=feasible & (reused | result.feasible),
            self_hand_size=self_hand_size,
        ),
        self_hand_size=self_hand_size,
    )
    return jnp.stack((ordinary, absence), axis=-1)


def _compare_target_frames(arguments, hand_size):
    """Complete each omitted target using its fixed numerical hand family.

    Args:
        arguments: Original prepared target constraints on game and variant axes.
        hand_size: Static number of physical slots in one hand.

    Returns:
        Possible and useful target masks on the original frame coordinates.
    """
    # Keep only the two answer words after a frame's temporary work is complete.
    feasible = arguments[8]
    shape = feasible.shape
    rows = jax.tree.map(
        lambda value: value.reshape((feasible.size,) + value.shape[len(shape):]), arguments,
    )

    def compare(row, *, self_hand_size):
        """Compare one original target without changing its supporting premises.

        Args:
            row: Original flattened frame index inside this game.
            self_hand_size: Fixed numerical width for this hand family.

        Returns:
            The requested target's possible and useful identity masks.
        """
        # Select all constraints together so omission cannot borrow another proof.
        selected = jax.tree.map(lambda value: value[row], rows)
        return _target_support(*selected, self_hand_size=self_hand_size)

    answers = grounding_batches.map_hand_families(
        compare, feasible.ravel(), rows[14],
        jnp.zeros((feasible.size, 2), jnp.uint32), hand_size=hand_size,
    )
    return answers.reshape(shape + (2,))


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
    # Keep public owner clues before narrowing the query to its two hidden hands.
    owner_domains = grid.domains[..., state.hand_card_ids.shape[-1]:]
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
    weak_masks, visible_weak, independent, roles = identity_coverage.weak_sources(
        state, grid, raw, physical_domains, owner, public_trash=unreachable,
        owner_domains=owner_domains,
    )
    return (
        domains[:, :, 0], promised[:, :, 0],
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
        ~grid.distinct[:, :, 0],
        independent[:, :, 0], roles[:, :, 0],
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
    ledger = promise_preparation.omission_ledger(state, variants, prepared_promises)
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

        Derive and consume the promises for one omitted card at a time, then
        put each owner's possible and useful identities into the result bank.

        Args:
            slot: Scalar hand-slot index visited by the fixed-bound loop.
            masks: Accumulated ordinary/useful baseline masks.

        Returns:
            Updated baseline masks with this slot's comparisons filled in.
        """
        def compare_owner(values):
            """Consume one omitted card's constraints before returning support.

            Args:
                values: Owner seat and the target's Stable Card ID in each game.

            Returns:
                Ordinary and absence support on the original variant axes.
            """
            # Keep the exact omission rule, including the absent-card sentinel.
            owner, omitted = values
            raw = promise_ledger.derive_promises(ledger, omitted)
            return _compare_target_frames(prepare(slot, owner, omitted, raw), hand_size)

        # Consume each owner's complete constraints before preparing the next.
        # Only its two support words survive into the shared result bank.
        compared = jax.lax.map(
            compare_owner,
            (jnp.arange(owners),
             jnp.moveaxis(state.hand_card_ids[:, :, slot], 1, 0)),
        )
        compared = jnp.moveaxis(compared, 0, 2)
        return masks.at[..., slot, :].set(compared)

    return jax.lax.fori_loop(0, hand_size, compare_slot, empty)
