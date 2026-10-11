# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Ground physical, useful-copy, and identity occurrence constraints exactly.

Use ground_domains for fresh frames and repair_grounding for queries with a
previous feasible witness. Independent frames use subset cuts; identity-local
relationships additionally retain allowed occurrence subsets until joint support
is complete. Both retain or construct one witness without assignment search.

Frame axes hold at most ten card positions, covering both hidden HSM hands.
Leading axes contain independent frames; game parallelism stays outside the
bounded within-game schedule. Absent cards consume no copies or useful demand.
"""

from __future__ import annotations

import functools
import math
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp

from rl.conventions.h_group import batching
from rl.conventions.h_group import grounding_batches
from rl.conventions.h_group import grounding_cuts
from rl.conventions.h_group import grounding_support
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import occurrence_counters


class GroundingProblem(NamedTuple):
    """Keep one independent frame's physical and useful-copy constraints.

    Attributes:
        domains: Packed allowed identities [..., N], with N <= 10.
        card_valid: Occupied-card flags with the same shape.
        capacities: Physical-copy ceilings [..., 25].
        promised: Strong-evidence flags [..., N].
        promise_capacities: Useful-copy ceilings [..., 25].
        promise_minimums: Useful-copy floors [..., 25].
        publicly_useful_bits: Packed publicly live identities on frame axes.
    """

    domains: jax.Array
    card_valid: jax.Array
    capacities: jax.Array
    promised: jax.Array
    promise_capacities: jax.Array
    promise_minimums: jax.Array
    publicly_useful_bits: jax.Array


class GroundedDomains(NamedTuple):
    """Store possible card identities and one assignment for each set.

    Keep all identities that can fit a complete assignment and retain one valid
    witness for later queries and assignment reuse. Optional duplicate masks
    mark possible identities that cannot also supply another useful copy.

    Attributes:
        identity_masks: Uint32 supported identities shaped [..., N], zero for
            absent cards or sets with no valid assignment.
        feasible: Flags showing whether all cards can be assigned together with
            the leading frame shape [...].
        matching: Int8 assigned identities shaped [..., N], with -1 for absent
            cards, sets with no valid assignment, or an unrequested witness.
        duplicate_identity_masks: Optional uint32 masks shaped [..., N]
            containing ordinary support that cannot supply an additional useful
            copy. Already promised cards have zero duplicate masks; None means
            not requested.
    """

    identity_masks: jax.Array
    feasible: jax.Array
    matching: jax.Array
    duplicate_identity_masks: jax.Array | None = None


class GroundingRequest(NamedTuple):
    """Keep a prepared numerical question and its original constraint factors.

    Attributes:
        problem: Explicit card, physical-copy and useful-copy premises.
        feasible: Whether this question is enabled by its prior proof.
        matching: Preferred complete assignment in these numerical coordinates.
        occurrences: Optional packed identity-local relationships.
        incompatibilities: Optional observer pair exclusions.
        counters: Optional observer distinct-identity limits.
    """

    problem: GroundingProblem
    feasible: jax.Array
    matching: jax.Array
    occurrences: jax.Array | None
    incompatibilities: jax.Array | None
    counters: occurrence_counters.Counters | None


def repair_request(request, *, recover_matching, feasibility_only=False):
    """Solve one already prepared question through the canonical exact kernel.

    Args:
        request: Complete numerical premises with all card axes already prepared.
        recover_matching: Whether this question needs a complete assignment;
            None omits assignment construction for an entire result family.
        feasibility_only: Whether to return only complete frame feasibility.

    Returns:
        Complete feasibility alone, or exact support with any requested assignment.
    """
    # Ordinary and absence stages differ in premises, not in their solver.
    problem = request.problem
    return repair_grounding(
        problem.domains, problem.card_valid, problem.capacities,
        request.feasible, request.matching, promised=problem.promised,
        promise_capacities=problem.promise_capacities,
        promise_minimums=problem.promise_minimums,
        publicly_useful_bits=problem.publicly_useful_bits,
        occurrence_masks=request.occurrences, incompatibilities=request.incompatibilities,
        counters=request.counters, recover_matching=recover_matching,
        feasibility_only=feasibility_only,
    )


def compact_self_problem(problem, matching, occurrences, hand_size):
    """Restrict numerical coordinates to the one real hand in a SELF frame.

    Args:
        problem: Original semantic frame with an empty second hand.
        matching: Preferred assignment on those original semantic coordinates.
        occurrences: Optional packed identity-occurrence factors for the full frame.
        hand_size: Static number of positions in the real first hand.

    Returns:
        Compact problem, preferred assignment and cofactored occurrence words.

    Raises:
        ValueError: The supplied geometry is not a supported two-hand frame.
    """
    # Semantic callers keep two hands' coordinates; only the exact numerical
    # calculation shrinks. Physical limits and observer-relative factors stay fixed.
    if not 1 <= hand_size <= 5 or problem.domains.shape[-1] != 2 * hand_size:
        raise ValueError("SELF grounding requires two semantic halves of at most five cards.")
    compact = problem._replace(
        domains=problem.domains[..., :hand_size],
        card_valid=problem.card_valid[..., :hand_size],
        promised=problem.promised[..., :hand_size],
    )
    if occurrences is not None:
        # Only subsets drawn entirely from the first hand can occur. For H=4,
        # retain the low sixteen bits; H=5 uses the complete first word.
        allowed = jnp.uint32((1 << (1 << hand_size)) - 1)
        occurrences = occurrences[..., :1] & allowed
    return compact, matching[..., :hand_size], occurrences


def restore_semantic_frame(result, width):
    """Restore empty second-hand slots after a compact SELF calculation.

    Args:
        result: Exact result whose card arrays contain only the real hand.
        width: Original semantic width shared with higher-level card coordinates.

    Returns:
        The same support and witness with zero masks and -1 absent assignments.
    """
    # Restoring coordinates adds no possible card or preferred identity.
    padding = ((0, 0),) * (result.identity_masks.ndim - 1)
    padding += ((0, width - result.identity_masks.shape[-1]),)
    duplicates = result.duplicate_identity_masks
    return result._replace(
        identity_masks=jnp.pad(result.identity_masks, padding),
        matching=jnp.pad(result.matching, padding, constant_values=-1),
        duplicate_identity_masks=None if duplicates is None else jnp.pad(duplicates, padding),
    )


def literal_support_is_complete(domains, promised, minimums, valid, literal_masks):
    """Prove that unchanged literal domains need no convention matching repair.

    The query must retain its literal physical limits and nonnegative useful-copy
    maxima. These are the existing convention-query bounds.

    Args:
        domains: Query identity masks on joint frame-card coordinates.
        promised: Useful-copy flags on the same coordinates.
        minimums: Required useful copies for each identity.
        valid: Occupied positions in the original literal assignment frames.
        literal_masks: Exact literal support with the same physical-copy bounds.

    Returns:
        Per-frame proof that ordinary support and its literal witness remain
        valid. Callers must also require literal and visible-query feasibility.
    """
    # Every retained value already has a literal witness. With no hidden useful
    # promises or minimums, retention keeps all assignments in that same witness.
    same_domains = jnp.all(~valid | (domains == literal_masks), axis=-1)
    return (
        same_domains & ~jnp.any(valid & promised, axis=-1)
        & jnp.all(minimums == 0, axis=-1)
    )


def public_copy_capacities(
    fireworks: jax.Array,
    discards: jax.Array,
) -> jax.Array:
    """Count copies that have not been publicly played or discarded.

    Start with the standard number of copies of each identity. Subtract the
    publicly played copy and all discarded copies, then replace negative
    remaining counts with zero.

    Args:
        fireworks: Public color heights shaped [..., 5].
        discards: Discarded-copy counts shaped [..., 25], using color-major
            order.

    Returns:
        Remaining physical-copy counts shaped [..., 25], clamped at zero.
    """
    # Subtract public plays and discards from the standard deck counts.
    played = identity_masks.played_membership(fireworks)
    remaining = (
        hsm_types.IDENTITY_COPY_COUNTS - discards - played.astype(jnp.int8)
    )
    return jnp.maximum(remaining, 0)


def _flatten_inputs(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    publicly_useful_bits: jax.Array,
) -> tuple:
    """Combine independent card-set axes into one row axis.

    Save the original leading shape and card count. Reshape the card arrays and
    copy-count arrays so each independent set occupies one row, retaining their
    final card or identity axis.

    Args:
        domains: Allowed identity masks shaped [..., N].
        card_valid: Present-card flags with the same shape as domains.
        capacities: Physical bounds shaped [..., 25].
        promised: Fully broadcast useful flags shaped [..., N].
        promise_capacities: Fully broadcast useful upper bounds shaped [...,
            25].
        promise_minimums: Fully broadcast useful lower bounds shaped [..., 25].
        publicly_useful_bits: Packed live identities on the leading frame axes.

    Returns:
        A tuple (leading_shape, N, domains, valid, capacities, promised,
        promise_capacities, promise_minimums, publicly_useful_bits). Arrays prepend
        one frame axis F=product(leading_shape) to their card or identity axis.
    """
    # Keep each independent card set together while flattening its batch axes.
    leading_shape = domains.shape[:-1]
    card_count = domains.shape[-1]
    frame_count = math.prod(leading_shape)
    return (
        leading_shape,
        card_count,
        domains.reshape((frame_count, card_count)),
        card_valid.reshape((frame_count, card_count)),
        capacities.reshape((frame_count, hsm_types.NUM_IDENTITIES)),
        promised.reshape((frame_count, card_count)),
        promise_capacities.reshape((frame_count, hsm_types.NUM_IDENTITIES)),
        promise_minimums.reshape((frame_count, hsm_types.NUM_IDENTITIES)),
        publicly_useful_bits.reshape((frame_count,)),
    )


def _prepare_problem(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array | bool | None,
    promise_capacities: jax.Array | None,
    promise_minimums: jax.Array | None,
    publicly_useful_bits: jax.Array | None,
) -> GroundingProblem:
    """Give one numerical problem explicit physical and useful-copy settings.

    Default missing promise flags to false, useful-copy maximums to one, and
    minimums to zero. Convert the values to their expected types and repeat them
    to match the card and identity-count arrays.

    Args:
        domains: Allowed identity masks supplying the [..., N] card shape.
        card_valid: Occupied positions in the same original frame.
        capacities: Physical counts supplying the [..., 25] identity shape.
        promised: Flags broadcastable to domains; None defaults to false.
        promise_capacities: Bounds broadcastable to capacities; None defaults to
            one.
        promise_minimums: Bounds broadcastable to capacities; None defaults to
            zero.
        publicly_useful_bits: Live identity bits broadcastable to frame axes;
            None treats every identity as publicly useful.

    Returns:
        GroundingProblem with explicitly broadcast promises and copy limits.
    """
    # Give every frame explicit promise flags and useful-copy limits.
    promised_array = jnp.asarray(
        False if promised is None else promised, dtype=jnp.bool_
    )
    promised_array = jnp.broadcast_to(promised_array, domains.shape)
    if promise_capacities is None:
        promise_capacities = jnp.ones_like(capacities)
    promise_capacities = jnp.broadcast_to(
        jnp.asarray(promise_capacities, dtype=jnp.int8), capacities.shape
    )
    if promise_minimums is None:
        promise_minimums = jnp.zeros_like(capacities)
    promise_minimums = jnp.broadcast_to(
        jnp.asarray(promise_minimums, dtype=jnp.int8), capacities.shape
    )
    useful = jnp.broadcast_to(
        hsm_types.FULL_IDENTITY_MASK if publicly_useful_bits is None
        else jnp.asarray(publicly_useful_bits, dtype=jnp.uint32), domains.shape[:-1],
    )
    return GroundingProblem(
        domains, card_valid, capacities, promised_array,
        promise_capacities, promise_minimums, useful,
    )


def _reshape_result(
    result: GroundedDomains,
    leading_shape: tuple[int, ...],
    card_count: int,
) -> GroundedDomains:
    """Restore the original leading axes on card-assignment results.

    Reshape card support, assignments, and feasibility back to the saved
    independent set dimensions. Reshape duplicate masks the same way when
    present, or keep them as None when they were not requested.

    Args:
        result: GroundedDomains with one flat leading frame axis.
        leading_shape: Original frame dimensions whose product matches that
            axis.
        card_count: Width N of the final card axis.

    Returns:
        GroundedDomains with card fields [..., N] and feasibility [...],
        preserving None when duplicate support was not requested.
    """
    # Restore the caller's original batch axes without changing any assignments.
    return GroundedDomains(
        identity_masks=result.identity_masks.reshape(
            (*leading_shape, card_count)
        ),
        feasible=result.feasible.reshape(leading_shape),
        matching=result.matching.reshape((*leading_shape, card_count)),
        duplicate_identity_masks=(
            None
            if result.duplicate_identity_masks is None
            else result.duplicate_identity_masks.reshape(
                (*leading_shape, card_count)
            )
        ),
    )


def ground_domains(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    *,
    promised: jax.Array | bool | None = None,
    promise_capacities: jax.Array | None = None,
    promise_minimums: jax.Array | None = None,
    publicly_useful_bits: jax.Array | None = None,
    occurrence_masks: jax.Array | None = None,
    project_duplicate_trash: bool = False,
    self_hand_size: int | None = None,
) -> GroundedDomains:
    """Find complete assignments and possible identities for card sets.

    Solve physical and useful-copy constraints through exact subset cuts and
    construct a supported witness through the shared complete repair entry.
    Restore the original leading shape on supported identities, assignments,
    and feasibility.

    Args:
        domains: Uint32 identity masks shaped [..., N], with N <= 10; each
            leading coordinate is an independent frame.
        card_valid: Present-card flags with exactly the same shape as domains.
        capacities: Nonnegative physical-copy counts shaped [..., 25].
        promised: Useful-copy flags broadcastable to domains; None means false.
        promise_capacities: Maximum useful copies broadcastable to capacities;
            None supplies one for each identity.
        promise_minimums: Minimum useful copies broadcastable to capacities;
            None supplies zero.
        publicly_useful_bits: Packed live identities broadcastable to frame axes;
            None treats every identity as publicly useful.
        occurrence_masks: Optional permitted occurrence subsets, broadcastable
            to [..., 25, W], with W=max(1, 2**N // 32). Bit s permits exactly
            the card positions in subset s to share that identity.
        project_duplicate_trash: Whether to calculate duplicate identity masks
            as well; requires zero-or-one maximum useful copies.
        self_hand_size: Static real-hand width for an explicitly scheduled SELF
            family. None retains the full numerical geometry for foreign hands.

    Returns:
        GroundedDomains with exact supported identity masks and one
        deterministic card assignment per feasible frame. Absent or cards in
        sets with no valid assignment receive zero masks and -1 assignments.
        Duplicate masks are None unless requested; when present they identify
        ordinary support unable to provide another useful copy.

    Raises:
        ValueError: The independent frame contains more than ten slots. HSM
            production frames contain at most two five-card hands.
    """
    # A fresh frame has no previous witness, but otherwise uses precisely the
    # same complete physical/useful calculation as existing-frame repairs.
    return repair_grounding(
        domains,
        card_valid,
        capacities,
        jnp.ones(domains.shape[:-1], dtype=jnp.bool_),
        jnp.full(domains.shape, -1, dtype=jnp.int8),
        promised=promised,
        promise_capacities=promise_capacities,
        promise_minimums=promise_minimums,
        publicly_useful_bits=publicly_useful_bits,
        occurrence_masks=occurrence_masks,
        project_duplicate_trash=project_duplicate_trash,
        self_hand_size=self_hand_size,
    )


def _select_independent_identity(preferred, card, carry):
    """Commit one supported identity without trials or backtracking.

    Args:
        preferred: Previous matching whose supported identities take priority.
        card: Next frame position, in the fixed at-most-ten-slot construction.
        carry: Residual problem, this card's support, and the matching being built.

    Returns:
        Residual capacities, the next card's support, and the extended witness.
    """
    # Every supported edge has a complete extension. Prefer an old edge where
    # possible, then choose the lowest supported identity without a trial.
    problem, support, matching = carry
    old = jnp.clip(preferred[card].astype(jnp.int32), 0, hsm_types.NUM_IDENTITIES - 1)
    keep = (preferred[card] >= 0) & (preferred[card] < hsm_types.NUM_IDENTITIES)
    keep &= (support & hsm_types.IDENTITY_BITS[old]) != 0
    identity = jnp.where(keep, old, mask_reductions.first_set_bit(support))
    occupied = problem.card_valid[card]
    selected = jnp.where(occupied, identity, -1).astype(matching.dtype)
    matching = matching.at[card].set(selected)
    charged = occupied & grounding_support.useful_copy_charge(
        problem.promised[card], identity, problem.publicly_useful_bits
    )
    capacities = problem.capacities.at[identity].add(
        -occupied.astype(problem.capacities.dtype)
    )
    upper = problem.promise_capacities.at[identity].add(
        -charged.astype(problem.promise_capacities.dtype)
    )
    lower = problem.promise_minimums.at[identity].set(jnp.maximum(
        problem.promise_minimums[identity]
        - charged.astype(problem.promise_minimums.dtype), 0
    ))
    problem = problem._replace(
        card_valid=problem.card_valid.at[card].set(False),
        capacities=capacities, promise_capacities=upper, promise_minimums=lower,
    )

    # Removing this card and its copy charges exactly conditions the remaining
    # worlds. Their original domains remain valid premises; only the next card's
    # supported identities will be read before another card is fixed.
    support = grounding_batches.run_if_needed(
        card + 1 < problem.domains.size,
        lambda: grounding_cuts.independent_identity_support(
            *problem, target_positions=jnp.reshape(card + 1, (1,)),
        )[0][0],
        support,
    )
    return problem, support, matching


def matching_is_valid(problem, matching):
    """Check whether the previous witness already satisfies every constraint.

    Args:
        problem: Independent domains and physical/useful bounds, with arbitrary
            leading frame axes and a final card or identity axis.
        matching: Identity assignments with the problem's frame and card axes.

    Returns:
        Complete assignment validity on the leading frame axes. This checks
        independent domains and copy bounds; coupled factors require their
        existing separate checks.
    """
    # First check that every occupied position names one permitted identity.
    identity = jnp.clip(matching.astype(jnp.int32), 0, hsm_types.NUM_IDENTITIES - 1)
    allowed = (matching >= 0) & (matching < hsm_types.NUM_IDENTITIES)
    allowed &= (problem.domains & hsm_types.IDENTITY_BITS[identity]) != 0
    assigned = problem.card_valid[..., None] & (
        identity[..., None] == jnp.arange(hsm_types.NUM_IDENTITIES)
    )
    # A count cannot exceed the number of positions. Standard ten-card frames
    # fit in one byte; larger callers retain the original wide accumulator.
    count_dtype = jnp.uint8 if matching.shape[-1] < 256 else jnp.int32
    physical = jnp.sum(assigned, axis=-2, dtype=count_dtype)

    # A strong card reserves a useful copy only for a publicly live identity.
    charged = grounding_support.useful_copy_charge(
        problem.promised, identity, jnp.asarray(problem.publicly_useful_bits)[..., None]
    )
    useful = jnp.sum(assigned & charged[..., None], axis=-2, dtype=count_dtype)
    return (
        jnp.all(~problem.card_valid | allowed, axis=-1)
        & jnp.all(physical <= problem.capacities, axis=-1)
        & jnp.all(useful <= problem.promise_capacities, axis=-1)
        & jnp.all(useful >= problem.promise_minimums, axis=-1)
    )


def _recover_independent_matching(problem, support, base_matching, feasible):
    """Keep a valid preferred assignment or construct its deterministic replacement.

    Args:
        problem: Complete original independent card and copy premises.
        support: Already calculated exact identity support.
        base_matching: Preferred assignment in the same card coordinates.
        feasible: Whether the original complete question has an answer.

    Returns:
        Preferred or canonical assignment, with absent cards marked -1.
    """
    # A valid old assignment needs no reconstruction. Otherwise each supported
    # identity leaves a complete extension for the next card in the fixed order.
    complete = matching_is_valid(problem, base_matching)
    retained = jnp.where(feasible & problem.card_valid, base_matching, -1)
    retained = retained.astype(jnp.result_type(base_matching, jnp.int8))
    residual = problem._replace(domains=support, card_valid=problem.card_valid & feasible)
    select = functools.partial(_select_independent_identity, base_matching)
    count = jnp.where(feasible & ~complete, problem.domains.size, 0)
    return lax.fori_loop(0, count, select, (residual, support[0], retained))[-1]


def _ground_independent_frame(arguments, *, project_duplicate_trash, recover_matching,
                              feasibility_only):
    """Ground one independent frame and retain or construct a valid witness.

    Args:
        arguments: GroundingProblem, prior feasibility, and prior matching [N].
        project_duplicate_trash: Whether to include useful-duplication support.
        recover_matching: Whether this request needs a complete assignment.
        feasibility_only: Whether only the Boolean complete-cut result is needed.

    Returns:
        Boolean feasibility or GroundedDomains preserving prior failure.
    """
    # One cut preparation publishes all ordinary and optional duplicate support.
    # Prior failure cannot recover merely because the new constraints loosened.
    problem, base_feasible, base_matching = arguments
    result = grounding_cuts.independent_identity_support(
        *problem, project_duplicate_trash=project_duplicate_trash,
        feasibility_only=feasibility_only,
    )
    if feasibility_only:
        return result & base_feasible
    support, feasible, duplicates = result
    feasible &= base_feasible
    support = jnp.where(feasible, support, jnp.uint32(0))
    if duplicates is not None:
        duplicates = jnp.where(feasible, duplicates, jnp.uint32(0))
    if not problem.domains.size:
        empty_matching = jnp.zeros_like(base_matching, dtype=jnp.int8)
        return GroundedDomains(support, feasible, empty_matching, duplicates)

    # Support-only stages also skip validation and preparation of an assignment
    # they will not use. The ordinary stage retains the same preferred witness.
    matching = grounding_batches.run_if_needed(
        recover_matching,
        lambda: _recover_independent_matching(problem, support, base_matching, feasible),
        jnp.full(base_matching.shape, -1, jnp.result_type(base_matching, jnp.int8)),
    )
    return GroundedDomains(support, feasible, matching, duplicates)


def _matching_occurrences_are_allowed(matching, valid, occurrence_masks):
    """Check a complete witness against every identity-local relationship.

    Args:
        matching: One assigned identity per fixed frame position.
        valid: Occupied positions, ignoring identities stored in absent slots.
        occurrence_masks: Packed permitted occurrence subsets [25, W].

    Returns:
        Whether every identity's actual position subset is permitted.
    """
    # A relationship includes the empty occurrence, so inspect all identities.
    positions = jnp.uint32(1) << jnp.arange(valid.size, dtype=jnp.uint32)
    member = valid[None, :] & (
        jnp.arange(hsm_types.NUM_IDENTITIES)[:, None] == matching[None, :]
    )
    subsets = mask_reductions.union(jnp.where(member, positions, 0), axis=1)
    words = occurrence_masks[jnp.arange(hsm_types.NUM_IDENTITIES), subsets // 32]
    return jnp.all((words & (jnp.uint32(1) << (subsets % 32))) != 0)


def _retain_preferred_matching(problem, previous, matching, occurrences, pairs, counters):
    """Prefer the saved assignment only after checking every current constraint.

    Args:
        problem: Current numerical card, physical-copy and useful-copy premises.
        previous: Saved preferred complete assignment.
        matching: Canonical assignment from the exact occurrence calculation.
        occurrences: Complete allowed identity occurrence factors.
        pairs: Optional observer pair exclusions.
        counters: Optional observer distinct-identity limits.

    Returns:
        The saved assignment if valid, otherwise the exact calculated assignment.
    """
    # A saved assignment cannot bypass a newly retained joint relationship.
    retain = matching_is_valid(problem, previous)
    retain &= _matching_occurrences_are_allowed(previous, problem.card_valid, occurrences)
    if pairs is not None:
        retain &= _matching_pairs_are_allowed(previous, problem.card_valid, pairs)
    if counters is not None:
        retain &= occurrence_counters.matching_allowed(counters, previous, problem.card_valid)
    return jnp.where(retain, previous, matching)


def _ground_occurrence_frame(arguments, occurrence_masks, incompatibilities, counters, *,
                             project_duplicate_trash, recover_matching, feasibility_only):
    """Compose a frame's occurrence factors before publishing any marginals.

    Args:
        arguments: Physical/useful problem, prior feasibility, and old witness.
        occurrence_masks: Exact permitted occurrence subsets [25, W].
        incompatibilities: Optional observer pair restrictions [H, H, 25].
        counters: Optional distinct-identity limits on observer card subsets.
        project_duplicate_trash: Whether to return additional useful support.
        recover_matching: Whether this request needs a complete assignment.
        feasibility_only: Whether complete feasibility is the only requested result.

    Returns:
        Boolean feasibility or GroundedDomains preserving prior failure.
    """
    # Every factor participates in the same complete assignment calculation.
    problem, base_feasible, previous = arguments
    result = grounding_support.occurrence_identity_support(
        *problem, occurrence_masks,
        project_duplicate_trash=project_duplicate_trash,
        incompatibilities=incompatibilities,
        counters=counters,
        recover_matching=recover_matching,
        feasibility_only=feasibility_only,
    )
    if feasibility_only:
        return result & base_feasible
    support, feasible, duplicates, matching = result
    feasible &= base_feasible
    matching = grounding_batches.run_if_needed(
        recover_matching,
        lambda: _retain_preferred_matching(
            problem, previous, matching, occurrence_masks, incompatibilities, counters,
        ),
        jnp.full_like(previous, -1),
    )
    matching = jnp.where(feasible & problem.card_valid, matching, -1)
    dtype = jnp.result_type(previous, jnp.int8) if previous.size else jnp.int8
    return GroundedDomains(
        jnp.where(feasible, support, jnp.uint32(0)), feasible,
        matching.astype(dtype),
        None if duplicates is None else jnp.where(feasible, duplicates, jnp.uint32(0)),
    )


def _matching_pairs_are_allowed(matching, valid, incompatibilities):
    """Check the observer part of a saved witness against retained exclusions.

    Args:
        matching: Previous assigned identities on all frame positions.
        valid: Occupied frame positions.
        incompatibilities: Forbidden neighbor identities [H, H, 25].

    Returns:
        Whether every occupied observer pair satisfies the exclusions.
    """
    # A previous witness cannot bypass a newly learned cross-identity fact.
    count = incompatibilities.shape[0]
    identities = jnp.maximum(matching[:count], 0).astype(jnp.uint32)
    rows = jnp.take_along_axis(incompatibilities, identities[:, None, None], axis=-1)[..., 0]
    forbidden = (rows & (jnp.uint32(1) << identities[None])) != 0
    return ~jnp.any(forbidden & valid[:count, None] & valid[None, :count])


@functools.partial(jax.jit, static_argnames=("project_duplicate_trash", "feasibility_only"))
def _ground_frame(arguments, occurrence_masks, incompatibilities, counters, *,
                  project_duplicate_trash, recover_matching, feasibility_only):
    """Select the exact specialization justified by the frame's constraints.

    Args:
        arguments: Physical/useful problem, prior feasibility, and old witness.
        occurrence_masks: Optional packed permitted identity occurrence subsets.
        incompatibilities: Optional observer pair restrictions [H, H, 25].
        counters: Optional distinct-identity limits on observer card subsets.
        project_duplicate_trash: Whether to return additional useful support.
        recover_matching: Whether this request needs a complete assignment.
        feasibility_only: Whether the solver returns only complete feasibility.

    Returns:
        Feasibility or support using cuts when no occurrence factor excludes a subset.
    """
    # An unrestricted occurrence bank adds no relationship to independent cards.
    ordinary = functools.partial(
        _ground_independent_frame, arguments,
        project_duplicate_trash=project_duplicate_trash,
        recover_matching=recover_matching,
        feasibility_only=feasibility_only,
    )
    if occurrence_masks is None and incompatibilities is None and counters is None:
        return ordinary()
    width = arguments[0].domains.size
    full_word = jnp.uint32((1 << min(1 << width, 32)) - 1)
    if occurrence_masks is None:
        occurrence_masks = jnp.full((25, max(1, (1 << width) // 32)), full_word)
    unrestricted = jnp.all((occurrence_masks & full_word) == full_word)
    if incompatibilities is not None:
        unrestricted &= ~jnp.any(incompatibilities != 0)
    if counters is not None:
        unrestricted &= ~jnp.any((counters.positions != 0) | (counters.budgets < 0))
    problem, _, matching = arguments
    empty_masks = jnp.zeros(problem.domains.shape, jnp.uint32)
    dtype = jnp.result_type(matching, jnp.int8) if matching.size else jnp.int8
    empty = GroundedDomains(
        empty_masks, jnp.bool_(False), jnp.full(problem.domains.shape, -1, dtype),
        empty_masks if project_duplicate_trash else None,
    )
    if feasibility_only:
        empty = jnp.bool_(False)
    # Each family stays dormant unless at least one parallel game needs it.
    # Mixed games still receive their own exact family, including its witness.
    independent = grounding_batches.run_if_needed(unrestricted, ordinary, empty)
    return grounding_batches.run_if_needed(
        ~unrestricted,
        lambda: _ground_occurrence_frame(
            arguments, occurrence_masks, incompatibilities, counters,
            project_duplicate_trash=project_duplicate_trash,
            recover_matching=recover_matching,
            feasibility_only=feasibility_only,
        ),
        independent,
    )


def _ground_frames(
    problems, feasible, matching, occurrence_masks, incompatibilities, counters, *,
    project_duplicate_trash, recover_matching, feasibility_only,
):
    """Stream frame calculations through one bounded subset workspace.

    Args:
        problems: GroundingProblem with flat leading frame coordinates.
        feasible: Prior feasibility on those coordinates.
        matching: Prior witnesses with the same frame coordinates.
        occurrence_masks: Optional packed factors with the same frame axis.
        incompatibilities: Optional pair matrices with the same frame axis.
        counters: Optional distinct-identity limits with the same frame axis.
        project_duplicate_trash: Whether to calculate useful duplication.
        recover_matching: Whether this request needs complete assignments.
        feasibility_only: Whether the frame schedule collects only Boolean answers.

    Returns:
        Boolean feasibility or GroundedDomains on the original flat frame coordinates.
    """
    # Only within-game frames are streamed; the HSM's outer vmap keeps games
    # parallel. No frame-by-subset history survives the scalar calculation.
    witness_dtype = (
        jnp.result_type(matching, jnp.int8)
        if problems.domains.shape[-1] else jnp.int8
    )
    failed = GroundedDomains(
        jnp.zeros_like(problems.domains), jnp.zeros_like(feasible),
        jnp.full(matching.shape, -1, dtype=witness_dtype),
        jnp.zeros_like(problems.domains) if project_duplicate_trash else None,
    )
    if feasibility_only:
        failed = jnp.zeros_like(feasible)

    def calculate(row):
        """Ground one previously feasible row in the bounded frame schedule.

        Args:
            row: Original flat frame coordinate selected by active-row packing.

        Returns:
            Complete supported identities and one witness for this frame.
        """
        # Inactive variants retain failure sentinels without a subset calculation.
        arguments = jax.tree.map(
            lambda value: value[row], (problems, feasible, matching)
        )
        # Identical scalar solver families share one compiled boundary even when
        # different callers supplied some constraints as unmapped constants.
        inputs = batching.local_loop_carry((
            arguments, None if occurrence_masks is None else occurrence_masks[row],
            None if incompatibilities is None else incompatibilities[row],
            None if counters is None else jax.tree.map(lambda value: value[row], counters),
        ), jnp.any(arguments[0].domains != 0))
        return _ground_frame(
            *inputs,
            project_duplicate_trash=project_duplicate_trash,
            recover_matching=recover_matching,
            feasibility_only=feasibility_only,
        )

    return grounding_batches.map_active_rows(calculate, feasible, failed)


def _broadcast_constraint(value, leading, trailing, dtype=None):
    """Give one optional constraint bank the same flat axes as its frames.

    Args:
        value: Optional array or named tuple of arrays to broadcast.
        leading: Original independent frame axes.
        trailing: Constraint coordinates preserved after those frame axes.
        dtype: Optional uniform dtype; counter leaves retain their compact types.

    Returns:
        The same constraint structure with one flat leading frame axis.
    """
    # Shared broadcasting keeps every constraint aligned with its own query.
    if value is None:
        return None
    return jax.tree.map(
        lambda leaf: jnp.broadcast_to(jnp.asarray(leaf, dtype), leading + trailing).reshape(
            (math.prod(leading),) + trailing
        ), value,
    )


@jax.jit
def repair_hand_frames(problem, base_feasible, base_matching, *, self_frames):
    """Repair independent hand questions through fixed SELF and foreign families.

    Args:
        problem: Physical and useful-copy premises in semantic two-hand layout.
        base_feasible: Original feasibility on the leading query coordinates.
        base_matching: Preferred assignments on the same semantic frame layout.
        self_frames: Leading flags identifying one-hand questions.

    Returns:
        Complete support and exact witnesses in the unchanged original layout.
        Like other frame schedulers, this runs inside the outer parallel game map.
    """
    # Normalize once before scheduling. The numerical call sees one independent
    # row at a time, with a fixed hand width chosen by its family stage.
    normalized = _prepare_problem(*problem)
    leading, cards, *arrays = _flatten_inputs(*normalized)
    flat = GroundingProblem(*arrays)
    feasible = base_feasible.reshape(-1)
    matching = base_matching.reshape((-1, cards))
    own = jnp.broadcast_to(self_frames, leading).reshape(-1)
    empty = GroundedDomains(
        jnp.zeros_like(flat.domains), jnp.zeros_like(feasible), jnp.full_like(matching, -1),
    )

    def calculate(row, *, self_hand_size):
        """Complete one original row without retaining its temporary workspace.

        Args:
            row: Original flattened local question index.
            self_hand_size: Fixed real-hand width for SELF, or None for foreign.

        Returns:
            One complete result restored to the original semantic card width.
        """
        # Every constraint belongs to the same original row and preferred witness.
        current = jax.tree.map(lambda value: value[row], flat)
        return repair_grounding(
            current.domains, current.card_valid, current.capacities, feasible[row], matching[row],
            promised=current.promised, promise_capacities=current.promise_capacities,
            promise_minimums=current.promise_minimums, publicly_useful_bits=current.publicly_useful_bits,
            self_hand_size=self_hand_size,
        )

    result = grounding_batches.map_hand_families(
        calculate, feasible, own, empty, hand_size=cards // 2,
    )
    return _reshape_result(result, leading, cards)


def _broadcast_grounding_constraints(occurrences, pairs, counters, leading, width):
    """Align all retained constraints with the flattened numerical frames.

    Args:
        occurrences: Optional allowed identity-occurrence subsets.
        pairs: Optional observer pair exclusions with their original hand geometry.
        counters: Optional complete distinct-identity counter descriptors.
        leading: Original frame axes, without card or constraint coordinates.
        width: Static numerical card width after any own-hand compaction.

    Returns:
        Occurrence, pair and counter banks with matching flat frame axes.
    """
    # Every constraint must follow its own frame when the numerical work streams.
    words = max(1, (1 << width) // 32)
    occurrences = _broadcast_constraint(
        occurrences, leading, (hsm_types.NUM_IDENTITIES, words), jnp.uint32,
    )
    if pairs is not None:
        pairs = _broadcast_constraint(pairs, leading, pairs.shape[-3:], jnp.uint32)
    return occurrences, pairs, _broadcast_constraint(counters, leading, (4,))


@functools.partial(
    jax.jit, static_argnames=("project_duplicate_trash", "self_hand_size", "feasibility_only"),
)
def repair_grounding(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    base_feasible: jax.Array,
    base_matching: jax.Array,
    *,
    promised: jax.Array | bool | None = None,
    promise_capacities: jax.Array | None = None,
    promise_minimums: jax.Array | None = None,
    publicly_useful_bits: jax.Array | None = None,
    occurrence_masks: jax.Array | None = None,
    incompatibilities: jax.Array | None = None,
    counters: occurrence_counters.Counters | None = None,
    project_duplicate_trash: bool = False,
    self_hand_size: int | None = None,
    recover_matching: bool | jax.Array | None = True,
    feasibility_only: bool = False,
) -> GroundedDomains | jax.Array:
    """Recheck saved assignments after card masks or copy limits change.

    Fill the promise settings and flatten constraints and old assignments.
    Exact subset cuts establish complete physical and useful-copy support;
    supported identity choices retain or rebuild a deterministic witness.
    Restore the original array shapes after calculating supported identities.

    Args:
        domains: New uint32 candidate masks shaped [..., N], with N <= 10.
        card_valid: Present-card flags with exactly the same shape as domains.
        capacities: Nonnegative physical-copy bounds shaped [..., 25].
        base_feasible: Previous frame feasibility shaped [...].
        base_matching: Previous assignments shaped [..., N], -1 if unmatched.
        promised: Useful-copy flags broadcastable to domains; None means false.
        promise_capacities: Maximum useful copies broadcastable to capacities;
            None defaults to one.
        promise_minimums: Minimum useful copies broadcastable to capacities;
            None defaults to zero.
        publicly_useful_bits: Packed live identities broadcastable to frame axes;
            None treats every identity as publicly useful.
        occurrence_masks: Optional permitted occurrence subsets, broadcastable
            to [..., 25, W], with W=max(1, 2**N // 32). Bit s permits exactly
            the card positions in subset s to share that identity.
        incompatibilities: Optional forbidden observer pairs, broadcastable to
            [..., H, H, 25], with observer positions first in the frame.
        counters: Optional normalized observer distinct-identity limits with
            leaves broadcastable to [..., 4]; requires pair-bank geometry.
        project_duplicate_trash: Whether to derive duplicate masks; requires
            zero-or-one maximum useful copies.
        self_hand_size: Static real-hand width when the second semantic half is
            known to be empty. Results still use the original two-hand layout.
        recover_matching: Scalar request for a deterministic complete assignment.
            False retains exact support and feasibility but returns -1 assignments.
            It may vary between stages in a shared local question schedule.
            None declares that this consumer never uses assignments, removing
            their construction before compilation while retaining -1 outputs.
        feasibility_only: Static request for only Boolean frame feasibility;
            no identity masks, assignment, or duplicate result is published.

    Returns:
        GroundedDomains with exact support for the complete constraints. False prior
        feasibility never becomes true, even if constraints are relaxed; use
        fresh grounding for that case. Matching inputs remain unchanged, and
        duplicate masks are None unless requested.
        With feasibility_only, return Boolean feasibility on the original frame
        axes instead. An unrequested card answer never masquerades as empty support.

    Raises:
        ValueError: An independent frame contains more than ten slots.
            Every production frame contains at most two five-card hands.
    """
    # Preserve old witnesses while repairing only previously possible frames.
    semantic_width = domains.shape[-1]
    problem = _prepare_problem(
        domains, card_valid, capacities, promised,
        promise_capacities, promise_minimums, publicly_useful_bits,
    )
    if self_hand_size is not None:
        problem, base_matching, occurrence_masks = compact_self_problem(
            problem, base_matching, occurrence_masks, self_hand_size,
        )
    flattened = _flatten_inputs(*problem)
    leading, card_count, *arrays = flattened
    frame_count = math.prod(leading)
    flat_feasible = base_feasible.reshape((frame_count,))
    flat_matching = base_matching.reshape((frame_count, card_count))
    problems = GroundingProblem(*arrays)
    occurrence_masks, incompatibilities, counters = _broadcast_grounding_constraints(
        occurrence_masks, incompatibilities, counters, leading, card_count,
    )
    # Every active frame receives the same complete calculation. No internal
    # attempt limit can turn a valid explanation into false infeasibility.
    result = _ground_frames(
        problems, flat_feasible, flat_matching, occurrence_masks, incompatibilities, counters,
        project_duplicate_trash=project_duplicate_trash,
        recover_matching=None if feasibility_only else recover_matching,
        feasibility_only=feasibility_only,
    )
    if feasibility_only:
        return result.reshape(leading)
    result = _reshape_result(result, leading, card_count)
    return result if self_hand_size is None else restore_semantic_frame(result, semantic_width)
