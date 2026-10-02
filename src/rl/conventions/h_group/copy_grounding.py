# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Find card identities that fit the available copy counts.

Use ground_domains to assign cards from scratch and repair_grounding to keep
compatible assignments after the allowed identities or copy limits change. Check
that every present card can be assigned together. Count cards marked promised
toward the minimum and maximum numbers of useful copies.

Use N card positions or 25 identity counts on the final array axis, with
independent sets of cards on earlier axes. Keep N <= 32 for packed card masks,
or N <= 25 when assigning required minimum copies first. Assign no copies to
absent cards and return all results in new arrays.
"""

from __future__ import annotations

import functools
import math
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp

from rl.conventions.h_group import grounding_batches
from rl.conventions.h_group import grounding_support
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import matching_minimums
from rl.conventions.h_group import matching_paths


class GroundedDomains(NamedTuple):
    """Store possible card identities and one assignment for each set.

    Keep all identities that can fit a complete assignment and save one
    assignment for later repairs. Optional duplicate masks mark possible
    identities that cannot also supply another useful copy.

    Attributes:
        identity_masks: Uint32 supported identities shaped [..., N], zero for
            absent cards or sets with no valid assignment.
        feasible: Flags showing whether all cards can be assigned together with
            the leading frame shape [...].
        matching: Int8 assigned identities shaped [..., N], with -1 for absent
            cards or sets with no valid assignment.
        duplicate_identity_masks: Optional uint32 masks shaped [..., N]
            containing ordinary support that cannot supply an additional useful
            copy. Already promised cards have zero duplicate masks; None means
            not requested.
    """

    identity_masks: jax.Array
    feasible: jax.Array
    matching: jax.Array
    duplicate_identity_masks: jax.Array | None = None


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


def _project_matching(
    problem: matching_paths.MatchingProblem,
    initial: tuple[jax.Array, ...],
    *,
    project_duplicate_trash: bool,
) -> GroundedDomains:
    """Find supported identities from a completed card assignment.

    Check that the assigned useful copies meet every required minimum. Calculate
    which identities can appear in a valid rearrangement of the assignment, then
    clear support and assignments for impossible sets or absent cards.

    Args:
        problem: One MatchingProblem, with N card positions and 25 identities.
        initial: Tuple (matching, loads, promise_loads, feasible), shaped [N],
            [25], [25], and scalar. Assignments must already cover present
            cards.
        project_duplicate_trash: Whether to derive duplicate masks; maximum
            useful copies must be zero or one when enabled.

    Returns:
        GroundedDomains for this frame, rejecting unsatisfied promise minima.
        Infeasible or absent cards receive zero support and unmatched sentinels.
    """
    # Check the required copies before projecting supported card identities.
    matching, loads, promise_loads, feasible = initial
    feasible &= jnp.all(promise_loads >= problem.promise_minimums)
    supported, duplicates = grounding_support.supported_identity_masks(
        *problem,
        matching,
        loads,
        promise_loads,
        feasible,
        project_duplicate_trash=project_duplicate_trash,
    )
    matching = jnp.where(feasible & problem.card_valid, matching, jnp.int8(-1))
    return GroundedDomains(supported, feasible, matching, duplicates)


def _positive_domains(
    problem: matching_paths.MatchingProblem,
) -> matching_paths.MatchingProblem:
    """Remove identities with no available copies from card masks.

    Pack a mask of identities whose physical copy count is positive. Intersect
    each present card's possibilities with that mask and clear the masks of
    absent cards, keeping the other problem fields unchanged.

    Args:
        problem: One MatchingProblem with domains [N] and capacities [25].

    Returns:
        A new problem with identities of nonpositive physical capacity removed;
        all fields other than domains retain their values.
    """
    # Remove identities that cannot fit even one remaining physical copy.
    positive = identity_masks.pack_membership(problem.capacities > 0)
    domains = jnp.where(
        problem.card_valid, problem.domains & positive, jnp.uint32(0)
    )
    return problem._replace(domains=domains)


def _empty_matching(card_count: int) -> tuple[jax.Array, ...]:
    """Create unassigned cards and zero copy counts.

    Fill the assignment array with -1 and both identity-count arrays with zero.
    Return those arrays with feasibility true so the caller can start assigning
    present cards.

    Args:
        card_count: Number N of card positions.

    Returns:
        A tuple (matching, physical_loads, useful_loads, feasible), containing
        [N] unmatched sentinels, two zero [25] count vectors, and scalar True.
    """
    # Begin with no assigned cards and no consumed copies.
    zero_loads = jnp.zeros((hsm_types.NUM_IDENTITIES,), dtype=jnp.int8)
    return (
        jnp.full((card_count,), -1, dtype=jnp.int8),
        zero_loads,
        zero_loads,
        jnp.asarray(True),
    )


def _retain_matching(
    domains: jax.Array, card_valid: jax.Array,
    capacities: jax.Array, promised: jax.Array,
    promise_capacities: jax.Array, base_feasible: jax.Array,
    base_matching: jax.Array,
    initial: tuple[jax.Array, jax.Array, jax.Array],
    publicly_useful_bits: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Keep old card assignments that still fit the new limits.

    Find previous assignments whose identities are still allowed and whose cards
    were not assigned by the minimum-copy step. Rank cards sharing each identity
    in card order, keep as many as both remaining copy budgets allow, and add
    their loads to the saved counts.

    Args:
        domains: Allowed identity masks shaped [N].
        card_valid: Present-card flags shaped [N].
        capacities: Maximum physical copies shaped [25].
        promised: Useful-copy flags shaped [N].
        promise_capacities: Maximum useful copies shaped [25].
        base_feasible: Scalar flag enabling retention from the prior card
            assignment.
        base_matching: Previous assigned identities shaped [N], -1 if unmatched.
        initial: Tuple (matching, physical_loads, useful_loads), shaped [N],
            [25], [25], supplying already-seeded assignments and their counts.
        publicly_useful_bits: Scalar packed publicly live identities.

    Returns:
        The same-shaped tuple with compatible unseeded cards retained in card
        order until physical and useful-copy limits are exhausted. No
        lower-bound feasibility is decided here, and neither supplied matching
        is mutated.
    """
    matching, loads, promise_loads = initial
    identity = jnp.clip(
        base_matching.astype(jnp.int32), 0, hsm_types.NUM_IDENTITIES - 1
    )
    candidate = (
        base_feasible
        & card_valid
        & (base_matching >= 0)
        & (base_matching < hsm_types.NUM_IDENTITIES)
        & ((domains & hsm_types.IDENTITY_BITS[identity]) != 0)
        & (matching < 0)
    )
    promised = grounding_support.useful_copy_charge(
        promised, identity, publicly_useful_bits
    )
    slots = jnp.arange(domains.shape[0])
    prefix = (identity[:, None] == identity[None, :]) & (
        slots[None, :] <= slots[:, None]
    )
    promise_rank = jnp.sum(prefix & (candidate & promised)[None, :], axis=1)
    promise_budget = (
        promise_capacities[identity].astype(jnp.int32)
        - promise_loads[identity]
    )
    # An invalid promise seed also rejects unpromised candidates in the old
    # greedy scan; retain that behavior before evaluating physical capacity.
    eligible = (
        candidate
        & (promise_budget >= 0)
        & (~promised | (promise_rank <= promise_budget))
    )
    physical_rank = jnp.sum(prefix & eligible[None, :], axis=1)
    keep = eligible & (
        physical_rank
        <= capacities[identity].astype(jnp.int32) - loads[identity]
    )
    membership = (
        identity[:, None] == jnp.arange(hsm_types.NUM_IDENTITIES)[None, :]
    )
    loads += jnp.sum(membership & keep[:, None], axis=0, dtype=jnp.int8)
    promise_loads += jnp.sum(
        membership & (keep & promised)[:, None], axis=0, dtype=jnp.int8
    )
    return jnp.where(keep, base_matching, matching), loads, promise_loads


def _repair_unmatched(
    problem: matching_paths.MatchingProblem,
    initial: tuple[jax.Array, ...],
    max_repairs: int | jax.Array,
) -> tuple[jax.Array, ...]:
    """Try to assign missing cards within the allowed repair count.

    Repair the first unassigned present card until all cards fit, an attempt
    fails, or the supplied budget is exhausted. Report failure if any present
    card still lacks an assignment.

    Args:
        problem: One MatchingProblem with N card positions and 25 identities.
        initial: Tuple (matching, loads, promise_loads, feasible), shaped [N],
            [25], [25], and scalar.
        max_repairs: Nonnegative scalar attempt count, shared across rows
            when this function is mapped over flattened frames.

    Returns:
        The same-shaped tuple after repair. Any unmatched present card left when
        the budget ends makes the returned feasibility false.
    """

    # Repair only missing present cards within the supplied attempt budget.
    def repair(_, state):
        """Try to fit the first present card that is still unassigned.

        Find the first unassigned card and run the shared path search when the
        current set is still possible. Keep the state when no card needs work
        and clear feasibility if a required search fails.

        Args:
            _: Unused scalar iteration index supplied by the repair loop.
            state: Tuple (matching, loads, promise_loads, feasible) for one
                frame.

        Returns:
            The updated tuple, unchanged when no card needs work, with
            feasibility cleared if a required assignment attempt fails.
        """
        # Choose one unassigned card and try to extend the current matching.
        current, loads, promise_loads, feasible = state
        unmatched = problem.card_valid & (current < 0)
        present = jnp.any(unmatched)
        root = jnp.argmax(unmatched).astype(jnp.int32)
        current, loads, promise_loads, found = matching_paths.augment_matching(
            problem, current, loads, promise_loads, root, feasible & present
        )
        return current, loads, promise_loads, feasible & (~present | found)

    def needs_repair(carry):
        """Stop when the budget ends or no successful repair remains possible.

        Args:
            carry: Attempt count and the matching, loads, and feasibility state.

        Returns:
            Whether another permitted attempt can assign a missing card.
        """
        # Failed and fully matched frames would only repeat disabled searches.
        attempt, state = carry
        missing = jnp.any(problem.card_valid & (state[0] < 0))
        return (attempt < max_repairs) & state[-1] & missing

    def attempt_repair(carry):
        """Spend one repair attempt on the same first missing card as before.

        Args:
            carry: Attempt count and the matching, loads, and feasibility state.

        Returns:
            Incremented attempt count and the repaired state.
        """
        # Preserve the ordered search and every resulting assignment.
        attempt, state = carry
        return attempt + 1, repair(attempt, state)

    _, result = lax.while_loop(needs_repair, attempt_repair, (jnp.int32(0), initial))
    feasible = result[-1] & ~jnp.any(problem.card_valid & (result[0] < 0))
    return (*result[:3], feasible)


def _retain_seeded_matching(problem, base_feasible, base_matching, seed):
    """Keep compatible previous assignments after reserving required copies.

    Args:
        problem: One MatchingProblem with unavailable identities removed.
        base_feasible: Previous feasibility; false must remain false.
        base_matching: Previous card assignments [N], or -1 for unmatched cards.
        seed: Required assignments, both copy-load vectors, and feasibility.

    Returns:
        Matching, physical loads, useful loads, and combined feasibility.
    """
    # Reserved useful copies take priority over reusable old assignments.
    retained = _retain_matching(
        problem.domains, problem.card_valid, problem.capacities,
        problem.promised, problem.promise_capacities,
        base_feasible, base_matching, seed[:3], problem.publicly_useful_bits,
    )
    return (*retained, base_feasible & seed[-1])


def _repair_batch(problems, initial, max_repairs):
    """Repair all feasible frames using one bounded attempt count.

    Args:
        problems: Flattened MatchingProblem with leading frame axis F.
        initial: Batched assignments, load vectors, and feasibility flags.
        max_repairs: Nonnegative scalar bound on attempts for every frame.

    Returns:
        Batched matching, physical loads, useful loads, and feasibility.
    """
    # Successful augmentations each fill one card; failed frames need no budget.
    unmatched = problems.card_valid & (initial[0] < 0)
    missing = jnp.where(
        initial[-1], jnp.sum(unmatched, axis=-1, dtype=jnp.int32), 0
    )
    attempts = jnp.minimum(max_repairs, jnp.max(missing, initial=0))
    return jax.vmap(_repair_unmatched, in_axes=(0, 0, None))(
        problems, initial, attempts
    )


def _repair_seeded_frame(
    problem, base_feasible, base_matching, max_repairs, first_phase
):
    """Share one assignment loop between minimum demands and real card repair.

    Args:
        problem: Positive-domain MatchingProblem with N <= 25 card positions.
        base_feasible: Scalar previous feasibility, which cannot become true.
        base_matching: Previous assignments [N], with -1 for unmatched cards.
        max_repairs: Real-card repair budget; minimum reservation is separate.
        first_phase: Shared starting phase, skipping reservation only when every
            batched frame has no required useful copies.

    Returns:
        Matching [N], both copy-load vectors [25], and scalar feasibility.
    """
    # Reversed demands have the same shapes as the real assignment problem.
    problem = _positive_domains(problem)
    demands, identities = matching_minimums.demand_problem(problem)
    empty = _empty_matching(base_matching.shape[-1])
    # Match retention's dtype promotion before either phase enters the loop.
    empty = (empty[0].astype(jnp.result_type(base_matching, jnp.int8)), *empty[1:])
    # No reservation can rescue a failed witness or a card with no usable copy.
    possible = base_feasible & jnp.all(
        ~problem.card_valid | (problem.domains != 0)
    )
    empty = (*empty[:3], possible)

    def repair_phase(phase, assigned):
        """Reserve useful copies, then repair the remaining original cards.

        Args:
            phase: Zero for reversed demands, one for original card repair.
            assigned: Matching, copy loads, and feasibility from the last phase.

        Returns:
            Assignments and loads in the current phase's problem coordinates.
        """
        # Invert the reservation only when entering the original problem.
        def retain():
            """Invert demanded copies and retain compatible saved assignments.

            Returns:
                Initial real-card assignments with both feasibility checks.
            """
            # Reserved copies take priority over the previously saved witness.
            seed = matching_minimums.restore_matching(
                problem, identities, assigned[0], assigned[-1]
            )
            return _retain_seeded_matching(
                problem, base_feasible, base_matching, seed
            )

        initial = lax.cond(phase == 0, lambda: empty, retain)
        current = jax.tree.map(
            lambda demand, real: jnp.where(phase == 0, demand, real),
            demands, problem,
        )
        budget = jnp.where(phase == 0, base_matching.shape[-1], max_repairs)
        missing = jnp.sum(current.card_valid & (initial[0] < 0), dtype=jnp.int32)
        attempts = jnp.minimum(budget, jnp.where(initial[-1], missing, 0))
        # Extra attempts after this frame finishes would only leave it unchanged.
        return _repair_unmatched(current, initial, attempts)

    return lax.fori_loop(first_phase, 2, repair_phase, empty)


@functools.partial(
    jax.jit, static_argnames=("seed_minimums", "project_duplicate_trash")
)
def _repair_frames(
    problems: matching_paths.MatchingProblem,
    base_feasible: jax.Array,
    base_matching: jax.Array,
    *,
    max_repairs: int | jax.Array,
    seed_minimums: bool,
    project_duplicate_trash: bool,
) -> GroundedDomains:
    """Repair flattened card sets without exceeding their assignment budgets.

    Reserve minimum copies when required, retain compatible old assignments,
    and fill the remaining present cards. Ordinary repairs share an attempt
    count; seeded frames skip their own trailing no-ops. Project support once
    after assignment finishes.

    Args:
        problems: MatchingProblem with F flattened frames, card fields [F, N],
            and identity-count fields [F, 25].
        base_feasible: Previous feasibility flags [F].
        base_matching: Previous card assignments [F, N], -1 if unmatched.
        max_repairs: Nonnegative scalar limit on assignment attempts per frame.
        seed_minimums: Whether to seed required useful copies before retaining
            compatible old assignments.
        project_duplicate_trash: Whether to calculate duplicate masks; useful
            upper bounds must be zero or one when enabled.

    Returns:
        GroundedDomains with card arrays [F, N] and feasibility [F]. Preserve
        deterministic assignments and failed prior feasibility. For N == 0,
        return the original empty domains, previous feasibility, and empty
        int8 assignments; return those domains as duplicate masks if requested.
    """
    if problems.domains.shape[-1] == 0:
        return GroundedDomains(
            problems.domains,
            base_feasible,
            jnp.zeros(problems.domains.shape, dtype=jnp.int8),
            problems.domains if project_duplicate_trash else None,
        )
    if seed_minimums:
        # Keep phases aligned so batching preserves the scalar reservation branch.
        first_phase = jnp.where(jnp.any(problems.promise_minimums > 0), 0, 1)
        repaired = jax.vmap(_repair_seeded_frame, in_axes=(0, 0, 0, None, None))(
            problems, base_feasible, base_matching, max_repairs, first_phase
        )
    else:
        problems = jax.vmap(_positive_domains)(problems)
        empty = jax.vmap(lambda _: _empty_matching(base_matching.shape[-1]))(
            base_feasible
        )
        initial = jax.vmap(_retain_seeded_matching)(
            problems, base_feasible, base_matching, empty
        )
        repaired = _repair_batch(problems, initial, max_repairs)
    # Matched and free-copy edges already exclude exhausted identities, so
    # projection need not retain a second positive-domain bank for seeded rows.
    project = functools.partial(
        _project_matching, project_duplicate_trash=project_duplicate_trash
    )
    return jax.vmap(project)(problems, repaired)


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


def _normalize_promises(
    domains: jax.Array,
    capacities: jax.Array,
    promised: jax.Array | bool | None,
    promise_capacities: jax.Array | None,
    promise_minimums: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fill and repeat optional useful-copy settings to the input shapes.

    Default missing promise flags to false, useful-copy maximums to one, and
    minimums to zero. Convert the values to their expected types and repeat them
    to match the card and identity-count arrays.

    Args:
        domains: Allowed identity masks supplying the [..., N] card shape.
        capacities: Physical counts supplying the [..., 25] identity shape.
        promised: Flags broadcastable to domains; None defaults to false.
        promise_capacities: Bounds broadcastable to capacities; None defaults to
            one.
        promise_minimums: Bounds broadcastable to capacities; None defaults to
            zero.

    Returns:
        A tuple (promised, capacities, minimums) of fully broadcast Boolean
        flags and int8 useful-copy upper/lower bounds. Inputs retain their
        values.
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
    return promised_array, promise_capacities, promise_minimums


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
    project_duplicate_trash: bool = False,
) -> GroundedDomains:
    """Find complete assignments and possible identities for card sets.

    Fill the optional promise settings and flatten independent sets into rows.
    Solve each row with the shared card-assignment routine, then restore the
    original leading shape on supported identities, assignments, and
    feasibility.

    Args:
        domains: Uint32 identity masks shaped [..., N]; each leading coordinate
            is an independent frame, within the module's packed-card width
            limits.
        card_valid: Present-card flags with exactly the same shape as domains.
        capacities: Nonnegative physical-copy counts shaped [..., 25].
        promised: Useful-copy flags broadcastable to domains; None means false.
        promise_capacities: Maximum useful copies broadcastable to capacities;
            None supplies one for each identity.
        promise_minimums: Minimum useful copies broadcastable to capacities;
            None supplies zero and skips lower-bound seeding.
        publicly_useful_bits: Packed live identities broadcastable to frame axes;
            None treats every identity as publicly useful.
        project_duplicate_trash: Whether to calculate duplicate identity masks
            as well; requires zero-or-one maximum useful copies.

    Returns:
        GroundedDomains with exact supported identity masks and one
        deterministic card assignment per feasible frame. Absent or cards in
        sets with no valid assignment receive zero masks and -1 assignments.
        Duplicate masks are None unless requested; when present they identify
        ordinary support unable to provide another useful copy.
    """
    # With no saved assignments, complete repair starts the same ordered search.
    return repair_grounding(
        domains,
        card_valid,
        capacities,
        jnp.ones(domains.shape[:-1], dtype=jnp.bool_),
        jnp.full(domains.shape, -1, dtype=jnp.int8),
        max_repairs=domains.shape[-1],
        promised=promised,
        promise_capacities=promise_capacities,
        promise_minimums=promise_minimums,
        publicly_useful_bits=publicly_useful_bits,
        project_duplicate_trash=project_duplicate_trash,
    )


@functools.partial(
    jax.jit, static_argnames=("max_repairs", "project_duplicate_trash")
)
def repair_grounding(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    base_feasible: jax.Array,
    base_matching: jax.Array,
    *,
    max_repairs: int,
    promised: jax.Array | bool | None = None,
    promise_capacities: jax.Array | None = None,
    promise_minimums: jax.Array | None = None,
    publicly_useful_bits: jax.Array | None = None,
    project_duplicate_trash: bool = False,
) -> GroundedDomains:
    """Recheck saved assignments after card masks or copy limits change.

    Fill the promise settings and flatten both the new constraints and old
    assignments. Keep compatible assignments, then repair every set using
    a shared attempt count capped by the requested limit. Restore the
    original array shapes after calculating supported identities.

    Args:
        domains: New uint32 candidate masks shaped [..., N], within the module's
            packed-card width limits.
        card_valid: Present-card flags with exactly the same shape as domains.
        capacities: Nonnegative physical-copy bounds shaped [..., 25].
        base_feasible: Previous frame feasibility shaped [...].
        base_matching: Previous assignments shaped [..., N], -1 if unmatched.
        max_repairs: Nonnegative static limit on assignment attempts. N attempts
            allow complete repair after arbitrary supported constraint changes.
        promised: Useful-copy flags broadcastable to domains; None means false.
        promise_capacities: Maximum useful copies broadcastable to capacities;
            None defaults to one.
        promise_minimums: Minimum useful copies broadcastable to capacities;
            None defaults to zero and skips lower-bound seeding.
        publicly_useful_bits: Packed live identities broadcastable to frame axes;
            None treats every identity as publicly useful.
        project_duplicate_trash: Whether to derive duplicate masks; requires
            zero-or-one maximum useful copies.

    Returns:
        GroundedDomains with exact support when repair completes. False prior
        feasibility never becomes true, even if constraints are relaxed; use
        fresh grounding for that case. Exhausting the repair budget also makes a
        frame infeasible. Matching inputs remain unchanged, and duplicate masks
        are None unless requested.
    """
    # Preserve old witnesses while repairing only previously possible frames.
    seed_minimums = promise_minimums is not None
    promised, promise_capacities, promise_minimums = _normalize_promises(
        domains, capacities, promised, promise_capacities, promise_minimums
    )
    publicly_useful_bits = jnp.broadcast_to(
        hsm_types.FULL_IDENTITY_MASK if publicly_useful_bits is None
        else jnp.asarray(publicly_useful_bits, dtype=jnp.uint32),
        domains.shape[:-1],
    )
    flattened = _flatten_inputs(
        domains, card_valid, capacities, promised,
        promise_capacities, promise_minimums, publicly_useful_bits,
    )
    leading, card_count, *arrays = flattened
    frame_count = math.prod(leading)
    flat_feasible = base_feasible.reshape((frame_count,))
    flat_matching = base_matching.reshape((frame_count, card_count))
    repair = functools.partial(
        _repair_frames, max_repairs=max_repairs, seed_minimums=seed_minimums,
        project_duplicate_trash=project_duplicate_trash,
    )
    problems = matching_paths.MatchingProblem(*arrays)
    failed = GroundedDomains(
        jnp.zeros_like(problems.domains),
        jnp.zeros_like(flat_feasible),
        jnp.full(flat_matching.shape, -1, dtype=jnp.int8),
        jnp.zeros_like(problems.domains) if project_duplicate_trash else None,
    )
    result = grounding_batches.repair_frames(
        repair, problems, flat_feasible, flat_matching, failed
    )
    return _reshape_result(result, leading, card_count)
