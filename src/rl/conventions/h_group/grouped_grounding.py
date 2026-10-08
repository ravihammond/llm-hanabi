# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Repair complete Clue Group choices through the existing promise compiler.

The Route bank stays shared. Each temporary choice changes only which retained
prescriptions contribute constraints to one matching query, never game history,
card locations, or persistent observer variants.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import card_notes
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import deferred_finesse
from rl.conventions.h_group import finesse_observations
from rl.conventions.h_group import group_choices
from rl.conventions.h_group import grouped_query_cache
from rl.conventions.h_group import grounding_support
from rl.conventions.h_group.grouped_query_cache import GroupedSupport
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_coverage
from rl.conventions.h_group import identity_relationships
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import occurrence_counters
from rl.conventions.h_group import promise_frames
from rl.conventions.h_group import promise_ledger
from rl.conventions.h_group import promise_records
from rl.conventions.h_group import query_frames
from rl.conventions.h_group import route_state
from rl.conventions.h_group import route_constraints


@custom_vmap
def optimization_barrier(value):
    """Retain one compiler barrier on a possibly batched support pytree.

    Args:
        value: Complete support whose published witnesses must be retained.

    Returns:
        The unchanged support behind the ordinary compiler barrier.
    """
    # Preserve the compiler boundary without changing any support or witness.
    return jax.lax.optimization_barrier(value)


@optimization_barrier.def_vmap
def _batch_optimization_barrier(axis_size, in_batched, value):
    """Apply the barrier once to arrays with their mapped axes exposed.

    Args:
        axis_size: Size of the newly exposed mapped axis.
        in_batched: Matching pytree flags for the single support argument.
        value: Support with each mapped axis moved to the front.

    Returns:
        Unchanged support and its original per-leaf batching flags.
    """
    # Calling the wrapper also handles any surrounding nested vmap trace.
    del axis_size
    return optimization_barrier(value), in_batched[0]



class _QueryFrame(NamedTuple):
    """Keep original literal evidence beside scalar matching geometry.

    Attributes:
        domains: Original literal domains used to certify independent identities.
        valid: Occupied hidden positions on singleton frame axes.
        capacities: Physical-copy bounds for that same frame.
        outer_cards: Outer observer's Stable Card IDs in hand order.
        owner_cards: Modeled owner's Stable Card IDs in hand order.
        owner_domains: Optional public literal domains for every visible owner.
    """

    domains: jax.Array
    valid: jax.Array
    capacities: jax.Array
    outer_cards: jax.Array
    owner_cards: jax.Array
    owner_domains: jax.Array | None


class _ObserverSupport(NamedTuple):
    """Keep the original self frame beside its already completed inference.

    Attributes:
        frame: Original literal self geometry on singleton axes.
        literal: Original self support and matching before conventions.
        grounding: Complete normal self support from the preceding owner visit.
        overflow: Whether that preceding self query was incomplete.
    """

    frame: promise_frames.AssignmentFrames
    literal: copy_grounding.GroundedDomains
    grounding: copy_grounding.GroundedDomains
    overflow: jax.Array


class _PreparedChoice(NamedTuple):
    """Keep one choice's complete constraints before any support projection.

    Attributes:
        state: Original observer bank with this choice's Route membership.
        raw: Promises compiled with the original target omission.
        domains: Hidden domains after guards and candidate restrictions.
        promised: Strong useful-copy flags on the same hidden positions.
        upper: Remaining useful-copy ceilings.
        minimums: Remaining useful-copy floors.
        visible: Consistency of obligations outside the two hidden hands.
        live: Publicly useful identities on the singleton frame axes.
        occurrences: Conjoined retained and selected identity-local factors.
        incompatibilities: Original observer pair exclusions, including omission.
        counters: Original distinct-identity/color limits, including omission.
    """

    state: hsm_types.HSMState
    raw: hsm_types.PromiseProjection
    domains: jax.Array
    promised: jax.Array
    upper: jax.Array
    minimums: jax.Array
    visible: jax.Array
    live: jax.Array
    occurrences: jax.Array
    incompatibilities: jax.Array
    counters: occurrence_counters.Counters


def select_query_bank(state, game, variant):
    """Select a constraint view of one game's original observer membership.

    Args:
        state: Shared batched Route, fact, and hand bank.
        game: Selected game index.
        variant: Original observer membership bit index.

    Returns:
        One-game bank with that observer's constraints mapped to bit zero.
    """
    # Slicing the bank does not allocate or advance an observer interpretation.
    bank = jax.tree.map(lambda value: value[game][None], state)
    bit = jnp.left_shift(jnp.uint32(1), variant.astype(jnp.uint32))
    return bank.replace(
        variant_outer=bank.variant_outer[:, variant, None],
        variant_guard_masks=bank.variant_guard_masks[:, variant, None],
        route_variant_bits=((bank.route_variant_bits & bit) != 0).astype(
            jnp.uint32
        ),
        good_touch_variant_bits=(
            (bank.good_touch_variant_bits & bit) != 0
        ).astype(jnp.uint32),
    )


def prepare_query_bank(state, game, variant):
    """Select one original observer and reserve a complete incoming clue's rows.

    Args:
        state: Shared persistent bank on original game and observer coordinates.
        game: Original game index, before any action or query expansion.
        variant: Original observer membership bit index.

    Returns:
        Scalar bank with inactive extensions for one immediate meaning, every
        connection lane, and one useful-touch fact per hand slot. Persistent
        records and all prerequisite/candidate dimensions remain unchanged.
    """
    # Select first so no action or query axis can replicate the padded bank.
    bank = select_query_bank(state, game, variant)
    absent_fields = {
        "route_focus_card_id", "route_group_id", "route_candidate_card_ids",
        "route_prerequisite_owners", "good_touch_card_id",
    }
    additions = {}
    for name in bank.__dataclass_fields__:
        if name.startswith("route_"):
            count = 1 + hsm_types.MAX_CONNECTION_LANES
        elif name.startswith("good_touch_"):
            count = bank.hand_card_ids.shape[-1]
        else:
            continue
        values = getattr(bank, name)
        padding = ((0, 0), (0, count)) + ((0, 0),) * (values.ndim - 2)
        # Temporary facts inherit the same strong default as persistent empty rows.
        fill = -1 if name in absent_fields else (
            int(hsm_types.EvidenceKind.STRONG_POSITIVE)
            if name == "good_touch_evidence_kind" else 0
        )
        additions[name] = jnp.pad(
            values, padding, constant_values=fill
        )
    return candidate_storage.update(bank, **additions)


def repair_query_frame(
    bank, frame, literal, physical, unreachable, owner, *,
    omitted_card_id=None, forced_routes=None, project_duplicate_trash=False,
    feasibility_only=False, supporting_routes=None, stop_after_first=False,
    project_observer_finesses=False, deferred_play=None, require_response=True,
    owner_domains=None,
):
    """Repair one canonical scalar query through the shared matching boundary.

    Args:
        bank: Selected scalar constraint bank, optionally extended for a clue.
        frame: Outer-first matching geometry with singleton leading axes.
        literal: Literal support and witness on the same frame coordinates.
        physical: Exact current hand masks [1, P, H].
        unreachable: Public unusable identity mask [1].
        owner: Absolute modeled-owner seat, normalized to int32.
        omitted_card_id: Optional target whose own restrictions are omitted.
            Negative values mean no target and never match absent card slots.
        forced_routes: Optional full-width mask separating incoming alternatives.
        project_duplicate_trash: Static request for additional useful support.
        feasibility_only: Static request for existence instead of support unions.
        supporting_routes: Optional prescriptions of the observed response. A
            complete choice must contain at least one of these prescriptions.
        stop_after_first: Dynamic existence-only request using the ordinary result
            shape. True returns the first witness, not exhaustive support masks.
        project_observer_finesses: Whether exhaustive ordinary queries retain
            observer certainty. Response and existence queries cannot certify it.
        deferred_play: Optional actor and original played card for deferred proof.
        require_response: Whether a combined evidence request filters responses.
        owner_domains: Original public literal domains [1, P, H], when supplied.

    Returns:
        GroupedSupport by default, or (feasible, overflow) Boolean scalars when
        feasibility_only is true. Response queries return (GroupedSupport,
        explaining_groups). Every mode checks the complete plan's capacity.
    """
    # Normalize metadata and discard unused witness fields before specializing.
    target = jnp.int32(-2) if omitted_card_id is None else jnp.asarray(
        omitted_card_id, dtype=jnp.int32
    )
    target = jnp.where(target >= 0, target, jnp.int32(-2))
    forced = jnp.zeros(bank.route_identity_mask.shape[1:], dtype=jnp.bool_)
    if forced_routes is not None:
        forced = jnp.asarray(forced_routes, dtype=jnp.bool_)
    witness = copy_grounding.GroundedDomains(
        literal.identity_masks, literal.feasible, literal.matching
    )
    geometry = _QueryFrame(
        frame.domains, frame.valid, frame.capacities, frame.outer_cards, frame.owner_cards,
        None if owner_domains is None else owner_domains[:, None],
    )
    result = _repair_frame(
        bank, geometry, witness, physical, unreachable, jnp.asarray(owner, jnp.int32),
        target, forced, project_duplicate_trash=project_duplicate_trash,
        feasibility_only=feasibility_only,
        supporting_routes=supporting_routes,
        stop_after_first=stop_after_first,
        project_observer_finesses=(
            project_observer_finesses and supporting_routes is None
        ),
        deferred_play=deferred_play, require_response=require_response,
    )
    # A first witness establishes existence, never agreement across explanations.
    if (
        project_observer_finesses and not feasibility_only
        and supporting_routes is None
    ):
        result = result._replace(observation_masks=jnp.where(
            stop_after_first, jnp.uint32(0), result.observation_masks
        ))
    # Support callers retain every published witness; existence needs no union.
    return result if feasibility_only else optimization_barrier(result)


def _supported_candidate_bits(state, row, pending, stable):
    """Project one supported Route's original remaining candidate positions.

    Args:
        state: One-game original Route bank.
        row: Selected original Route row with a supported focus.
        pending: Remaining prerequisite flags for this Route [K].
        stable: Complete matching support on Stable Card IDs.

    Returns:
        Packed original candidate positions for each remaining stage [K].
    """
    # Support retains every original position permitted by this complete choice.
    cards = state.route_candidate_card_ids[0, row]
    safe = jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
    positions = jnp.arange(cards.shape[-1])
    retained = route_state.retained_candidates(
        cards, route_constraints.starts(state)[0, row], state.route_candidate_counts[0, row]
    )
    retained &= route_constraints.eligible(state)[0, row]
    supported = (
        stable[safe] & state.route_prerequisite_identity_masks[0, row, :, None]
    ) != 0
    valid = retained & supported & pending[:, None]
    bits = jnp.left_shift(jnp.uint32(1), positions.astype(jnp.uint32))
    return mask_reductions.union(jnp.where(valid, bits, 0), axis=-1).astype(jnp.uint8)


def _route_support(state, frame_cards, support, physical, selected):
    """Project supported Route identities from one complete matching choice.

    Args:
        state: One-frame constraint bank with selected Route memberships.
        frame_cards: Stable Card IDs in matching order [C].
        support: Complete supported hidden domains [C].
        physical: Exact outside-frame hand identities [P, H].
        selected: Route membership [R] used for this complete choice.

    Returns:
        Focus support [R] and original candidate bitsets [R, K].
    """
    # A branch earns a meaning only from its own complete compatible support.
    stable, _ = group_choices._card_domains(state, frame_cards, support, physical)
    focus = jnp.clip(state.route_focus_card_id[0], 0, hsm_types.MAX_CARDS - 1)
    focus_masks = jnp.where(selected, stable[focus] & state.route_identity_mask[0], 0)
    pending = route_state.evidence_prerequisites(state)[0]
    active = selected & (focus_masks != 0) & jnp.any(pending, axis=-1)
    empty = jnp.zeros(pending.shape, jnp.uint8)

    def project(row, accumulated):
        """Fill candidate support at its original active Route position.

        Args:
            row: Supported unfinished original Route row.
            accumulated: Candidate support for previously visited rows.

        Returns:
            Candidate support including this complete Route's remaining stages.
        """
        # Direct, completed, and impossible-focus rows keep their zero support.
        bits = _supported_candidate_bits(state, row, pending[row], stable)
        return accumulated.at[row].set(bits)

    return focus_masks, promise_records.apply_active_records(active, project, empty)


def _prepare_choice(
    state, grid, literal, physical, unreachable, owner, selected, local,
    omitted_card_id, initial_promises, occurrence_masks,
    incompatibilities, counters,
):
    """Compile one complete choice without projecting or merging assignments.

    Args:
        state: One-frame original constraint bank.
        grid: AssignmentFrames with leading shape [1, 1, 1].
        literal: Literal matching witness on the same coordinates.
        physical: Exact current hand masks [1, P, H].
        unreachable: Public unusable identity mask [1].
        owner: Absolute modeled-owner seat.
        selected: Complete selected Route membership [R].
        local: Original candidate restrictions in frame order [C].
        omitted_card_id: Target whose own promises are omitted, or -2 for none.
        initial_promises: Original touch facts and supplier geometry shared by choices.
        occurrence_masks: Packed identity-local constraints for every selected group.
        incompatibilities: Observer pair exclusions shared across these choices.
        counters: Distinct-identity limits shared by this complete choice.

    Returns:
        Prepared constraints in the original evidence observer's frame. Attempt
        and response gates remain the calling combination's responsibility.
    """
    # Reuse the production compiler for useful copies and response obligations.
    chosen = state.replace(
        route_variant_bits=selected[None].astype(jnp.uint32)
    )
    omitted = jnp.atleast_1d(omitted_card_id)
    raw = card_notes.compile_promises(
        chosen, 1, omitted, defer_conditional=False, initial_promises=initial_promises
    )
    domains, promised, capacities, minimums, visible, _, _ = (
        promise_frames.conditioned_frames(
            chosen,
            grid,
            literal,
            raw,
            physical,
            unreachable,
            omitted_card_ids=omitted,
            modeled_owners=jnp.atleast_1d(owner),
        )
    )
    domains &= local[None, None, None]
    return _PreparedChoice(
        chosen, raw, domains, promised, capacities, minimums, visible,
        (~unreachable & hsm_types.FULL_IDENTITY_MASK)[:, None, None],
        occurrence_masks, incompatibilities, counters,
    )


def _repair_choice(
    state, grid, literal, physical, unreachable, owner, selected, local,
    omitted_card_id, project_duplicate_trash, initial_promises, occurrence_masks,
    incompatibilities, counters,
):
    """Project ordinary and absence support from the same prepared choice.

    Args:
        state: Original one-observer constraint bank.
        grid: Singleton two-hand geometry with physical-copy capacities.
        literal: Original literal support and preferred matching witness.
        physical: Exact identities outside the hidden frame.
        unreachable: Publicly unusable identities.
        owner: Modeled-owner seat in the original frame.
        selected: Complete Route membership for this explanation.
        local: Candidate restrictions in frame order.
        omitted_card_id: Target whose own promises are omitted, or -2.
        project_duplicate_trash: Whether additional useful support is requested.
        initial_promises: Original shared touch facts and supplier geometry.
        occurrence_masks: Complete selected and retained identity-local factors.
        incompatibilities: Original observer pair exclusions.
        counters: Original distinct-identity/color limits.

    Returns:
        Exact grounding, optional useful support, independent finesse meanings,
        and this owner's qualified live-role guarantees.
    """
    # Preserve the complete constraints until both ordinary and absence queries
    # have consumed them; neither query may rebuild a weaker copy of the choice.
    choice = _prepare_choice(
        state, grid, literal, physical, unreachable, owner, selected, local,
        omitted_card_id, initial_promises, occurrence_masks, incompatibilities, counters,
    )
    repaired = _repair_choice_support(grid, literal, choice)
    useful = None
    if project_duplicate_trash:
        eligible = _useful_card_eligibility(choice.state, grid, choice.raw, unreachable)
        useful = identity_coverage.project_choice_absence(
            choice, grid, physical, owner, repaired, eligible,
        )
    roles = _choice_live_roles(choice, grid, repaired, owner)
    return repaired, useful, choice.raw.reason_masks[..., int(hsm_types.CardNoteKind.FINESSE)], roles


def _choice_live_roles(choice, grid, repaired, owner):
    """Read this owner's strong live guarantees inside one complete choice.

    Args:
        choice: Original complete choice with its compiled role provenance.
        grid: Original literal domains and hand geometry for this choice.
        repaired: Complete compatible support on the outer-first joint frame.
        owner: Modeled owner whose guarantees will be retained.

    Returns:
        Boolean guarantees [H]; an infeasible choice certifies nothing.
    """
    # The role and its surviving live identities must share one interpretation.
    roles = identity_coverage.established_positive_roles(
        choice.state, choice.raw, ~choice.live[:, 0, 0],
        owner_domains=grid.owner_domains, selected_prerequisites=True,
    )
    width = choice.state.hand_card_ids.shape[-1]
    masks = repaired.identity_masks[0, 0, 0]
    own = jnp.where(
        choice.state.variant_outer[0, 0] == owner, masks[:width], masks[width:],
    )
    return roles[0, 0, owner] & ((own & choice.live[0, 0, 0]) != 0) & repaired.feasible[0, 0, 0]


def _repair_choice_support(grid, literal, choice):
    """Reuse an unchanged scalar literal witness or repair its full constraints.

    Args:
        grid: Original singleton-frame occupancy and physical-copy capacities.
        literal: Exact literal support and its saved physical assignment.
        choice: Complete original prepared constraints, before support unions.

    Returns:
        Exact ordinary support, feasibility and matching.
    """
    # The shared proof includes local candidate restrictions; visible obligations
    # can still consume useful copies without changing this physical witness.
    feasible = literal.feasible & choice.visible
    reused = feasible & copy_grounding.literal_support_is_complete(
        choice.domains, choice.promised, choice.minimums, grid.valid, literal.identity_masks
    )
    # Unchanged unary domains cannot certify a new joint prefix restriction.
    reused &= jnp.all(choice.occurrences == jnp.uint32(0xFFFFFFFF))
    reused &= ~jnp.any(choice.incompatibilities != 0)
    reused &= ~jnp.any((choice.counters.positions != 0) | (choice.counters.budgets < 0))
    complete = copy_grounding.GroundedDomains(
        literal.identity_masks, feasible, literal.matching
    )
    # Each call has exactly one frame, so the scalar branch skips the solver
    # completely while leaving every changed or infeasible query on its old path.
    return jax.lax.cond(
        jnp.all(reused),
        lambda: complete,
        lambda: copy_grounding.repair_grounding(
            choice.domains, grid.valid, grid.capacities, feasible, literal.matching,
            promised=choice.promised,
            promise_capacities=choice.upper, promise_minimums=choice.minimums,
            publicly_useful_bits=choice.live,
            occurrence_masks=choice.occurrences,
            incompatibilities=choice.incompatibilities,
            counters=choice.counters,
        ),
    )


def _useful_card_eligibility(state, grid, raw, unreachable):
    """Locate original target eligibility within this complete explanation.

    Args:
        state: One-game constraint bank with the complete choice selected.
        grid: Original target-owner frame with singleton leading axes.
        raw: Compiled promises after any requested target omission.
        unreachable: Publicly unusable identity mask [1].

    Returns:
        Packed raw eligibility [C], without intersecting projected support.
    """
    # Stable IDs map each original target's eligibility into the joint frame.
    # The later absence mode keeps original floors instead of promoting a card.
    cards = jnp.concatenate((grid.outer_cards, grid.owner_cards), axis=-1)[0, 0, 0]
    eligible = jnp.where(
        cards[:, None, None] == state.hand_card_ids[0, None],
        raw.prompt_eligible_masks[0, 0, None], 0,
    )
    eligible = mask_reductions.union(
        eligible.reshape(cards.shape[0], -1), axis=-1
    ) & ~unreachable[0]
    return jnp.where(grid.valid[0, 0, 0], eligible, jnp.uint32(0))


def _union_choice(
    accumulated, repaired, focus, candidates, useful, observations=None,
    deferred_candidates=None, established_live=None,
):
    """Accumulate only a complete feasible combination's support.

    Args:
        accumulated: Scalar-frame support from earlier complete combinations.
        repaired: Newly repaired witness with leading [1, 1, 1] axes.
        focus: This choice's Route focus identities [R].
        candidates: This choice's original candidate bitsets [R, K].
        useful: Optional useful support on this choice's frame-card coordinates.
        observations: Optional certified observations from this complete choice.
        deferred_candidates: Optional certified deferred supplier bits [R].
        established_live: This choice's qualified owner live-role flags [H].

    Returns:
        Unioned GroupedSupport retaining one actual compatible matching for
        subsequent witness preferences and actor identity-exclusion questions.
    """
    # A complete witness bounds later actor identity questions. Keep it separate
    # from the support union, which represents every compatible complete choice.
    feasible = repaired.feasible[0, 0, 0]
    grounding = accumulated.grounding
    return GroupedSupport(
        copy_grounding.GroundedDomains(
            grounding.identity_masks | repaired.identity_masks[0, 0, 0],
            grounding.feasible | feasible,
            jnp.where(
                feasible, repaired.matching[0, 0, 0], grounding.matching
            ),
        ),
        accumulated.focus_masks | jnp.where(feasible, focus, 0),
        accumulated.candidate_bits | jnp.where(feasible, candidates, 0),
        accumulated.overflow,
        None if useful is None else (
            accumulated.useful_masks | jnp.where(feasible, useful, 0)
        ),
        None if observations is None else finesse_observations.intersect_choice(
            accumulated.observation_masks, observations, grounding.feasible, feasible
        ),
        None if deferred_candidates is None else finesse_observations.intersect_choice(
            accumulated.deferred_candidates, deferred_candidates,
            grounding.feasible, feasible,
        ),
        established_live=(accumulated.established_live if established_live is None else
            finesse_observations.intersect_choice(
                accumulated.established_live, established_live, grounding.feasible, feasible,
            )),
    )


def _union_response(
    accumulated, repaired, focus, candidates, selected, supports,
    require_response=True, deferred_candidates=None, established_live=None,
):
    """Remember every prescription explaining a feasible complete choice.

    Args:
        accumulated: Ordinary support and feasible response prescription flags.
        repaired: Complete matching result after applying the response filter.
        focus: Supported focus identities for this complete choice.
        candidates: Supported original candidate positions for this choice.
        selected: Route alternatives chosen together.
        supports: Original prescriptions of the successful response.
        require_response: Whether response prescriptions belong to this request.
        deferred_candidates: Optional agreed supplier candidates for this choice.
        established_live: This complete choice's owner live-role flags.

    Returns:
        Unioned support and feasible responding prescriptions on original rows.
    """
    # A choice can justify the play through several groups. Preserve every reason
    # before later partitioning the retained disjunction in a deterministic order.
    normal, witnesses = accumulated
    feasible = repaired.feasible[0, 0, 0]
    witnesses |= selected & supports & feasible & require_response
    return _union_choice(
        normal, repaired, focus, candidates, None,
        deferred_candidates=deferred_candidates, established_live=established_live,
    ), witnesses


def _repair_combination(
    choice, accumulated, *, state, grid, literal, physical, unreachable, owner,
    omitted_card_id, project_duplicate_trash, feasibility_only, supporting_routes,
    plan, initial_promises, retained_occurrences, incompatibilities,
    deferred_play=None, require_response=True,
):
    """Compile one complete explanation and add only its compatible support.

    Args:
        choice: Selected Routes, restrictions, complete attempt feasibility, and
            packed occurrence factors shared by the complete choice.
        accumulated: Support from previously repaired combinations.
        state: Original one-observer constraint bank.
        grid: Original singleton matching geometry.
        literal: Original support and matching witness.
        physical: Exact hand identities outside the hidden frame.
        unreachable: Publicly unusable identity masks.
        owner: Absolute modeled-owner seat.
        omitted_card_id: Optional target exempt from its own promises.
        project_duplicate_trash: Whether additional useful support is needed.
        feasibility_only: Whether one complete witness suffices.
        supporting_routes: Optional prescriptions explaining a public response.
        plan: Prepared complete group and candidate choices.
        initial_promises: Original touch facts and supplier geometry shared by choices.
        retained_occurrences: Original observer relationships compiled once for this frame.
        incompatibilities: Original observer pair exclusions, including under omission.
        deferred_play: Optional actor and played card for deferred supplier proof.
        require_response: Whether selected choices must explain the response.

    Returns:
        Accumulated ordinary or response support, or this choice's feasibility.
    """
    # All groups share one matching, including every remaining supplier.
    selected, local, attempts_safe, occurrence_masks, counters = choice
    # Target omission removes local meanings, never independent retained clauses.
    occurrence_masks &= retained_occurrences
    repaired, useful, established, live_roles = _repair_choice(
        state, grid, literal, physical, unreachable, owner, selected, local,
        omitted_card_id, project_duplicate_trash and not feasibility_only,
        initial_promises, occurrence_masks, incompatibilities, counters,
    )
    repaired = repaired._replace(
        identity_masks=jnp.where(attempts_safe, repaired.identity_masks, 0),
        feasible=repaired.feasible & attempts_safe,
    )
    if supporting_routes is not None:
        explains = ~jnp.asarray(require_response) | jnp.any(selected & supporting_routes)
        repaired = repaired._replace(
            identity_masks=jnp.where(explains, repaired.identity_masks, 0),
            feasible=repaired.feasible & explains,
        )
    if feasibility_only:
        return repaired.feasible[0, 0, 0]

    # Response evidence keeps its group correlation as well as route marginals.
    focus, candidates = _route_support(
        state, plan.frame_cards, repaired.identity_masks[0, 0, 0], physical[0], selected,
    )
    deferred = None if deferred_play is None else deferred_finesse.choice_candidates(
        state, candidates, deferred_play,
    )
    if supporting_routes is not None:
        return _union_response(
            accumulated, repaired, focus, candidates, selected,
            supporting_routes, require_response, deferred, live_roles,
        )
    observations = None
    if accumulated.observation_masks is not None:
        observations = finesse_observations.choice_masks(
            state, grid, repaired, physical, selected, established, owner
        )
    return _union_choice(
        accumulated, repaired, focus, candidates, useful, observations, deferred, live_roles,
    )


def _prepare_frame_choices(
    state, frame_cards, domains, physical, omitted_card_id, forced_choices, unreachable,
    initial_promises,
):
    """Prepare the same independent choices for every matching query mode.

    Args:
        state: One-observer bank of retained meanings and original cards.
        frame_cards: Original Stable Card IDs in this hidden matching frame.
        domains: Literal support on those frame coordinates.
        physical: Exact visible hand identities.
        omitted_card_id: Target exempt from its own convention restrictions.
        forced_choices: Incoming routes requiring complete alternatives.
        unreachable: Public played or blocked identities.
        initial_promises: Original touch facts and supplier geometry before selection.

    Returns:
        One complete choice plan with independently established restrictions.
    """
    # A separately established identity can remove a card from a prompt window.
    raw = card_notes.compile_promises(
        state, 1, jnp.atleast_1d(omitted_card_id), initial_promises=initial_promises
    )
    independent = jnp.full((hsm_types.MAX_CARDS,), hsm_types.FULL_IDENTITY_MASK)
    cards = state.hand_card_ids[0].reshape(-1)
    slots = jnp.where(cards >= 0, cards, hsm_types.MAX_CARDS)
    independent = independent.at[slots].set(raw.local_masks[0, 0].reshape(-1), mode="drop")
    return group_choices.prepare_choices(
        state, frame_cards, domains, physical, omitted_card_id, forced_choices,
        independent=independent, unreachable=unreachable,
    )


def _prepare_frame_constraints(state, grid, literal, physical, unreachable,
                               omitted_card_id, forced_choices):
    """Prepare shared Route choices and retained relationships once per frame.

    Args:
        state: One-game observer bank.
        grid: Original hidden-card frame geometry.
        literal: Literal identity support before selecting Route alternatives.
        physical: Observer-safe visible-card identities.
        unreachable: Publicly unusable identity bits.
        omitted_card_id: Target omitted for the independent-copy comparison.
        forced_choices: Prospective Route choices requiring separate alternatives.

    Returns:
        Prepared promises, complete choice plan, and binary incompatibilities.
    """
    # All alternatives start from the same original frame and record ledger.
    cards = jnp.concatenate((grid.outer_cards, grid.owner_cards), axis=-1)
    cards = jnp.where(grid.valid, cards, -1)[0, 0, 0]
    promises = promise_ledger.prepare_promises(state, 1)
    focus = route_state.grouped_focus_masks(state, (state.route_variant_bits != 0)[:, None])
    promises = promises._replace(focus_masks=focus, focus_masks_valid=True)
    plan = _prepare_frame_choices(
        state, cards, literal.identity_masks[0, 0, 0], physical[0],
        omitted_card_id, forced_choices, unreachable[0], promises,
    )
    incompatibilities = identity_relationships.binary_incompatibilities(state, grid)
    # Native weak sources retain a rank/color clue. Report a malformed external
    # bank explicitly rather than truncating an incident card's identity domain.
    fits = grounding_support.incompatibility_domains_supported(
        literal.identity_masks[0, 0, 0], grid.valid[0, 0, 0], incompatibilities,
    )
    plan = plan._replace(overflow=plan.overflow | ~fits)
    promises = promise_ledger.prepare_choice_promises(
        state, promises, plan, original_focus_masks=focus,
    )
    return promises, plan, incompatibilities


def _prefix_fold_is_safe(state, plan, owner, omitted_card_id,
                         project_observer_finesses, deferred_play):
    """Check whether merging outcomes preserves this query's certificates.

    Args:
        state: Original one-observer Route bank.
        plan: Prepared choices and hidden-card coordinates.
        owner: Modeled-owner seat.
        omitted_card_id: Target exempt from its own convention restrictions.
        project_observer_finesses: Whether observer certificates are requested.
        deferred_play: Optional actor and played card requiring a deferral proof.

    Returns:
        Whether independent and dependent prefix folds preserve all projections.
    """
    # A vanished focus or a hidden certificate witness can distinguish outcomes
    # even when those outcomes have the same complete assignment union.
    conditional = plan.membership & plan.conditional
    omits_focus = jnp.any(conditional & (state.route_focus_card_id[0] == omitted_card_id))
    enabled = (omitted_card_id < 0) | ~omits_focus
    if project_observer_finesses:
        enabled &= finesse_observations.fold_preserves_certificates(state, plan, owner)
    if deferred_play is not None:
        enabled &= deferred_finesse.actor_is_visible(state, plan.frame_cards, deferred_play)
    return enabled


@functools.partial(
    jax.jit, static_argnames=(
        "project_duplicate_trash", "feasibility_only", "project_observer_finesses",
    )
)
def _repair_frame(
    state, grid, literal, physical, unreachable, owner, omitted_card_id,
    forced_choices, *, project_duplicate_trash, feasibility_only=False,
    supporting_routes=None, stop_after_first=False,
    project_observer_finesses=False, deferred_play=None, require_response=True,
):
    """Stream complete conditional combinations through the existing matcher.

    Args:
        state: One-game bank with one original observer mapped to bit zero.
        grid: One-frame geometry with leading [1, 1, 1] axes.
        literal: Exact literal support and a matching on those coordinates.
        physical: Exact current hand masks [1, P, H].
        unreachable: Public unusable identity mask [1].
        owner: Absolute modeled-owner seat.
        omitted_card_id: Target for Convention Trash, or -2 to omit nothing.
        forced_choices: Prospective Route membership needing separate
            complete alternatives even without an established Play stage.
        project_duplicate_trash: Static additional-useful-support specialization.
        feasibility_only: Static request to stop at the first feasible choice.
        supporting_routes: Optional response prescriptions requiring a witness
            in each retained complete explanation.
        stop_after_first: Dynamic request for a first witness in the ordinary
            support shape; only feasibility and overflow are complete in this mode.
        project_observer_finesses: Whether to derive complete observer observations.
        deferred_play: Optional actor and played card for deferred supplier proof.
        require_response: Whether selected choices must explain the response.

    Returns:
        GroupedSupport, Boolean (feasible, overflow) for existence queries, or
        (GroupedSupport, explaining_groups) for response queries. Traversal
        overflow clears support and feasibility in every mode.
    """
    # Prepare complete constraints once, before selecting any Route alternative.
    initial_promises, plan, incompatibilities = _prepare_frame_constraints(
        state, grid, literal, physical, unreachable, omitted_card_id, forced_choices,
    )
    # Boolean existence returns before all support and certainty projections.
    # Ordinary support keeps their proved omission and visibility exclusions.
    enabled = jnp.asarray(True) if feasibility_only else _prefix_fold_is_safe(
        state, plan, owner, omitted_card_id, project_observer_finesses, deferred_play
    )
    plan = group_choices.fold_live_prefixes(state, plan, enabled)
    repair = functools.partial(
        _repair_combination, state=state, grid=grid, literal=literal,
        physical=physical, unreachable=unreachable, owner=owner,
        omitted_card_id=omitted_card_id, project_duplicate_trash=project_duplicate_trash,
        feasibility_only=feasibility_only, supporting_routes=supporting_routes,
        plan=plan, initial_promises=initial_promises, deferred_play=deferred_play,
        retained_occurrences=identity_relationships.occurrence_factors(state, grid, physical),
        incompatibilities=incompatibilities,
        require_response=require_response,
    )
    # Both result shapes use one traversal, including complete capacity checks.
    if feasibility_only:
        return _collect_support(
            repair, jnp.asarray(False), state, plan, literal.feasible[0, 0, 0],
            True, feasibility_only=True,
        )
    empty = grouped_query_cache.empty_support(
        literal, state, project_duplicate_trash, project_observer_finesses,
        deferred_play,
    )
    if supporting_routes is not None:
        empty = (empty, jnp.zeros_like(supporting_routes))
    return _collect_support(
        repair, empty, state, plan, literal.feasible[0, 0, 0], stop_after_first,
        response_query=supporting_routes is not None,
    )


def _has_witness(support, feasibility_only, response_query):
    """Read feasibility from the query's existing result shape.

    Args:
        support: Boolean, ordinary support, or response support.
        feasibility_only: Whether support is already a Boolean.
        response_query: Whether support also carries explaining groups.

    Returns:
        Whether a complete matching witness has been found.
    """
    # No new result representation is needed for the shared traversal.
    if feasibility_only:
        return support
    ordinary = support[0] if response_query else support
    return ordinary.grounding.feasible


def _complete_support(support, empty, overflow, feasibility_only, response_query):
    """Publish a complete result or clear every partial fact after overflow.

    Args:
        support: Accumulated matching and semantic support.
        empty: Matching empty result for this query kind.
        overflow: Whether the complete traversal exceeded capacity.
        feasibility_only: Whether this query returns Boolean feasibility.
        response_query: Whether support includes explaining groups.

    Returns:
        The original query result shape with atomic overflow handling.
    """
    # An early witness cannot turn an incomplete traversal into semantic support.
    support = jax.tree.map(lambda value, zero: jnp.where(overflow, zero, value), support, empty)
    if feasibility_only:
        return support, overflow
    ordinary = support[0] if response_query else support
    ordinary = ordinary._replace(overflow=overflow)
    return (ordinary, support[1]) if response_query else ordinary


def _collect_support(
    repair, empty, state, plan, enabled, stop_after_first, *,
    feasibility_only=False, response_query=False,
):
    """Share one traversal body between existence and exhaustive support requests.

    Args:
        repair: Existing complete-choice compiler and matching callback.
        empty: Empty Boolean, ordinary, or response support.
        state: Original scalar route bank.
        plan: Complete connector plan with transient prefix alternatives.
        enabled: Whether the literal frame is feasible.
        stop_after_first: Whether this query needs only one complete witness.
        feasibility_only: Whether this query returns Boolean feasibility.
        response_query: Static indication that support also carries response groups.

    Returns:
        Exhaustive support, or first-witness support for an existence-only request.
    """
    # Count and match each clause together rather than decoding the plan twice.
    count = jnp.where(enabled & ~plan.overflow, plan.count, 0)
    expanded = group_choices.has_prefix_alternatives(state, plan)
    witness = functools.partial(
        _has_witness, feasibility_only=feasibility_only, response_query=response_query
    )

    def pending(carry):
        """Continue until support is complete or an existence witness is found.

        Args:
            carry: Next choice cursor, accumulated support, and visited count.

        Returns:
            Whether another complete choice must be visited.
        """
        # Expanded plans must finish counting even after an existence witness.
        cursor, support, visited = carry
        return (cursor.combination < count) & (visited < group_choices.MAX_COMBINATIONS) & (
            expanded | ~(stop_after_first & witness(support))
        )

    def advance(carry):
        """Accumulate the next complete choice using the unchanged shared matcher.

        Args:
            carry: Next choice cursor, accumulated support, and visited count.

        Returns:
            Following choice index and support including this choice.
        """
        # After an existence witness, only capacity counting remains necessary.
        cursor, support, visited = carry
        selected, local, feasible, counts, occurrences, counters = group_choices.decode_choice(state, plan, cursor)
        updated = jax.lax.cond(
            stop_after_first & witness(support), lambda: support,
            lambda: repair((selected, local, feasible, occurrences, counters), support),
        )
        return group_choices.next_choice(cursor, counts), updated, visited + 1

    cursor, support, visited = jax.lax.while_loop(
        pending, advance, (group_choices.first_choice(plan), empty, jnp.int32(0))
    )
    overflow = enabled & (plan.overflow | (
        (visited >= group_choices.MAX_COMBINATIONS) & (cursor.combination < count)
    ))
    return _complete_support(support, empty, overflow, feasibility_only, response_query)


def _ordinary_owner_support(
    bank, geometry, original, physical, project_observer_finesses,
    owner, live_roles, public_trash,
):
    """Project one inexpensive owner result before complete-group repair.

    Args:
        bank: Scalar scratch bank with inactive incoming records.
        geometry: Original outer-first owner frame.
        original: Ordinary semantic support for this frame.
        physical: Exact hand identities for the selected game.
        project_observer_finesses: Whether to allocate separate observer evidence.
        owner: Modeled owner whose half supplies this support.
        live_roles: Independently qualified baseline role flags [H].
        public_trash: Public dead identity mask for this game.

    Returns:
        Scalar support with full scratch Route dimensions and no overflow.
    """
    # Baseline notes are replaced wherever a group or relationship needs repair.
    cards = jnp.concatenate((geometry.outer_cards, geometry.owner_cards), axis=-1)
    cards = jnp.where(geometry.valid, cards, -1)[0, 0, 0]
    focus, candidates = _route_support(
        bank, cards, original.identity_masks, physical,
        bank.route_variant_bits[0] != 0,
    )
    width = bank.hand_card_ids.shape[-1]
    identities = jnp.where(
        owner == bank.variant_outer[0, 0],
        original.identity_masks[:width], original.identity_masks[width:],
    )
    live_roles &= ((identities & ~public_trash) != 0) & original.feasible
    return GroupedSupport(
        original, focus, candidates, jnp.asarray(False),
        jnp.zeros_like(original.identity_masks),
        jnp.zeros(bank.hand_card_ids.shape[1:], jnp.uint32)
        if project_observer_finesses else None,
        established_live=live_roles,
    )


def _unchanged_omissions(bank, owner, hand_ids, literal_masks, valid):
    """Prove which targets have no convention restriction to remove.

    Args:
        bank: One observer's active Route, Good Touch, and guard records.
        owner: Absolute owner of the queried hand.
        hand_ids: Stable Card IDs in that hand.
        literal_masks: Exact literal support in outer-first frame order [C].
        valid: Occupied positions in the same outer-first frame [C].

    Returns:
        Boolean hand-slot flags permitting exact reuse of normal group support.
    """
    # Any stored candidate reference may affect supplier activation, even when
    # the current choice does not select it. Keep those omissions independent.
    routes = bank.route_variant_bits[0] != 0
    candidates = bank.route_candidate_card_ids[0]
    referenced = jnp.any(
        routes[:, None, None, None]
        & (candidates[..., None] == hand_ids), axis=(0, 1, 2),
    )
    referenced |= jnp.any(
        routes[:, None] & (bank.route_focus_card_id[0, :, None] == hand_ids), axis=0
    )
    referenced |= jnp.any(
        (bank.good_touch_variant_bits[0, :, None] != 0)
        & (bank.good_touch_card_id[0, :, None] == hand_ids), axis=0,
    )

    # Only the observer's own omitted card can have its guard relaxed. Its
    # literal possibilities occupy the first hand and can already imply that guard.
    guards = bank.variant_guard_masks[0, 0]
    width = hand_ids.shape[0]
    implied = valid[:width] & ((literal_masks[:width] & ~guards) == 0)
    unchanged_guard = (owner != bank.variant_outer[0, 0]) | implied | (
        guards == hsm_types.FULL_IDENTITY_MASK
    )
    # Retained relationships are identical in normal and omitted-target queries;
    # they need no exception here once the normal support includes their factors.
    return (hand_ids >= 0) & ~referenced & unchanged_guard


def _repair_owner_query_mode(
    mode, carry, *, bank, frame, literal, physical, unreachable, owner,
    conditional, hand_ids, unchanged_omissions, observer, owner_domains,
):
    """Check ordinary meanings or one omitted target through the same repair.

    Args:
        mode: Zero for ordinary support; later values select hand slot plus one.
        carry: Normal support, target comparisons, and accumulated overflow.
        bank: One original observer's scalar scratch records.
        frame: Original outer-first owner frame.
        literal: Original literal support and witness for every query.
        physical: Exact hand identities for this game.
        unreachable: Publicly unusable identity mask for this game.
        owner: Absolute modeled owner seat.
        conditional: Whether this observer has retained alternatives or relationships.
        hand_ids: Stable Card IDs in this owner's hand.
        unchanged_omissions: Targets whose omitted constraints equal normal constraints.
        observer: Original self frame and completed ordinary self inference.
        owner_domains: Public literal clues for all owners, before projection.

    Returns:
        Updated normal support or one comparison, with combined query overflow.
    """
    normal, comparisons, overflow = carry
    is_normal = mode == 0
    slot = jnp.maximum(mode - 1, 0)
    target = jnp.where(is_normal, jnp.int32(-2), hand_ids[slot])
    distinct = owner != bank.variant_outer[0, 0]
    enabled = (bank.variant_outer[0, 0] >= 0) & (conditional | distinct) & (
        is_normal | (literal.feasible[0, 0, 0] & (target >= 0))
    )
    # Referenced targets start from literal facts. Unrelated targets have the
    # exact normal choices, useful support, and traversal-overflow outcome.
    reused = ~is_normal & unchanged_omissions[slot]
    repaired = jax.lax.cond(
        enabled & ~reused,
        lambda: _repair_with_observer(
            bank, frame, literal, physical, unreachable, owner, target,
            observer, is_normal,
            project_observer_finesses=normal.observation_masks is not None,
            owner_domains=owner_domains,
        ),
        lambda: normal,
    )
    normal = jax.tree.map(
        lambda old, new: jnp.where(is_normal, new, old), normal, repaired
    )
    # Omission comparisons never change normal notes or observer feasibility.
    cards = jnp.concatenate((frame.outer_cards, frame.owner_cards), axis=-1)
    target_slots = ((cards == target) & frame.valid)[0, 0, 0]
    possible = mask_reductions.union(
        jnp.where(target_slots, repaired.grounding.identity_masks, 0), axis=-1
    )
    useful = mask_reductions.union(
        jnp.where(target_slots, repaired.useful_masks, 0), axis=-1
    )
    compared = jnp.stack((possible, useful))
    comparisons = comparisons.at[slot].set(jnp.where(
        enabled & ~is_normal, compared, comparisons[slot]
    ))
    return normal, comparisons, overflow | (enabled & repaired.overflow)


def _repair_with_observer(
    bank, frame, literal, physical, unreachable, owner, target, observer, is_normal,
    *, project_observer_finesses, owner_domains,
):
    """Carry the observer's own inference into one complete owner query.

    Args:
        bank: Original observer records and guards.
        frame: Modeled owner's original joint frame.
        literal: Unmodified literal support and matching for that frame.
        physical: Exact visible hand masks.
        unreachable: Publicly unavailable identities.
        owner: Modeled owner seat.
        target: Stable card omitted from this query, or a negative sentinel.
        observer: Original self frame and completed normal self inference.
        is_normal: Whether the existing ordinary self result can be reused.
        project_observer_finesses: Whether to retain observer certainty.
        owner_domains: Public literal clues retained independently of this query.

    Returns:
        Complete owner support, including any inherited self-query overflow.
    """
    # Only these three self facts affect the owner's proof. Full self notes and
    # matching witnesses need not travel through a two-stage result loop.
    outer = bank.variant_outer[0, 0]
    width = bank.hand_card_ids.shape[-1]
    initial = (observer.grounding.identity_masks[:width],
               observer.grounding.feasible, observer.overflow)
    repair = functools.partial(
        _repair_owner_stage, bank=bank, physical=physical, unreachable=unreachable,
        target=target, project_observer_finesses=project_observer_finesses,
        owner_domains=owner_domains,
    )

    def repair_self():
        """Recompute the omitted self proof from its original literal frame.

        Returns:
            Supported observer identities, feasibility, and complete overflow.
        """
        # The same omitted card applies to both proofs, but self never inherits
        # masks or failure from the earlier ordinary observer calculation.
        result = repair(initial, frame=observer.frame, literal=observer.literal, owner=outer)
        return (result.grounding.identity_masks[:width],
                result.grounding.feasible, result.overflow)

    evidence = jax.lax.cond((owner != outer) & ~is_normal, repair_self, lambda: initial)
    result = repair(evidence, frame=frame, literal=literal, owner=owner)
    # Incomplete self support cannot justify any dependent convention fact.
    empty = grouped_query_cache.empty_support(literal, bank, True, project_observer_finesses)
    cleared = jax.tree.map(
        lambda value, zero: jnp.where(result.overflow, zero, value), result, empty,
    )
    return cleared._replace(overflow=result.overflow)


def _repair_owner_stage(
    evidence, *, bank, frame, literal, physical, unreachable, owner, target,
    project_observer_finesses, owner_domains,
):
    """Repair one owner with self evidence only when its observer is distinct.

    Args:
        evidence: Self-supported identities, feasibility, and overflow.
        bank: Original observer records and guards.
        frame: Modeled owner's original joint frame.
        literal: Original literal support for that owner frame.
        physical: Exact visible hand masks.
        unreachable: Publicly unavailable identities.
        owner: Modeled owner seat.
        target: Stable card omitted from both proofs, or a negative sentinel.
        project_observer_finesses: Whether to retain observer certainty.
        owner_domains: Original public literal domains for all owners.

    Returns:
        Complete owner support, including any required self-proof overflow.
    """
    # Self queries always start from their original frame. Distinct owners use
    # only the exact identity and feasibility conclusions of the self proof.
    identities, feasible, overflow = evidence
    transfer = owner != bank.variant_outer[0, 0]
    # Restrict a scratch guard rather than altering literal proof or stored state.
    masks = jnp.where(
        transfer, identities, hsm_types.FULL_IDENTITY_MASK,
    )
    restricted = bank.replace(
        variant_guard_masks=bank.variant_guard_masks & masks[None, None]
    )
    # Empty hands have no masks that could carry the observer's infeasibility.
    literal = literal._replace(
        feasible=literal.feasible & (~transfer | feasible),
    )
    result = repair_query_frame(
        restricted, frame, literal, physical, unreachable,
        owner, omitted_card_id=target,
        project_duplicate_trash=True,
        project_observer_finesses=project_observer_finesses,
        owner_domains=owner_domains,
    )
    # Only the owner's stage inherits the self proof's completeness requirement.
    return result._replace(overflow=result.overflow | (transfer & overflow))


def _observer_support(grid, literal, accumulated, game, variant, outer):
    """Read the preceding self result without copying the owner result bank.

    Args:
        grid: Original joint-frame geometry.
        literal: Original literal support and witnesses.
        accumulated: Already completed owner results.
        game: Selected game index.
        variant: Selected original observer variant.
        outer: That observer's physical seat.

    Returns:
        Original self geometry and its completed conventional inference.
    """
    # Original literal inputs remain available for independent omission queries.
    coordinates = (game, variant, outer)
    return _ObserverSupport(
        *query_frames.select_query(grid, literal, coordinates),
        jax.tree.map(lambda value: value[coordinates], accumulated.grounding),
        accumulated.overflow[coordinates],
    )


def _repair_owner_queries(
    state, grid, literal, physical, unreachable, baseline, comparisons, index,
    accumulated, project_observer_finesses=False, baseline_live_roles=None,
):
    """Repair one owner and its target comparisons without expanding the bank.

    Args:
        state: Shared current game and Route bank.
        grid: Owner assignment geometry [B, V, P, ...].
        literal: Matching witnesses before convention constraints.
        physical: Exact current hand identities [B, P, H].
        unreachable: Public unusable identity masks [B].
        baseline: Existing inexpensive repair for unconditional frames.
        comparisons: Ordinary and useful target baselines [B, V, P, H, 2].
        index: Flattened game/variant/owner coordinate.
        accumulated: Complete support from owners already visited in this variant.
        project_observer_finesses: Whether to retain observer certainty for reports.
        baseline_live_roles: Qualified baseline roles [B, V, P, H].

    Returns:
        Original coordinates, scalar normal support, and target comparisons.
    """
    # Keep original variant coordinates until its membership is selected.
    shape = literal.feasible.shape
    game = index // (shape[1] * shape[2])
    variant = (index // shape[2]) % shape[1]
    owner = index % shape[2]
    bank = select_query_bank(state, game, variant)
    outer = jnp.maximum(bank.variant_outer[0, 0], 0)
    observer = _observer_support(grid, literal, accumulated, game, variant, outer)
    geometry, witness = query_frames.select_query(grid, literal, (game, variant, owner))
    original = jax.tree.map(
        lambda value: value[game, variant, owner], baseline
    )
    ordinary = _ordinary_owner_support(
        bank, geometry, original, physical[game], project_observer_finesses,
        owner, baseline_live_roles[game, variant, owner], unreachable[game],
    )
    membership = bank.route_variant_bits[0] != 0
    conditional = group_choices.pending_membership_union(bank, membership[None])[0]
    # Relationships can constrain a self frame even without any pending Route.
    conditional |= identity_relationships.has_relations(bank)[0]
    conditional &= bank.variant_outer[0, 0] >= 0
    visit = functools.partial(
        _repair_owner_query_mode, bank=bank, frame=geometry, literal=witness,
        physical=physical[game][None], unreachable=unreachable[game][None],
        owner=owner, hand_ids=state.hand_card_ids[game, owner],
        conditional=conditional,
        observer=observer,
        owner_domains=grid.domains[game, variant, :, state.hand_card_ids.shape[-1]:][None],
        unchanged_omissions=_unchanged_omissions(
            bank, owner, state.hand_card_ids[game, owner],
            witness.identity_masks[0, 0, 0], geometry.valid[0, 0, 0],
        ),
    )
    # Self baselines require repair for relationships as well as alternatives.
    enabled = conditional | ((owner != outer) & (bank.variant_outer[0, 0] >= 0))
    count = jnp.where(enabled, state.hand_card_ids.shape[-1] + 1, 0)
    repaired, compared, overflow = jax.lax.fori_loop(
        0, count, visit,
        (ordinary, comparisons[game, variant, owner], jnp.asarray(False)),
    )
    # Existing-query notes already use the persistent bank's Route coordinates.
    repaired = repaired._replace(overflow=overflow, useful_masks=None)
    return (game, variant, owner), repaired, compared


def _route_owners(state):
    """Identify which modeled owner supplies each focus and candidate result.

    Args:
        state: Current Stable Card IDs and original Route candidates.

    Returns:
        Focus owners [B, R] and owner-specific candidate bits [B, P, R, K].
    """
    # Each physical card has one current owner, so other owner-frame results
    # cannot contribute to that card's self-relative note or readiness.
    owners, _ = route_state.card_owner_and_slot(state.hand_card_ids)
    batch = jnp.arange(owners.shape[0])
    focus = state.route_focus_card_id
    focus_owners = owners[batch[:, None], jnp.maximum(focus, 0)]
    focus_owners = jnp.where(focus >= 0, focus_owners, -1)
    cards = state.route_candidate_card_ids
    candidate_owners = owners[
        batch[:, None, None, None], jnp.maximum(cards, 0)
    ]
    players = jnp.arange(state.hand_card_ids.shape[1])[
        None, :, None, None, None
    ]
    matches = (candidate_owners[:, None] == players) & (cards[:, None] >= 0)
    bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(cards.shape[-1], dtype=jnp.uint32)
    )
    candidate_bits = mask_reductions.union(
        jnp.where(matches, bits, 0), axis=-1
    )
    return focus_owners, candidate_bits.astype(jnp.uint8)


def _retain_owner_support(accumulated, repaired, coordinates, route_owners):
    """Write one matching and only the notes belonging to its modeled owner.

    Args:
        accumulated: Batched matching support and compact Route note buffers.
        repaired: Exact scalar-frame support from one complete traversal.
        coordinates: Original game, observer-variant, and modeled-owner indices.
        route_owners: Focus owners and packed owner-specific candidate positions.

    Returns:
        Updated matching buffers and compact per-observer Route support.
    """
    # Discard unused owner projections immediately, before retaining any large
    # frame-by-Route result bank. No supported identity for its actual owner is lost.
    game, variant, owner = coordinates
    grounding = jax.tree.map(
        lambda old, new: old.at[game, variant, owner].set(new),
        accumulated.grounding,
        repaired.grounding,
    )
    focus = jnp.where(route_owners[0][game] == owner, repaired.focus_masks, 0)
    candidates = repaired.candidate_bits & route_owners[1][game, owner]
    return GroupedSupport(
        grounding,
        accumulated.focus_masks.at[game, variant].set(
            accumulated.focus_masks[game, variant] | focus
        ),
        accumulated.candidate_bits.at[game, variant].set(
            accumulated.candidate_bits[game, variant] | candidates
        ),
        accumulated.overflow.at[game, variant, owner].set(repaired.overflow),
        observation_masks=None if accumulated.observation_masks is None else (
            accumulated.observation_masks.at[game, variant].set(
                accumulated.observation_masks[game, variant] | repaired.observation_masks
            )
        ),
        established_live=accumulated.established_live.at[game, variant, owner].set(
            repaired.established_live
        ),
    )


def _owner_query_result(
    state, grid, literal, physical, unreachable, baseline, comparisons, index,
    reused_rows, cache, accumulated,
    project_observer_finesses=False, baseline_live_roles=None,
):
    """Reuse an exactly equal previous owner query or complete its usual repair.

    Args:
        state: Current shared convention state.
        grid: Current owner-frame geometry.
        literal: Unchanged literal support and witnesses.
        physical: Current physical identity masks.
        unreachable: Publicly unusable identities.
        baseline: Ordinary owner support before complete group traversal.
        comparisons: Ordinary omitted-target comparisons.
        index: Flattened current game, observer and owner coordinate.
        reused_rows: Proven previous observer indices, or None without caching.
        cache: Optional complete results from this same prepared boundary.
        accumulated: Completed preceding owners, including this observer's self.
        project_observer_finesses: Whether this projection needs observer certainty.
        baseline_live_roles: Qualified baseline roles [B, V, P, H].

    Returns:
        Current coordinates, exact owner support and omitted-target comparisons.
    """
    # Ordinary callers retain the original path without allocating a cache lookup.
    repair = functools.partial(
        _repair_owner_queries, state, grid, literal, physical, unreachable,
        baseline, comparisons, index,
        accumulated, project_observer_finesses, baseline_live_roles,
    )
    if cache is None:
        return repair()
    coordinates = jnp.unravel_index(index, literal.feasible.shape)
    game, variant, owner = coordinates
    previous = reused_rows[game, variant]

    def reuse():
        """Restore one complete result on its current observer coordinates.

        Returns:
            Current coordinates, cached owner support and target comparisons.
        """
        # Aggregate Route notes still pass through the existing owner filter.
        support, compared = grouped_query_cache.owner_result(
            cache, game, jnp.maximum(previous, 0), owner
        )
        return coordinates, support, compared

    return jax.lax.cond(previous >= 0, reuse, repair)


def repair_owner_queries(
    state, grid, literal, physical, unreachable, baseline, comparisons, *, cache=None,
    project_observer_finesses=False, baseline_live_roles=None,
):
    """Repair owner meanings and omitted targets through one scalar traversal.

    Args:
        state: Shared current game and Route bank.
        grid: Owner assignment geometry [B, V, P, ...].
        literal: Matching witnesses before convention constraints.
        physical: Exact current hand identities [B, P, H].
        unreachable: Public unusable identity masks [B].
        baseline: Existing inexpensive repair for unconditional frames.
        comparisons: Ordinary and useful target baselines [B, V, P, H, 2].
        cache: Previous complete owner results at this same physical boundary.
        project_observer_finesses: Whether to retain observer certainty for reports.
        baseline_live_roles: Optional qualified baseline roles [B, V, P, H].

    Returns:
        GroupedSupport and target comparisons. Notes come only from normal
        owner queries; overflow includes both normal and omitted-target checks.
    """
    # Stream native frames while keeping one compact Route-support bank.
    shape = literal.feasible.shape
    if baseline_live_roles is None:
        baseline_live_roles = jnp.zeros(shape + state.hand_card_ids.shape[-1:], jnp.bool_)
    cache = grouped_query_cache.compatible_cache(cache, project_observer_finesses)
    reused_rows = None if cache is None else grouped_query_cache.matching_rows(
        state, cache, shape[1]
    )
    route_owners = _route_owners(state)
    empty = GroupedSupport(
        baseline,
        jnp.zeros(
            shape[:2] + state.route_identity_mask.shape[1:], dtype=jnp.uint32
        ),
        jnp.zeros(
            shape[:2] + state.route_candidate_counts.shape[1:], dtype=jnp.uint8
        ),
        jnp.zeros(shape, dtype=jnp.bool_),
        observation_masks=jnp.zeros(shape[:2] + state.hand_card_ids.shape[1:], jnp.uint32)
        if project_observer_finesses else None,
        established_live=jnp.zeros_like(baseline_live_roles),
    )

    def repair(index, carry):
        """Retain one owner's exact notes and its separate target comparisons.

        Args:
            index: Flattened game/variant/owner coordinate.
            carry: Matching, compact notes, and comparisons from earlier frames.

        Returns:
            Buffers including this frame's matching and its own cards' notes.
        """
        # Each result is complete before its support joins the public projection.
        accumulated, compared = carry
        # Visit the observer first; subsequent owners reuse this exact self result.
        row, position = index // shape[2], index % shape[2]
        outer = jnp.maximum(state.variant_outer[:, :shape[1]].reshape(-1)[row], 0)
        owner_index = row * shape[2] + (outer + position) % shape[2]
        coordinates, repaired, owner_comparisons = _owner_query_result(
            state, grid, literal, physical, unreachable, baseline, compared, owner_index,
            reused_rows, cache, accumulated,
            project_observer_finesses, baseline_live_roles,
        )
        accumulated = _retain_owner_support(
            accumulated, repaired, coordinates, route_owners
        )
        return accumulated, compared.at[coordinates].set(owner_comparisons)

    # Trailing unused observers have no owner notes or overflow to contribute.
    # Their exact grounding and comparisons are already retained in the baseline.
    # Keep interior holes so original game, variant, and owner coordinates stay fixed.
    outer = state.variant_outer[:, :shape[1]].reshape(-1)
    last_stored = jnp.max(
        jnp.where(outer >= 0, jnp.arange(outer.size, dtype=jnp.int32) + 1, 0),
        initial=0,
    )
    # Useful-touch facts and relationships can constrain hands without a Route.
    retained = jnp.any(state.route_variant_bits != 0) | jnp.any(
        state.good_touch_variant_bits != 0
    )
    retained |= jnp.any(identity_relationships.has_relations(state))
    count = jnp.where(retained, last_stored * shape[2], 0)
    return jax.lax.fori_loop(0, count, repair, (empty, comparisons))
