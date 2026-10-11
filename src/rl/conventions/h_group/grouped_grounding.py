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
from rl.conventions.h_group import batching
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import deferred_finesse
from rl.conventions.h_group import finesse_observations
from rl.conventions.h_group import group_choices
from rl.conventions.h_group import grouped_query_cache
from rl.conventions.h_group import grounding_batches
from rl.conventions.h_group import grounding_support
from rl.conventions.h_group.grouped_query_cache import GroupedSupport, OwnerQuestionKind, QueryDemand
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_coverage
from rl.conventions.h_group import identity_relationships
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import occurrence_counters
from rl.conventions.h_group import promise_frames
from rl.conventions.h_group import promise_ledger
from rl.conventions.h_group import promise_records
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


class PreparedFrameFacts(NamedTuple):
    """Keep immutable facts shared by one frame's normal and omitted questions.

    Attributes:
        promises: Original touch facts, supplier positions and group focus unions.
        frame_cards: Valid Stable Card IDs in the original hidden-frame order.
        occurrences: Retained relationship factors in that same frame.
        incompatibilities: Original observer's pair exclusions.
    """

    promises: promise_ledger.PreparedPromises
    frame_cards: jax.Array
    occurrences: jax.Array
    incompatibilities: jax.Array


@jax.jit
def prepare_bank_promises(bank):
    """Prepare original record facts shared by every owner of one observer.

    Args:
        bank: One observer's fixed hands, records, memberships, and Route cursors.

    Returns:
        Original touch facts, supplier positions, and complete focus unions.
    """
    # These facts do not depend on the queried owner or its hidden-frame geometry.
    promises = promise_ledger.prepare_promises(bank, 1)
    focus = route_state.grouped_focus_masks(bank, (bank.route_variant_bits != 0)[:, None])
    return promises._replace(focus_masks=focus, focus_masks_valid=True)


@jax.jit
def prepare_frame_facts(bank, frame, physical, *, promises=None):
    """Prepare immutable record and relationship facts before asking targets.

    Args:
        bank: One original observer's fixed Route, fact and relationship bank.
        frame: Original Stable Card IDs and occupied positions for one owner.
        physical: Fixed visible identities at the same action boundary.
        promises: Optional original facts from this same unchanged observer bank.

    Returns:
        Facts reusable while those records, memberships, cards and visibility
        stay unchanged. Target omissions and temporary guards are not baked in.
    """
    # These facts describe the original bank. Each later target still constructs
    # its own choices, promise activation, copy limits and complete explanation.
    cards = jnp.concatenate((frame.outer_cards, frame.owner_cards), axis=-1)
    cards = jnp.where(frame.valid, cards, -1)[0, 0, 0]
    promises = prepare_bank_promises(bank) if promises is None else promises
    return PreparedFrameFacts(
        promises, cards, identity_relationships.occurrence_factors(bank, frame, physical),
        identity_relationships.binary_incompatibilities(bank, frame),
    )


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
    demand=QueryDemand.OWNER_NOTES, omitted_card_id=None, forced_routes=None,
    supporting_routes=None, stop_after_first=False,
    deferred_play=None, require_response=True,
    owner_domains=None, target_positions=None, prepared=None, self_hand_size=None,
    question_kind=None, self_question=None,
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
        demand: Static request kind defining the required outputs and admission.
        supporting_routes: Optional prescriptions of the observed response. A
            complete choice must contain at least one of these prescriptions.
        stop_after_first: Dynamic existence-only request using the ordinary result
            shape. True returns the first witness, not exhaustive support masks.
        deferred_play: Optional actor and original played card for deferred proof.
        require_response: Whether a combined evidence request filters responses.
        owner_domains: Original public literal domains [1, P, H], when supplied.
        target_positions: Explicit frame positions [Q] for useful support.
            Omitted means no absence questions. Omitted-target demand requires Q=1.
        prepared: Optional immutable facts from this same bank, frame and visibility.
        self_hand_size: Static real-hand width for a scheduled SELF family.
        question_kind: The owner schedule's shared OwnerQuestionKind, required only
            for OWNER_QUESTIONS or REPORT_OWNER_QUESTIONS. Other demands omit it.
        self_question: Optional shared owner phase selecting compact SELF geometry
            when true and full foreign geometry otherwise. It must be shared by
            parallel games, and requires the static self_hand_size.

    Returns:
        GroupedSupport for complete support or notes, compact OmittedSupport for
        one target, OwnerQuestionSupport for a shared owner schedule, Boolean
        (feasible, overflow) for existence, RouteSupport for clue meanings, or
        (RouteSupport, explaining_groups) for responses. All check complete admission.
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
    # Keep the requested question axis separate from complete assignment support.
    targets = (jnp.empty((0,), dtype=jnp.int32)
        if target_positions is None else jnp.asarray(target_positions, jnp.int32))
    if demand.is_omitted and targets.shape != (1,):
        raise ValueError("An omitted-card query requires exactly one target position.")
    if demand.is_owner_family != (question_kind is not None):
        raise ValueError("Only an owner-question family supplies its question kind.")
    if self_question is not None and self_hand_size is None:
        raise ValueError("A shared owner phase requires its static own-hand width.")
    facts = prepare_frame_facts(bank, frame, physical) if prepared is None else prepared
    result = _repair_frame(
        bank, geometry, witness, physical, unreachable, jnp.asarray(owner, jnp.int32),
        target, forced, targets, facts, demand=demand, self_hand_size=self_hand_size,
        supporting_routes=supporting_routes,
        stop_after_first=stop_after_first,
        deferred_play=deferred_play, require_response=require_response,
        question_kind=question_kind, self_question=self_question,
    )
    # A first witness establishes existence, never agreement across explanations.
    if demand == QueryDemand.REPORT:
        result = result._replace(observation_masks=jnp.where(
            stop_after_first, jnp.uint32(0), result.observation_masks
        ))
    # Support callers retain every published witness; existence needs no union.
    return result if demand == QueryDemand.EXISTS else optimization_barrier(result)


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


def project_route_support(state, frame_cards, support, physical, selected):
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
    omitted_card_id, demand, initial_promises, occurrence_masks,
    incompatibilities, counters, target_positions, self_hand_size, question_kind,
    self_question,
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
        demand: Static result kind controlling optional projections.
        initial_promises: Original shared touch facts and supplier geometry.
        occurrence_masks: Complete selected and retained identity-local factors.
        incompatibilities: Original observer pair exclusions.
        counters: Original distinct-identity/color limits.
        target_positions: Frame positions whose useful support is requested.
        self_hand_size: Static real-hand width for a scheduled SELF family.
        question_kind: Shared owner-family consumer, or None for a single query.
        self_question: Shared numerical-geometry phase, or None for static geometry.

    Returns:
        Original choice facts, grounding or Boolean feasibility, and useful support
        when requested. Existence queries publish no card-level result.
    """
    # Preserve the complete constraints until both ordinary and absence queries
    # have consumed them; neither query may rebuild a weaker copy of the choice.
    choice = _prepare_choice(
        state, grid, literal, physical, unreachable, owner, selected, local,
        omitted_card_id, initial_promises, occurrence_masks, incompatibilities, counters,
    )
    if demand == QueryDemand.EXISTS:
        return choice, identity_coverage.choice_is_feasible(
            choice, grid, literal, self_hand_size, self_question=self_question,
        ), None
    targets = (target_positions if demand.keeps_notes or demand.is_omitted
               else jnp.empty((0,), jnp.int32))
    # Recipients reuse the SELF assignment. Clue/response evidence and the owner's
    # explicit premise phase have no assignment reader or absence certificate.
    repaired, useful = identity_coverage.project_choice_support(
        choice, grid, physical, owner, literal,
        target_positions=targets, self_hand_size=self_hand_size, self_question=self_question,
        target_count=(None if question_kind is None else jnp.where(
            question_kind == OwnerQuestionKind.NOTES, targets.shape[0],
            jnp.where(question_kind == OwnerQuestionKind.OMITTED_TARGET, 1, 0),
        )),
        recover_matching=(not demand.only_route_evidence if question_kind is None
                          else question_kind != OwnerQuestionKind.SELF_SUPPORT),
    )
    # Notes are projected only after the caller chooses the normal consumer.
    return choice, repaired, useful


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
        None if focus is None else accumulated.focus_masks | jnp.where(feasible, focus, 0),
        None if candidates is None else accumulated.candidate_bits | jnp.where(feasible, candidates, 0),
        accumulated.overflow,
        accumulated.complete,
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


def _union_route_evidence(evidence, repaired, focus, deferred_candidates=None):
    """Keep only Route support from this same complete feasible explanation.

    Args:
        evidence: Earlier compact clue or response results.
        repaired: This choice's complete matching support.
        focus: Supported Route identities on their original rows.
        deferred_candidates: Optional same-choice supplier evidence.

    Returns:
        Compact support without accumulating unused card or candidate banks.
    """
    # Supplier agreement must see each original choice's feasibility before union.
    feasible = repaired.feasible[0, 0, 0]
    deferred = None if deferred_candidates is None else finesse_observations.intersect_choice(
        evidence.deferred_candidates, deferred_candidates, evidence.feasible, feasible,
    )
    return evidence._replace(
        feasible=evidence.feasible | feasible,
        focus_masks=evidence.focus_masks | jnp.where(feasible, focus, 0),
        deferred_candidates=deferred,
    )


def _union_response(
    accumulated, repaired, focus, selected, supports,
    require_response=True, deferred_candidates=None,
):
    """Remember every prescription explaining a feasible complete choice.

    Args:
        accumulated: Response evidence and feasible response prescription flags.
        repaired: Complete matching result after applying the response filter.
        focus: Supported focus identities for this complete choice.
        selected: Route alternatives chosen together.
        supports: Original prescriptions of the successful response.
        require_response: Whether response prescriptions belong to this request.
        deferred_candidates: Optional agreed supplier candidates for this choice.

    Returns:
        Unioned support and feasible responding prescriptions on original rows.
    """
    # A choice can justify the play through several groups. Preserve every reason
    # before later partitioning the retained disjunction in a deterministic order.
    evidence, witnesses = accumulated
    feasible = repaired.feasible[0, 0, 0]
    witnesses |= selected & supports & feasible & require_response
    return _union_route_evidence(evidence, repaired, focus, deferred_candidates), witnesses


def _union_omitted(accumulated, repaired, useful, valid, position):
    """Retain one target's two masks from a complete compatible choice.

    Args:
        accumulated: Earlier complete choices' compact target answer.
        repaired: This choice's complete ordinary grounding.
        useful: Requested useful identities; only the leading target is consumed.
        valid: Occupied positions in the original semantic frame.
        position: Requested frame position, including possible missing sentinels.

    Returns:
        Compact comparison with no unrelated notes or full-hand accumulator.
    """
    # Invalid positions match no occupied card; they cannot alias the first slot.
    selected = (jnp.arange(valid.shape[-1]) == position) & valid
    possible = mask_reductions.union(jnp.where(selected, repaired.identity_masks[0, 0, 0], 0))
    return grouped_query_cache.OmittedSupport(
        accumulated.possible | possible,
        accumulated.useful | jnp.where(repaired.feasible[0, 0, 0], useful[0], 0),
        accumulated.overflow,
    )


def _union_noted_choice(
    accumulated, repaired, useful, choice, *, state, grid, physical, owner,
    selected, plan, supporting_routes, deferred_play, require_response,
):
    """Project the Route evidence and optional notes consumed by this query.

    Args:
        accumulated: Normal or response support from preceding choices.
        repaired: This complete choice's exact supported identities and witness.
        useful: Requested useful identities, or None when unasked.
        choice: Original prepared meanings and positive evidence provenance.
        state: Original scalar observer bank.
        grid: Original semantic matching coordinates.
        physical: Visible physical identities.
        owner: Modeled owner receiving these notes.
        selected: Complete selected Route membership.
        plan: Original choice plan retaining Stable Card coordinates.
        supporting_routes: Optional response prescriptions.
        deferred_play: Optional prerequisite deferral question.
        require_response: Whether response prescriptions filter explanations.

    Returns:
        Updated complete normal or response support.
    """
    # A target-only question never enters this projection. Its two masks are
    # accumulated directly from the same already completed numerical proof.
    focus, candidates = project_route_support(
        state, plan.frame_cards, repaired.identity_masks[0, 0, 0], physical[0], selected,
    )
    deferred = None if deferred_play is None else deferred_finesse.choice_candidates(
        state, candidates, deferred_play,
    )
    if supporting_routes is not None:
        return _union_response(
            accumulated, repaired, focus, selected,
            supporting_routes, require_response, deferred,
        )
    if isinstance(accumulated, grouped_query_cache.RouteSupport):
        return _union_route_evidence(accumulated, repaired, focus)
    # Only full owner notes consume live-role guarantees. Response candidate
    # support has already been consumed by its deferred proof and stays local.
    live_roles = _choice_live_roles(choice, grid, repaired, owner)
    observations = None
    if accumulated.observation_masks is not None:
        established = choice.raw.reason_masks[..., int(hsm_types.CardNoteKind.FINESSE)]
        observations = finesse_observations.choice_masks(
            state, grid, repaired, physical, selected, established, owner,
        )
    return _union_choice(
        accumulated, repaired, focus, candidates, useful, observations, deferred, live_roles,
    )


def _union_owner_question(accumulated, repaired, useful, valid, position,
                          question_kind, normal):
    """Send a completed choice to its notes, target or SELF-evidence consumer.

    Args:
        accumulated: Separate normal and target accumulators for this question.
        repaired: Exact complete-choice proof shared by either consumer.
        useful: Requested useful masks; omissions consume only the first entry.
        valid: Occupied positions in original semantic coordinates.
        position: Requested omitted position, or inactive padding.
        question_kind: Shared consumer of the fixed owner-question schedule.
        normal: Normal-note projection accepting its previous complete support.

    Returns:
        Only the active consumer's accumulator updated with this choice.
    """
    # The phase is independent of game data. Intermediate SELF evidence retains
    # only identities and feasibility; neither it nor omissions projects notes.
    def self_evidence():
        """Keep the exact prerequisite without manufacturing an unused witness.

        Returns:
            Accumulated SELF identities and feasibility, leaving notes empty.
        """
        # The later owner consumes no matching from this prerequisite. Ordinary
        # note questions retain their canonical assignment through their own arm.
        grounding = accumulated.normal.grounding
        evidence = grounding._replace(
            identity_masks=grounding.identity_masks | repaired.identity_masks[0, 0, 0],
            feasible=grounding.feasible | repaired.feasible[0, 0, 0],
        )
        return accumulated._replace(normal=accumulated.normal._replace(grounding=evidence))

    return jax.lax.switch(question_kind, (
        lambda: grouped_query_cache.OwnerQuestionSupport(
            normal(accumulated.normal), accumulated.omitted,
        ),
        lambda: grouped_query_cache.OwnerQuestionSupport(
            accumulated.normal,
            _union_omitted(accumulated.omitted, repaired, useful, valid, position),
        ),
        self_evidence,
    ))


def _repair_combination(
    choice, accumulated, *, state, grid, literal, physical, unreachable, owner,
    omitted_card_id, demand, supporting_routes,
    plan, initial_promises, retained_occurrences, incompatibilities, target_positions,
    self_hand_size,
    deferred_play=None, require_response=True, question_kind=None, self_question=None,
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
        demand: Static result kind consumed by this query.
        supporting_routes: Optional prescriptions explaining a public response.
        plan: Prepared complete group and candidate choices.
        initial_promises: Original touch facts and supplier geometry shared by choices.
        retained_occurrences: Original observer relationships compiled once for this frame.
        incompatibilities: Original observer pair exclusions, including under omission.
        target_positions: Requested useful-card positions in caller order.
        self_hand_size: Static real-hand width for a scheduled SELF family.
        deferred_play: Optional actor and played card for deferred supplier proof.
        require_response: Whether selected choices must explain the response.
        question_kind: Shared owner-family consumer, or None for one query kind.
        self_question: Shared numerical-geometry phase, or None for static geometry.

    Returns:
        Accumulated ordinary or response support, or this choice's feasibility.
    """
    # All groups share one matching, including every remaining supplier.
    selected, local, attempts_safe, occurrence_masks, counters = choice
    # Target omission removes local meanings, never independent retained clauses.
    occurrence_masks &= retained_occurrences
    prepared_choice, repaired, useful = _repair_choice(
        state, grid, literal, physical, unreachable, owner, selected, local,
        omitted_card_id, demand,
        initial_promises, occurrence_masks, incompatibilities, counters, target_positions,
        self_hand_size, question_kind, self_question,
    )
    accepted = attempts_safe
    if supporting_routes is not None:
        accepted &= ~jnp.asarray(require_response) | jnp.any(selected & supporting_routes)
    if demand == QueryDemand.EXISTS:
        return repaired[0, 0, 0] & accepted
    repaired = repaired._replace(
        identity_masks=jnp.where(accepted, repaired.identity_masks, 0),
        feasible=repaired.feasible & accepted,
    )
    if demand.is_omitted:
        return _union_omitted(
            accumulated, repaired, useful, grid.valid[0, 0, 0], target_positions[0],
        )
    if not demand.keeps_notes:
        return _union_choice(accumulated, repaired, None, None, None)

    normal = functools.partial(
        _union_noted_choice, repaired=repaired, useful=useful, choice=prepared_choice,
        state=state, grid=grid, physical=physical, owner=owner, selected=selected,
        plan=plan, supporting_routes=supporting_routes, deferred_play=deferred_play,
        require_response=require_response,
    )
    if demand.is_owner_family:
        return _union_owner_question(
            accumulated, repaired, useful, grid.valid[0, 0, 0], target_positions[0],
            question_kind, normal,
        )
    return normal(accumulated)


def _prepare_target_choices(
    state, grid, literal, physical, unreachable, omitted_card_id, forced_choices, prepared,
):
    """Build target-dependent choices using the original immutable frame facts.

    Args:
        state: Scalar observer bank with this question's temporary guards.
        grid: Original hidden-frame geometry and literal domains.
        literal: Original exact support before applying the target's meanings.
        physical: Fixed identities visible outside this frame.
        unreachable: Publicly unusable identity bits.
        omitted_card_id: Target whose own meanings are removed, or a sentinel.
        forced_choices: Incoming alternatives requiring separate explanations.
        prepared: Original promises, frame coordinates and retained relationships.

    Returns:
        This target's promise preparation and complete choice plan.
    """
    # Omission can change supplier activation. Recompute that dependent evidence
    # while reusing only the original facts and physical supplier coordinates.
    raw = card_notes.compile_promises(
        state, 1, jnp.atleast_1d(omitted_card_id), initial_promises=prepared.promises,
    )
    independent = jnp.full((hsm_types.MAX_CARDS,), hsm_types.FULL_IDENTITY_MASK)
    cards = state.hand_card_ids[0].reshape(-1)
    slots = jnp.where(cards >= 0, cards, hsm_types.MAX_CARDS)
    independent = independent.at[slots].set(raw.local_masks[0, 0].reshape(-1), mode="drop")
    plan = group_choices.prepare_choices(
        state, prepared.frame_cards, literal.identity_masks[0, 0, 0], physical[0],
        omitted_card_id, forced_choices, independent=independent, unreachable=unreachable[0],
    )

    # Malformed external domains must still fail admission instead of silently
    # losing an identity that the pair-constraint solver cannot represent.
    fits = grounding_support.incompatibility_domains_supported(
        literal.identity_masks[0, 0, 0], grid.valid[0, 0, 0], prepared.incompatibilities,
    )
    plan = plan._replace(overflow=plan.overflow | ~fits)
    promises = promise_ledger.prepare_choice_promises(
        state, prepared.promises, plan, original_focus_masks=prepared.promises.focus_masks,
    )
    return promises, plan


def _prefix_fold_is_safe(state, plan, owner, omitted_card_id,
                         demand, deferred_play):
    """Check whether merging outcomes preserves this query's certificates.

    Args:
        state: Original one-observer Route bank.
        plan: Prepared choices and hidden-card coordinates.
        owner: Modeled-owner seat.
        omitted_card_id: Target exempt from its own convention restrictions.
        demand: Static request retaining its original capacity admission rules.
        deferred_play: Optional actor and played card requiring a deferral proof.

    Returns:
        Whether independent and dependent prefix folds preserve all projections.
    """
    # A vanished focus or a hidden certificate witness can distinguish outcomes
    # even when those outcomes have the same complete assignment union.
    conditional = plan.membership & plan.conditional
    omits_focus = jnp.any(conditional & (state.route_focus_card_id[0] == omitted_card_id))
    enabled = (omitted_card_id < 0) | ~omits_focus
    if demand.checks_certificates:
        enabled &= finesse_observations.fold_preserves_certificates(state, plan, owner)
    if deferred_play is not None:
        enabled &= deferred_finesse.actor_is_visible(state, plan.frame_cards, deferred_play)
    return enabled


@functools.partial(jax.jit, static_argnames=("demand", "self_hand_size"))
def _repair_frame(
    state, grid, literal, physical, unreachable, owner, omitted_card_id,
    forced_choices, target_positions, prepared, *, demand, self_hand_size=None,
    supporting_routes=None, stop_after_first=False,
    deferred_play=None, require_response=True, question_kind=None, self_question=None,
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
        target_positions: Requested positions for useful support, shaped [Q].
        prepared: Original immutable promises and relationship factors for this frame.
        demand: Static result family and its complete capacity admission policy.
        self_hand_size: Static real-hand width for a scheduled SELF family.
        supporting_routes: Optional response prescriptions requiring a witness
            in each retained complete explanation.
        stop_after_first: Dynamic request for a first witness in the ordinary
            support shape; only feasibility and overflow are complete in this mode.
        deferred_play: Optional actor and played card for deferred supplier proof.
        require_response: Whether selected choices must explain the response.
        question_kind: Shared owner-family consumer, or None for one query kind.
        self_question: Shared numerical-geometry phase, or None for static geometry.

    Returns:
        GroupedSupport, Boolean (feasible, overflow) for existence queries, or
        RouteSupport for meanings, or (RouteSupport, explaining_groups) for responses. Traversal
        overflow clears support and feasibility in every mode.
    """
    # Prepare complete constraints once, before selecting any Route alternative.
    initial_promises, plan = _prepare_target_choices(
        state, grid, literal, physical, unreachable, omitted_card_id, forced_choices, prepared,
    )
    # Boolean existence returns before all support and certainty projections.
    # Ordinary support keeps their proved omission and visibility exclusions.
    enabled = jnp.asarray(True) if demand == QueryDemand.EXISTS else _prefix_fold_is_safe(
        state, plan, owner, omitted_card_id, demand, deferred_play
    )
    plan = group_choices.fold_live_prefixes(state, plan, enabled)
    repair = functools.partial(
        _repair_combination, state=state, grid=grid, literal=literal,
        physical=physical, unreachable=unreachable, owner=owner,
        omitted_card_id=omitted_card_id, demand=demand, supporting_routes=supporting_routes,
        plan=plan, initial_promises=initial_promises, deferred_play=deferred_play,
        retained_occurrences=prepared.occurrences,
        incompatibilities=prepared.incompatibilities, target_positions=target_positions,
        require_response=require_response, self_hand_size=self_hand_size,
        question_kind=question_kind, self_question=self_question,
    )
    # Both result shapes use one traversal, including complete capacity checks.
    if demand == QueryDemand.EXISTS:
        return _collect_support(
            repair, jnp.asarray(False), state, plan, literal.feasible[0, 0, 0],
            True, demand=demand,
        )
    empty = grouped_query_cache.empty_support(
        literal, state, demand,
        deferred_play, target_count=target_positions.shape[0],
    )
    if demand == QueryDemand.RESPONSE:
        empty = (empty, jnp.zeros_like(supporting_routes))
    return _collect_support(
        repair, empty, state, plan, literal.feasible[0, 0, 0], stop_after_first,
        demand=demand,
    )


def _has_witness(support, demand):
    """Read feasibility from the query's existing result shape.

    Args:
        support: Boolean, ordinary support, or response support.
        demand: Static kind identifying the result's proof fields.

    Returns:
        Whether a complete matching witness has been found.
    """
    # Each compact result retains feasibility without unused card-level output.
    if demand == QueryDemand.EXISTS:
        return support
    if demand.is_owner_family:
        return support.normal.grounding.feasible | (support.omitted.possible != 0)
    if demand.is_omitted:
        return support.possible != 0
    if demand == QueryDemand.RESPONSE:
        return support[0].feasible
    if demand == QueryDemand.MEANINGS:
        return support.feasible
    return support.grounding.feasible


def _complete_support(support, empty, overflow, complete, demand):
    """Publish a complete result or clear every partial fact after overflow.

    Args:
        support: Accumulated matching and semantic support.
        empty: Matching empty result for this query kind.
        overflow: Whether the complete traversal exceeded capacity.
        complete: Whether the cursor reached the end of every admitted choice.
        demand: Static kind identifying the result's proof fields.

    Returns:
        The original query result shape with atomic overflow handling.
    """
    # An early witness cannot turn an incomplete traversal into semantic support.
    support = jax.tree.map(lambda value, zero: jnp.where(overflow, zero, value), support, empty)
    if demand == QueryDemand.EXISTS:
        return support, overflow
    if demand.is_owner_family:
        return grouped_query_cache.OwnerQuestionSupport(
            support.normal._replace(overflow=overflow, complete=complete & ~overflow),
            support.omitted._replace(overflow=overflow),
        )
    ordinary = support[0] if demand == QueryDemand.RESPONSE else support
    ordinary = ordinary._replace(overflow=overflow)
    if not demand.is_omitted:
        ordinary = ordinary._replace(complete=complete & ~overflow)
    return (ordinary, support[1]) if demand == QueryDemand.RESPONSE else ordinary


def _collect_support(
    repair, empty, state, plan, enabled, stop_after_first, *,
    demand,
):
    """Share one traversal body between existence and exhaustive support requests.

    Args:
        repair: Existing complete-choice compiler and matching callback.
        empty: Empty Boolean, ordinary, or response support.
        state: Original scalar route bank.
        plan: Complete connector plan with transient prefix alternatives.
        enabled: Whether the literal frame is feasible.
        stop_after_first: Whether this query needs only one complete witness.
        demand: Static result family selecting its complete proof fields.

    Returns:
        Exhaustive support, or first-witness support for an existence-only request.
    """
    # Count and match each clause together rather than decoding the plan twice.
    count = jnp.where(enabled & ~plan.overflow, plan.count, 0)
    expanded = group_choices.has_prefix_alternatives(state, plan)
    witness = functools.partial(_has_witness, demand=demand)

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
        updated = grounding_batches.run_if_needed(
            ~(stop_after_first & witness(support)),
            lambda: repair((selected, local, feasible, occurrences, counters), support),
            support,
        )
        return group_choices.next_choice(cursor, counts), updated, visited + 1

    initial = batching.local_loop_carry(
        (group_choices.first_choice(plan), empty, jnp.int32(0)), enabled,
    )
    cursor, support, visited = jax.lax.while_loop(pending, advance, initial)
    overflow = enabled & (plan.overflow | (
        (visited >= group_choices.MAX_COMBINATIONS) & (cursor.combination < count)
    ))
    return _complete_support(support, empty, overflow, cursor.combination >= count, demand)
