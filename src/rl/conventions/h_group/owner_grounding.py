# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Share SELF questions before completing foreign notes and target comparisons."""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import batching
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import group_choices
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import grouped_query_cache
from rl.conventions.h_group import grounding_batches
from rl.conventions.h_group.grouped_query_cache import GroupedSupport, OwnerQuestionKind, QueryDemand
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_relationships
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import query_frames
from rl.conventions.h_group import route_state


def has_retained_constraints(state):
    """Identify games whose stored meanings enable the complete owner traversal.

    Args:
        state: Original game bank, before selecting one observer's scratch rows.

    Returns:
        Boolean game flags for retained Routes, positive touches or relationships.
    """
    # An empty bank still needs its ordinary answers. Check the original game
    # here because selecting one observer can hide another observer's records.
    return (
        jnp.any(state.route_variant_bits != 0, axis=-1)
        | jnp.any(state.good_touch_variant_bits != 0, axis=-1)
        | identity_relationships.has_relations(state)
    )


def required_owner_repairs(state, variant_limit):
    """Identify owner frames replaced by complete explanation reasoning.

    Args:
        state: Original bank or the selected observer's equivalent scratch bank.
        variant_limit: Static number of retained observer rows being projected.

    Returns:
        Boolean [games, variants, owners] flags within an enabled owner traversal.
        Callers first establish that the original game has retained constraints.
    """
    # Conditional meanings and relationships replace SELF answers. Foreign-hand
    # answers also need the completed SELF premise before they can be published.
    outer = state.variant_outer[:, :variant_limit]
    pending = group_choices.pending_membership_union(state, state.route_variant_bits)
    conditional = observer_state.variant_membership(pending[:, None], variant_limit)[..., 0]
    seats = jnp.uint32(1) << jnp.maximum(outer, 0).astype(jnp.uint32)
    conditional |= (identity_relationships.observer_bits(state)[:, None] & seats) != 0
    owners = jnp.arange(state.hand_card_ids.shape[1])[None, None, :]
    return (outer >= 0)[..., None] & (conditional[..., None] | (owners != outer[..., None]))


class _SelfEvidence(NamedTuple):
    """Keep only the completed SELF premise consumed by a foreign owner.

    Attributes:
        identities: Supported own-hand masks [H], or [P, H, H] for target answers.
        feasible: Whether each original question has a complete explanation.
        overflow: Whether each question exceeded its complete admission capacity.
    """

    identities: jax.Array
    feasible: jax.Array
    overflow: jax.Array


class _OmissionQueries(NamedTuple):
    """Separate present owner targets from those requiring independent reasoning.

    Attributes:
        active: Owner/slot flags whose literal frame and physical target exist.
        needed: Active owner/slot flags not proved equivalent to normal reasoning.
    """

    active: jax.Array
    needed: jax.Array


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
    focus, candidates = grouped_grounding.project_route_support(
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
        original, focus, candidates, jnp.asarray(False), jnp.asarray(True),
        jnp.zeros((width,), jnp.uint32),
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


def _omission_queries(bank, grid, literal, game, variant):
    """Prepare the exact omission schedule before any normal query can fail.

    Args:
        bank: Original one-observer records and guards.
        grid: Original semantic owner frames.
        literal: Original literal support, before this observer's conventions.
        game: Original game coordinate.
        variant: Original observer coordinate.

    Returns:
        Active targets and the exact subset needing independent omitted reasoning.
    """
    # These decisions use only original records and literal facts. An impossible
    # normal explanation therefore cannot suppress a question that reopens it.
    hands = bank.hand_card_ids[0]
    owners = jnp.arange(hands.shape[0], dtype=jnp.int32)
    unchanged = jax.vmap(functools.partial(_unchanged_omissions, bank))(
        owners, hands, literal.identity_masks[game, variant], grid.valid[game, variant],
    )
    enabled = required_owner_repairs(bank, 1)[0, 0]
    active = enabled[:, None] & literal.feasible[game, variant, :, None] & (hands >= 0)
    return _OmissionQueries(active, active & ~unchanged)


def _owner_question_targets(frame, target, normal_question, normal_positions):
    """Place the single omitted target on its original semantic coordinates.

    Args:
        frame: Original outer-first hand geometry, including absent positions.
        target: Stable Card ID omitted by this question, or a negative sentinel.
        normal_question: Shared phase selecting complete ordinary owner targets.
        normal_positions: Every requested position for the normal owner result.

    Returns:
        Fixed target storage; omissions have exactly one active leading entry.
    """
    # A missing target stays -1 rather than silently becoming the first card.
    cards = jnp.concatenate((frame.outer_cards, frame.owner_cards), axis=-1)
    selected = ((cards == target) & frame.valid & (target >= 0))[0, 0, 0]
    position = jnp.where(jnp.any(selected), jnp.argmax(selected), -1).astype(jnp.int32)
    omitted = jnp.full_like(normal_positions, -1).at[0].set(position)
    return jnp.where(normal_question, normal_positions, omitted)


def _evaluate_owner_question(
    question_kind, target, targets, *, bank, frame, literal, physical,
    unreachable, owner, evidence, owner_domains, prepared,
    project_observer_finesses, self_question,
):
    """Run the same complete traversal with distinct normal and target consumers.

    Args:
        question_kind: Shared consumer, independent of per-game question contents.
        target: Original omitted Stable Card ID, or -2 for normal reasoning.
        targets: Normal owner positions or one active omitted position.
        bank: Original scalar observer records and guards.
        frame: Original owner geometry.
        literal: Original literal support and preferred matching witness.
        physical: Exact visible hand identities.
        unreachable: Publicly unavailable identities.
        owner: Modeled owner seat.
        evidence: Exact completed SELF premise, consumed only by foreign owners.
        owner_domains: Original public literal domains for all owners.
        prepared: Immutable facts for the original owner frame.
        project_observer_finesses: Whether reports need certificate-sensitive admission.
        self_question: Shared phase selecting the compact own-hand calculation.

    Returns:
        Separate normal or target support, cleared on this question's overflow.
    """
    # Every SELF question starts from literal facts, including the prerequisites
    # of foreign omissions. Only foreign geometry receives a completed premise.
    restricted, witness, inherited = _condition_owner_evidence(
        evidence, bank, literal, foreign=~self_question,
    )
    demand = (QueryDemand.REPORT_OWNER_QUESTIONS if project_observer_finesses
              else QueryDemand.OWNER_QUESTIONS)
    result = grouped_grounding.repair_query_frame(
        restricted, frame, witness, physical, unreachable, owner,
        demand=demand, omitted_card_id=target, owner_domains=owner_domains,
        target_positions=targets, prepared=prepared,
        self_hand_size=bank.hand_card_ids.shape[-1], self_question=self_question,
        question_kind=question_kind,
    )
    # An incomplete prerequisite cannot certify either result. This operation
    # clears only the current question; the schedule retains earlier normal notes.
    overflow = inherited | result.normal.overflow
    empty = grouped_query_cache.empty_support(
        literal, bank, demand, target_count=targets.shape[0],
    )
    cleared = jax.tree.map(lambda value, zero: jnp.where(overflow, zero, value), result, empty)
    return grouped_query_cache.OwnerQuestionSupport(
        cleared.normal._replace(overflow=overflow),
        cleared.omitted._replace(overflow=overflow),
    )


def _retain_owner_question(result, carry, kind, owner, slot, active, needed):
    """Retain only the answer consumed by this phase of the owner schedule.

    Args:
        result: This question's notes, omitted comparison or SELF support.
        carry: Normal notes, comparisons, their overflow and compact prerequisites.
        kind: Shared question consumer for this phase.
        owner: Absolute owner of the omitted target, including foreign targets.
        slot: Original target hand slot.
        active: Whether this target has a feasible original literal frame.
        needed: Whether its independent question actually ran.

    Returns:
        Updated compact answers, with each question's overflow kept separate.
    """
    # Omissions never replace the normal assignment or borrow its failure. SELF
    # prerequisites also keep their own overflow until their foreign owner uses it.
    normal, comparisons, overflow, prerequisites = carry
    notes = kind == OwnerQuestionKind.NOTES
    omitted = kind == OwnerQuestionKind.OMITTED_TARGET
    retained = jax.lax.cond(notes, lambda: result.normal, lambda: normal)
    answer = jnp.stack((result.omitted.possible, result.omitted.useful))
    comparisons = jax.lax.cond(
        omitted, lambda: comparisons.at[slot].set(jnp.where(active, answer, comparisons[slot])),
        lambda: comparisons,
    )
    overflow |= jnp.where(notes, result.normal.overflow,
                          omitted & active & result.omitted.overflow)
    width = prerequisites.identities.shape[-1]
    evidence = _SelfEvidence(
        result.normal.grounding.identity_masks[:width],
        result.normal.grounding.feasible, result.normal.overflow,
    )
    prerequisites = jax.lax.cond(
        (kind == OwnerQuestionKind.SELF_SUPPORT) & needed,
        lambda: jax.tree.map(lambda bank, value: bank.at[owner, slot].set(value),
                             prerequisites, evidence),
        lambda: prerequisites,
    )
    return retained, comparisons, overflow, prerequisites


def _visit_owner_question(
    stage, carry, *, enabled, bank, frame, literal, physical, unreachable,
    owner, observer, owner_domains, prepared, omissions, prerequisites,
    normal_positions, self_question,
):
    """Share SELF notes, own omissions and foreign prerequisites in one body.

    Args:
        stage: Fixed phase shared across games, with normal reasoning first.
        carry: Complete normal notes, compact answers and independent overflow.
        enabled: Whether this game's normal owner needs complete grouped repair.
        bank: Original one-observer bank.
        frame: Original owner geometry.
        literal: Original literal support and preferred assignment.
        physical: Exact visible hand identities.
        unreachable: Publicly unavailable identity mask.
        owner: Modeled owner seat.
        observer: Completed normal SELF premise for foreign-owner questions.
        owner_domains: Original public literal knowledge.
        prepared: Immutable owner-frame facts.
        omissions: Original active targets and independently required omissions.
        prerequisites: Completed target-conditioned SELF evidence for foreign owners.
        normal_positions: Original positions of every normal owner target.
        self_question: Shared phase selecting the compact own-hand calculation.

    Returns:
        Completed normal notes and compact target answers on their original slots.
    """
    normal = carry[0]
    normal_question = stage == 0
    width = bank.hand_card_ids.shape[-1]
    slot = jnp.maximum(stage - 1, 0) % width
    offset = jnp.where(self_question, jnp.maximum(stage - 1, 0) // width, 0)
    target_owner = (owner + offset) % bank.hand_card_ids.shape[1]
    kind = jnp.where(normal_question, OwnerQuestionKind.NOTES, jnp.where(
        offset > 0, OwnerQuestionKind.SELF_SUPPORT, OwnerQuestionKind.OMITTED_TARGET,
    ))
    target = jnp.where(normal_question, jnp.int32(-2), bank.hand_card_ids[0, target_owner, slot])
    active_slot = omissions.active[target_owner, slot]
    needed = jnp.where(normal_question, enabled, omissions.needed[target_owner, slot])
    cards = jnp.concatenate((frame.outer_cards, frame.owner_cards), axis=-1)
    selected = ((cards == target) & frame.valid & (target >= 0))[0, 0, 0]
    reference = grouped_query_cache.OmittedSupport(
        mask_reductions.union(jnp.where(selected, normal.grounding.identity_masks, 0)),
        normal.useful_masks[slot], normal.overflow,
    )
    evidence = jax.tree.map(
        lambda ordinary, answers: jnp.where(normal_question, ordinary, answers[owner, slot]),
        observer, prerequisites,
    )
    calculate = functools.partial(
        _evaluate_owner_question, kind, target,
        _owner_question_targets(frame, target, normal_question, normal_positions),
        bank=bank, frame=frame, literal=literal, physical=physical,
        unreachable=unreachable, owner=owner, evidence=evidence,
        owner_domains=owner_domains, prepared=prepared,
        project_observer_finesses=normal.observation_masks is not None,
        self_question=self_question,
    )
    result = grounding_batches.run_if_needed(
        needed, calculate, grouped_query_cache.OwnerQuestionSupport(normal, reference),
    )
    return _retain_owner_question(result, carry, kind, target_owner, slot, active_slot, needed)


def _condition_owner_evidence(evidence, bank, literal, *, foreign):
    """Transfer the exact completed SELF premise to a foreign owner's question.

    Args:
        evidence: Self-supported identities, feasibility, and overflow.
        bank: Original observer records and guards.
        literal: Original literal support for that owner frame.
        foreign: Shared phase flag; SELF questions retain their original premises.

    Returns:
        Restricted scratch bank, literal feasibility and inherited overflow.
    """
    # The caller applies this only to foreign geometry. SELF questions always
    # start from their original frame and never inherit normal-query failure.
    identities, feasible, overflow = evidence
    # Restrict a scratch guard rather than altering literal proof or stored state.
    restricted = bank.replace(
        variant_guard_masks=bank.variant_guard_masks & jnp.where(
            foreign, identities[None, None], hsm_types.FULL_IDENTITY_MASK,
        )
    )
    # Empty hands have no masks that could carry the observer's infeasibility.
    literal = literal._replace(
        feasible=literal.feasible & (~foreign | feasible),
    )
    return restricted, literal, foreign & overflow


def _solve_owner_questions(
    ordinary, comparisons, enabled, *, bank, frame, literal, physical,
    unreachable, owner, observer, hand_ids, owner_domains, self_question,
    observer_prepared, omissions, prerequisites,
):
    """Share one traversal while keeping normal notes and target answers distinct.

    Args:
        ordinary: Inexpensive complete baseline when grouped repair is unnecessary.
        comparisons: Original literal target-comparison baselines.
        enabled: Whether this game's owner requires complete grouped repair.
        bank: Original one-observer records and guards.
        frame: Original semantic owner frame.
        literal: Original literal support and preferred matching witness.
        physical: Exact visible identities.
        unreachable: Publicly unavailable identities.
        owner: Modeled owner seat.
        observer: Completed normal SELF premise for foreign-owner questions.
        hand_ids: Original owner-hand Stable Card IDs.
        owner_domains: Original public literal owner domains.
        self_question: Shared phase selecting the compact own-hand calculation.
        observer_prepared: Original SELF facts prepared once for this observer.
        omissions: Original active targets and the subset needing independent work.
        prerequisites: Compact target-conditioned SELF premises built in phase zero.

    Returns:
        Complete notes, target comparisons and this family's compact SELF premises.
    """
    # Preparation belongs to this immutable frame. Every question still builds
    # its own dependent choices and checks its complete admission separately.
    prepared = jax.lax.cond(
        self_question, lambda: observer_prepared,
        lambda: grouped_grounding.prepare_frame_facts(
            bank, frame, physical, promises=observer_prepared.promises,
        ),
    )
    positions = jnp.arange(hand_ids.shape[0], dtype=jnp.int32)
    positions += jnp.where(self_question, 0, hand_ids.shape[0])
    visit = functools.partial(
        _visit_owner_question, enabled=enabled, bank=bank, frame=frame, literal=literal,
        physical=physical, unreachable=unreachable, owner=owner, observer=observer,
        owner_domains=owner_domains, prepared=prepared, normal_positions=positions,
        self_question=self_question, omissions=omissions, prerequisites=prerequisites,
    )
    width = hand_ids.shape[0]
    owners = bank.hand_card_ids.shape[1]
    pending = enabled | (self_question & jnp.any(omissions.needed))
    count = jnp.where(self_question, owners * width + 1, width + 1)
    initial = (ordinary, comparisons, jnp.asarray(False), prerequisites)
    # A fixed question count keeps the phase shared across mapped games. No game
    # can enter normal-note projection while its neighbour enters target projection.
    normal, compared, overflow, completed_self = grounding_batches.run_if_needed(
        pending, lambda: jax.lax.fori_loop(0, count, visit, initial), initial,
    )
    return normal._replace(
        overflow=overflow, complete=normal.complete & ~overflow, useful_masks=None,
    ), compared, completed_self


def _repair_owner_queries(
    state, grid, literal, physical, unreachable, baseline, comparisons, index,
    accumulated, project_observer_finesses=False, baseline_live_roles=None, *, self_question,
    bank, observer_prepared, omissions, prerequisites,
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
        self_question: Shared phase selecting the compact own-hand calculation.
        bank: Original observer bank selected once before visiting its owners.
        observer_prepared: Original SELF facts shared by all owner questions.
        omissions: Active and independently required targets for this observer.
        prerequisites: Compact target-conditioned evidence, populated by SELF first.

    Returns:
        Original coordinates, normal support, target comparisons and SELF premises.
    """
    # Keep original variant coordinates until its membership is selected.
    shape = literal.feasible.shape
    game = index // (shape[1] * shape[2])
    variant = (index // shape[2]) % shape[1]
    owner = index % shape[2]
    outer = jnp.maximum(bank.variant_outer[0, 0], 0)
    width = state.hand_card_ids.shape[-1]
    observer = _SelfEvidence(
        accumulated.grounding.identity_masks[game, variant, outer, :width],
        accumulated.grounding.feasible[game, variant, outer],
        accumulated.overflow[game, variant, outer],
    )
    geometry, witness = query_frames.select_query(grid, literal, (game, variant, owner))
    original = jax.tree.map(
        lambda value: value[game, variant, owner], baseline
    )
    ordinary = _ordinary_owner_support(
        bank, geometry, original, physical[game], project_observer_finesses,
        owner, baseline_live_roles[game, variant, owner], unreachable[game],
    )
    enabled = required_owner_repairs(bank, 1)[0, 0, owner]
    repaired, compared, completed_self = _solve_owner_questions(
        ordinary, comparisons[game, variant, owner], enabled,
        bank=bank, frame=geometry, literal=witness,
        physical=physical[game][None], unreachable=unreachable[game][None],
        owner=owner, hand_ids=state.hand_card_ids[game, owner],
        observer=observer,
        owner_domains=grid.domains[game, variant, :, state.hand_card_ids.shape[-1]:][None],
        self_question=self_question, observer_prepared=observer_prepared,
        omissions=omissions, prerequisites=prerequisites,
    )
    # Existing-query notes already use the persistent bank's Route coordinates.
    return (game, variant, owner), repaired, compared, completed_self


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
        accumulated.complete.at[game, variant, owner].set(repaired.complete),
        observation_masks=None if accumulated.observation_masks is None else (
            accumulated.observation_masks.at[game, variant].set(
                accumulated.observation_masks[game, variant] | repaired.observation_masks
            )
        ),
        established_live=accumulated.established_live.at[game, variant, owner].set(
            repaired.established_live
        ),
    )


def _repair_observer_owners(
    row, carry, *, state, grid, literal, physical, unreachable, baseline,
    route_owners, project_observer_finesses, baseline_live_roles,
):
    """Finish one compact SELF family before visiting its foreign owners.

    Args:
        row: Original game and observer coordinate within this local schedule.
        carry: Completed owner support and omitted-card comparisons.
        state: Original retained meanings and hand registry.
        grid: Original semantic two-hand frames.
        literal: Complete literal support and preferred assignments.
        physical: Fixed visible identities at this boundary.
        unreachable: Publicly unusable identity masks.
        baseline: Ordinary support before grouped repair.
        route_owners: Ownership of each retained route focus and candidate.
        project_observer_finesses: Whether reports need complete observer certainty.
        baseline_live_roles: Independently established roles for each owner.

    Returns:
        Updated support after SELF and every foreign owner in the original order.
    """
    # Every game visits the same owner offset. The phase selects a numerical
    # geometry for all games together, leaving their surrounding traversal shared.
    shape = literal.feasible.shape
    game, variant = row // shape[1], row % shape[1]
    outer = jnp.maximum(state.variant_outer[:, :shape[1]].reshape(-1)[row], 0)
    bank = grouped_grounding.select_query_bank(state, game, variant)
    frame, _ = query_frames.select_query(grid, literal, (game, variant, outer))
    observer_prepared = grouped_grounding.prepare_frame_facts(
        bank, frame, physical[game][None],
    )
    omissions = _omission_queries(bank, grid, literal, game, variant)

    def repair(position, current):
        """Store one owner result while carrying the preceding SELF prerequisites.

        Args:
            position: Owner offset after the original observer's SELF position.
            current: Support, comparisons and prerequisites from preceding owners.

        Returns:
            Updated accumulators and the compact SELF evidence for later owners.
        """
        # Foreign queries consume the SELF result already written by position zero.
        accumulated, compared, prerequisites = current
        index = row * shape[2] + (outer + position) % shape[2]
        coordinates, support, answers, completed_self = _repair_owner_queries(
            state, grid, literal, physical, unreachable, baseline, compared, index,
            accumulated, project_observer_finesses, baseline_live_roles,
            self_question=position == 0, bank=bank, observer_prepared=observer_prepared,
            omissions=omissions, prerequisites=prerequisites,
        )
        accumulated = _retain_owner_support(accumulated, support, coordinates, route_owners)
        return accumulated, compared.at[coordinates].set(answers), completed_self

    # Only H identity masks and two flags survive for each foreign target. This
    # scratch belongs to one observer and never joins the persistent game state.
    width = state.hand_card_ids.shape[-1]
    prerequisites = _SelfEvidence(
        jnp.zeros((shape[2], width, width), jnp.uint32),
        jnp.zeros((shape[2], width), jnp.bool_), jnp.zeros((shape[2], width), jnp.bool_),
    )
    return jax.lax.fori_loop(0, shape[2], repair, (*carry, prerequisites))[:2]


def _reuse_owner_row(row, carry, *, state, literal, previous, cache, route_owners):
    """Restore every owner of one exactly matching cached observer row.

    Args:
        row: Original game and observer coordinate in the local schedule.
        carry: Owner results and comparisons completed before this row.
        state: Current observer positions and unchanged hand registry.
        literal: Original literal support supplying the owner geometry.
        previous: Proven matching cached observer, or a harmless baseline index.
        cache: Complete previous results from this same physical boundary.
        route_owners: Existing owner filters for aggregate Route notes.

    Returns:
        Results restored on current coordinates without rebuilding immutable facts.
    """
    # Cache matching covers the whole observer row. Its owners share the same
    # unchanged premises, so none needs a second preparation or admission check.
    shape = literal.feasible.shape
    game, variant = row // shape[1], row % shape[1]
    outer = jnp.maximum(state.variant_outer[game, variant], 0)

    def restore(position, current):
        """Restore the next owner using the established note ownership filter.

        Args:
            position: Owner offset after this observer's SELF position.
            current: Accumulated support and comparisons from previous owners.

        Returns:
            Updated results with this cached owner on its current coordinates.
        """
        # Keep the original SELF-first order and every per-owner result field.
        accumulated, compared = current
        owner = (outer + position) % shape[2]
        coordinates = game, variant, owner
        support, answers = grouped_query_cache.owner_result(
            cache, game, jnp.maximum(previous, 0), owner,
        )
        retained = _retain_owner_support(accumulated, support, coordinates, route_owners)
        return retained, compared.at[coordinates].set(answers)

    return jax.lax.fori_loop(0, shape[2], restore, carry)


def _repair_owner_row(row, carry, *, reused_rows, cache, **inputs):
    """Choose one complete cached row or prepare its immutable facts once.

    Args:
        row: Original game and observer coordinate in the local schedule.
        carry: Completed owner support and target comparisons.
        reused_rows: Proven previous observer coordinates, or None without caching.
        cache: Complete previous results at the same physical boundary.
        **inputs: Original state, frames, baselines and note filters for this row.

    Returns:
        Complete owner results, preserving each disabled game's original carry.
    """
    # Cache reuse precedes preparation. Only a changed observer enters the shared
    # preparation and SELF-first owner calculation, still inside the game map.
    repair = functools.partial(_repair_observer_owners, row, carry, **inputs)
    if cache is None:
        return repair()
    previous = reused_rows.reshape(-1)[row]
    reused = _reuse_owner_row(
        row, carry, state=inputs["state"], literal=inputs["literal"],
        previous=previous, cache=cache, route_owners=inputs["route_owners"],
    )
    return grounding_batches.run_if_needed(previous < 0, repair, reused)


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
        jnp.zeros(shape[:2] + state.route_identity_mask.shape[1:], jnp.uint32),
        jnp.zeros(
            shape[:2] + state.route_candidate_counts.shape[1:], dtype=jnp.uint8
        ),
        jnp.zeros(shape, dtype=jnp.bool_),
        jnp.ones(shape, dtype=jnp.bool_),
        observation_masks=jnp.zeros(shape[:2] + state.hand_card_ids.shape[1:], jnp.uint32)
        if project_observer_finesses else None,
        established_live=jnp.zeros_like(baseline_live_roles),
    )

    repair = functools.partial(
        _repair_owner_row, state=state, grid=grid, literal=literal, physical=physical,
        unreachable=unreachable, baseline=baseline, reused_rows=reused_rows, cache=cache,
        route_owners=route_owners, project_observer_finesses=project_observer_finesses,
        baseline_live_roles=baseline_live_roles,
    )

    # Trailing unused observers have no owner notes or overflow to contribute.
    # Their exact grounding and comparisons are already retained in the baseline.
    # Keep interior holes so original game, variant, and owner coordinates stay fixed.
    outer = state.variant_outer[:, :shape[1]].reshape(-1)
    last_stored = jnp.max(
        jnp.where(outer >= 0, jnp.arange(outer.size, dtype=jnp.int32) + 1, 0),
        initial=0,
    )
    # Useful-touch facts and relationships can constrain hands without a Route.
    retained = jnp.any(has_retained_constraints(state))
    count = jnp.where(retained, last_stored, 0)
    start, initial = batching.local_loop_carry(
        (jnp.int32(0), (empty, comparisons)), retained,
    )
    return jax.lax.fori_loop(start, count, repair, initial)
