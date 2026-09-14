# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Collect the HSM facts used to explain a profiler result.

Use profile_evidence after the shared HSM classifier has finished. These
helpers combine its kept interpretations and card notes into explanation
fields; they do not check the actions again or change the game state.
"""

from __future__ import annotations

from typing import NamedTuple, TYPE_CHECKING

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import clue_analysis
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import route_state
from obl.obl_train.conventions.h_group import rule_hierarchy
from obl.obl_train.conventions.h_group import trash_semantics

if TYPE_CHECKING:
    from obl.obl_train.conventions.h_group import semantic_model


class ProfilerEvidence(NamedTuple):
    """Store the rule, card, and action facts shown by the profiler.

    Store action arrays with leading [games, actions] dimensions and add the
    RuleKind dimension for rule facts. Card notes use [games, players,
    hand_size, note_kind], and ready masks replace note_kind with Play,
    Prompt, and Finesse in that order. Known Trash by card has no note
    dimension; Early Game and action availability each have one value per game.

    Attributes:
        rule_follows: Independent per-rule Follow evidence.
        rule_violations: Independent per-rule Violation evidence.
        known_trash: Whether the selected discard is established Known Trash.
        chop: Whether the selected discard targets positional Chop.
        focus_card_id: Stable focus card ID, or -1 when no focus exists.
        focus_slot: Zero-based focus slot, meaningful only when
            focus_card_id is nonnegative.
        direct_route: Whether a clue has direct or established-only Play
            support.
        prompt_route: Whether a clue requires a new Prompt prerequisite.
        finesse_route: Whether a clue requires a new Finesse prerequisite.
        good_touch: True in every kept interpretation Good Touch Follow for
            each action.
        good_touch_playable: Whether a Good Touch meaning establishes a
            playable card.
        save_principle: True in every kept interpretation Save Principle for
            each action.
        play_meaning: Whether any actor interpretation has a direct or
            connected Play.
        five_save_meaning: Whether any actor interpretation has a five Save
            meaning.
        two_save_meaning: Whether any actor interpretation has a two Save
            meaning.
        critical_save_meaning: Whether any actor interpretation has a
            critical Save meaning.
        card_note_masks: Concrete card notes reduced across surviving actor
            variants.
        ready_masks: Actionable Play, Prompt, and Finesse masks in that
            order.
        capacity_overflow: Whether fixed-size convention storage cannot
            represent a lane.
        minimum_value: Whether every actor interpretation establishes a
            newly useful recipient card or an active Finesse prerequisite.
        known_trash_by_card: Established Known Trash flags by owner and hand
            slot.
        trash_before_chop: Whether the target respects Known Trash before
            Chop.
        early_game_active: Boolean [B] public opening phase, independent of
            the queried action.
        actions_available: Boolean [B] qualifying play or clue availability,
            independent of the public phase and queried action.
        conditional_finesses: Paired identity and blocking-card annotations
            shaped [games, variants, players, routes] for kept actor views.
    """

    rule_follows: jax.Array
    rule_violations: jax.Array
    known_trash: jax.Array
    chop: jax.Array
    focus_card_id: jax.Array
    focus_slot: jax.Array
    direct_route: jax.Array
    prompt_route: jax.Array
    finesse_route: jax.Array
    good_touch: jax.Array
    good_touch_playable: jax.Array
    save_principle: jax.Array
    play_meaning: jax.Array
    five_save_meaning: jax.Array
    two_save_meaning: jax.Array
    critical_save_meaning: jax.Array
    card_note_masks: jax.Array
    ready_masks: jax.Array
    capacity_overflow: jax.Array
    minimum_value: jax.Array
    known_trash_by_card: jax.Array
    trash_before_chop: jax.Array
    early_game_active: jax.Array
    actions_available: jax.Array
    conditional_finesses: hsm_types.ConditionalFinesseProjection


class ProfiledClassification(NamedTuple):
    """Keep an HSM result together with the facts that explain it.

    Keep the final [games, actions] classification masks next to the
    profiler's action facts and per-game card notes. Both come from the same
    action-list calculation, so formatting the report needs no second HSM
    check.

    Attributes:
        result: Final HSM Follow, Violation, and overflow masks.
        evidence: Facts from the same calculation used to explain those
            masks.
    """

    result: hsm_types.HSMClassification
    evidence: ProfilerEvidence


def _variant_any(
    value: jax.Array, work: semantic_model.ClassificationWork
) -> jax.Array:
    """Check whether any kept actor interpretation has this fact.

    Restore the game, action, and interpretation dimensions, then keep only
    active interpretations belonging to the actor. Combine their Boolean
    values with any; return false when none of those interpretations has the
    fact.

    Args:
        value: Boolean facts shaped [rows, ...], where rows combines
            work.shape.
        work: Completed action checks with shape [games, actions, variants].

    Returns:
        Boolean facts shaped [games, actions, ...], true where any kept
        actor interpretation has the fact. Inactive and other-player views
        do not contribute; no kept actor view means false.
    """
    # Restore the action axes before discarding other observers' interpretations.
    shape = work.shape + value.shape[1:]
    active = rule_hierarchy.actor_variant_mask(work.variants.pre, work.shape)
    mask = active.reshape(active.shape + (1,) * (value.ndim - 1))
    return jnp.any(mask & value.reshape(shape), axis=2)


def _variant_all(
    value: jax.Array, work: semantic_model.ClassificationWork
) -> jax.Array:
    """Check whether every kept actor interpretation has this fact.

    Use the shared all_actor_variants helper to ignore inactive and
    other-player interpretations. Require at least one kept actor
    interpretation as well as agreement across all of them, so an empty set
    gives false.

    Args:
        value: Boolean facts shaped [rows, ...], where rows combines
            work.shape.
        work: Completed action checks with shape [games, actions, variants].

    Returns:
        Boolean facts shaped [games, actions, ...], true only with at least
        one kept actor view and agreement across all those views.
    """
    # Share the classifier's agreement rule so empty observer cohorts stay false.
    return rule_hierarchy.all_actor_variants(
        value, work.variants.pre, work.shape
    )


def profile_card_notes(
    views: hsm_types.SafeProjection,
) -> tuple[jax.Array, jax.Array]:
    """Combine the actor's kept card notes for display.

    Combine note and readiness masks across the actor's active
    interpretations. Restore the separate literal Grounded masks, then mark
    Convention Trash only where an identity is possible but cannot supply
    another useful copy in any kept interpretation.

    Args:
        views: Player-safe views with leading [games, variants] dimensions.
            Their separate literal Grounded and Trash masks do not depend on
            which convention interpretations remain possible.

    Returns:
        A tuple (notes, ready) of uint32 identity masks. Notes are shaped
        [games, players, hand_size, NUM_CARD_NOTES]; ready is shaped [games,
        players, hand_size, 3] for Play, Prompt, and Finesse. Notes and
        readiness combine identities across kept actor views. Convention
        Trash includes identities possible in at least one view but useful
        in none.
    """
    active = views.variant_active & (
        views.outer_observer == views.subject_player
    )
    notes = jnp.bitwise_or.reduce(
        jnp.where(
            active[..., None, None, None],
            views.card_notes.masks,
            jnp.uint32(0),
        ),
        axis=1,
    )
    grounded = views.literal_grounded_masks[:, 0]
    possible = jnp.bitwise_or.reduce(
        jnp.where(
            active[..., None, None],
            views.card_notes.redundancy_possible_masks,
            0,
        ),
        axis=1,
    )
    possibly_useful = jnp.bitwise_or.reduce(
        jnp.where(
            active[..., None, None],
            views.card_notes.redundancy_useful_masks,
            0,
        ),
        axis=1,
    )
    # An impossible identity supplies no counterexample to conditional Trash.
    literal_trash = views.literal_trash_masks[:, 0]
    notes = notes.at[..., int(hsm_types.CardNoteKind.GROUNDED)].set(grounded)
    notes = notes.at[..., int(hsm_types.CardNoteKind.TRASH)].set(
        trash_semantics.trash_masks(
            grounded, literal_trash, possible, possibly_useful
        )
    )
    ready = jnp.bitwise_or.reduce(
        jnp.where(
            active[..., None, None, None],
            views.card_notes.ready_masks,
            jnp.uint32(0),
        ),
        axis=1,
    )
    return notes, ready


def _profile_conditions(
    views: hsm_types.SafeProjection,
) -> hsm_types.ConditionalFinesseProjection:
    """Retain the actor's conditional identities with their original blockers.

    Args:
        views: Current player-safe projection with game and variant axes.

    Returns:
        Paired conditional records on their original [B, V, P, R] axes.
        Inactive and other-observer records use absent card IDs and zero masks.
    """
    # Filter whole records; combining identities and blockers separately loses
    # which earlier response each possible identity depends on.
    active = views.variant_active & (
        views.outer_observer == views.subject_player
    )
    condition = views.conditional_finesses
    active = active[..., None, None]
    return hsm_types.ConditionalFinesseProjection(
        card_ids=jnp.where(active, condition.card_ids, -1),
        identity_masks=jnp.where(active, condition.identity_masks, 0),
        blocker_card_ids=jnp.where(active, condition.blocker_card_ids, -1),
    )


def _profile_focus(
    work: semantic_model.ClassificationWork,
) -> tuple[jax.Array, jax.Array]:
    """Find the recorded focus card and hand slot for each action.

    Take the largest active focus-card ID across the action's
    interpretations, using -1 when none is present. Look up each ID's
    current hand slot and take the largest active slot as well, keeping game
    and action dimensions separate.

    Args:
        work: Completed checks with game, action, and interpretation
            dimensions.

    Returns:
        A tuple (card_ids, slots), both shaped [games, actions], taking the
        largest value in active rows for each field. A card ID of -1 means
        no focus; ignore its slot in that case.
    """
    # Resolve retained focus IDs against the current hand, not the original slot.
    pre = work.variants.pre
    focus_id = jnp.max(
        jnp.where(pre.active, pre.focus_card_id, jnp.int8(-1)).reshape(
            work.shape
        ),
        axis=2,
    )
    _, slots = route_state.card_owner_and_slot(pre.view.hand_card_ids)
    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    focus_slot = slots[
        batch, jnp.clip(pre.focus_card_id, 0, hsm_types.MAX_CARDS - 1)
    ]
    focus_slot = jnp.max(
        jnp.where(pre.active, focus_slot, -1).reshape(work.shape), axis=2
    )
    return focus_id, focus_slot


def _profile_rule_evidence(
    work: semantic_model.ClassificationWork,
) -> tuple[jax.Array, jax.Array]:
    """Combine the actor's Follow and Violation flags for each rule.

    Require every kept actor interpretation for each rule's Follow flag, but
    only one for its Violation flag. Keep the rule dimension so the report
    can show individual checks alongside the final action result.

    Args:
        work: Completed checks with per-rule facts for each interpretation.

    Returns:
        A tuple (follows, violations), both shaped [games, actions,
        NUM_RULES]. Follow needs every kept actor view and at least one such
        view; Violation needs any kept actor view.
    """
    # Keep per-rule disagreement visible using the classifier's actor cohort.
    variant = work.variants
    rule_shape = work.shape + (len(rule_hierarchy.RuleKind),)
    active = rule_hierarchy.actor_variant_mask(variant.pre, work.shape)
    rule_follows = _variant_all(variant.rule_follows, work)
    rule_violations = jnp.any(
        active[..., None] & variant.rule_violations.reshape(rule_shape), axis=2
    )
    return rule_follows, rule_violations


def _clue_route_evidence(
    analysis: clue_analysis.ClueAnalysis,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Read the Play, Prompt, and Finesse paths found for a clue.

    Check valid connection plans for new Prompt or Finesse steps. Count a
    direct play, or a valid connection made only of already-established Play
    steps, as direct support; report all connected Play support
    separately.

    Args:
        analysis: Clue checks with flattened action rows and a connection
            plan for each possible focus identity.

    Returns:
        A tuple (direct, prompt, finesse, connected) of Boolean [rows]
        arrays. Direct includes already-established Play prerequisites;
        prompt and finesse identify newly required steps; connected records
        any supported connected Play meaning.
    """
    # Explain the already-computed clue paths without interpreting the clue again.
    plan = analysis.connection_plan
    plan_active = plan.valid[..., None]
    prompt = jnp.any(
        plan_active
        & (plan.prerequisite_kinds == int(hsm_types.RouteKind.PROMPT)),
        axis=(1, 2),
    )
    finesse = jnp.any(
        plan_active
        & (
            (plan.prerequisite_kinds == int(hsm_types.RouteKind.FINESSE))
            | (
                plan.prerequisite_kinds
                == int(hsm_types.RouteKind.CONDITIONAL_FINESSE)
            )
        ),
        axis=(1, 2),
    )
    direct = jnp.any(analysis.direct_play_lanes, axis=1)
    positions = jnp.arange(plan.prerequisite_kinds.shape[-1])
    remaining = positions < plan.prerequisite_count[..., None]
    established = jnp.all(
        ~remaining
        | (plan.prerequisite_kinds == int(hsm_types.RouteKind.PLAY)),
        axis=-1,
    )
    direct |= jnp.any(plan.valid & established, axis=-1)
    connected = jnp.any(analysis.connection_lanes, axis=1)
    return direct, prompt, finesse, connected


def profile_evidence(
    work: semantic_model.ClassificationWork,
) -> ProfilerEvidence:
    """Collect explanation fields from a completed HSM calculation.

    Read the saved rule checks, discard facts, clue paths, focus cards, and
    card notes. Combine actor interpretations with any or all as each field
    requires, then return the fields in ProfilerEvidence order for the
    report.

    Args:
        work: Completed shared HSM checks for a batch of action lists.

    Returns:
        ProfilerEvidence with [games, actions] action facts and per-game
        card notes. Rule facts add a RuleKind dimension. Building this
        result does not advance state or check the actions again.
    """
    # Assemble retained facts once; presentation consumes this result directly.
    variant = work.variants
    focus_id, focus_slot = _profile_focus(work)
    direct, prompt, finesse, connected = _clue_route_evidence(variant.analysis)
    card_notes, ready_masks = profile_card_notes(work.views)
    rule_follows, rule_violations = _profile_rule_evidence(work)
    return ProfilerEvidence(
        rule_follows,
        rule_violations,
        work.discard.known_trash,
        work.discard.chop,
        focus_id,
        focus_slot,
        _variant_any(direct, work),
        _variant_any(prompt, work),
        _variant_any(finesse, work),
        rule_follows[..., int(rule_hierarchy.RuleKind.GOOD_TOUCH)],
        _variant_all(variant.good_touch_playable, work) & work.result.follows,
        rule_follows[..., int(rule_hierarchy.RuleKind.SAVE_PRINCIPLE)],
        _variant_any(direct | connected, work),
        _variant_any(jnp.any(variant.analysis.save.five_save, axis=1), work),
        _variant_any(jnp.any(variant.analysis.save.two_save, axis=1), work),
        _variant_any(
            jnp.any(variant.analysis.save.critical_save, axis=1), work
        ),
        card_notes,
        ready_masks,
        work.result.capacity_overflow,
        work.minimum_value,
        work.discard.known_trash_by_card,
        work.discard.trash_before_chop,
        work.views.early_game[:, 0],
        work.actions_available,
        _profile_conditions(work.views),
    )
