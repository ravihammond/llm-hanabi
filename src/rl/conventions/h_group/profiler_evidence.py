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

from rl.conventions.h_group import clue_analysis
from rl.conventions.h_group import conditional_finesse
from rl.conventions.h_group import finesse_observations
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import rule_hierarchy
from rl.conventions.h_group import trash_semantics

if TYPE_CHECKING:
    from rl.conventions.h_group import semantic_model


class ClueMeaningMasks(NamedTuple):
    """Retain recipient identities for clues with an established giver proof.

    Attributes:
        immediate_play: Immediately playable focus identities [games, actions].
        delayed_play: Connected focus identities with remaining prerequisites.
        five_save: Accepted Five Save identities on the same action axes.
        two_save: Accepted Two Save identities on the same action axes.
        critical_save: Accepted Critical Save identities on the same action axes.
    """

    immediate_play: jax.Array
    delayed_play: jax.Array
    five_save: jax.Array
    two_save: jax.Array
    critical_save: jax.Array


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
        focus_card_ids: Stable focus alternatives shaped [games, actions,
            variants]. Inactive and other-observer interpretations use -1.
            Presentation resolves each retained ID against the current hands.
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
        trash_before_chop: Whether an independent duplicate permission applies,
            or the target respects ordinary public-Trash-before-Chop ordering.
        early_game_active: Boolean [B] public opening phase, independent of
            the queried action.
        actions_available: Boolean [B] qualifying play or clue availability,
            independent of the public phase and queried action.
        conditional_finesses: Paired identity and blocking-card annotations
            shaped [games, variants, players, routes] for kept actor views.
        required_finesse_card_ids: All established actor obligations shaped
            [games, hand_size], with -1 in slots without an obligation.
        prioritized_finesse_card_id: Already selected current-slot response
            shaped [games], or -1 when no finesse is required.
        known_playable: Whether every active actor interpretation establishes
            the queried play as immediately playable, independent of final Follow.
        focus_good_touch: Whether every active actor interpretation establishes
            Good Touch on the focus independently of side cards.
        focus_bad_touch: Whether any active actor interpretation reports a bad
            focus touch for each action.
        focus_bad_touch_card_ids: Affected focus alternatives [games, actions,
            variants], keeping each bad-touch finding paired with its card.
        side_bad_touch_card_ids: Affected recipient cards [games, actions,
            hand_size], using -1 where no actor interpretation finds a bad touch.
        necessary_save_exception: Whether any active actor interpretation
            applies the existing necessary-save exception for each action.
        meaning_identities: Recipient clue identity masks, reduced only across
            surviving actor interpretations and gated by universal giver proof.
        observed_finesse_masks: Separate observer-certified identities [B, P, H].
        note_identities: Preferred supported compact-note identities [B, P, H].
    """

    rule_follows: jax.Array
    rule_violations: jax.Array
    known_trash: jax.Array
    chop: jax.Array
    focus_card_ids: jax.Array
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
    required_finesse_card_ids: jax.Array
    prioritized_finesse_card_id: jax.Array
    known_playable: jax.Array
    focus_good_touch: jax.Array
    focus_bad_touch: jax.Array
    focus_bad_touch_card_ids: jax.Array
    side_bad_touch_card_ids: jax.Array
    necessary_save_exception: jax.Array
    meaning_identities: ClueMeaningMasks
    observed_finesse_masks: jax.Array | None = None
    note_identities: jax.Array | None = None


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


def _profile_categories(views, active):
    """Combine compatible Good Touch evidence and observer-wide duplicate proofs.

    Args:
        views: Safe card projections on game and observer-variant axes.
        active: Surviving variants belonging to the inspected observer.

    Returns:
        Permanent Trash, Duplicated, and Good Touch masks on hand coordinates.
    """
    # A possible absence in any live interpretation defeats certain duplication.
    grounded = views.literal_grounded_masks[:, 0]
    possible = mask_reductions.union(
        jnp.where(
            active[..., None, None],
            views.card_notes.redundancy_possible_masks,
            0,
        ),
        axis=1,
    )
    possibly_useful = mask_reductions.union(
        jnp.where(
            active[..., None, None],
            views.card_notes.redundancy_useful_masks,
            0,
        ),
        axis=1,
    )
    # Aggregate absence before deciding certain duplication, but keep each
    # positive/useful Good Touch witness together in its original interpretation.
    literal_trash = views.literal_trash_masks[:, 0]
    positive = views.card_notes.masks[..., int(hsm_types.CardNoteKind.GOOD_TOUCH)]
    positive = mask_reductions.union(
        jnp.where(active[..., None, None], positive, jnp.uint32(0)), axis=1
    )
    return trash_semantics.identity_categories(
        grounded, literal_trash, possible, possibly_useful, positive
    )


def profile_card_notes(views: hsm_types.SafeProjection) -> tuple[jax.Array, jax.Array]:
    """Combine existing meanings and derive this observer's diagnostic categories.

    Args:
        views: Safe views with leading game and observer-variant dimensions.

    Returns:
        Complete note masks [B, P, H, N] and ready Play/Prompt/Finesse masks
        [B, P, H, 3], using only the inspected observer's surviving variants.
    """
    # Meanings and readiness are unions; duplication uses its separate supports.
    active = views.variant_active & (views.outer_observer == views.subject_player)
    notes = mask_reductions.union(jnp.where(
        active[..., None, None, None], views.card_notes.masks, jnp.uint32(0)
    ), axis=1)
    grounded = views.literal_grounded_masks[:, 0]
    trash, duplicated, good_touch = _profile_categories(views, active)
    notes = notes.at[..., int(hsm_types.CardNoteKind.GROUNDED)].set(grounded)
    notes = notes.at[..., int(hsm_types.CardNoteKind.TRASH)].set(trash)
    notes = notes.at[..., int(hsm_types.CardNoteKind.DUPLICATED)].set(duplicated)
    notes = notes.at[..., int(hsm_types.CardNoteKind.GOOD_TOUCH)].set(good_touch)
    ready = mask_reductions.union(
        jnp.where(
            active[..., None, None, None],
            views.card_notes.ready_masks,
            jnp.uint32(0),
        ),
        axis=1,
    )
    return notes, ready


def profile_note_identities(views, notes, observed, literal_clued):
    """Choose narrow compact-note identities from this observer's support.

    Args:
        views: Original safe projections on game and observer-variant axes.
        notes: Complete observer-wide diagnostic category masks.
        observed: Independently certified observer finesse identities.
        literal_clued: Positive literal clue flags [B, P, H], excluding Finesse.

    Returns:
        Good Touch or independently established Finesse identities; otherwise
        eligible Duplicated or known-useless Trash identities. Diagnostic
        possibilities alone cannot create a compact identity note.
    """
    # Owner meanings stay distinct from the observer's separately certified fact.
    active = views.variant_active & (views.outer_observer == views.subject_player)
    supported = mask_reductions.union(jnp.where(
        active[..., None, None], views.semantic_identity_masks, jnp.uint32(0)
    ), axis=1) | observed
    trash = notes[..., int(hsm_types.CardNoteKind.TRASH)]
    duplicated = notes[..., int(hsm_types.CardNoteKind.DUPLICATED)]
    positive = notes[..., int(hsm_types.CardNoteKind.GOOD_TOUCH)]
    good_touch = positive & supported & ~(trash | duplicated)
    # Empty GT does not prove expendability: every supported identity must agree.
    discardable = (supported != 0) & ((supported & ~(trash | duplicated)) == 0)
    duplicate_candidates = jnp.where(
        literal_clued & discardable, supported & duplicated, 0
    )
    known_useless = (supported != 0) & ((supported & ~trash) == 0)
    trash_candidates = jnp.where(known_useless, supported & trash, 0)
    # A separately established Finesse does not require a positive literal clue.
    finesse = (notes[..., int(hsm_types.CardNoteKind.FINESSE)] & supported) | observed
    fallback = jnp.where(
        duplicate_candidates != 0, duplicate_candidates, trash_candidates
    )
    retained = jnp.where(finesse != 0, finesse, fallback)
    return jnp.where(good_touch != 0, good_touch, retained)


def _profile_conditions(
    views: hsm_types.SafeProjection,
) -> hsm_types.ConditionalFinesseProjection:
    """Retain genuine conditional responders with their original blockers.

    Args:
        views: Current player-safe projection with game and variant axes.

    Returns:
        Paired conditional records on their original [B, V, P, R] axes.
        Recipient, inactive, and foreign records use absent IDs and zero masks.
    """
    # Filter whole records; combining identities and blockers separately loses
    # which earlier response each possible identity depends on.
    active = views.variant_active & (
        views.outer_observer == views.subject_player
    )
    condition = views.conditional_finesses
    # Recipient uncertainty belongs in Play; only responders need annotations.
    focus_ids = views.grounding.program.state.route_focus_card_id
    recipient = conditional_finesse.is_recipient_fallback(
        condition.card_ids, focus_ids[:, None, None, :]
    )
    active = active[..., None, None] & ~recipient
    return hsm_types.ConditionalFinesseProjection(
        card_ids=jnp.where(active, condition.card_ids, -1),
        identity_masks=jnp.where(active, condition.identity_masks, 0),
        blocker_card_ids=jnp.where(active, condition.blocker_card_ids, -1),
    )


def _profile_focus(
    work: semantic_model.ClassificationWork,
) -> jax.Array:
    """Keep every focus named by an active actor interpretation.

    Args:
        work: Completed checks with game, action, and interpretation
            dimensions.

    Returns:
        Stable Card IDs shaped [games, actions, variants], with -1 for
        interpretations outside the active actor cohort or without a focus.
        Host projection resolves each ID's current seat and slot together.
    """
    # Preserve alternatives instead of inventing agreement between card IDs
    # and independently reduced hand slots.
    active = rule_hierarchy.actor_variant_mask(work.variants.pre, work.shape)
    return jnp.where(
        active,
        work.variants.pre.focus_card_id.reshape(work.shape),
        jnp.int8(-1),
    )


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
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Read the Play, Prompt, and Finesse paths found for a clue.

    Check valid connection plans for new Prompt or Finesse steps. Count a
    direct play, or a valid connection made only of already-established Play
    steps, as direct support. Meaning identity sets are retained separately.

    Args:
        analysis: Clue checks with flattened action rows and a connection
            plan for each possible focus identity.

    Returns:
        A tuple (direct, prompt, finesse) of Boolean [rows]
        arrays. Direct includes already-established Play prerequisites;
        prompt and finesse identify newly required steps.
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
    return direct, prompt, finesse


def _profile_responses(
    work: semantic_model.ClassificationWork,
) -> tuple[jax.Array, jax.Array]:
    """Read the actor's already established finesse response decision.

    Args:
        work: Completed checks retaining the shared boundary response priority.

    Returns:
        Required card IDs [games, hand_size] and the prioritized ID [games].
        Absent actor interpretations or obligations use -1.
    """
    # Every surviving interpretation of this observer carries the same proven
    # obligations, so select one copy without inferring duty from ready notes.
    views = work.views
    active = views.variant_active & (
        views.outer_observer == views.subject_player
    )
    actor_variant = jnp.argmax(active, axis=1)
    games = jnp.arange(active.shape[0])
    present = jnp.any(active, axis=1)
    response = work.response
    return (
        jnp.where(
            present[:, None],
            response.required_finesse_card_ids[games, actor_variant],
            jnp.int8(-1),
        ),
        jnp.where(
            present, response.finesse_card_id[games, actor_variant], jnp.int8(-1)
        ),
    )


def _profile_play_reasons(
    work: semantic_model.ClassificationWork,
) -> tuple[jax.Array, jax.Array]:
    """Retain existing play justifications without reevaluating card knowledge.

    Args:
        work: Completed checks retaining the reasons used by ordinary play rules.

    Returns:
        Good Touch playability and independent known-playable flags [games,
        actions]. Both require legal plays; only Good Touch retains its
        existing final-Follow presentation gate.
    """
    # Keep the factual known-playable reason even when a competing duty vetoes it.
    variant = work.variants
    eligible = (variant.pre.action_kind == int(hsm_types.ActionKind.PLAY)) & (
        variant.pre.card_id >= 0
    )
    reasons = variant.play_reasons
    return (
        _variant_all(eligible & reasons.good_touch_playable, work)
        & work.result.follows,
        _variant_all(eligible & reasons.known_playable, work),
    )


def _profile_clue_checks(
    work: semantic_model.ClassificationWork,
) -> tuple[jax.Array, ...]:
    """Keep focus acceptance and bad touches from the same clue calculation.

    Args:
        work: Completed action checks with already computed Good Touch and Save.

    Returns:
        Universal focus-good flags, existential focus-bad flags, affected focus
        IDs [B,A,V], affected side IDs [B,A,H], and existential necessary-save
        exception flags [B,A].
    """
    # Associate each adverse finding with its original card before combining
    # interpretations; an unrelated observer cannot introduce a bad touch.
    variant = work.variants
    pre = variant.pre
    good_touch = variant.analysis.good_touch
    active = rule_hierarchy.actor_variant_mask(pre, work.shape)
    focus_ids = jnp.where(
        active & good_touch.focus_bad.reshape(work.shape),
        pre.focus_card_id.reshape(work.shape),
        jnp.int8(-1),
    )
    rows = jnp.arange(pre.target_player.shape[0])
    recipient_cards = pre.view.hand_card_ids[rows, jnp.maximum(pre.target_player, 0)]
    bad_side = good_touch.side_bad_by_card & (pre.target_player >= 0)[:, None]
    side_ids = jnp.where(
        active[..., None] & bad_side.reshape(work.shape + bad_side.shape[1:]),
        recipient_cards.reshape(work.shape + recipient_cards.shape[1:]),
        jnp.int8(-1),
    )

    # Recipient slots name the same physical cards across these interpretations.
    return (
        _variant_all(good_touch.focus_good, work),
        _variant_any(good_touch.focus_bad, work),
        focus_ids,
        jnp.max(side_ids, axis=2),
        _variant_any(variant.analysis.side_bad_save_override, work),
    )


def _profile_additional_outcomes(
    work: semantic_model.ClassificationWork, known_playable: jax.Array,
) -> tuple[jax.Array, ...]:
    """Collect independent response and clue outcomes for display.

    Args:
        work: Completed shared classification and supporting semantic facts.
        known_playable: Previously reduced factual play reason [games, actions].

    Returns:
        Additional profiler fields in their declared response and clue order.
    """
    # Each helper projects a result already used by the same classifier call.
    return (
        *_profile_responses(work), known_playable, *_profile_clue_checks(work),
    )


def _profile_meaning_identities(work, focal_justified):
    """Report recipient alternatives only after the giver justifies the focus.

    Args:
        work: Shared classification with flattened accepted clue meanings.
        focal_justified: Focus proof across all active giver interpretations.

    Returns:
        Five packed identity sets on [games, actions] axes, excluding foreign
        and inactive observer interpretations and unjustified clues.
    """
    # Pack identities before reducing variants; each meaning keeps its own set.
    analysis = work.variants.analysis
    lanes = jnp.stack((
        analysis.direct_play_lanes, analysis.connection_lanes,
        analysis.save.five_save, analysis.save.two_save,
        analysis.save.critical_save,
    ), axis=1)
    masks = mask_reductions.union(
        jnp.where(lanes, hsm_types.IDENTITY_BITS, jnp.uint32(0)), axis=-1
    )
    active = rule_hierarchy.actor_variant_mask(work.variants.pre, work.shape)
    masks = mask_reductions.union(
        jnp.where(active[..., None], masks.reshape(work.shape + (5,)), 0),
        axis=2,
    )
    # Once justified, preserve every compatible recipient alternative.
    masks = jnp.where(focal_justified[..., None], masks, jnp.uint32(0))
    return ClueMeaningMasks(*(masks[..., index] for index in range(5)))


def profile_evidence(
    work: semantic_model.ClassificationWork,
    literal_clued: jax.Array,
) -> ProfilerEvidence:
    """Collect explanation fields from a completed HSM calculation.

    Read the saved rule checks, discard facts, clue paths, focus cards, and
    card notes. Combine actor interpretations with any or all as each field
    requires. Clue meanings and routes require giver justification, even when
    recipient alternatives are possible. Other rules may still reject the clue.

    Args:
        work: Completed shared HSM checks for a batch of action lists.
        literal_clued: Positive literal clue flags [B, P, H] at this boundary.

    Returns:
        ProfilerEvidence with [games, actions] action facts and per-game
        card notes. Rule facts add a RuleKind dimension. Building this
        result does not advance state or check the actions again.
    """
    # Assemble retained facts once; presentation consumes this result directly.
    variant = work.variants
    focus_ids = _profile_focus(work)
    direct, prompt, finesse = _clue_route_evidence(variant.analysis)
    card_notes, ready_masks = profile_card_notes(work.views)
    rule_follows, rule_violations = _profile_rule_evidence(work)
    good_touch_playable, known_playable = _profile_play_reasons(work)

    # Read the classifier's agreement across every active giver interpretation.
    focal_justified = rule_follows[..., int(rule_hierarchy.RuleKind.FOCUSED_CLUE)]
    meanings = _profile_meaning_identities(work, focal_justified)
    observed = finesse_observations.profile_masks(work.views)
    return ProfilerEvidence(
        rule_follows,
        rule_violations,
        work.discard.known_trash,
        work.discard.chop,
        focus_ids,
        _variant_any(direct, work) & focal_justified,
        _variant_any(prompt, work) & focal_justified,
        _variant_any(finesse, work) & focal_justified,
        rule_follows[..., int(rule_hierarchy.RuleKind.GOOD_TOUCH)],
        good_touch_playable,
        rule_follows[..., int(rule_hierarchy.RuleKind.SAVE_PRINCIPLE)],
        (meanings.immediate_play | meanings.delayed_play) != 0,
        meanings.five_save != 0,
        meanings.two_save != 0,
        meanings.critical_save != 0,
        card_notes,
        ready_masks,
        work.result.capacity_overflow,
        work.minimum_value,
        work.discard.known_trash_by_card,
        work.discard.trash_before_chop,
        work.views.early_game[:, 0],
        work.actions_available,
        _profile_conditions(work.views),
        *_profile_additional_outcomes(work, known_playable),
        meanings,
        observed,
        profile_note_identities(work.views, card_notes, observed, literal_clued),
    )
