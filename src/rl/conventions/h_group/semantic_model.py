# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Classify Hanabi actions and update H-group state.

Initialize at reset, evaluate candidate actions, and advance real transitions.
Shapes use B games, A actions, V variants, P players, and H hand slots;
flatten [B, A, V] in that order into N rule rows.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import action_batches
from rl.conventions.h_group import action_projection
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import batching
from rl.conventions.h_group import clue_analysis
from rl.conventions.h_group import clue_promises
from rl.conventions.h_group import clue_update
from rl.conventions.h_group import discard_semantics
from rl.conventions.h_group import early_game_semantics
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import grounding_batches
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import play_semantics
from rl.conventions.h_group import profiler_evidence
from rl.conventions.h_group import rule_hierarchy
from rl.conventions.h_group import selected_actions
from rl.conventions.h_group import trash_semantics


class _BoundaryFacts(NamedTuple):
    """Keep shared facts for checking actions in the same game state.

    Keep the Good Touch context and known trash cards.
    Action checks and alternative-action scans read these values
    instead of calculating them again.

    Attributes:
        clue_context: Resolved responses and reusable clue Good Touch context.
        known_trash_by_card: Boolean [B, P, H] actor-established Known Trash.
        known_public_trash_by_card: Actor-established permanently public Trash.
        response: Observer-established response priority shaped [B, V].
    """

    clue_context: action_projection.ClueContext
    known_trash_by_card: jax.Array
    known_public_trash_by_card: jax.Array
    response: play_semantics.ResponsePriority


class _VariantWork(NamedTuple):
    """Keep rule results and clue meanings for each action and variant.

    Keep the action facts, the clue meanings that fit the copy limits, and each
    rule's Follow and Violation flags. The selected-action update also reads
    these facts when it adds the accepted clue meanings to state.

    Attributes:
        pre: Flattened PreAction facts and their aligned safe views.
        analysis: Clue evidence after exact proposed promise conditioning.
        clue_projection: Literal support and feasible proposed clue groups.
        rule_follows: Boolean [N, len(RuleKind)] independent Follow evidence.
        rule_violations: Boolean [N, len(RuleKind)] independent Violation
            evidence.
        play_reasons: Existing independent PlayReasons for each selected card;
            action eligibility is applied by the rule and evidence consumers.
        insertion: Immutable clue meanings used for both admission and advancement.
    """

    pre: hsm_types.PreAction
    analysis: clue_analysis.ClueAnalysis
    clue_projection: hsm_types.CluePromiseProjection
    rule_follows: jax.Array
    rule_violations: jax.Array
    play_reasons: play_semantics.PlayReasons
    insertion: clue_update.ClueInsertion


class ClassificationWork(NamedTuple):
    """Keep action results together with the facts used to calculate them.

    Keep the original player views, per-variant rule results, and final action
    masks. The Early Game check adds information about other available actions
    and replaces the final masks when it blocks a discard.

    Attributes:
        views: Safe boundary projections with original leading axes [B, V].
        variants: Flattened evidence in [B, A, V] order.
        shape: Tuple (B, A, V) used to restore original action/variant
            dimensions.
        result: Hierarchy-resolved Follow, Violation, and overflow masks [B, A].
        minimum_value: Boolean [B, A] Minimum Value established in every active
            actor interpretation: a newly useful touch or supported Finesse.
        discard: Actor-established discard checks [B, A] and Known Trash by
            card.
        actions_available: Boolean [B] qualifying alternative availability,
            initially false before alternative inspection.
        response: Shared observer response priority for lifecycle handling.
    """

    views: hsm_types.SafeProjection
    variants: _VariantWork
    shape: tuple[int, int, int]
    result: hsm_types.HSMClassification
    minimum_value: jax.Array
    discard: discard_semantics.DiscardFacts
    actions_available: jax.Array
    response: play_semantics.ResponsePriority


def _response_rule_bits(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    priority: play_semantics.ResponsePriority,
) -> tuple[jax.Array, jax.Array]:
    """Authorize ready Prompts and enforce required Finesse responses.

    Read the ready card notes and find which card the action plays. Mark a
    matching play as following its response rule. A required Finesse blocks
    every competing action; a Prompt leaves other actions available.

    Args:
        view: Safe projection with N flattened action/variant rows and ready
            notes.
        pre: Aligned selected-action facts and active-row mask.
        priority: Established boundary responses expanded to these rows.

    Returns:
        A tuple of boolean Follow and Violation arrays [N, len(RuleKind)]. Only
        Prompt and Finesse response columns are set. Matching plays follow their
        response rule. Only a required Finesse rejects competing actions.
    """
    # Find whether the played card answers one of the actor's ready responses.
    hands = view.hand_card_ids
    prompt_cards = (hands >= 0) & (view.card_notes.ready_masks[..., 1] != 0)
    prompt, finesse = priority.prompt, priority.finesse
    selected = hands == pre.card_id[:, None, None]
    selected_prompt = jnp.any(selected & prompt_cards, axis=(1, 2))
    finesse_answered = play_semantics.answers_finesse(
        priority, pre.action_kind, pre.card_id
    )
    is_play = pre.action_kind == int(hsm_types.ActionKind.PLAY)
    follows, violations = rule_hierarchy.empty_rule_bits(pre.active.shape[0])
    # A ready prompt authorizes its play without rejecting other actions.
    follows = follows.at[:, int(rule_hierarchy.RuleKind.PROMPT_RESPONSE)].set(
        pre.active & prompt & is_play & selected_prompt
    )
    follows = follows.at[:, int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)].set(
        pre.active & finesse_answered
    )
    # Once the finesse is required, even an otherwise useful discard waits.
    violations = violations.at[:, int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)].set(
        pre.active & finesse & ~finesse_answered
    )
    return follows, violations


def _clue_rule_bits(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
) -> tuple[jax.Array, jax.Array]:
    """Check the Focused Clue, Good Touch, and Save rules.

    Compare the focus's possible identities with the recognized Play and Save
    meanings. Set the separate clue-rule flags when those meanings fit storage;
    leave mixed Focused Clue support undecided for later rule reduction.

    Args:
        view: Safe projection with N flattened action/variant rows.
        pre: Selected-action facts aligned with view.
        analysis: Clue meanings after proposed promise conditioning.

    Returns:
        A tuple of boolean Follow and Violation arrays [N, len(RuleKind)], with
        only clue-related rule columns populated. Focused Clue follows when all
        supported focus identities are recognized and violates when none are;
        mixed support remains undecided. Insufficient clue capacity suppresses
        these bits. Good Touch violations remain independent of Save protection;
        exceptions and active actor filtering apply during variant reduction.
    """
    # Keep clue meaning evidence separate from response-priority vetoes.
    supported = analysis.supported_focus_lanes
    recognized = clue_analysis.giver_recognized_lanes(analysis)
    is_clue = pre.action_kind >= int(hsm_types.ActionKind.REVEAL_COLOR)
    focus_valid = (pre.focus_card_id >= 0) & jnp.any(pre.touched_card_mask, axis=1)
    capacity_ok = analysis.capacity_ok
    focus_follow = (
        is_clue
        & focus_valid
        & jnp.any(supported, axis=1)
        & jnp.all(~supported | recognized, axis=1)
        & capacity_ok
    )
    focus_violation = (
        is_clue
        & focus_valid
        & jnp.any(supported, axis=1)
        & jnp.all(~supported | ~recognized, axis=1)
        & capacity_ok
    )
    follows, violations = rule_hierarchy.empty_rule_bits(view.early_game.shape[0])
    follows = follows.at[:, int(rule_hierarchy.RuleKind.FOCUSED_CLUE)].set(focus_follow)
    follows = follows.at[:, int(rule_hierarchy.RuleKind.GOOD_TOUCH)].set(
        is_clue & focus_valid & analysis.good_touch_follow & capacity_ok
    )
    follows = follows.at[:, int(rule_hierarchy.RuleKind.SAVE_PRINCIPLE)].set(
        clue_analysis.save_principle_follow(analysis) & capacity_ok
    )
    violations = violations.at[:, int(rule_hierarchy.RuleKind.FOCUSED_CLUE)].set(
        focus_violation
    )
    violations = violations.at[:, int(rule_hierarchy.RuleKind.GOOD_TOUCH)].set(
        focus_valid & capacity_ok & (
            analysis.good_touch.violation | analysis.unexcused_good_touch_violation
        )
    )
    return follows, violations


def _variant_rules(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
    discard: discard_semantics.DiscardFacts,
    response: play_semantics.ResponsePriority,
) -> tuple[jax.Array, jax.Array, play_semantics.PlayReasons]:
    """Check play, discard, response, and clue rules for each variant.

    Start with Prompt, Finesse, and clue results. Add ordinary play support and
    violations, then add the actor's known-trash and chop discard results.
    Return these separate rule flags before applying rule priorities.

    Args:
        view: Safe projection with N flattened action/variant rows.
        pre: Aligned action facts and active-row mask.
        analysis: Promise-conditioned clue evidence for these rows.
        discard: Actor-established discard checks broadcast and flattened to N.
        response: Boundary response priority broadcast and flattened to N.

    Returns:
        A tuple containing Follow bits [N, len(RuleKind)], Violation bits of the
        same shape, and existing PlayReasons with boolean [N] fields.
        Rule priority and actor-variant reduction are deferred to _reduce_variants.
    """
    # Collect ordinary convention evidence alongside the shared response
    # decision.
    discard_rules = discard_semantics.discard_rule_facts(discard, False, False)
    is_discard = pre.active & (pre.action_kind == int(hsm_types.ActionKind.DISCARD))
    discard_follow = is_discard & discard_rules.follow_evidence
    discard_violation = is_discard & discard_rules.priority_violation
    rule_follow, rule_violation = _response_rule_bits(view, pre, response)
    clue_follow, clue_violation = _clue_rule_bits(view, pre, analysis)
    rule_follow |= clue_follow
    rule_violation |= clue_violation
    reasons = play_semantics.play_reasons(view, pre.card_id)
    legal_play = pre.active & (pre.action_kind == int(hsm_types.ActionKind.PLAY))
    eligible = legal_play & (pre.card_id >= 0)
    play = eligible & play_semantics.ordinary_play_supported(reasons)
    prompt = eligible & reasons.prompt
    finesse = eligible & reasons.finesse
    play_violation = legal_play & ~(play | prompt | finesse)
    rows = (
        (rule_hierarchy.RuleKind.PLAY_RESPONSE, play, play_violation),
        (rule_hierarchy.RuleKind.DISCARD, discard_follow, discard_violation),
    )
    for rule, follows, violations in rows:
        row = int(rule)
        rule_follow = rule_follow.at[:, row].set(rule_follow[:, row] | follows)
        rule_violation = rule_violation.at[:, row].set(
            rule_violation[:, row] | violations
        )
    return rule_follow, rule_violation, reasons


def _decision_rule_violations(variant_work):
    """Apply side-touch protection without changing independent rule evidence.

    Args:
        variant_work: Rule evidence and conditioned clue facts for each variant.

    Returns:
        Per-variant rule violations that still prevent the action from following.
    """
    # Protection belongs to one interpretation and cannot excuse failed proofs.
    analysis = variant_work.analysis
    excused = (
        analysis.side_bad_save_override
        & ~analysis.unexcused_good_touch_violation
    )

    # Keep the original facts intact for the canonical snapshot and its consumers.
    violations = variant_work.rule_violations
    good_touch = int(rule_hierarchy.RuleKind.GOOD_TOUCH)
    return violations.at[:, good_touch].set(violations[:, good_touch] & ~excused)


def _reduce_variants(
    variant_work: _VariantWork, shape: tuple[int, int, int]
) -> hsm_types.HSMClassification:
    """Combine rule results from the actor's active variants.

    Resolve side-touch protection and combine legitimate reasons within each
    actor variant. Keep Follow when every active actor variant has a reason,
    even if those reasons differ. Keep a Violation when any active actor variant
    establishes an unexcused failure, then suppress both masks on overflow.

    Args:
        variant_work: Rule evidence and safe facts with N flattened rows.
        shape: Tuple (B, A, V) matching that flattening order.

    Returns:
        HSMClassification with boolean [B, A] masks after rule-priority
        reduction. Only active variants belonging to the acting subject
        contribute. Prior overflow or insufficient focused-clue capacity in any
        such variant sets overflow and suppresses both classification masks for
        that action.
    """
    # Resolve protection inside each interpretation before combining actor views.
    batch_size, action_width, _ = shape
    flat_active = variant_work.pre.active & (
        variant_work.pre.view.outer_observer == variant_work.pre.view.subject_player
    )
    active = flat_active.reshape(shape)
    # An action needs a reason in every interpretation, not one rule shared by
    # them all. Apply each interpretation's exceptions before this reduction.
    resolved = rule_hierarchy.reduce_hierarchy(
        variant_work.rule_follows, _decision_rule_violations(variant_work)
    )
    follows = rule_hierarchy.all_actor_variants(
        resolved.follows, variant_work.pre, shape
    )
    violates = jnp.any(active & resolved.violates.reshape(shape), axis=2)
    focused = (
        flat_active
        & (variant_work.pre.action_kind >= int(hsm_types.ActionKind.REVEAL_COLOR))
        & (variant_work.pre.focus_card_id >= 0)
        & jnp.any(variant_work.pre.touched_card_mask, axis=1)
    )
    overflow = flat_active & (
        variant_work.pre.view.capacity_overflow
        | (focused & ~variant_work.analysis.capacity_ok)
    )
    overflow = jnp.any(overflow.reshape(shape), axis=2)
    matrix = (batch_size, action_width)
    return hsm_types.HSMClassification(
        follows.reshape(matrix) & ~overflow,
        violates.reshape(matrix) & ~overflow,
        overflow,
    )


def _boundary_facts(views, clue_context):
    """Complete reusable original-boundary facts for catalogue and selected rules.

    Args:
        views: Solved boundary projections with their original observer rows.
        clue_context: Clue response and Good Touch facts calculated for these views.

    Returns:
        Shared context, subject-established trash, and original response rows.
    """
    # Every caller uses the same subject and response interpretation.
    return _BoundaryFacts(
        clue_context,
        trash_semantics.known_trash_for_subject(views),
        trash_semantics.known_trash_for_subject(views, public_only=True),
        play_semantics.response_priority(views, views.subject_player[:, 0]),
    )


def _classify_projected_actions(
    views: hsm_types.SafeProjection,
    actions: authority_lib.ActionFacts,
    action_ids: jax.Array,
    legal_mask: jax.Array,
    topology: game_topology.Topology,
    context: _BoundaryFacts,
    *,
    actor_only: bool = False,
) -> ClassificationWork:
    """Classify prepared actions before the Early Game discard check.

    Build clue facts, find the actor's discard targets, and check each rule for
    each variant. Combine the actor's variant results and return them with the
    facts needed for the later Early Game check or selected-action update.

    Args:
        views: Solved original boundary projections with leading axes [B, V].
        actions: Public ActionFacts for the requested matrix, leading [B, A].
        action_ids: Standard action IDs [B, A] aligned with actions.
        legal_mask: Boolean [B, A] legal and enabled requested actions.
        topology: Static game geometry matching the boundary.
        context: Prepared Good Touch context and actor-established boundary
            facts.
        actor_only: Whether only actor classifications are needed. When true,
            deactivate non-actor observers and keep one unsplit clue group; this
            work cannot supply receiver children during advancement.

    Returns:
        ClassificationWork with boolean result masks [B, A], flattened variant
        evidence, and false action availability. No Early Game discard gate has
        been applied, and no stored H-group state is changed.
    """
    # Prepare each action once, then combine its observer-safe rule evidence.
    evidence = action_projection.prepare_action_clues(
        views,
        actions,
        legal_mask,
        topology,
        context.clue_context,
        actor_only,
        semantic_group_limit=clue_promises.MAX_SEMANTIC_GROUPS,
    )
    return _complete_action_classification(
        views, *evidence, action_ids, legal_mask, context,
    )


def _complete_action_classification(
    views,
    pre,
    analysis,
    clue_projection,
    value,
    insertion,
    action_ids,
    legal_mask,
    context,
):
    """Complete ordinary rules using clue evidence already proved for this query.

    Args:
        views: Exact original boundary views.
        pre: Prepared action facts and flattened observer rows.
        analysis: Conditioned clue meanings for these exact restrictions.
        clue_projection: Supported prospective meanings and literal support.
        value: Raw Minimum Value before promise conditioning.
        insertion: Immutable validated clue meanings shared with advancement.
        action_ids: Canonical requested IDs.
        legal_mask: Authority legality and request enablement.
        context: Shared Good Touch, trash, and response facts.

    Returns:
        Classification work before the independent Early Game discard gate.
    """
    # Catalogue and selected schedules combine the same independent rule bits.
    variant_limit = views.variant_active.shape[1]
    shape = action_ids.shape + (variant_limit,)
    discard = discard_semantics.discard_facts(
        views, action_ids, legal_mask, context.known_trash_by_card,
        context.known_public_trash_by_card,
    )
    rule_follow, rule_violation, play_reasons = _variant_rules(
        pre.view,
        pre,
        analysis,
        _expand_discard(discard, variant_limit),
        play_semantics.expand_response_priority(context.response, action_ids.shape[1]),
    )
    variants = _VariantWork(
        pre,
        analysis,
        clue_projection,
        rule_follow,
        rule_violation,
        play_reasons,
        insertion,
    )
    return ClassificationWork(
        views,
        variants,
        shape,
        _reduce_variants(variants, shape),
        value,
        discard,
        jnp.zeros((action_ids.shape[0],), dtype=jnp.bool_),
        context.response,
    )


def _qualifying_action(views, actions, ids, legal, topology, context):
    """Find a semantic witness before proving that its complete storage fits.

    Args:
        views: Already solved boundary views shared by both checks.
        actions: One candidate action per game.
        ids: Matching canonical action identifiers.
        legal: Enabled authority-legal candidates.
        topology: Static game geometry.
        context: Shared boundary convention facts.

    Returns:
        Per-game availability after ordinary semantics and exact admission.
    """
    # Keep the actor's complete proof. Only a semantic witness needs the other
    # observers and the final storage check, which cannot repeat that actor work.
    proof = action_projection.prepare_action_clues(
        views, actions, legal, topology, context.clue_context, True,
        semantic_group_limit=clue_promises.MAX_SEMANTIC_GROUPS, check_capacity=False,
    )
    work = _complete_action_classification(views, *proof, ids, legal, context)
    possible = early_game_semantics.actions_available(work)

    def admit():
        """Finish the promising candidate against all required storage evidence.

        Returns:
            Per-game availability after complete observer proof and admission.
        """
        # A failed speculative admission affects only this candidate's availability.
        enabled = legal & possible[:, None]
        complete = action_projection.complete_action_admission(
            views, actions, enabled, topology, context.clue_context, True, proof,
            semantic_group_limit=clue_promises.MAX_SEMANTIC_GROUPS,
        )
        classified = _complete_action_classification(views, *complete, ids, enabled, context)
        return early_game_semantics.actions_available(classified)

    return grounding_batches.run_if_needed(jnp.any(possible), admit, possible)


def _scan_actions_available(
    state: hsm_types.HSMState,
    authority: object,
    topology: game_topology.Topology,
    views: hsm_types.SafeProjection,
    context: _BoundaryFacts,
    enabled: jax.Array,
) -> jax.Array:
    """Find a qualifying play or clue with bounded action temporaries.

    Read the available action IDs and split them into equally sized groups,
    padding the final group with disabled actions. Reuse the boundary views and
    skip further classification once each enabled game has a qualifying action.

    Args:
        state: Persistent convention state for B games at the current boundary.
        authority: Matching game engine state for the batch state supplying
            public legality.
        topology: Static player count, hand size, and action geometry.
        views: Already-solved boundary projections with leading axes [B, V].
        context: Prepared Good Touch context and actor-established boundary
            facts.
        enabled: Boolean [B] games requiring complete alternative inspection.

    Returns:
        Boolean [B] availability; disabled games and padded actions stay false.
    """
    # Reuse solved views while inspecting legal alternatives in small groups.
    ids, actions, legal = authority_lib.alternative_action_facts(
        state, authority, topology
    )
    tile_width = 1
    padding = (-ids.shape[1]) % tile_width

    def action_tiles(value: jax.Array) -> jax.Array:
        """Split one candidate array into equally sized action groups.

        Args:
            value: Candidate array [B, candidates, ...] with the captured action
                width.

        Returns:
            Array [tiles, B, tile_width, ...] with disabled padding at the end.
        """
        # Keep padding aligned with legality as action groups move to the front.
        widths = ((0, 0), (0, padding)) + ((0, 0),) * (value.ndim - 2)
        padded = jnp.pad(value, widths)
        shape = (value.shape[0], -1, tile_width) + value.shape[2:]
        return jnp.moveaxis(padded.reshape(shape), 1, 0)

    candidates = jax.tree.map(action_tiles, (ids, actions, legal & enabled[:, None]))

    def inspect(
        available: jax.Array,
        candidate: tuple[jax.Array, authority_lib.ActionFacts, jax.Array],
    ) -> tuple[jax.Array, None]:
        """Inspect this group only for games still needing a qualifying action.

        Args:
            available: Boolean [B] availability accumulated from previous tiles.
            candidate: Tuple of action IDs [B, tile_width], aligned ActionFacts,
                and boolean legality [B, tile_width].

        Returns:
            Updated availability and no per-group output.
        """
        tile_ids, tile_actions, tile_legal = candidate
        # A found witness completes this game's availability check.
        outstanding = enabled & ~available
        found = grounding_batches.run_if_needed(
            jnp.any(tile_legal & outstanding[:, None]),
            lambda: _qualifying_action(
                views, tile_actions, tile_ids, tile_legal & outstanding[:, None],
                topology, context,
            ),
            jnp.zeros_like(available),
        )
        return available | found, None

    initial = jnp.zeros((ids.shape[0],), dtype=jnp.bool_)
    available, _ = jax.lax.scan(inspect, initial, candidates)
    return available


def _complete_catalogue(
    action_ids: jax.Array, topology: game_topology.Topology
) -> jax.Array:
    """Check whether the query contains every action exactly once.

    Reject queries with the wrong number of actions. Otherwise, sort each game's
    IDs and compare them with the full action-ID range so duplicates or missing
    actions cannot count as complete coverage.

    Args:
        action_ids: Int action IDs [B, A], possibly reordered or repeated.
        topology: Static geometry defining the complete action count.

    Returns:
        Boolean [B] complete-coverage flags. Equal width alone is insufficient;
        duplicated or missing action IDs make the corresponding game false.
    """
    # Check whether the supplied IDs cover every real alternative.
    if action_ids.shape[1] != topology.action_count:
        return jnp.zeros(action_ids.shape[0], dtype=jnp.bool_)
    return jnp.all(
        jnp.sort(action_ids, axis=1) == jnp.arange(topology.action_count),
        axis=1,
    )


def _needs_discard_alternatives(views, discard):
    """Identify opening chop discards requiring complete alternative evidence.

    Args:
        views: Exact boundary views with public Early Game flags.
        discard: Known Trash and chop facts for requested actions.

    Returns:
        Per-game need for a complete play-and-clue availability check.
    """
    # A selected clue or a known-Trash discard never triggers this opening gate.
    rules = discard_semantics.discard_rule_facts(
        discard, views.early_game[:, :1], False
    )
    return jnp.any(rules.needs_alternative, axis=-1)


def _actions_available(
    state: hsm_types.HSMState,
    authority: object,
    action_ids: jax.Array,
    work: ClassificationWork,
    topology: game_topology.Topology,
    context: _BoundaryFacts,
    report_actions_available: bool,
    complete_catalogue: bool,
) -> jax.Array:
    """Find alternatives needed to classify discards or report availability.

    Use the requested action results when they already cover every action. For
    an Early Game chop check or profiler report with an incomplete
    query, scan all plays and clues in the affected games and use that complete
    result.

    Args:
        state: Persistent convention state for B games at the current boundary.
        authority: Matching game engine state supplying public action legality.
        action_ids: Requested canonical action IDs [B, A].
        work: Their ClassificationWork before applying the Early Game discard
            check.
        topology: Static game geometry matching state.
        context: Prepared boundary evidence reusable across alternative actions.
        report_actions_available: Whether profiler evidence requires complete
            availability independently of the phase and queried actions.
        complete_catalogue: Static contract from the profiler-owned canonical
            catalogue with complete, unfiltered authority legality.

    Returns:
        Boolean [B] availability. Complete requested catalogues reuse
        their classifications. Incomplete catalogues trigger a full play/clue
        scan only for games requiring an Early Game chop check or profiler
        evidence; other games retain availability from the requested actions.
    """
    # Reuse complete catalogues before asking the shared alternative scan.
    existing = early_game_semantics.actions_available(work)
    if complete_catalogue:
        return existing
    needs_discard_check = _needs_discard_alternatives(work.views, work.discard)
    needs_complete = report_actions_available | needs_discard_check
    scan = needs_complete & ~_complete_catalogue(action_ids, topology)
    inspected = grounding_batches.run_if_needed(
        jnp.any(scan),
        lambda: _scan_actions_available(
            state, authority, topology, work.views, context, scan
        ),
        jnp.zeros((action_ids.shape[0],), dtype=jnp.bool_),
    )
    return jnp.where(scan, inspected, existing)


def _apply_early_game_check(
    work: ClassificationWork,
    actions_available: jax.Array,
) -> ClassificationWork:
    """Add Early Game violations for blocked chop discards.

    Find non-trash chop discards during Early Game that have a qualifying
    alternative. Set their Early Game violation flags, apply the rule
    priorities again, and keep the alternative facts with the updated result.

    Args:
        work: Classified actions before the Early Game discard check, with shape
            (B, A, V).
        actions_available: Boolean [B] established alternative availability.

    Returns:
        New ClassificationWork containing Early Game violations for non-trash
        chop discards with a qualifying alternative. The check creates
        no Follow evidence. It retains alternatives for diagnostics and leaves
        the input work unchanged.
    """
    # Apply the opening discard rule after ordinary alternatives are known.
    rules = discard_semantics.discard_rule_facts(
        work.discard, work.views.early_game[:, :1], actions_available[:, None]
    )
    active = work.variants.pre.active
    expanded = jnp.broadcast_to(
        rules.early_game_violation[..., None], work.shape
    ).reshape(-1)
    violations = work.variants.rule_violations.at[
        :, int(rule_hierarchy.RuleKind.EARLY_GAME)
    ].set(active & expanded)
    variants = work.variants._replace(rule_violations=violations)
    return work._replace(
        variants=variants,
        result=_reduce_variants(variants, work.shape),
        actions_available=actions_available,
    )


def _classify_action_matrix(
    state: hsm_types.HSMState,
    authority_state: object,
    action_ids: jax.Array,
    legal_mask: jax.Array,
    topology: game_topology.Topology,
    *,
    all_outer: bool = False,
    variant_limit: int = hsm_types.MAX_OBSERVER_VARIANTS,
    report_actions_available: bool = False,
    complete_catalogue: bool = False,
    prepared_boundary: object | None = None,
    project_observer_finesses: bool = False,
) -> ClassificationWork:
    """Read safe player views and classify the requested actions.

    Read action facts and solve the player's possible cards once for the current
    game state. Reuse those views to check the requested actions, inspect any
    needed alternatives, and apply the Early Game discard check.

    Args:
        state: Current HSMState for B games aligned with authority_state.
        authority_state: Batched JAXMARL game engine state at the same boundary.
        action_ids: Int canonical action IDs [B, A].
        legal_mask: Boolean [B, A] legality supplied by the game engine and
            caller-enabled actions.
        topology: Static game geometry matching state and authority_state.
        all_outer: Whether to project every outer observer for selected-state
            advancement. False limits consumption to actor classification.
        variant_limit: Static number of leading observer slots to project, at
            most MAX_OBSERVER_VARIANTS; it must include every relevant live
            slot.
        report_actions_available: Whether profiler evidence needs complete
            availability in addition to classification's alternative checks.
        complete_catalogue: Private static contract for a boundary that owns
            every canonical ID and receives full authority legality.
        prepared_boundary: Optional opaque preparation for these same hands,
            engine boundary, and action IDs, shared with selected refinement.
        project_observer_finesses: Whether to derive separate observer observations.

    Returns:
        ClassificationWork containing final [B, A] masks, shared boundary views,
        flattened action/variant evidence, and action availability. Includes the
        Early Game discard check and overflow suppression without changing
        state.
    """
    # Solve this boundary once so candidate and selected paths share facts.
    if prepared_boundary is None:
        prepared_boundary = authority_lib._prepare_action_boundary_one_game(
            state, authority_state, action_ids, topology
        )
    _, (views, clue_views, actions) = action_projection._project_response_boundary_one_game(
        state, prepared_boundary, all_outer=all_outer,
        variant_limit=variant_limit,
        project_observer_finesses=project_observer_finesses,
    )
    context = _boundary_facts(views, action_projection.boundary_context(
        views, clue_views=clue_views,
    ))
    # A failed boundary proof cannot authorize any action from partial support.
    overflow = context.clue_context.good_touch.capacity_overflow
    views = views.replace(capacity_overflow=(
        views.capacity_overflow | overflow.reshape(views.variant_active.shape)
    ))
    work = action_batches.classify_actions(
        _classify_projected_actions,
        views,
        actions,
        action_ids,
        legal_mask,
        topology,
        context,
        actor_only=not all_outer,
    )
    actions_available = _actions_available(
        state, authority_state, action_ids, work, topology, context,
        report_actions_available, complete_catalogue,
    )
    return _apply_early_game_check(work, actions_available)


def _expand_discard(
    discard: discard_semantics.DiscardFacts, variants: int
) -> discard_semantics.DiscardFacts:
    """Repeat the actor's discard results for every observer variant.

    Add a variant axis to the three per-action discard checks and flatten them
    in game, action, then variant order. Keep the separate table of known trash
    cards in its original shape.

    Args:
        discard: DiscardFacts with boolean action checks [B, A] and Known Trash
            indexed by game, player, and slot.
        variants: Static observer-variant count V.

    Returns:
        DiscardFacts whose three action checks are flattened from [B, A, V] to N
        rows. The known_trash_by_card field is retained without expansion.
    """

    # Carry the actor's discard evidence into each interpretation.
    def expand(value: jax.Array) -> jax.Array:
        """Repeat one discard check for all variants and flatten it.

        Add the captured number of variants as a final axis and repeat the
        action's boolean value along it. Flatten the result in the order used by
        the rule calculations.

        Args:
            value: Boolean per-action check [B, A].

        Returns:
            Boolean [B * A * variants] in game, action, then variant order.
        """
        # Repeat only these small facts in action-and-variant order.
        return jnp.broadcast_to(value[..., None], value.shape + (variants,)).reshape(-1)

    return discard_semantics.DiscardFacts(
        expand(discard.known_trash),
        expand(discard.chop),
        expand(discard.trash_before_chop),
        discard.known_trash_by_card,
    )


def evaluate_actions_profiled(
    state: hsm_types.HSMState,
    authority_state: object,
    action_ids: jax.Array,
    legal_mask: jax.Array,
    topology: game_topology.Topology,
) -> profiler_evidence.ProfiledClassification:
    """Classify actions and return the facts needed by the profiler.

    Run the shared action classifier with discard report details enabled. Build
    the profiler's explanations from that same calculation and return them
    beside the final Follow, Violation, and overflow masks.

    Args:
        state: Current HSMState for B games aligned with authority_state.
        authority_state: Game engine state for the batch state at the same
            pre-action boundary.
        action_ids: Int canonical action IDs [B, A].
        legal_mask: Boolean [B, A] legality supplied by the game engine and
            caller-enabled actions.
        topology: Static game geometry matching the batch.

    Returns:
        ProfiledClassification containing final boolean masks [B, A] and the
        profiler evidence derived from that same calculation. Incomplete queries
        inspect all alternatives for factual action availability. Stored H-group
        state is unchanged.
    """
    # Arbitrary columns retain complete alternative checks even at catalogue width.
    operation = functools.partial(
        _profile_action_matrix_one_game, topology=topology, complete_catalogue=False,
    )
    return batching.map_games(operation, state, authority_state, action_ids, legal_mask)


def evaluate_catalogue_profiled(state, authority_state, legal_mask, *, topology):
    """Own a complete canonical catalogue and its evidence on the shared game map.

    Args:
        state: Current convention memory with leading game dimension.
        authority_state: Matching batched engine boundary.
        legal_mask: Complete unfiltered authority legality [B, action_count].
        topology: Static player, hand, and action geometry.

    Returns:
        Every action's classification and evidence from the same calculation.

    Raises:
        ValueError: The legality array does not cover the complete catalogue.
    """
    # Constructing every ID here establishes completeness independently of width.
    shape = (state.hand_card_ids.shape[0], topology.action_count)
    if legal_mask.shape != shape:
        raise ValueError("the profiler catalogue requires full authority legality")
    action_ids = jnp.broadcast_to(
        jnp.arange(topology.action_count, dtype=jnp.int32), shape,
    )
    operation = functools.partial(
        _profile_action_matrix_one_game, topology=topology, complete_catalogue=True,
    )
    return batching.map_games(operation, state, authority_state, action_ids, legal_mask)


def _profile_action_matrix_one_game(
    state, authority_state, action_ids, legal_mask, *, topology, complete_catalogue,
):
    """Classify and explain one game inside the owning public game map.

    Args:
        state: Convention memory with its singleton game axis.
        authority_state: Matching engine boundary.
        action_ids: Canonical requested actions [1, A].
        legal_mask: Authority and caller-enabled legality [1, A].
        topology: Static player, hand, and action geometry.
        complete_catalogue: Whether the caller owns every canonical action ID.

    Returns:
        Classifications and rich evidence from this same observer-safe proof.
    """
    # Build profiler explanations from the work that classified the actions.
    work = _classify_action_matrix(
        state,
        authority_state,
        action_ids,
        legal_mask,
        topology,
        report_actions_available=True,
        complete_catalogue=complete_catalogue,
        project_observer_finesses=True,
    )
    return profiler_evidence.ProfiledClassification(
        work.result, profiler_evidence.profile_evidence(
            work, authority_lib.literal_clued_slots(authority_state)
        )
    )


@dataclasses.dataclass(frozen=True)
class HSM:
    """Configure H-group action checks and updates.

    Store the player and action layout and the number of Route slots. Game state
    is passed into each method and returned separately; all games in a batch
    must use the same settings.

    Attributes:
        topology: Static player count, hand size, and canonical action geometry.
        route_capacity: Positive static number of compact Route rows per game;
            defaults to 64. Observer variants use MAX_OBSERVER_VARIANTS slots.
    """

    topology: game_topology.Topology
    route_capacity: int = 64

    def initialize(self, authority_state: object) -> hsm_types.HSMState:
        """Create H-group state for a new batch of games.

        Read the reset game engine state and assign the starting Stable Card
        IDs. Keep literal card knowledge, start with empty convention records,
        and enable Early Game with no overflow flags.

        Args:
            authority_state: Reset JAXMARL state with leading game axis B and
                the configured player and hand dimensions. This must be an
                actual reset boundary; prior convention history cannot be
                reconstructed from it.

        Returns:
            Fresh HSMState with one variant per observer, canonical Stable Card
            IDs, literal owner knowledge, empty Routes and Good Touch facts,
            active Early Game, and no capacity overflow. Game engine arrays
            remain unchanged.
        """
        # Derive stable cards and fresh convention memory from the reset
        # boundary.
        return authority_lib.initialize_state(
            authority_state, self.topology, self.route_capacity
        )

    def evaluate_actions(
        self,
        state: hsm_types.HSMState,
        authority_state: object,
        action_ids: jax.Array,
        legal_mask: jax.Array,
    ) -> hsm_types.HSMClassification:
        """Check candidate actions without changing the game state.

        Read the current player views and check each requested action against
        the H-group rules. Combine the actor's variant results and inspect other
        legal actions when an Early Game discard decision needs them.

        Args:
            state: Current HSMState for B games, aligned with authority_state.
            authority_state: Matching batched JAXMARL state at the current
                boundary.
            action_ids: Int canonical action IDs [B, A], where A is fixed for
                the call. Queries may be partial, reordered, or contain
                duplicates.
            legal_mask: Boolean [B, A] legality supplied by the game engine for
                those IDs; false entries disable a query. The caller supplies
                legality for the current actor.

        Returns:
            HSMClassification with boolean [B, A] Follow, Violation, and
            capacity overflow masks. Follow requires all active actor
            interpretations; an established Violation is resolved through the
            rule hierarchy. Overflow suppresses both classifications. Illegal
            actions have all three masks false, and undecided legal actions may
            have neither Follow nor Violation. State and game engine arrays are
            unchanged.
        """
        # Keep evaluation read-only by returning the shared classification
        # result.
        return batching.map_games(
            lambda current, authority, actions, legal: _classify_action_matrix(
                current, authority, actions, legal, self.topology
            ).result,
            state, authority_state, action_ids, legal_mask,
        )

    def step_selected(
        self,
        state: hsm_types.HSMState,
        authority_before: object,
        authority_after: object,
        selected_action_ids: jax.Array,
        selected_legal: jax.Array,
        reset_mask: jax.Array,
    ) -> hsm_types.HSMUpdate:
        """Check real actions and return their updated H-group state.

        Read the supplied before and after game states, classify each selected
        action, and advance its card records and accepted meanings. Replace
        reset games with fresh H-group state, then return that state with the
        action's classification.

        Args:
            state: Pre-action HSMState for B games.
            authority_before: Matching batched pre-action JAXMARL state.
            authority_after: Real post-action state after executing the selected
                actions, including fresh reset buffers wherever reset_mask is
                true.
            selected_action_ids: Int canonical selected action IDs [B].
            selected_legal: Boolean [B] legality supplied by the game engine at
                authority_before.
            reset_mask: Boolean [B] games to initialize from authority_after
                instead of advancing their previous convention state.

        Returns:
            HSMUpdate containing next_state and boolean [B] pre-action Follow,
            Violation, and capacity overflow masks. Failure to store new
            meanings suppresses classification, retains real public/lifecycle
            progress, and sets sticky overflow until reset. Illegal non-reset
            games retain state; reset games receive fresh state, while returned
            classifications still describe the supplied pre-action query. Inputs
            are never mutated.
        """
        # One schedule owns original classification and every restricted proof.
        return batching.map_games(
            functools.partial(selected_actions.step_selected, self),
            state,
            authority_before,
            authority_after,
            selected_action_ids,
            selected_legal,
            reset_mask,
        )
