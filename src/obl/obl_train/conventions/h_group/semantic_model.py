# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Classify Hanabi actions and update H-group state.

Read each player's possible cards, check the H-group rules, and combine the
results from the actor's possible interpretations. Call HSM.initialize at game
reset, evaluate_actions to check candidate actions, and step_selected after the
game engine executes a real action. Use evaluate_actions_profiled to read the
facts used to explain each result. Receive new values without changing inputs.

Use B games, A actions, V observer variants, P players, and H hand slots to read
the array shapes. Store one possible set of hand restrictions and conventions
per player variant. Flatten [B, A, V] in that order into N rows for rule
calculations.
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import action_projection
from obl.obl_train.conventions.h_group import authority as authority_lib
from obl.obl_train.conventions.h_group import batching
from obl.obl_train.conventions.h_group import clue_analysis
from obl.obl_train.conventions.h_group import clue_partitions
from obl.obl_train.conventions.h_group import clue_promises
from obl.obl_train.conventions.h_group import discard_semantics
from obl.obl_train.conventions.h_group import early_game_semantics
from obl.obl_train.conventions.h_group import game_topology
from obl.obl_train.conventions.h_group import good_touch_semantics
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import play_semantics
from obl.obl_train.conventions.h_group import profiler_evidence
from obl.obl_train.conventions.h_group import promise_preparation
from obl.obl_train.conventions.h_group import rule_hierarchy
from obl.obl_train.conventions.h_group import selected_update
from obl.obl_train.conventions.h_group import trash_semantics


class _BoundaryFacts(NamedTuple):
    """Keep shared facts for checking actions in the same game state.

    Keep the Good Touch context, known trash cards, and required Finesse
    responses. Action checks and alternative-action scans read these values
    instead of calculating them again.

    Attributes:
        good_touch: Reusable Good Touch context with B * V flattened rows.
        known_trash_by_card: Boolean [B, P, H] actor-established Known Trash.
        finesse_available: Boolean [B] indicating a required Finesse response in
            any active actor interpretation.
    """

    good_touch: good_touch_semantics.GoodTouchContext
    known_trash_by_card: jax.Array
    finesse_available: jax.Array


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
        good_touch_playable: Boolean [N] eligible plays established by Good
            Touch.
        response_play: Boolean [N] eligible plays with Prompt or Finesse
            support.
    """

    pre: hsm_types.PreAction
    analysis: clue_analysis.ClueAnalysis
    clue_projection: hsm_types.CluePromiseProjection
    rule_follows: jax.Array
    rule_violations: jax.Array
    good_touch_playable: jax.Array
    response_play: jax.Array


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
        alternatives: Boolean [B] qualifying ordinary-alternative and Save
            availability. These are initially false before alternative
            inspection.
        finesse_available: Boolean [B] Finesse availability across actor
            variants.
    """

    views: hsm_types.SafeProjection
    variants: _VariantWork
    shape: tuple[int, int, int]
    result: hsm_types.HSMClassification
    minimum_value: jax.Array
    discard: discard_semantics.DiscardFacts
    alternatives: early_game_semantics.AlternativeMetrics
    finesse_available: jax.Array


def _response_rule_bits(
    view: hsm_types.SafeProjection, pre: hsm_types.PreAction
) -> tuple[jax.Array, jax.Array]:
    """Check whether actions obey required Prompt and Finesse responses.

    Read the ready card notes and find which card the action plays. Mark a
    matching play as following its response rule. Mark other active non-discard
    actions as violations when a Prompt or Finesse response is required.

    Args:
        view: Safe projection with N flattened action/variant rows and ready
            notes.
        pre: Aligned selected-action facts and active-row mask.

    Returns:
        A tuple of boolean Follow and Violation arrays [N, len(RuleKind)]. Only
        Prompt and Finesse response columns are set. Matching plays follow their
        response rule; other active non-discard actions violate a required
        response. Discard priorities are handled separately.
    """
    hands = view.hand_card_ids
    prompt_cards = (hands >= 0) & (view.card_notes.ready_masks[..., 1] != 0)
    finesse_cards = (hands >= 0) & (view.card_notes.ready_masks[..., 2] != 0)
    prompt, finesse = play_semantics.response_priority(view, pre.actor)
    selected = hands == pre.card_id[:, None, None]
    selected_prompt = jnp.any(selected & prompt_cards, axis=(1, 2))
    selected_finesse = jnp.any(selected & finesse_cards, axis=(1, 2))
    is_play = pre.action_kind == int(hsm_types.ActionKind.PLAY)
    is_discard = pre.action_kind == int(hsm_types.ActionKind.DISCARD)
    response_required = pre.active & ~is_discard
    follows, violations = rule_hierarchy.empty_rule_bits(pre.active.shape[0])
    follows = follows.at[:, int(rule_hierarchy.RuleKind.PROMPT_RESPONSE)].set(
        pre.active & prompt & is_play & selected_prompt
    )
    follows = follows.at[:, int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)].set(
        pre.active & finesse & is_play & selected_finesse
    )
    violations = violations.at[
        :, int(rule_hierarchy.RuleKind.PROMPT_RESPONSE)
    ].set(response_required & prompt & ~(is_play & selected_prompt))
    violations = violations.at[
        :, int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
    ].set(response_required & finesse & ~(is_play & selected_finesse))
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
        these bits. Active actor filtering occurs during variant reduction.
    """
    supported = analysis.supported_focus_lanes
    recognized = (
        analysis.direct_play_lanes
        | analysis.connection_lanes
        | analysis.save.valid
    )
    is_clue = pre.action_kind >= int(hsm_types.ActionKind.REVEAL_COLOR)
    focus_valid = (pre.focus_card_id >= 0) & jnp.any(
        pre.touched_card_mask, axis=1
    )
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
    follows, violations = rule_hierarchy.empty_rule_bits(
        view.early_game.shape[0]
    )
    follows = follows.at[:, int(rule_hierarchy.RuleKind.FOCUSED_CLUE)].set(
        focus_follow
    )
    follows = follows.at[:, int(rule_hierarchy.RuleKind.GOOD_TOUCH)].set(
        is_clue & focus_valid & analysis.good_touch_follow & capacity_ok
    )
    follows = follows.at[:, int(rule_hierarchy.RuleKind.SAVE_PRINCIPLE)].set(
        jnp.any(analysis.save.valid, axis=1) & capacity_ok
    )
    violations = violations.at[
        :, int(rule_hierarchy.RuleKind.FOCUSED_CLUE)
    ].set(focus_violation)
    violations = violations.at[:, int(rule_hierarchy.RuleKind.GOOD_TOUCH)].set(
        focus_valid & analysis.good_touch_violation & capacity_ok
    )
    return follows, violations


def _variant_rules(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
    discard: discard_semantics.DiscardFacts,
) -> tuple[jax.Array, ...]:
    """Check play, discard, response, and clue rules for each variant.

    Start with Prompt, Finesse, and clue results. Add ordinary play support and
    violations, then add the actor's known-trash and chop discard results.
    Return these separate rule flags before applying rule priorities.

    Args:
        view: Safe projection with N flattened action/variant rows.
        pre: Aligned action facts and active-row mask.
        analysis: Promise-conditioned clue evidence for these rows.
        discard: Actor-established discard checks broadcast and flattened to N.

    Returns:
        A tuple containing Follow bits [N, len(RuleKind)], Violation bits of the
        same shape, Good Touch playable flags [N], and Prompt-or-Finesse play
        flags [N]. All arrays are boolean. Rule priority and actor-variant
        reduction are deferred to _reduce_variants.
    """
    known_trash, chop = discard.known_trash, discard.chop
    is_discard = pre.active & (
        pre.action_kind == int(hsm_types.ActionKind.DISCARD)
    )
    discard_follow = is_discard & (known_trash | chop)
    discard_violation = is_discard & ~discard.trash_before_chop
    rule_follow, rule_violation = _response_rule_bits(view, pre)
    clue_follow, clue_violation = _clue_rule_bits(view, pre, analysis)
    rule_follow |= clue_follow
    rule_violation |= clue_violation
    reasons = play_semantics.play_reasons(view, pre.card_id)
    legal_play = pre.active & (
        pre.action_kind == int(hsm_types.ActionKind.PLAY)
    )
    eligible = legal_play & (pre.card_id >= 0)
    play = eligible & play_semantics.ordinary_play_supported(reasons)
    good_touch_playable = eligible & reasons.good_touch_playable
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
    return rule_follow, rule_violation, good_touch_playable, prompt | finesse


def _reduce_variants(
    variant_work: _VariantWork, shape: tuple[int, int, int]
) -> hsm_types.HSMClassification:
    """Combine rule results from the actor's active variants.

    Keep Follow only when every active actor variant agrees, and keep a
    Violation when any active actor variant establishes it. Apply the rule
    priorities, then clear both result masks if a relevant variant reports
    insufficient storage.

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
    batch_size, action_width, _ = shape
    flat_active = variant_work.pre.active & (
        variant_work.pre.view.outer_observer
        == variant_work.pre.view.subject_player
    )
    active = flat_active.reshape(shape)
    rules_shape = shape + (len(rule_hierarchy.RuleKind),)
    rule_violations = variant_work.rule_violations.reshape(rules_shape)
    universal = rule_hierarchy.all_actor_variants(
        variant_work.rule_follows, variant_work.pre, shape
    )
    established = jnp.any(active[..., None] & rule_violations, axis=2)
    reduced = rule_hierarchy.reduce_hierarchy(
        universal.reshape(-1, len(rule_hierarchy.RuleKind)),
        established.reshape(-1, len(rule_hierarchy.RuleKind)),
    )
    focused = (
        flat_active
        & (
            variant_work.pre.action_kind
            >= int(hsm_types.ActionKind.REVEAL_COLOR)
        )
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
        reduced.follows.reshape(matrix) & ~overflow,
        reduced.violates.reshape(matrix) & ~overflow,
        overflow,
    )


def _prepare_action_clues(
    views: hsm_types.SafeProjection,
    actions: authority_lib.ActionFacts,
    action_ids: jax.Array,
    legal_mask: jax.Array,
    topology: game_topology.Topology,
    context: _BoundaryFacts,
    actor_only: bool,
) -> tuple[
    hsm_types.PreAction,
    clue_analysis.ClueAnalysis,
    hsm_types.CluePromiseProjection,
    jax.Array,
]:
    """Build action facts and check which clue meanings can fit.

    Repeat the shared Good Touch context across the requested actions and find
    each clue's focus. Calculate Minimum Value before adding new promises, then
    keep the clue meanings that have a valid card assignment under those
    promises.

    Args:
        views: Solved boundary projections with leading axes [B, V].
        actions: Decoded public ActionFacts with leading axes [B, A].
        action_ids: Standard action IDs [B, A] aligned with actions.
        legal_mask: Boolean [B, A] legality supplied by the game engine and
            caller-enabled actions.
        topology: Static game geometry matching views.
        context: Reusable B * V boundary evidence, before action expansion.
        actor_only: Whether to deactivate non-actor observers and retain one
            unsplit clue group, sufficient for read-only actor classification.

    Returns:
        A tuple containing flattened PreAction facts, conditioned ClueAnalysis,
        CluePromiseProjection, and Minimum Value flags [B, A]. The first three
        have N = B * A * V rows; Minimum Value is measured before proposed
        promise conditioning and reduced across actor interpretations.
    """
    shape = action_ids.shape + (views.variant_active.shape[1],)
    action_context = action_projection.expand_action_context(
        context.good_touch, views.variant_active.shape, action_ids.shape[1]
    )
    pre = action_projection.build_pre(views, actions, legal_mask)
    if actor_only:
        pre = pre.replace(
            active=pre.active
            & (pre.view.outer_observer == pre.view.subject_player)
        )
    analysis = clue_analysis.analyze_clue(
        pre.view, pre, topology, action_context
    )
    value = rule_hierarchy.all_actor_variants(
        early_game_semantics.minimum_clue_value(pre, analysis), pre, shape
    )
    analysis, clue_projection = action_projection.condition_action_clues(
        views, pre, analysis, action_ids.shape, actor_only=actor_only
    )
    return pre, analysis, clue_projection, value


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
        evidence, and empty alternative metrics. No Early Game discard gate has
        been applied, and no stored H-group state is changed.
    """
    variant_limit = views.variant_active.shape[1]
    shape = action_ids.shape + (variant_limit,)
    pre, analysis, clue_projection, value = _prepare_action_clues(
        views, actions, action_ids, legal_mask, topology, context, actor_only
    )
    discard = discard_semantics.discard_facts(
        views, action_ids, legal_mask, context.known_trash_by_card
    )
    rule_follow, rule_violation, good_touch_playable, response_play = (
        _variant_rules(
            pre.view, pre, analysis, _expand_discard(discard, variant_limit)
        )
    )
    variants = _VariantWork(
        pre,
        analysis,
        clue_projection,
        rule_follow,
        rule_violation,
        good_touch_playable,
        response_play,
    )
    return ClassificationWork(
        views,
        variants,
        shape,
        _reduce_variants(variants, shape),
        value,
        discard,
        early_game_semantics.empty_alternative_metrics(action_ids.shape[0]),
        context.finesse_available,
    )


def _scan_alternatives(
    state: hsm_types.HSMState,
    authority: object,
    topology: game_topology.Topology,
    views: hsm_types.SafeProjection,
    context: _BoundaryFacts,
    enabled: jax.Array,
) -> early_game_semantics.AlternativeMetrics:
    """Check all legal play and clue alternatives in groups of four.

    Read the available action IDs and split them into equally sized groups,
    padding the final group with disabled actions. Classify each group using the
    same player views and keep whether any following ordinary action or Save is
    available.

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
        AlternativeMetrics with boolean [B] qualifying ordinary-alternative and
        Save availability. Disabled games remain false. A JAX scan visits every
        real play/clue candidate even after a match; padded candidates are
        illegal.
    """
    ids, actions, legal = authority_lib.alternative_action_facts(
        state, authority, topology
    )
    tile_width = 4
    padding = (-ids.shape[1]) % tile_width

    def action_tiles(value: jax.Array) -> jax.Array:
        """Split one candidate array into equally sized action groups.

        Pad the action axis with zeros, reshape it into groups of four, and move
        the group axis to the front. The matching legality array keeps padded
        actions from contributing to the scan.

        Args:
            value: Candidate array [B, candidates, ...] with the captured action
                width.

        Returns:
            Array [tiles, B, tile_width, ...] with zero padding at the end. The
            caller tiles legality alongside values so padded entries cannot
            contribute.
        """
        widths = ((0, 0), (0, padding)) + ((0, 0),) * (value.ndim - 2)
        padded = jnp.pad(value, widths)
        shape = (value.shape[0], -1, tile_width) + value.shape[2:]
        return jnp.moveaxis(padded.reshape(shape), 1, 0)

    candidates = jax.tree.map(
        action_tiles, (ids, actions, legal & enabled[:, None])
    )

    def inspect(
        metrics: early_game_semantics.AlternativeMetrics,
        candidate: tuple[jax.Array, authority_lib.ActionFacts, jax.Array],
    ) -> tuple[early_game_semantics.AlternativeMetrics, None]:
        """Add one action group's alternatives to the running result.

        Classify the group's actions from the actor's views and find its
        following ordinary actions and Saves. Combine those availability flags
        with the flags already found by the scan.

        Args:
            metrics: Boolean [B] availability accumulated from previous tiles.
            candidate: Tuple of action IDs [B, tile_width], aligned ActionFacts,
                and boolean legality [B, tile_width].

        Returns:
            A tuple containing metrics OR-ed with this tile's qualifying
            alternatives and None, since the enclosing JAX scan needs no
            per-tile output.
        """
        tile_ids, tile_actions, tile_legal = candidate
        work = _classify_projected_actions(
            views,
            tile_actions,
            tile_ids,
            tile_legal,
            topology,
            context,
            actor_only=True,
        )
        current = early_game_semantics.summarize_alternatives(work)
        return jax.tree.map(jnp.logical_or, metrics, current), None

    initial = early_game_semantics.empty_alternative_metrics(ids.shape[0])
    metrics, _ = jax.lax.scan(inspect, initial, candidates)
    return metrics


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
    if action_ids.shape[1] != topology.action_count:
        return jnp.zeros(action_ids.shape[0], dtype=jnp.bool_)
    return jnp.all(
        jnp.sort(action_ids, axis=1) == jnp.arange(topology.action_count),
        axis=1,
    )


def _alternative_metrics(
    state: hsm_types.HSMState,
    authority: object,
    action_ids: jax.Array,
    work: ClassificationWork,
    topology: game_topology.Topology,
    context: _BoundaryFacts,
    profile_metrics: bool,
) -> early_game_semantics.AlternativeMetrics:
    """Find any extra alternatives needed to judge requested discards.

    Use the requested action results when they already cover every action. For
    an Early Game chop check or profiler discard report with an incomplete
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
        profile_metrics: Whether legal discard diagnostics also require complete
            Save availability, even outside the Early Game check.

    Returns:
        Boolean [B] alternative metrics. Complete requested catalogues reuse
        their classifications. Incomplete catalogues trigger a full play/clue
        scan only for games requiring an Early Game chop check or profiler
        discard metrics; other games retain metrics from the requested actions.
    """
    first_chop = work.discard.chop & ~work.discard.known_trash
    required = work.views.early_game[:, 0] & jnp.any(first_chop, axis=1)
    pre = work.variants.pre
    legal_discard = pre.active & (
        pre.action_kind == int(hsm_types.ActionKind.DISCARD)
    )
    required |= profile_metrics & jnp.any(
        legal_discard.reshape(work.shape), axis=(1, 2)
    )
    scan = required & ~_complete_catalogue(action_ids, topology)
    existing = early_game_semantics.summarize_alternatives(work)
    inspected = jax.lax.cond(
        jnp.any(scan),
        lambda: _scan_alternatives(
            state, authority, topology, work.views, context, scan
        ),
        lambda: early_game_semantics.empty_alternative_metrics(
            action_ids.shape[0]
        ),
    )
    return jax.tree.map(
        lambda old, new: jnp.where(scan, new, old), existing, inspected
    )


def _apply_early_game_check(
    work: ClassificationWork,
    alternatives: early_game_semantics.AlternativeMetrics,
) -> ClassificationWork:
    """Add Early Game violations for blocked chop discards.

    Find non-trash chop discards during Early Game that have a qualifying
    ordinary alternative. Set their Early Game violation flags, apply the rule
    priorities again, and keep the alternative facts with the updated result.

    Args:
        work: Classified actions before the Early Game discard check, with shape
            (B, A, V).
        alternatives: Boolean [B] established alternative availability.

    Returns:
        New ClassificationWork containing Early Game violations for non-trash
        chop discards with a qualifying ordinary alternative. The check creates
        no Follow evidence. It retains alternatives for diagnostics and leaves
        the input work unchanged.
    """
    blocked = (
        work.discard.chop
        & ~work.discard.known_trash
        & work.views.early_game[:, :1]
        & alternatives.qualifying_alternative[:, None]
    )
    active = work.variants.pre.active
    expanded = jnp.broadcast_to(blocked[..., None], work.shape).reshape(-1)
    violations = work.variants.rule_violations.at[
        :, int(rule_hierarchy.RuleKind.EARLY_GAME)
    ].set(active & expanded)
    variants = work.variants._replace(rule_violations=violations)
    return work._replace(
        variants=variants,
        result=_reduce_variants(variants, work.shape),
        alternatives=alternatives,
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
    profile_metrics: bool = False,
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
        profile_metrics: Whether discard diagnostics need complete Save
            availability in addition to classification's alternative checks.

    Returns:
        ClassificationWork containing final [B, A] masks, shared boundary views,
        flattened action/variant evidence, and alternative metrics. Includes the
        Early Game discard check and overflow suppression without changing
        state.
    """
    views, actions = authority_lib.project_safe_actions(
        state,
        authority_state,
        action_ids,
        topology,
        all_outer=all_outer,
        variant_limit=variant_limit,
    )
    context = _BoundaryFacts(
        action_projection.boundary_context(views),
        trash_semantics.known_trash_for_subject(views),
        early_game_semantics.finesse_available(views),
    )
    work = _classify_projected_actions(
        views,
        actions,
        action_ids,
        legal_mask,
        topology,
        context,
        actor_only=not all_outer,
    )
    alternatives = _alternative_metrics(
        state,
        authority_state,
        action_ids,
        work,
        topology,
        context,
        profile_metrics,
    )
    return _apply_early_game_check(work, alternatives)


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
        return jnp.broadcast_to(
            value[..., None], value.shape + (variants,)
        ).reshape(-1)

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
        profiler evidence derived from that same calculation. Legal discard
        queries also inspect Save availability when needed for diagnostics.
        Stored H-group state is unchanged.
    """
    work = _classify_action_matrix(
        state,
        authority_state,
        action_ids,
        legal_mask,
        topology,
        profile_metrics=True,
    )
    return profiler_evidence.ProfiledClassification(
        work.result, profiler_evidence.profile_evidence(work)
    )


def _conditional_clue_work(
    state: hsm_types.HSMState,
    authority: object,
    action_ids: jax.Array,
    legal: jax.Array,
    work: ClassificationWork,
    topology: game_topology.Topology,
    *,
    prepared_promises: promise_preparation.PreparedPromises | None = None,
) -> ClassificationWork:
    """Recheck guarded clue meanings using the original giver's trust.

    Read fresh player views from the supplied hand restrictions and recalculate
    the clue's possible meanings. Test those meanings using the original Good
    Touch trust flags, then replace the clue facts while keeping the original
    action classification.

    Args:
        state: Scratch or refined HSMState with the guards to validate.
        authority: Original batched pre-action game engine state for B games.
        action_ids: Int selected action IDs [B], one action per game.
        legal: Boolean [B] enabled selected actions.
        work: Original all-observer ClassificationWork with action width one.
            Its giver trust remains authoritative after guard conditioning.
        topology: Static geometry matching state and authority.
        prepared_promises: Optional guard-independent raw constraints prepared
            from this state's unchanged record bank. Omit after changing that
            bank or allocating children.

    Returns:
        ClassificationWork with refreshed views, PreAction, clue analysis, and
        promise projection. Original action results and other rule evidence are
        retained; this function validates conditional meanings without granting
        new giver acceptance or reclassifying the selected action.
    """
    views, actions = authority_lib.project_safe_actions(
        state,
        authority,
        action_ids[:, None],
        topology,
        all_outer=True,
        prepared_promises=prepared_promises,
    )
    pre = action_projection.build_pre(views, actions, legal[:, None])

    grounding = action_projection.action_grounding(
        views, pre, action_ids[:, None].shape
    )
    context = good_touch_semantics.good_touch_context(
        pre.view.replace(grounding=grounding),
        pre,
        variant_count=views.variant_active.shape[1],
    )
    analysis = clue_analysis.analyze_clue(pre.view, pre, topology, context)
    trusted = work.variants.clue_projection.good_touch_trusted
    projection = clue_promises.project_clue_promises(
        pre, analysis, grounding, trusted
    )
    analysis = clue_promises.condition_clue_analysis(analysis, projection)
    variants = work.variants._replace(
        pre=pre, analysis=analysis, clue_projection=projection
    )
    return work._replace(views=views, variants=variants)


def _conditional_meanings_valid(
    state: hsm_types.HSMState,
    *,
    authority: object,
    action_ids: jax.Array,
    legal: jax.Array,
    work: ClassificationWork,
    topology: game_topology.Topology,
    prepared_promises: promise_preparation.PreparedPromises | None = None,
) -> jax.Array:
    """Check whether each restricted variant keeps a clue meaning.

    Recalculate the clue promises for the supplied state and reshape their valid
    groups by game and variant. Return true for a variant when at least one
    meaning group has a valid card assignment.

    Args:
        state: Scratch HSMState containing the observer guards to validate.
        authority: Original batched pre-action game engine state for B games.
        action_ids: Int selected action IDs [B].
        legal: Boolean [B] enabled selected actions.
        work: Original all-observer ClassificationWork with action width one.
        topology: Static game geometry matching the boundary.
        prepared_promises: Optional raw constraints prepared from the unchanged
            record bank, reusable across guard-only scratch states.

    Returns:
        Boolean [B, MAX_OBSERVER_VARIANTS] indicating at least one feasible
        semantic clue group in each observer row. Original giver acceptance is
        retained while evaluating the guarded meanings.
    """
    conditional = _conditional_clue_work(
        state,
        authority,
        action_ids,
        legal,
        work,
        topology,
        prepared_promises=prepared_promises,
    )
    valid = conditional.variants.clue_projection.valid.reshape(
        state.variant_outer.shape + (-1,)
    )
    return jnp.any(valid, axis=-1)


def _conditional_meaning_valid(
    state: hsm_types.HSMState,
    parents: jax.Array,
    guards: jax.Array,
    selected: jax.Array,
    *,
    evaluate_all: Callable,
) -> jax.Array:
    """Check selected hand restrictions against all existing variants.

    Apply each selected restriction to every variant belonging to that same
    player in a temporary state. Evaluate all clue meanings in that state, then
    return the results for the selected parent rows.

    Args:
        state: Original HSMState before allocating conditional children.
        parents: Int original variant indices [B, P], one per outer observer;
            inactive columns may use an out-of-range sentinel.
        guards: Packed terminal observer-hand restrictions [B, P, H].
        selected: Boolean [B, P] terminals to validate. Selected parent indices
            must be valid and belong to distinct outer observers.
        evaluate_all: Callable(scratch_state) -> bool[B, MAX_OBSERVER_VARIANTS]
            performing complete conditional-meaning validation.

    Returns:
        Boolean [B, P] selected-terminal validity. Each selected guard
        constrains every original variant of its outer observer in a scratch
        state, so same-observer alternatives remain available during the proof.
        Unselected columns are false and the original state is unchanged.
    """
    batch = jnp.arange(state.variant_outer.shape[0])[:, None]
    parents = jnp.clip(parents, 0, state.variant_outer.shape[1] - 1)
    outer = state.variant_outer[batch, parents]
    same_outer = state.variant_outer[:, :, None] == outer[:, None]
    applies = same_outer & selected[:, None] & (outer[:, None] >= 0)
    restrictions = jnp.bitwise_and.reduce(
        jnp.where(
            applies[..., None], guards[:, None], hsm_types.FULL_IDENTITY_MASK
        ),
        axis=2,
    )
    conditioned = state.replace(
        variant_guard_masks=state.variant_guard_masks
        & restrictions.astype(jnp.uint32)
    )
    return evaluate_all(conditioned)[batch, parents] & selected


def _prepare_conditional_meaning(
    state: hsm_types.HSMState, *, evaluate_all: Callable
) -> Callable:
    """Prepare shared promise data for checking many hand restrictions.

    Read the promises from the unchanged card and Route records once. Return a
    function that reuses those promises when it checks temporary states with
    different hand restrictions.

    Args:
        state: Selected-clue HSMState before allocating any children.
        evaluate_all: Callable(state, prepared_promises=...) returning boolean
            validity [B, MAX_OBSERVER_VARIANTS] for every observer row.

    Returns:
        A callable(state, parents, guards, selected) -> bool[B, P] matching
        _conditional_meaning_valid. It reuses guard-independent constraints from
        this record bank and must only receive scratch states that change
        guards. Packed children and final projections require fresh constraints.
    """
    prepared = promise_preparation.prepare_promises(
        state, state.variant_outer.shape[1]
    )
    evaluate = functools.partial(evaluate_all, prepared_promises=prepared)
    return functools.partial(_conditional_meaning_valid, evaluate_all=evaluate)


def _refine_selected_clue(
    state: hsm_types.HSMState,
    authority: object,
    action_ids: jax.Array,
    legal: jax.Array,
    work: ClassificationWork,
    topology: game_topology.Topology,
) -> tuple[hsm_types.HSMState, ClassificationWork, jax.Array]:
    """Split hand restrictions after the giver accepts a clue.

    Keep the new literal clue knowledge and remove impossible old variants. Plan
    conditional child variants only for accepted following clues, restore the
    original state where they do not fit, and recheck successful new variants.

    Args:
        state: Original pre-action HSMState for B games.
        authority: Matching batched pre-action game engine state.
        action_ids: Int selected action IDs [B].
        legal: Boolean [B] accepted, non-reset selected actions.
        work: Original all-observer ClassificationWork with action width one.
        topology: Static game geometry matching the batch.

    Returns:
        A tuple containing refined state, conditional ClassificationWork, and
        boolean allocation failures [B]. Literal conditioning and stale-frame
        reclamation precede refinement. Successful changed games are reprojected
        with original giver trust; failed games retain their original state.
    """
    evaluate_all = functools.partial(
        _conditional_meanings_valid,
        authority=authority,
        action_ids=action_ids,
        legal=legal,
        work=work,
        topology=topology,
    )
    refined, changed = clue_partitions.refine_clue_variants(
        selected_update.prepare_selected_clue_state(state, work, legal),
        work.views,
        work.variants.pre,
        work.variants.analysis,
        legal & work.result.follows[:, 0],
        work.variants.clue_projection,
        functools.partial(
            _prepare_conditional_meaning, evaluate_all=evaluate_all
        ),
        evaluate_all,
    )
    failed = refined.capacity_overflow & ~state.capacity_overflow
    refined = batching.select_lanes(~failed, refined, state)
    conditional = jax.lax.cond(
        jnp.any(changed & ~failed),
        lambda: _conditional_clue_work(
            refined, authority, action_ids, legal, work, topology
        ),
        lambda: work,
    )
    return refined, conditional._replace(shape=work.shape), failed


def _advance_conditional_meanings(
    state: hsm_types.HSMState,
    authority: object,
    actions: jax.Array,
    work: ClassificationWork,
    transition: object,
    topology: game_topology.Topology,
) -> tuple[hsm_types.HSMState, jax.Array, jax.Array]:
    """Add selected meanings and undo partial additions on overflow.

    Refine any conditional clue variants, then advance existing Routes and add
    accepted meanings. If either addition fails, use the original state to
    retain only the real Route and Early Game progress, and set the overflow
    flag.

    Args:
        state: Original pre-action HSMState for B games.
        authority: Matching batched pre-action game engine state.
        actions: Int selected action IDs [B].
        work: Original all-observer ClassificationWork with action width one.
        transition: PublicTransition describing the real selected result; its
            accepted mask excludes illegal actions and reset lanes.
        topology: Static game geometry matching the batch.

    Returns:
        A tuple containing the advanced H-group state, int actor seats [B], and
        boolean failures [B]. Failure rolls back all new clue allocations while
        retaining Route lifecycle changes and public Early Game progress, and
        sets sticky overflow. Stable hand-registry advancement happens later.
    """
    refined, conditional, failed = _refine_selected_clue(
        state, authority, actions, transition.accepted, work, topology
    )
    semantic, actor, allocation_failed = (
        selected_update.advance_selected_meanings(
            refined, conditional, transition, topology, work.shape[2]
        )
    )
    failed |= allocation_failed

    def rollback() -> hsm_types.HSMState:
        """Keep real progress in games whose new meanings did not fit.

        Advance the existing Routes and Early Game facts again from the original
        state. Use that result for failed games and keep the completed semantic
        update for successful games.

        Returns:
            A new HSMState selecting lifecycle-only advancement for captured
            failed games and the completed semantic result for successful games.
            The original state supplies the lifecycle baseline, avoiding partial
            writes.
        """
        lifecycle, _ = selected_update.selected_lifecycle(
            state, work, transition
        )
        return batching.select_lanes(~failed, semantic, lifecycle)

    semantic = jax.lax.cond(
        jnp.any(failed), rollback, lambda: semantic
    ).replace(capacity_overflow=state.capacity_overflow | failed)
    return semantic, actor, failed


def _step_selected(
    machine: HSM,
    state: hsm_types.HSMState,
    authority_before: object,
    authority_after: object,
    selected_action_ids: jax.Array,
    selected_legal: jax.Array,
    reset_mask: jax.Array,
) -> hsm_types.HSMUpdate:
    """Classify a real selected action and update its H-group state.

    Classify the action against the old game state, read its actual public
    result, and update the accepted meanings. Then update card IDs and hand
    positions, apply any resets, and return the old-state classification with
    the new state.

    Args:
        machine: Immutable HSM configuration matching state and game engine
            arrays.
        state: Original pre-action HSMState for B games.
        authority_before: Matching batched pre-action game engine state.
        authority_after: Real post-action game engine state, including reset
            states.
        selected_action_ids: Int canonical selected action IDs [B].
        selected_legal: Boolean [B] legality supplied by the game engine for
            selected actions.
        reset_mask: Boolean [B] games initialized from authority_after instead
            of advancing their old convention state.

    Returns:
        HSMUpdate containing next_state and boolean [B] pre-action Follow,
        Violation, and overflow masks. Allocation failure suppresses both
        classifications and preserves real lifecycle progress. Illegal non-reset
        games retain their prior state; reset games receive fresh bounded state.
    """
    work = _classify_action_matrix(
        state,
        authority_before,
        selected_action_ids[:, None],
        selected_legal[:, None],
        machine.topology,
        all_outer=True,
    )
    transition = authority_lib.project_public_transition(
        state,
        authority_before,
        authority_after,
        selected_action_ids,
        selected_legal & ~reset_mask,
        machine.topology,
    )
    semantic, actor, allocation_failed = _advance_conditional_meanings(
        state,
        authority_before,
        selected_action_ids,
        work,
        transition,
        machine.topology,
    )
    next_state = selected_update.advance_selected_registry(
        machine,
        state,
        semantic,
        transition,
        actor,
        selected_legal,
        reset_mask,
        authority_after,
    )
    overflow = work.result.capacity_overflow[:, 0] | allocation_failed
    return hsm_types.HSMUpdate(
        next_state,
        work.result.follows[:, 0] & ~overflow,
        work.result.violations[:, 0] & ~overflow,
        overflow,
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
        return _classify_action_matrix(
            state, authority_state, action_ids, legal_mask, self.topology
        ).result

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
        return _step_selected(
            self,
            state,
            authority_before,
            authority_after,
            selected_action_ids,
            selected_legal,
            reset_mask,
        )
