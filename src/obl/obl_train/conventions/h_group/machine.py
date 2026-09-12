"""Bounded observer-relative H-Group Semantic Model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .authority import (
    _ActionFacts,
    _alternative_action_facts,
    _initialize_state,
    _project_public_transition,
    _project_safe_actions,
)
from .action_projection import (
    _build_pre,
    _condition_action_clues,
    action_grounding,
    boundary_context,
    expand_action_context,
)
from .clue_analysis import ClueAnalysis, analyze_clue
from .clue_partitions import refine_clue_variants
from .clue_update import condition_clue_analysis, project_clue_promises
from .discard_semantics import DiscardFacts, discard_facts
from .early_game_semantics import (
    AlternativeMetrics,
    empty_alternative_metrics,
    finesse_available,
    minimum_clue_value,
    summarize_alternatives,
)
from .good_touch_semantics import GoodTouchContext, good_touch_context
from .hierarchy import RuleKind, all_actor_variants, empty_rule_bits, reduce_hierarchy
from .play_semantics import ordinary_play_supported, play_reasons, response_priority

# Preserve the existing card-note projection import used by boundary checks.
from .profile_evidence import _profile_card_notes  # noqa: F401
from .profile_evidence import _profile_evidence, _ProfiledClassification
from .promise_preparation import PreparedPromises, prepare_promises
from .selected_update import (
    _advance_selected_meanings,
    _advance_selected_registry,
    _prepare_selected_clue_state,
    _select_lanes,
    _selected_lifecycle,
)
from .topology import Topology
from .trash_semantics import known_trash_for_subject
from .types import (
    FULL_IDENTITY_MASK,
    MAX_OBSERVER_VARIANTS,
    ActionKind,
    HSMClassification,
    HSMState,
    HSMUpdate,
    _CluePromiseProjection,
    _PreAction,
    _SafeProjection,
)


class _BoundaryFacts(NamedTuple):
    """Action-independent clue context and actor facts shared by candidate passes."""

    good_touch: GoodTouchContext
    known_trash_by_card: jax.Array
    finesse_available: jax.Array


class _VariantWork(NamedTuple):
    """Per-variant evidence retained from one action catalogue."""

    pre: _PreAction
    analysis: ClueAnalysis
    clue_projection: _CluePromiseProjection
    rule_follows: jax.Array
    rule_violations: jax.Array
    good_touch_playable: jax.Array
    response_play: jax.Array


class _ClassificationWork(NamedTuple):
    """Grounded views, action work, and hierarchy-resolved result."""

    views: _SafeProjection
    variants: _VariantWork
    shape: tuple[int, int, int]
    result: HSMClassification
    minimum_value: jax.Array
    discard: DiscardFacts
    alternatives: AlternativeMetrics
    finesse_available: jax.Array


def _response_rule_bits(
    view: _SafeProjection, pre: _PreAction
) -> tuple[jax.Array, jax.Array]:
    """Apply Prompt/Finesse response requirements to plays and clues."""

    hands = view.hand_card_ids
    prompt_cards = (hands >= 0) & (view.card_notes.ready_masks[..., 1] != 0)
    finesse_cards = (hands >= 0) & (view.card_notes.ready_masks[..., 2] != 0)
    prompt, finesse = response_priority(view, pre.actor)
    selected = hands == pre.card_id[:, None, None]
    selected_prompt = jnp.any(selected & prompt_cards, axis=(1, 2))
    selected_finesse = jnp.any(selected & finesse_cards, axis=(1, 2))
    is_play = pre.action_kind == int(ActionKind.PLAY)
    is_discard = pre.action_kind == int(ActionKind.DISCARD)
    response_required = pre.active & ~is_discard
    follows, violations = empty_rule_bits(pre.active.shape[0])
    follows = follows.at[:, int(RuleKind.PROMPT_RESPONSE)].set(
        pre.active & prompt & is_play & selected_prompt
    )
    follows = follows.at[:, int(RuleKind.FINESSE_RESPONSE)].set(
        pre.active & finesse & is_play & selected_finesse
    )
    violations = violations.at[:, int(RuleKind.PROMPT_RESPONSE)].set(
        response_required & prompt & ~(is_play & selected_prompt)
    )
    violations = violations.at[:, int(RuleKind.FINESSE_RESPONSE)].set(
        response_required & finesse & ~(is_play & selected_finesse)
    )
    return follows, violations


def _clue_rule_bits(
    view: _SafeProjection, pre: _PreAction, analysis: ClueAnalysis
) -> tuple[jax.Array, jax.Array]:
    """Emit independent Focused-Clue, Good-Touch, and Save evidence."""

    supported = analysis.supported_focus_lanes
    recognized = (
        analysis.direct_play_lanes | analysis.connection_lanes | analysis.save.valid
    )
    is_clue = pre.action_kind >= int(ActionKind.REVEAL_COLOR)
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
    follows, violations = empty_rule_bits(view.early_game.shape[0])
    follows = follows.at[:, int(RuleKind.FOCUSED_CLUE)].set(focus_follow)
    follows = follows.at[:, int(RuleKind.GOOD_TOUCH)].set(
        is_clue & focus_valid & analysis.effective_gtp_follow & capacity_ok
    )
    follows = follows.at[:, int(RuleKind.SAVE_PRINCIPLE)].set(
        jnp.any(analysis.save.valid, axis=1) & capacity_ok
    )
    violations = violations.at[:, int(RuleKind.FOCUSED_CLUE)].set(focus_violation)
    violations = violations.at[:, int(RuleKind.GOOD_TOUCH)].set(
        focus_valid & analysis.effective_gtp_violation & capacity_ok
    )
    return follows, violations


def _variant_rules(
    view: _SafeProjection,
    pre: _PreAction,
    analysis: ClueAnalysis,
    discard: DiscardFacts,
) -> tuple[jax.Array, ...]:
    """Collect rule evidence independently for every safe variant."""

    known_trash, chop = discard.known_trash, discard.chop
    is_discard = pre.active & (pre.action_kind == int(ActionKind.DISCARD))
    discard_follow = is_discard & (known_trash | chop)
    discard_violation = is_discard & ~discard.trash_before_chop
    rule_follow, rule_violation = _response_rule_bits(view, pre)
    clue_follow, clue_violation = _clue_rule_bits(view, pre, analysis)
    rule_follow |= clue_follow
    rule_violation |= clue_violation
    reasons = play_reasons(view, pre.card_id)
    legal_play = pre.active & (pre.action_kind == int(ActionKind.PLAY))
    eligible = legal_play & (pre.card_id >= 0)
    play = eligible & ordinary_play_supported(reasons)
    good_touch_playable = eligible & reasons.good_touch_playable
    prompt = eligible & reasons.prompt
    finesse = eligible & reasons.finesse
    play_violation = legal_play & ~(play | prompt | finesse)
    rows = (
        (RuleKind.PLAY_RESPONSE, play, play_violation),
        (RuleKind.DISCARD, discard_follow, discard_violation),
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
) -> HSMClassification:
    """Apply universal Follow and any-established-Violation reduction."""

    batch_size, action_width, variants = shape
    flat_active = variant_work.pre.active & (
        variant_work.pre.view.outer_observer == variant_work.pre.view.subject_player
    )
    active = flat_active.reshape(shape)
    rules_shape = shape + (len(RuleKind),)
    rule_violations = variant_work.rule_violations.reshape(rules_shape)
    universal = all_actor_variants(variant_work.rule_follows, variant_work.pre, shape)
    established = jnp.any(active[..., None] & rule_violations, axis=2)
    reduced = reduce_hierarchy(
        universal.reshape(-1, len(RuleKind)),
        established.reshape(-1, len(RuleKind)),
    )
    focused = (
        flat_active
        & (variant_work.pre.action_kind >= int(ActionKind.REVEAL_COLOR))
        & (variant_work.pre.focus_card_id >= 0)
        & jnp.any(variant_work.pre.touched_card_mask, axis=1)
    )
    overflow = flat_active & (
        variant_work.pre.view.capacity_overflow
        | (focused & ~variant_work.analysis.capacity_ok)
    )
    overflow = jnp.any(overflow.reshape(shape), axis=2)
    matrix = (batch_size, action_width)
    return HSMClassification(
        reduced.follows.reshape(matrix) & ~overflow,
        reduced.violates.reshape(matrix) & ~overflow,
        overflow,
    )


def _classify_projected_actions(
    views: _SafeProjection,
    actions: _ActionFacts,
    action_ids: jax.Array,
    legal_mask: jax.Array,
    topology: Topology,
    context: _BoundaryFacts,
    *,
    actor_only: bool = False,
) -> _ClassificationWork:
    """Classify prepared actions once, without requesting Early Game alternatives.

    Args:
        views: Already-solved native boundary views.
        actions: Public facts for the requested action matrix.
        action_ids: Game-by-action identifiers.
        legal_mask: Legal and enabled rows in the requested action matrix.
        topology: Static game geometry.
        context: Prepared Good Touch context and native actor facts.
        actor_only: Whether only actor classifications, without receiver children,
            are consumed. Legal clues then need one unsplit meaning group.

    Returns:
        Canonical action facts and classification before the Early Game gate.
    """

    variant_limit = views.variant_active.shape[1]
    shape = action_ids.shape + (variant_limit,)
    action_context = expand_action_context(
        context.good_touch, views.variant_active.shape, action_ids.shape[1]
    )
    pre = _build_pre(views, actions, legal_mask)
    if actor_only:
        pre = pre.replace(
            active=pre.active & (pre.view.outer_observer == pre.view.subject_player)
        )
    analysis = analyze_clue(pre.view, pre, topology, action_context)
    value = all_actor_variants(minimum_clue_value(pre, analysis), pre, shape)
    analysis, clue_projection = _condition_action_clues(
        views, pre, analysis, action_ids.shape, actor_only=actor_only
    )
    discard = discard_facts(views, action_ids, legal_mask, context.known_trash_by_card)
    rule_follow, rule_violation, good_touch_playable, response_play = _variant_rules(
        pre.view, pre, analysis, _expand_discard(discard, variant_limit)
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
    return _ClassificationWork(
        views,
        variants,
        shape,
        _reduce_variants(variants, shape),
        value,
        discard,
        empty_alternative_metrics(action_ids.shape[0]),
        context.finesse_available,
    )


def _scan_alternatives(
    state: HSMState,
    authority: object,
    topology: Topology,
    views: _SafeProjection,
    context: _BoundaryFacts,
    enabled: jax.Array,
) -> AlternativeMetrics:
    """Inspect every alternative in fixed tiles through the canonical classifier.

    Args:
        state: Persistent convention state for the boundary.
        authority: Public game state supplying legal action geometry.
        topology: Static game geometry.
        views: Already-solved native boundary views.
        context: Prepared Good Touch context and native actor facts.
        enabled: Games requiring alternative inspection.

    Returns:
        Availability metrics from all candidates; padded actions are illegal and
        every real action is visited even after an alternative is found.
    """

    ids, actions, legal = _alternative_action_facts(state, authority, topology)
    tile_width = 4
    padding = (-ids.shape[1]) % tile_width

    def action_tiles(value: jax.Array) -> jax.Array:
        """Pad candidate fields and expose equal fixed-width action tiles."""
        widths = ((0, 0), (0, padding)) + ((0, 0),) * (value.ndim - 2)
        padded = jnp.pad(value, widths)
        shape = (value.shape[0], -1, tile_width) + value.shape[2:]
        return jnp.moveaxis(padded.reshape(shape), 1, 0)

    candidates = jax.tree.map(action_tiles, (ids, actions, legal & enabled[:, None]))

    def inspect(
        metrics: AlternativeMetrics,
        candidate: tuple[jax.Array, _ActionFacts, jax.Array],
    ) -> tuple[AlternativeMetrics, None]:
        """Summarize every action tile after its normal actor-variant reduction."""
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
        current = summarize_alternatives(work)
        return jax.tree.map(jnp.logical_or, metrics, current), None

    initial = empty_alternative_metrics(ids.shape[0])
    metrics, _ = jax.lax.scan(inspect, initial, candidates)
    return metrics


def _complete_catalogue(action_ids: jax.Array, topology: Topology) -> jax.Array:
    """Recognize complete candidate coverage rather than assuming it from width.

    Args:
        action_ids: Game-by-action identifiers, possibly reordered or repeated.
        topology: Static game geometry defining the complete action set.

    Returns:
        Whether each game includes every action exactly once.
    """

    if action_ids.shape[1] != topology.action_count:
        return jnp.zeros(action_ids.shape[0], dtype=jnp.bool_)
    return jnp.all(
        jnp.sort(action_ids, axis=1) == jnp.arange(topology.action_count), axis=1
    )


def _alternative_metrics(
    state: HSMState,
    authority: object,
    action_ids: jax.Array,
    work: _ClassificationWork,
    topology: Topology,
    context: _BoundaryFacts,
    profile_metrics: bool,
) -> AlternativeMetrics:
    """Reuse complete catalogues and inspect narrower queries only when needed.

    Args:
        state: Persistent convention state for the boundary.
        authority: Public game state supplying legal action geometry.
        action_ids: Requested game-by-action identifiers.
        work: Their canonical classifications before the Early Game gate.
        topology: Static game geometry.
        context: Prepared Good Touch context and native actor facts.
        profile_metrics: Whether discard diagnostics require Save availability.

    Returns:
        Availability from existing catalogue facts or one conditional scan.
    """

    first_chop = work.discard.chop & ~work.discard.known_trash
    required = work.views.early_game[:, 0] & jnp.any(first_chop, axis=1)
    pre = work.variants.pre
    legal_discard = pre.active & (pre.action_kind == int(ActionKind.DISCARD))
    required |= profile_metrics & jnp.any(
        legal_discard.reshape(work.shape), axis=(1, 2)
    )
    scan = required & ~_complete_catalogue(action_ids, topology)
    existing = summarize_alternatives(work)
    inspected = jax.lax.cond(
        jnp.any(scan),
        lambda: _scan_alternatives(
            state, authority, topology, work.views, context, scan
        ),
        lambda: empty_alternative_metrics(action_ids.shape[0]),
    )
    return jax.tree.map(lambda old, new: jnp.where(scan, new, old), existing, inspected)


def _apply_early_game_check(
    work: _ClassificationWork, alternatives: AlternativeMetrics
) -> _ClassificationWork:
    """Apply the discard gate without giving checks their own positive support.

    Args:
        work: Canonical action facts before the Early Game gate.
        alternatives: Established alternative availability for each game.

    Returns:
        Classification with Early Game discard violations and diagnostic facts.
    """

    blocked = (
        work.discard.chop
        & ~work.discard.known_trash
        & work.views.early_game[:, :1]
        & alternatives.qualifying_alternative[:, None]
    )
    active = work.variants.pre.active
    expanded = jnp.broadcast_to(blocked[..., None], work.shape).reshape(-1)
    violations = work.variants.rule_violations.at[:, int(RuleKind.EARLY_GAME)].set(
        active & expanded
    )
    variants = work.variants._replace(rule_violations=violations)
    return work._replace(
        variants=variants,
        result=_reduce_variants(variants, work.shape),
        alternatives=alternatives,
    )


def _classify_action_matrix(
    state: HSMState,
    authority_state: object,
    action_ids: jax.Array,
    legal_mask: jax.Array,
    topology: Topology,
    *,
    all_outer: bool = False,
    variant_limit: int = MAX_OBSERVER_VARIANTS,
    profile_metrics: bool = False,
) -> _ClassificationWork:
    """Classify requested actions and reuse their facts for discard checks."""

    views, actions = _project_safe_actions(
        state,
        authority_state,
        action_ids,
        topology,
        all_outer=all_outer,
        variant_limit=variant_limit,
    )
    context = _BoundaryFacts(
        boundary_context(views),
        known_trash_for_subject(views),
        finesse_available(views),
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
        state, authority_state, action_ids, work, topology, context, profile_metrics
    )
    return _apply_early_game_check(work, alternatives)


def _expand_discard(discard: DiscardFacts, variants: int) -> DiscardFacts:
    """Broadcast established actor facts without repeating their calculation."""

    def expand(value: jax.Array) -> jax.Array:
        """Align a per-action Boolean with the flattened variant axis."""
        return jnp.broadcast_to(value[..., None], value.shape + (variants,)).reshape(-1)

    return DiscardFacts(
        expand(discard.known_trash),
        expand(discard.chop),
        expand(discard.trash_before_chop),
        discard.known_trash_by_card,
    )


def _evaluate_actions_profiled(
    state: HSMState,
    authority_state: object,
    action_ids: jax.Array,
    legal_mask: jax.Array,
    topology: Topology,
) -> _ProfiledClassification:
    """Classify once and retain the command-private profiler projection."""

    work = _classify_action_matrix(
        state, authority_state, action_ids, legal_mask, topology, profile_metrics=True
    )
    return _ProfiledClassification(work.result, _profile_evidence(work))


def _conditional_clue_work(
    state: HSMState,
    authority: object,
    action_ids: jax.Array,
    legal: jax.Array,
    work: _ClassificationWork,
    topology: Topology,
    *,
    prepared_promises: PreparedPromises | None = None,
) -> _ClassificationWork:
    """Reproject guarded clue meanings while preserving original giver trust."""

    views, actions = _project_safe_actions(
        state,
        authority,
        action_ids[:, None],
        topology,
        all_outer=True,
        prepared_promises=prepared_promises,
    )
    pre = _build_pre(views, actions, legal[:, None])

    grounding = action_grounding(views, pre, action_ids[:, None].shape)
    context = good_touch_context(
        pre.view.replace(grounding=grounding),
        pre,
        variant_count=views.variant_active.shape[1],
    )
    analysis = analyze_clue(pre.view, pre, topology, context)
    trusted = work.variants.clue_projection.good_touch_trusted
    projection = project_clue_promises(pre, analysis, grounding, trusted)
    analysis = condition_clue_analysis(analysis, projection)
    variants = work.variants._replace(
        pre=pre, analysis=analysis, clue_projection=projection
    )
    return work._replace(views=views, variants=variants)


def _conditional_meanings_valid(
    state: HSMState,
    *,
    authority: object,
    action_ids: jax.Array,
    legal: jax.Array,
    work: _ClassificationWork,
    topology: Topology,
    prepared_promises: PreparedPromises | None = None,
) -> jax.Array:
    """Check all guarded clue meanings with the shared conditional projection."""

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
    state: HSMState,
    parents: jax.Array,
    guards: jax.Array,
    selected: jax.Array,
    *,
    evaluate_all: Callable,
) -> jax.Array:
    """Validate one terminal guard per outer with full inherited alternatives.

    Args:
        state: Original state, before allocating conditional alternatives.
        parents: Original variant indices shaped [B, P], one per outer.
        guards: Terminal observer-hand restrictions shaped [B, P, H].
        selected: Terminal columns to validate, shaped [B, P].
        evaluate_all: Shared complete-meaning validation for scratch states.

    Returns:
        Complete-meaning validity for each selected terminal parent [B, P].
    """

    batch = jnp.arange(state.variant_outer.shape[0])[:, None]
    parents = jnp.clip(parents, 0, state.variant_outer.shape[1] - 1)
    outer = state.variant_outer[batch, parents]
    same_outer = state.variant_outer[:, :, None] == outer[:, None]
    applies = same_outer & selected[:, None] & (outer[:, None] >= 0)
    restrictions = jnp.bitwise_and.reduce(
        jnp.where(applies[..., None], guards[:, None], FULL_IDENTITY_MASK), axis=2
    )
    conditioned = state.replace(
        variant_guard_masks=state.variant_guard_masks & restrictions.astype(jnp.uint32)
    )
    return evaluate_all(conditioned)[batch, parents] & selected


def _prepare_conditional_meaning(
    state: HSMState, *, evaluate_all: Callable
) -> Callable:
    """Prepare raw promises once when a streamed guard search is needed.

    Args:
        state: Prepared selected-clue state before allocating any children.
        evaluate_all: Shared conditional projection used by every validation.

    Returns:
        A validator that reuses only guard-independent raw constraints. Packed
        children and final projections use fresh constraints for their state.
    """

    prepared = prepare_promises(state, state.variant_outer.shape[1])
    evaluate = partial(evaluate_all, prepared_promises=prepared)
    return partial(_conditional_meaning_valid, evaluate_all=evaluate)


def _refine_selected_clue(
    state: HSMState,
    authority: object,
    action_ids: jax.Array,
    legal: jax.Array,
    work: _ClassificationWork,
    topology: Topology,
) -> tuple[HSMState, _ClassificationWork, jax.Array]:
    """Prepare exact side alternatives only after original giver acceptance."""

    evaluate_all = partial(
        _conditional_meanings_valid,
        authority=authority,
        action_ids=action_ids,
        legal=legal,
        work=work,
        topology=topology,
    )
    refined, changed = refine_clue_variants(
        _prepare_selected_clue_state(state, work, legal),
        work.views,
        work.variants.pre,
        work.variants.analysis,
        legal & work.result.follows[:, 0],
        work.variants.clue_projection,
        partial(_prepare_conditional_meaning, evaluate_all=evaluate_all),
        evaluate_all,
    )
    failed = refined.capacity_overflow & ~state.capacity_overflow
    refined = _select_lanes(~failed, refined, state)
    conditional = jax.lax.cond(
        jnp.any(changed & ~failed),
        lambda: _conditional_clue_work(
            refined, authority, action_ids, legal, work, topology
        ),
        lambda: work,
    )
    return refined, conditional._replace(shape=work.shape), failed


def _advance_conditional_meanings(
    state: HSMState,
    authority: object,
    actions: jax.Array,
    work: _ClassificationWork,
    transition: object,
    topology: Topology,
) -> tuple[HSMState, jax.Array, jax.Array]:
    """Advance complete clue alternatives with rollback to original lifecycle."""

    refined, conditional, failed = _refine_selected_clue(
        state, authority, actions, transition.accepted, work, topology
    )
    semantic, actor, allocation_failed = _advance_selected_meanings(
        refined, conditional, transition, topology, work.shape[2]
    )
    failed |= allocation_failed

    def rollback() -> HSMState:
        """Retain real lifecycle progress without partial clue allocations."""

        lifecycle, _ = _selected_lifecycle(state, work, transition)
        return _select_lanes(~failed, semantic, lifecycle)

    semantic = jax.lax.cond(jnp.any(failed), rollback, lambda: semantic).replace(
        capacity_overflow=state.capacity_overflow | failed
    )
    return semantic, actor, failed


def _step_selected(
    machine: "HSM",
    state: HSMState,
    authority_before: object,
    authority_after: object,
    selected_action_ids: jax.Array,
    selected_legal: jax.Array,
    reset_mask: jax.Array,
) -> HSMUpdate:
    """Apply one selected transition at the fixed observer-variant capacity."""

    work = _classify_action_matrix(
        state,
        authority_before,
        selected_action_ids[:, None],
        selected_legal[:, None],
        machine.topology,
        all_outer=True,
    )
    transition = _project_public_transition(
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
    next_state = _advance_selected_registry(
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
    return HSMUpdate(
        next_state,
        work.result.follows[:, 0] & ~overflow,
        work.result.violations[:, 0] & ~overflow,
        overflow,
    )


@dataclass(frozen=True)
class HSM:
    """Topology-specific forward convention transducer."""

    topology: Topology
    route_capacity: int = 64

    def initialize(self, authority_state: object) -> HSMState:
        """Initialize bounded state from a batched reset authority state."""

        return _initialize_state(authority_state, self.topology, self.route_capacity)

    def evaluate_actions(
        self,
        state: HSMState,
        authority_state: object,
        action_ids: jax.Array,
        legal_mask: jax.Array,
    ) -> HSMClassification:
        """Classify a fixed action matrix without creating candidate states."""

        return _classify_action_matrix(
            state, authority_state, action_ids, legal_mask, self.topology
        ).result

    def step_selected(
        self,
        state: HSMState,
        authority_before: object,
        authority_after: object,
        selected_action_ids: jax.Array,
        selected_legal: jax.Array,
        reset_mask: jax.Array,
    ) -> HSMUpdate:
        """Classify and apply the public portion of one selected transition."""

        return _step_selected(
            self,
            state,
            authority_before,
            authority_after,
            selected_action_ids,
            selected_legal,
            reset_mask,
        )
