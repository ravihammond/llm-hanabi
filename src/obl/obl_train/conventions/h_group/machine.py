"""Bounded observer-relative H-Group Semantic Model."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .authority import (
    _ActionFacts,
    _initialize_state,
    _project_public_transition,
    _project_safe_actions,
)
from .clue_analysis import ClueAnalysis, analyze_clue
from .clue_update import (
    apply_following_clue,
    condition_clue_analysis,
    prepare_following_clue_variants,
    project_clue_promises,
)
from .discard_semantics import classify_discard
from .early_game_semantics import early_alternative_exists
from .good_touch_semantics import GoodTouchContext, good_touch_context
from .hierarchy import RuleKind, empty_rule_bits, reduce_hierarchy
from .perspective_state import (
    advance_variant_hands,
    clear_good_touch_cards,
    condition_revealed_variants,
    merge_variants,
    restrict_variant_guards,
    retain_variants,
)
from .play_semantics import ordinary_play_supported, play_reasons, response_priority

# Preserve the existing card-note projection import used by boundary checks.
from .profile_evidence import _profile_card_notes  # noqa: F401
from .profile_evidence import (
    _profile_evidence,
    _ProfiledClassification,
)
from .relationship_lifecycle import advance_route_lifecycle, retract_impossible_routes
from .topology import Topology
from .types import (
    IDENTITY_BITS,
    IDENTITY_COLORS,
    IDENTITY_RANKS,
    MAX_CARDS,
    MAX_OBSERVER_VARIANTS,
    ActionKind,
    CardNoteKind,
    HSMClassification,
    HSMState,
    HSMUpdate,
    _CluePromiseProjection,
    _PreAction,
    _SafeProjection,
)


class _VariantWork(NamedTuple):
    """Per-variant evidence retained from one action catalogue."""

    pre: _PreAction
    analysis: ClueAnalysis
    clue_projection: _CluePromiseProjection
    rule_follows: jax.Array
    rule_violations: jax.Array
    known_trash: jax.Array
    chop: jax.Array
    good_touch_playable: jax.Array


class _ClassificationWork(NamedTuple):
    """Grounded views, action work, and hierarchy-resolved result."""

    views: _SafeProjection
    variants: _VariantWork
    shape: tuple[int, int, int]
    result: HSMClassification
    minimum_value: jax.Array


def _flatten_views(views: _SafeProjection, action_width: int) -> _SafeProjection:
    """Broadcast only safe projections over the action axis."""

    grounding = views.grounding

    def empty(value: jax.Array) -> jax.Array:
        return value[..., :0]

    views = views.replace(
        grounding=grounding.replace(
            subject_domains=empty(grounding.subject_domains),
            subject_valid=empty(grounding.subject_valid),
            subject_capacities=empty(grounding.subject_capacities),
            subject_matching=empty(grounding.subject_matching),
            subject_promised=empty(grounding.subject_promised),
            subject_promise_capacities=empty(grounding.subject_promise_capacities),
            subject_promise_minimums=empty(grounding.subject_promise_minimums),
            observer_domains=empty(grounding.observer_domains),
            observer_valid=empty(grounding.observer_valid),
            observer_capacities=empty(grounding.observer_capacities),
            observer_matching=empty(grounding.observer_matching),
            observer_promised=empty(grounding.observer_promised),
            observer_promise_capacities=empty(grounding.observer_promise_capacities),
            observer_promise_minimums=empty(grounding.observer_promise_minimums),
            recipient_domains=empty(grounding.recipient_domains),
            recipient_valid=empty(grounding.recipient_valid),
            recipient_capacities=empty(grounding.recipient_capacities),
            recipient_matching=empty(grounding.recipient_matching),
            recipient_promised=empty(grounding.recipient_promised),
            recipient_promise_capacities=empty(grounding.recipient_promise_capacities),
            recipient_promise_minimums=empty(grounding.recipient_promise_minimums),
            stable_promised=empty(grounding.stable_promised),
        )
    )
    views = views.replace(effective_route_indices=empty(views.effective_route_indices))
    batch_size, variant_count = views.variant_active.shape

    def flatten(value: jax.Array) -> jax.Array:
        expanded = jnp.broadcast_to(
            value[:, None], (batch_size, action_width) + value.shape[1:]
        )
        return expanded.reshape(
            (batch_size * action_width * variant_count,) + value.shape[2:]
        )

    return jax.tree.map(flatten, views)


def _focus_slot(touched: jax.Array, gotten: jax.Array, valid: jax.Array) -> jax.Array:
    """Select clue focus using the accepted four-case rule."""

    hand_size = touched.shape[-1]
    slots = jnp.arange(hand_size, dtype=jnp.int8)
    newly_touched = touched & ~gotten
    new_count = jnp.sum(newly_touched, axis=-1)
    chop = jnp.min(jnp.where(valid & ~gotten, slots, hand_size), axis=-1)
    safe_chop = jnp.clip(chop, 0, hand_size - 1)
    chop_new = (chop < hand_size) & jnp.take_along_axis(
        newly_touched, safe_chop[..., None], axis=-1
    )[..., 0]
    last_touched = jnp.max(jnp.where(touched, slots, -1), axis=-1)
    last_new = jnp.max(jnp.where(newly_touched, slots, -1), axis=-1)
    return jnp.where(
        new_count == 0,
        last_touched,
        jnp.where(new_count == 1, last_new, jnp.where(chop_new, chop, last_new)),
    )


def _action_variant_arrays(
    views: _SafeProjection, actions: _ActionFacts
) -> tuple[jax.Array, ...]:
    """Expand public action geometry over observer variants."""

    batch_size, action_width = actions.actor.shape
    variants = views.variant_active.shape[1]
    target_cards = jnp.broadcast_to(
        actions.target_card_ids[:, :, None, :],
        (batch_size, action_width, variants, actions.target_card_ids.shape[-1]),
    )
    safe_cards = jnp.clip(target_cards, 0, MAX_CARDS - 1)
    gotten = jnp.broadcast_to(
        views.gotten[:, None],
        (batch_size, action_width, variants, MAX_CARDS),
    )
    hand_gotten = jnp.take_along_axis(gotten, safe_cards, axis=3)
    touched = jnp.broadcast_to(actions.touched_slots[:, :, None, :], target_cards.shape)
    valid = target_cards >= 0
    focus_slot = _focus_slot(touched, hand_gotten & valid, valid)
    focus_card = jnp.take_along_axis(
        target_cards,
        jnp.clip(focus_slot, 0, target_cards.shape[-1] - 1)[..., None],
        axis=3,
    )[..., 0]
    focus_card = jnp.where(focus_slot >= 0, focus_card, -1).astype(jnp.int8)
    identity = jnp.broadcast_to(
        views.subject_identity_masks[:, None],
        (batch_size, action_width, variants, MAX_CARDS),
    )
    focus_mask = jnp.take_along_axis(
        identity, jnp.clip(focus_card, 0, MAX_CARDS - 1)[..., None], axis=3
    )[..., 0]
    matches = jnp.where(
        actions.clue_is_color[..., None],
        IDENTITY_COLORS[None, None, :] == actions.clue_value[..., None],
        IDENTITY_RANKS[None, None, :] == actions.clue_value[..., None],
    )
    clue_mask = jnp.bitwise_or.reduce(
        jnp.where(matches, IDENTITY_BITS, jnp.uint32(0)), axis=2
    )
    focus_mask &= clue_mask[:, :, None]
    return focus_card, jnp.where(focus_card >= 0, focus_mask, 0), focus_slot


def _build_pre(
    views: _SafeProjection,
    actions: _ActionFacts,
    legal_mask: jax.Array,
) -> _PreAction:
    """Build flattened action-and-variant safe semantic inputs."""

    batch_size, action_width = legal_mask.shape
    variants = views.variant_active.shape[1]
    flat_view = _flatten_views(views, action_width)
    focus_card, focus_mask, _ = _action_variant_arrays(views, actions)

    def expand(value: jax.Array) -> jax.Array:
        shaped = jnp.broadcast_to(
            value[:, :, None], value.shape[:2] + (variants,) + value.shape[2:]
        )
        return shaped.reshape((batch_size * action_width * variants,) + value.shape[2:])

    touched = jnp.broadcast_to(
        actions.touched_card_mask[:, :, None, :],
        (batch_size, action_width, variants, MAX_CARDS),
    ).reshape(-1, MAX_CARDS)
    return _PreAction(
        flat_view,
        (legal_mask[:, :, None] & views.variant_active[:, None, :]).reshape(-1),
        expand(actions.actor),
        expand(actions.action_kind),
        expand(actions.card_id),
        expand(actions.target_player),
        expand(actions.clue_value),
        expand(actions.clue_is_color),
        touched,
        focus_card.reshape(-1),
        focus_mask.reshape(-1),
    )


def _boundary_pre(view: _SafeProjection, actor: jax.Array) -> _PreAction:
    """Build action-independent safe inputs for Early Game reduction."""

    batch_size = view.variant_active.shape[0]
    return _PreAction(
        view,
        view.variant_active,
        actor,
        jnp.full((batch_size,), -1, dtype=jnp.int8),
        jnp.full((batch_size,), -1, dtype=jnp.int8),
        jnp.full((batch_size,), -1, dtype=jnp.int8),
        jnp.full((batch_size,), -1, dtype=jnp.int8),
        jnp.zeros((batch_size,), dtype=jnp.bool_),
        jnp.zeros((batch_size, MAX_CARDS), dtype=jnp.bool_),
        jnp.full((batch_size,), -1, dtype=jnp.int8),
        jnp.zeros((batch_size,), dtype=jnp.uint32),
    )


def _flatten_boundary_views(views: _SafeProjection) -> _SafeProjection:
    """Flatten the native batch and variant axes without an action copy."""

    batch_size, variants = views.variant_active.shape
    return jax.tree.map(
        lambda value: value.reshape((batch_size * variants,) + value.shape[2:]),
        views,
    )


def _response_rule_bits(
    view: _SafeProjection, pre: _PreAction, known_trash: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Emit hard Prompt/Finesse response and Save-discard evidence."""

    hands = view.hand_card_ids
    notes = view.card_notes.masks
    prompt_cards = (hands >= 0) & (view.card_notes.ready_masks[..., 1] != 0)
    finesse_cards = (hands >= 0) & (view.card_notes.ready_masks[..., 2] != 0)
    protected_masks = jnp.bitwise_or.reduce(
        notes[..., int(CardNoteKind.FIVE_SAVE) : int(CardNoteKind.TRASH)], axis=-1
    )
    protected_cards = (hands >= 0) & (protected_masks != 0)
    prompt, finesse = response_priority(view, pre.actor)
    selected = hands == pre.card_id[:, None, None]
    selected_prompt = jnp.any(selected & prompt_cards, axis=(1, 2))
    selected_finesse = jnp.any(selected & finesse_cards, axis=(1, 2))
    selected_save = jnp.any(selected & protected_cards, axis=(1, 2))
    is_play = pre.action_kind == int(ActionKind.PLAY)
    is_discard = pre.action_kind == int(ActionKind.DISCARD)
    trash_exception = is_discard & known_trash
    follows, violations = empty_rule_bits(pre.active.shape[0])
    follows = follows.at[:, int(RuleKind.PROMPT_RESPONSE)].set(
        pre.active & prompt & is_play & selected_prompt
    )
    follows = follows.at[:, int(RuleKind.FINESSE_RESPONSE)].set(
        pre.active & finesse & is_play & selected_finesse
    )
    violations = violations.at[:, int(RuleKind.PROMPT_RESPONSE)].set(
        pre.active & prompt & ~trash_exception & ~(is_play & selected_prompt)
    )
    violations = violations.at[:, int(RuleKind.FINESSE_RESPONSE)].set(
        pre.active & finesse & ~trash_exception & ~(is_play & selected_finesse)
    )
    violations = violations.at[:, int(RuleKind.SAVE_PRINCIPLE)].set(
        pre.active & is_discard & selected_save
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
    qualifying: jax.Array,
) -> tuple[jax.Array, ...]:
    """Collect rule evidence independently for every safe variant."""

    discard_follow, discard_violation, known_trash, chop = classify_discard(view, pre)
    rule_follow, rule_violation = _response_rule_bits(view, pre, known_trash)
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
    early_discard = view.early_game & chop & ~known_trash
    rows = (
        (RuleKind.PLAY_RESPONSE, play, play_violation),
        (RuleKind.TRASH_BEFORE_CHOP, discard_follow, discard_violation),
        (
            RuleKind.EARLY_GAME,
            early_discard & ~qualifying,
            early_discard & qualifying,
        ),
    )
    for rule, follows, violations in rows:
        row = int(rule)
        rule_follow = rule_follow.at[:, row].set(rule_follow[:, row] | follows)
        rule_violation = rule_violation.at[:, row].set(
            rule_violation[:, row] | violations
        )
    return rule_follow, rule_violation, known_trash, chop, good_touch_playable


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
    rule_follows = variant_work.rule_follows.reshape(rules_shape)
    rule_violations = variant_work.rule_violations.reshape(rules_shape)
    universal = jnp.all(~active[..., None] | rule_follows, axis=2)
    universal &= jnp.any(active, axis=2)[..., None]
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


def _action_minimum_value(clue_values: jax.Array, actions: _ActionFacts) -> jax.Array:
    """Gather minimum value for each requested clue action."""

    batch = jnp.arange(actions.actor.shape[0])[:, None]
    target = jnp.clip(actions.target_player, 0, clue_values.shape[1] - 1)
    component = actions.clue_value + jnp.where(actions.clue_is_color, 0, 5)
    values = clue_values[batch, target, jnp.clip(component, 0, 9)]
    return (actions.action_kind >= int(ActionKind.REVEAL_COLOR)) & values


def _action_context(
    views: _SafeProjection, actions: _ActionFacts, topology: Topology
) -> tuple[GoodTouchContext, jax.Array, jax.Array]:
    """Expand current Good Touch and Early Game facts over candidate actions."""

    action_shape = actions.actor.shape
    action_count = actions.actor.size
    variant_limit = views.variant_active.shape[1]
    boundary_view = _flatten_boundary_views(views)
    boundary_actor = jnp.broadcast_to(
        actions.actor[:, :1], views.variant_active.shape
    ).reshape(-1)
    boundary_pre = _boundary_pre(boundary_view, boundary_actor)
    boundary_context = good_touch_context(
        boundary_view, boundary_pre, variant_count=variant_limit
    )
    alternatives = early_alternative_exists(
        boundary_view,
        boundary_pre,
        topology,
        boundary_context,
        views.variant_active.shape,
    )
    qualifying = jnp.broadcast_to(
        alternatives.qualifying_alternative[:, None], views.variant_active.shape
    )
    qualifying = jnp.broadcast_to(
        qualifying[:, None],
        (action_shape[0], action_shape[1], variant_limit),
    ).reshape(-1)

    def expand(value: jax.Array) -> jax.Array:
        native = value.reshape((action_shape[0], variant_limit) + value.shape[1:])
        expanded = jnp.broadcast_to(native[:, None], action_shape + native.shape[1:])
        return expanded.reshape((action_count * variant_limit,) + value.shape[1:])

    context = jax.tree.map(expand, boundary_context)
    return (
        context,
        qualifying,
        _action_minimum_value(alternatives.clue_minimum_value, actions),
    )


def _condition_action_clues(
    views: _SafeProjection,
    pre: _PreAction,
    analysis: ClueAnalysis,
    action_shape: tuple[int, int],
) -> tuple[ClueAnalysis, _CluePromiseProjection]:
    """Condition clue meanings on actor trust and existing joint grounding."""

    variant_limit = views.variant_active.shape[1]
    shape = action_shape + (variant_limit,)
    action_count = action_shape[0] * action_shape[1]
    source = pre.active & (pre.view.outer_observer == pre.view.subject_player)
    source = source.reshape(shape)
    source_accepted = analysis.good_touch.source_accepted.reshape(shape)
    trusted = jnp.all(~source | source_accepted, axis=2) & jnp.any(source, axis=2)
    trusted = jnp.broadcast_to(trusted[..., None], shape).reshape(-1)

    def expand_view(value: jax.Array) -> jax.Array:
        expanded = jnp.broadcast_to(value[:, None], action_shape + value.shape[1:])
        return expanded.reshape((action_count * variant_limit,) + value.shape[2:])

    grounding = jax.tree.map(expand_view, views.grounding)
    clue_projection = project_clue_promises(pre, analysis, grounding, trusted)
    analysis = condition_clue_analysis(analysis, clue_projection)
    return analysis, clue_projection


def _classify_action_matrix(
    state: HSMState,
    authority_state: object,
    action_ids: jax.Array,
    legal_mask: jax.Array,
    topology: Topology,
    *,
    all_outer: bool = False,
    variant_limit: int = MAX_OBSERVER_VARIANTS,
) -> _ClassificationWork:
    """Classify one native batch/action/variant catalogue."""

    views, actions = _project_safe_actions(
        state,
        authority_state,
        action_ids,
        topology,
        all_outer=all_outer,
        variant_limit=variant_limit,
    )
    context, qualifying, minimum_value = _action_context(views, actions, topology)
    pre = _build_pre(views, actions, legal_mask)
    analysis = analyze_clue(pre.view, pre, topology, context)
    analysis, clue_projection = _condition_action_clues(
        views, pre, analysis, action_ids.shape
    )
    shape = action_ids.shape + (variant_limit,)
    rule_follow, rule_violation, known_trash, chop, good_touch_playable = (
        _variant_rules(pre.view, pre, analysis, qualifying)
    )
    variants = _VariantWork(
        pre,
        analysis,
        clue_projection,
        rule_follow,
        rule_violation,
        known_trash,
        chop,
        good_touch_playable,
    )
    return _ClassificationWork(
        views, variants, shape, _reduce_variants(variants, shape), minimum_value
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
        state, authority_state, action_ids, legal_mask, topology
    )
    return _ProfiledClassification(work.result, _profile_evidence(work))


def _overflow_by_outer(work: _ClassificationWork, num_players: int) -> jax.Array:
    """Reduce selected capacity failures for each outer observer."""

    variant = work.variants
    active = variant.pre.active.reshape(work.shape)[:, 0]
    outer = variant.pre.view.outer_observer.reshape(work.shape)[:, 0]
    players = jnp.arange(num_players, dtype=jnp.int8)
    applies = active[:, None, :] & (outer[:, None, :] == players[None, :, None])
    focused = (variant.pre.focus_card_id.reshape(work.shape)[:, 0] >= 0) & jnp.any(
        variant.pre.touched_card_mask.reshape(work.shape + (MAX_CARDS,))[:, 0],
        axis=2,
    )
    capacity_ok = variant.analysis.capacity_ok.reshape(work.shape)[:, 0]
    view_overflow = variant.pre.view.capacity_overflow.reshape(work.shape)[:, 0]
    return jnp.any(
        applies & (view_overflow | (focused & ~capacity_ok))[:, None], axis=2
    )


def _gather_selected_variant(
    tree: object,
    parent: jax.Array,
    batch_size: int,
    variants: int,
) -> object:
    """Gather one possibly different selected parent in each game lane."""

    batch = jnp.arange(batch_size, dtype=jnp.int32)

    def select(value: jax.Array) -> jax.Array:
        reshaped = value.reshape((batch_size, variants) + value.shape[1:])
        return reshaped[batch, parent]

    return jax.tree.map(select, tree)


def _advance_variant_early_game(
    state: HSMState,
    work: _ClassificationWork,
    accepted: jax.Array,
) -> HSMState:
    """End Early Game in variants that observe a real non-Trash chop discard."""

    batch_size, _, variants = work.shape
    active = work.variants.pre.active.reshape(work.shape)[:, 0]
    known_trash = work.variants.known_trash.reshape(work.shape)[:, 0]
    chop = work.variants.chop.reshape(work.shape)[:, 0]
    ended = accepted[:, None] & active & chop & ~known_trash
    ended = jnp.pad(
        ended, ((0, 0), (0, MAX_OBSERVER_VARIANTS - variants)), constant_values=False
    )
    return state.replace(variant_early_game=state.variant_early_game & ~ended)


def _apply_clue_group(
    item: int,
    current: HSMState,
    *,
    work: _ClassificationWork,
    flat_memberships: jax.Array,
    group_count: int,
    good_touch_trusted: jax.Array,
    filters: jax.Array,
    recipient_masks: jax.Array,
    follows: jax.Array,
    ordered: jax.Array,
) -> HSMState:
    """Apply one prepared clue group using its parent variant's meanings."""

    batch_size, _, variants = work.shape
    batch = jnp.arange(batch_size, dtype=jnp.int32)
    candidate = ordered[:, item]
    valid = candidate < flat_memberships.shape[1]
    safe_candidate = jnp.where(valid, candidate, 0)
    parent = safe_candidate // group_count
    group = safe_candidate % group_count
    pre = _gather_selected_variant(work.variants.pre, parent, batch_size, variants)
    analysis = _gather_selected_variant(
        work.variants.analysis, parent, batch_size, variants
    )
    recipient = _gather_selected_variant(recipient_masks, parent, batch_size, variants)
    return apply_following_clue(
        current,
        pre,
        analysis,
        valid & follows[batch, parent],
        flat_memberships[batch, safe_candidate],
        good_touch_trusted,
        filters[batch, parent, group],
        recipient,
    )


def _apply_following_views(
    state: HSMState,
    work: _ClassificationWork,
    selected_accepted: jax.Array,
    selected_follows: jax.Array,
    topology: Topology,
) -> HSMState:
    """Insert actor-trusted clue semantics into each grounded outer view."""

    batch_size, _, variants = work.shape
    flat_pre = work.variants.pre
    flat_outer = flat_pre.view.outer_observer.astype(jnp.int32)
    flat_batch = jnp.repeat(jnp.arange(batch_size, dtype=jnp.int32), variants)
    valid_outer = (flat_outer >= 0) & (flat_outer < topology.num_players)
    flat_follows = selected_follows[flat_batch] & valid_outer & flat_pre.active
    flat_accepted = selected_accepted[flat_batch] & valid_outer & flat_pre.active
    clue_projection = work.variants.clue_projection
    follows = flat_follows.reshape(batch_size, variants)
    prepared, memberships, filters, recipient_masks = prepare_following_clue_variants(
        state,
        flat_pre,
        clue_projection,
        flat_accepted,
        flat_follows,
        batch_size,
    )
    flat_memberships = memberships.reshape(batch_size, -1)
    good_touch_trusted = clue_projection.good_touch_trusted.reshape(
        batch_size, variants
    )[:, 0]
    candidate_count = flat_memberships.shape[1]
    candidates = jnp.arange(candidate_count, dtype=jnp.int32)
    ordered = jnp.sort(
        jnp.where(flat_memberships != 0, candidates[None, :], candidate_count),
        axis=1,
    )[:, :MAX_OBSERVER_VARIANTS]

    apply = partial(
        _apply_clue_group,
        work=work,
        flat_memberships=flat_memberships,
        group_count=memberships.shape[2],
        good_touch_trusted=good_touch_trusted,
        filters=filters,
        recipient_masks=recipient_masks,
        follows=follows,
        ordered=ordered,
    )
    return jax.lax.fori_loop(0, MAX_OBSERVER_VARIANTS, apply, prepared)


def _select_lanes(
    choose: jax.Array, selected: HSMState, otherwise: HSMState
) -> HSMState:
    """Select complete persistent states independently by game lane."""

    def select(left: jax.Array, right: jax.Array) -> jax.Array:
        mask = choose.reshape((choose.shape[0],) + (1,) * (left.ndim - 1))
        return jnp.where(mask, left, right)

    return jax.tree.map(select, selected, otherwise)


def _advance_selected_registry(
    machine: "HSM",
    state: HSMState,
    semantic: HSMState,
    transition: object,
    actor: jax.Array,
    selected_legal: jax.Array,
    reset_mask: jax.Array,
    authority_after: object,
    variant_limit: int,
) -> HSMState:
    """Advance public card storage, reclaim semantics, and apply reset."""

    advanced = advance_variant_hands(
        semantic,
        actor=actor,
        removed_slot=transition.removed_slot,
        drew=transition.drawn_card_id >= 0,
        accepted=transition.accepted,
    ).replace(hand_card_ids=transition.next_hand_card_ids)
    advanced = restrict_variant_guards(advanced, transition.owner_identity_masks)
    advanced = clear_good_touch_cards(advanced, transition.removed_card_id)
    advanced = retract_impossible_routes(advanced)
    advanced = merge_variants(advanced, variant_limit)
    advanced = _select_lanes(selected_legal, advanced, state)
    reset_state = _initialize_state(
        authority_after, machine.topology, machine.route_capacity
    )
    return _select_lanes(reset_mask, reset_state, advanced)


def _selected_lifecycle(
    state: HSMState,
    work: _ClassificationWork,
    transition: object,
    variant_limit: int,
) -> tuple[HSMState, _PreAction]:
    """Advance existing routes and Early Game facts for the selected action."""

    batch_size = state.hand_card_ids.shape[0]
    selected_pre = _gather_selected_variant(
        work.variants.pre,
        jnp.zeros((batch_size,), dtype=jnp.int32),
        batch_size,
        work.shape[2],
    )
    live = state.variant_outer[:, :variant_limit] >= 0
    working = retain_variants(state, ~live | work.views.variant_live, variant_limit)
    lifecycle = advance_route_lifecycle(
        working,
        selected_pre.actor,
        selected_pre.action_kind,
        selected_pre.card_id,
        transition,
        work.views.effective_route_indices,
        work.views.variant_active,
    )
    lifecycle = _advance_variant_early_game(lifecycle, work, transition.accepted)
    return lifecycle, selected_pre


def _advance_selected_meanings(
    state: HSMState,
    work: _ClassificationWork,
    transition: object,
    topology: Topology,
    variant_limit: int,
) -> tuple[HSMState, jax.Array, jax.Array]:
    """Advance trusted meanings atomically and retain allocation failures."""

    lifecycle, selected_pre = _selected_lifecycle(
        state, work, transition, variant_limit
    )
    actor = selected_pre.actor.astype(jnp.int32)
    outer_overflow = _overflow_by_outer(work, topology.num_players)
    semantic = _apply_following_views(
        lifecycle,
        work,
        transition.accepted,
        work.result.follows[:, 0],
        topology,
    )
    semantic = condition_revealed_variants(
        semantic,
        actor=actor,
        removed_slot=transition.removed_slot,
        revealed_identity=transition.revealed_identity,
        accepted=transition.accepted,
        observer_domains=work.views.grounding.observer_domains,
        variant_limit=variant_limit,
    )
    allocation_failed = (
        (semantic.capacity_overflow & ~state.capacity_overflow)
        | work.result.capacity_overflow[:, 0]
        | jnp.any(outer_overflow, axis=1)
    )
    semantic = _select_lanes(~allocation_failed, semantic, lifecycle).replace(
        capacity_overflow=state.capacity_overflow | allocation_failed
    )
    return semantic, actor, allocation_failed


def _step_selected_width(
    machine: "HSM",
    state: HSMState,
    authority_before: object,
    authority_after: object,
    selected_action_ids: jax.Array,
    selected_legal: jax.Array,
    reset_mask: jax.Array,
    variant_limit: int,
) -> HSMUpdate:
    """Apply one selected transition at a static observer-variant width."""

    work = _classify_action_matrix(
        state,
        authority_before,
        selected_action_ids[:, None],
        selected_legal[:, None],
        machine.topology,
        all_outer=True,
        variant_limit=variant_limit,
    )
    transition = _project_public_transition(
        state,
        authority_before,
        authority_after,
        selected_action_ids,
        selected_legal & ~reset_mask,
        machine.topology,
    )
    semantic, actor, allocation_failed = _advance_selected_meanings(
        state, work, transition, machine.topology, variant_limit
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
        variant_limit,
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

        return _step_selected_width(
            self,
            state,
            authority_before,
            authority_after,
            selected_action_ids,
            selected_legal,
            reset_mask,
            MAX_OBSERVER_VARIANTS,
        )
