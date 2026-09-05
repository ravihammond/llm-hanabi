"""Bounded observer-relative H-Group Semantic Model."""

from __future__ import annotations

from dataclasses import dataclass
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
from .good_touch_semantics import good_touch_context
from .hierarchy import RuleKind, empty_rule_bits, reduce_hierarchy
from .perspective_state import (
    advance_variant_hands,
    clear_good_touch_cards,
    condition_revealed_variants,
    merge_variants,
    retain_variants,
    restrict_variant_guards,
)
from .play_semantics import play_reasons
from .relationship_lifecycle import advance_route_lifecycle, retract_impossible_routes
from .route_state import card_owner_and_slot
from .topology import Topology
from .types import (
    IDENTITY_BITS,
    IDENTITY_COLORS,
    IDENTITY_RANKS,
    MAX_CARDS,
    MAX_OBSERVER_VARIANTS,
    ActionKind,
    CardNoteKind,
    _CluePromiseProjection,
    HSMClassification,
    HSMState,
    HSMUpdate,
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


class _ClassificationWork(NamedTuple):
    """Grounded views, action work, and hierarchy-resolved result."""

    views: _SafeProjection
    variants: _VariantWork
    shape: tuple[int, int, int]
    result: HSMClassification


class _ProfilerEvidence(NamedTuple):
    """Profiler-only projection retained from the shared classifier."""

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
    save_principle: jax.Array
    play_meaning: jax.Array
    five_save_meaning: jax.Array
    two_save_meaning: jax.Array
    critical_save_meaning: jax.Array
    card_note_masks: jax.Array
    play_ready: jax.Array
    capacity_overflow: jax.Array


class _ProfiledClassification(NamedTuple):
    """Narrow classification plus command-private profiler evidence."""

    result: HSMClassification
    evidence: _ProfilerEvidence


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
            subject_promise_capacities=empty(
                grounding.subject_promise_capacities
            ),
            subject_promise_minimums=empty(grounding.subject_promise_minimums),
            observer_domains=empty(grounding.observer_domains),
            observer_valid=empty(grounding.observer_valid),
            observer_capacities=empty(grounding.observer_capacities),
            observer_matching=empty(grounding.observer_matching),
            observer_promised=empty(grounding.observer_promised),
            observer_promise_capacities=empty(
                grounding.observer_promise_capacities
            ),
            observer_promise_minimums=empty(grounding.observer_promise_minimums),
            recipient_domains=empty(grounding.recipient_domains),
            recipient_valid=empty(grounding.recipient_valid),
            recipient_capacities=empty(grounding.recipient_capacities),
            recipient_matching=empty(grounding.recipient_matching),
            recipient_promised=empty(grounding.recipient_promised),
            recipient_promise_capacities=empty(
                grounding.recipient_promise_capacities
            ),
            recipient_promise_minimums=empty(grounding.recipient_promise_minimums),
            stable_promised=empty(grounding.stable_promised),
        )
    )
    views = views.replace(
        effective_route_indices=empty(views.effective_route_indices)
    )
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
    prompt_cards = (hands >= 0) & (notes[..., int(CardNoteKind.PROMPT)] != 0)
    finesse_cards = (hands >= 0) & (notes[..., int(CardNoteKind.FINESSE)] != 0)
    protected_masks = jnp.bitwise_or.reduce(
        notes[..., int(CardNoteKind.FIVE_SAVE) : int(CardNoteKind.TRASH)], axis=-1
    )
    protected_cards = (hands >= 0) & (protected_masks != 0)
    prompt = jnp.any(prompt_cards, axis=(1, 2))
    finesse = ~prompt & jnp.any(finesse_cards, axis=(1, 2))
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
    play = eligible & (reasons.known_playable | reasons.direct)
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
    return rule_follow, rule_violation, known_trash, chop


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
    boundary_view = _flatten_boundary_views(views)
    boundary_actor = jnp.broadcast_to(
        actions.actor[:, :1], views.variant_active.shape
    ).reshape(-1)
    boundary_pre = _boundary_pre(boundary_view, boundary_actor)
    boundary_context = good_touch_context(boundary_view, boundary_pre)
    pre = _build_pre(views, actions, legal_mask)
    alternatives = early_alternative_exists(
        boundary_view,
        boundary_pre,
        topology,
        boundary_context,
        views.variant_active.shape,
    )
    qualifying = jnp.broadcast_to(alternatives[:, None], views.variant_active.shape)
    qualifying = jnp.broadcast_to(
        qualifying[:, None],
        (action_ids.shape[0], action_ids.shape[1], variant_limit),
    ).reshape(-1)

    def expand(value: jax.Array) -> jax.Array:
        native = value.reshape((action_ids.shape[0], variant_limit) + value.shape[1:])
        expanded = jnp.broadcast_to(
            native[:, None], action_ids.shape + native.shape[1:]
        )
        return expanded.reshape((action_ids.size * variant_limit,) + value.shape[1:])

    shape = action_ids.shape + (variant_limit,)
    context = jax.tree.map(expand, boundary_context)
    analysis = analyze_clue(pre.view, pre, topology, context)
    source = pre.active & (
        pre.view.outer_observer == pre.view.subject_player
    )
    source = source.reshape(shape)
    source_accepted = analysis.good_touch.source_accepted.reshape(shape)
    trusted = jnp.all(~source | source_accepted, axis=2) & jnp.any(source, axis=2)
    trusted = jnp.broadcast_to(trusted[..., None], shape).reshape(-1)

    def expand_view(value: jax.Array) -> jax.Array:
        expanded = jnp.broadcast_to(
            value[:, None], action_ids.shape + value.shape[1:]
        )
        return expanded.reshape(
            (action_ids.size * variant_limit,) + value.shape[2:]
        )

    grounding = jax.tree.map(expand_view, views.grounding)
    clue_projection = project_clue_promises(pre, analysis, grounding, trusted)
    analysis = condition_clue_analysis(analysis, clue_projection)
    rule_follow, rule_violation, known_trash, chop = _variant_rules(
        pre.view, pre, analysis, qualifying
    )
    variants = _VariantWork(
        pre,
        analysis,
        clue_projection,
        rule_follow,
        rule_violation,
        known_trash,
        chop,
    )
    return _ClassificationWork(
        views, variants, shape, _reduce_variants(variants, shape)
    )


def _variant_any(value: jax.Array, work: _ClassificationWork) -> jax.Array:
    """Reduce a flattened Boolean projection over active variants."""

    shape = work.shape + value.shape[1:]
    active = work.variants.pre.active.reshape(work.shape)
    mask = active.reshape(active.shape + (1,) * (value.ndim - 1))
    return jnp.any(mask & value.reshape(shape), axis=2)


def _variant_all(value: jax.Array, work: _ClassificationWork) -> jax.Array:
    """Require a Boolean projection in every active actor variant."""

    shape = work.shape + value.shape[1:]
    active = work.variants.pre.active.reshape(work.shape)
    mask = active.reshape(active.shape + (1,) * (value.ndim - 1))
    universal = jnp.all(~mask | value.reshape(shape), axis=2)
    return universal & jnp.any(active, axis=2).reshape(
        active.shape[:2] + (1,) * (value.ndim - 1)
    )


def _profile_card_notes(views: _SafeProjection) -> tuple[jax.Array, jax.Array]:
    """Marginalize trusted variants with existential and definite rules."""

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
    definite_trash = jnp.bitwise_and.reduce(
        jnp.where(
            active[..., None, None],
            views.card_notes.masks[..., int(CardNoteKind.TRASH)],
            jnp.uint32((1 << 25) - 1),
        ),
        axis=1,
    )
    support = jnp.where(
        active[..., None, None], views.semantic_identity_masks, jnp.uint32(0)
    )
    possible = jnp.bitwise_or.reduce(support, axis=1)
    possibly_useful = jnp.bitwise_or.reduce(
        support & ~views.card_notes.masks[..., int(CardNoteKind.TRASH)], axis=1
    )
    # An impossible identity supplies no counterexample to conditional Trash.
    definite_trash |= possible & ~possibly_useful
    literal_trash = views.literal_trash_masks[:, 0]
    any_active = jnp.any(active, axis=1)[:, None, None]
    notes = notes.at[..., int(CardNoteKind.GROUNDED)].set(grounded)
    notes = notes.at[..., int(CardNoteKind.TRASH)].set(
        jnp.where(any_active, definite_trash, literal_trash)
    )
    ready = jnp.bitwise_or.reduce(
        jnp.where(
            active[..., None, None],
            views.card_notes.play_ready,
            jnp.uint32(0),
        ),
        axis=1,
    )
    return notes, ready


def _profile_evidence(work: _ClassificationWork) -> _ProfilerEvidence:
    """Reshape already-computed facts for profiler presentation."""

    variant = work.variants
    focus = _variant_any(variant.pre.focus_card_id >= 0, work)
    focus_id = jnp.max(
        jnp.where(
            variant.pre.active,
            variant.pre.focus_card_id,
            jnp.int8(-1),
        ).reshape(work.shape),
        axis=2,
    )
    flat_hands = variant.pre.view.hand_card_ids
    _, slots = card_owner_and_slot(flat_hands)
    batch = jnp.arange(variant.pre.active.shape[0], dtype=jnp.int32)
    focus_slot = slots[batch, jnp.clip(variant.pre.focus_card_id, 0, MAX_CARDS - 1)]
    focus_slot = jnp.max(
        jnp.where(variant.pre.active, focus_slot, -1).reshape(work.shape), axis=2
    )
    plan = variant.analysis.connection_plan
    plan_active = plan.valid[..., None]
    prompt = jnp.any(plan_active & (plan.prerequisite_kinds == 3), axis=(1, 2))
    finesse = jnp.any(plan_active & (plan.prerequisite_kinds == 4), axis=(1, 2))
    direct = jnp.any(variant.analysis.direct_play_lanes, axis=1)
    connected = jnp.any(variant.analysis.connection_lanes, axis=1)
    card_notes, play_ready = _profile_card_notes(work.views)
    del focus
    rule_shape = work.shape + (len(RuleKind),)
    active = variant.pre.active.reshape(work.shape)
    rule_follows = jnp.all(
        ~active[..., None] | variant.rule_follows.reshape(rule_shape), axis=2
    )
    rule_violations = jnp.any(
        active[..., None] & variant.rule_violations.reshape(rule_shape), axis=2
    )
    return _ProfilerEvidence(
        rule_follows,
        rule_violations,
        _variant_all(variant.known_trash, work),
        _variant_all(variant.chop, work),
        focus_id,
        focus_slot,
        _variant_any(direct, work),
        _variant_any(prompt, work),
        _variant_any(finesse, work),
        rule_follows[..., int(RuleKind.GOOD_TOUCH)],
        rule_follows[..., int(RuleKind.SAVE_PRINCIPLE)],
        _variant_any(direct | connected, work),
        _variant_any(jnp.any(variant.analysis.save.five_save, axis=1), work),
        _variant_any(jnp.any(variant.analysis.save.two_save, axis=1), work),
        _variant_any(jnp.any(variant.analysis.save.critical_save, axis=1), work),
        card_notes,
        play_ready,
        work.result.capacity_overflow,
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
    good_touch_trusted = clue_projection.good_touch_trusted.reshape(
        batch_size, variants
    )[:, 0]
    follows = flat_follows.reshape(batch_size, variants)
    prepared, memberships, filters, recipient_masks = prepare_following_clue_variants(
        state,
        flat_pre,
        clue_projection,
        flat_accepted,
        flat_follows,
        batch_size,
    )
    group_count = memberships.shape[2]
    flat_memberships = memberships.reshape(batch_size, -1)
    candidate_count = flat_memberships.shape[1]
    candidates = jnp.arange(candidate_count, dtype=jnp.int32)
    ordered = jnp.sort(
        jnp.where(flat_memberships != 0, candidates[None, :], candidate_count),
        axis=1,
    )[:, :MAX_OBSERVER_VARIANTS]
    batch = jnp.arange(batch_size, dtype=jnp.int32)

    def apply(item: int, current: HSMState) -> HSMState:
        candidate = ordered[:, item]
        valid = candidate < candidate_count
        safe_candidate = jnp.where(valid, candidate, 0)
        parent = safe_candidate // group_count
        group = safe_candidate % group_count
        pre = _gather_selected_variant(flat_pre, parent, batch_size, variants)
        analysis = _gather_selected_variant(
            work.variants.analysis, parent, batch_size, variants
        )
        recipient = _gather_selected_variant(
            recipient_masks, parent, batch_size, variants
        )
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
    outer_overflow = _overflow_by_outer(work, machine.topology.num_players)
    batch_size = state.hand_card_ids.shape[0]
    selected_pre = _gather_selected_variant(
        work.variants.pre,
        jnp.zeros((batch_size,), dtype=jnp.int32),
        batch_size,
        work.shape[2],
    )
    actor = selected_pre.actor.astype(jnp.int32)
    live = state.variant_outer[:, :variant_limit] >= 0
    working = retain_variants(
        state, ~live | work.views.variant_live, variant_limit
    )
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
    semantic = _apply_following_views(
        lifecycle,
        work,
        transition.accepted,
        work.result.follows[:, 0],
        machine.topology,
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
