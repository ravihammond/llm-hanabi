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
from .clue_update import apply_following_clue, prepare_following_clue_variants
from .discard_semantics import classify_discard
from .early_game_semantics import qualifying_clue_remains
from .good_touch_semantics import GoodTouchContext, good_touch_context
from .hierarchy import RuleKind, empty_rule_bits, reduce_hierarchy
from .perspective_state import (
    advance_variant_hands,
    clear_good_touch_cards,
    merge_variants,
    restrict_variant_guards,
)
from .relationship_lifecycle import advance_route_lifecycle, retract_impossible_routes
from .route_state import card_owner_and_slot
from .topology import Topology
from .trash_semantics import unreachable_identity_mask
from .types import (
    MAX_CARDS,
    MAX_OBSERVER_VARIANTS,
    NUM_IDENTITIES,
    NUM_MEANINGS,
    ActionKind,
    HSMClassification,
    HSMState,
    HSMUpdate,
    MeaningKind,
    _PreAction,
    _SafeProjection,
)


class _VariantWork(NamedTuple):
    """Per-variant evidence retained from one action catalogue."""

    flat_view: _SafeProjection
    pre: _PreAction
    analysis: ClueAnalysis
    rule_follows: jax.Array
    rule_violations: jax.Array
    known_trash: jax.Array
    chop: jax.Array


class _ClassificationWork(NamedTuple):
    """Shared variant work and hierarchy-resolved public result."""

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
    belief_identity_masks: jax.Array
    belief_reason_masks: jax.Array
    belief_trash_masks: jax.Array
    belief_critical_masks: jax.Array
    capacity_overflow: jax.Array


class _ProfiledClassification(NamedTuple):
    """Narrow classification plus command-private profiler evidence."""

    result: HSMClassification
    evidence: _ProfilerEvidence


def _flatten_views(views: _SafeProjection, action_width: int) -> _SafeProjection:
    """Broadcast only safe projections over the action axis."""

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
        views.identity_masks[:, None],
        (batch_size, action_width, variants, MAX_CARDS),
    )
    focus_mask = jnp.take_along_axis(
        identity, jnp.clip(focus_card, 0, MAX_CARDS - 1)[..., None], axis=3
    )[..., 0]
    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    matches = jnp.where(
        actions.clue_is_color[..., None],
        identities[None, None, :] // 5 == actions.clue_value[..., None],
        identities[None, None, :] % 5 == actions.clue_value[..., None],
    )
    clue_mask = jnp.bitwise_or.reduce(jnp.where(matches, bits, jnp.uint32(0)), axis=2)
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


def _qualifying_by_variant(
    views: _SafeProjection, actions: _ActionFacts, topology: Topology
) -> jax.Array:
    """Compute the Early Game gate once per observer variant."""

    flat = _flatten_boundary_views(views)
    actor = jnp.broadcast_to(actions.actor[:, :1], views.variant_active.shape).reshape(
        -1
    )
    pre = _boundary_pre(flat, actor)
    context = good_touch_context(flat, pre)
    qualifies = qualifying_clue_remains(flat, pre, topology, context)
    return qualifies.reshape(views.variant_active.shape)


def _known_playable_masks(view: _SafeProjection, masks: jax.Array) -> jax.Array:
    """Return whether every supported identity in each mask is playable."""

    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    supported = (masks[..., None] & bits) != 0
    playable = view.public_fireworks[:, identities // 5] == identities % 5
    return jnp.any(supported, axis=-1) & jnp.all(~supported | playable, axis=-1)


def _play_response_reasons(
    view: _SafeProjection, pre: _PreAction
) -> tuple[jax.Array, ...]:
    """Return Play, Prompt, Finesse, and Good Touch response reasons."""

    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    safe_card = jnp.clip(pre.card_id, 0, MAX_CARDS - 1)
    meanings = view.meaning_masks[batch, safe_card]
    eligible = (
        pre.active & (pre.action_kind == int(ActionKind.PLAY)) & (pre.card_id >= 0)
    )
    reasons = (
        meanings[:, int(MeaningKind.PLAY_READY)] != 0,
        meanings[:, int(MeaningKind.PROMPT)] != 0,
        meanings[:, int(MeaningKind.FINESSE)] != 0,
        _known_playable_masks(view, meanings[:, int(MeaningKind.GOOD_TOUCH)]),
    )
    return tuple(eligible & reason for reason in reasons)


def _response_rule_bits(
    view: _SafeProjection, pre: _PreAction
) -> tuple[jax.Array, jax.Array]:
    """Emit hard Prompt/Finesse response and Save-discard evidence."""

    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)[:, None, None]
    hands = view.hand_card_ids
    safe_cards = jnp.clip(hands, 0, MAX_CARDS - 1)
    meanings = view.meaning_masks[batch, safe_cards]
    prompt_cards = (hands >= 0) & (meanings[..., int(MeaningKind.PROMPT)] != 0)
    finesse_cards = (hands >= 0) & (meanings[..., int(MeaningKind.FINESSE)] != 0)
    save_cards = (hands >= 0) & (meanings[..., int(MeaningKind.SAVE)] != 0)
    prompt = jnp.any(prompt_cards, axis=(1, 2))
    finesse = ~prompt & jnp.any(finesse_cards, axis=(1, 2))
    selected = hands == pre.card_id[:, None, None]
    selected_prompt = jnp.any(selected & prompt_cards, axis=(1, 2))
    selected_finesse = jnp.any(selected & finesse_cards, axis=(1, 2))
    selected_save = jnp.any(selected & save_cards, axis=(1, 2))
    is_play = pre.action_kind == int(ActionKind.PLAY)
    is_discard = pre.action_kind == int(ActionKind.DISCARD)
    follows, violations = empty_rule_bits(pre.active.shape[0])
    follows = follows.at[:, int(RuleKind.PROMPT_RESPONSE)].set(
        pre.active & prompt & is_play & selected_prompt
    )
    follows = follows.at[:, int(RuleKind.FINESSE_RESPONSE)].set(
        pre.active & finesse & is_play & selected_finesse
    )
    violations = violations.at[:, int(RuleKind.PROMPT_RESPONSE)].set(
        pre.active & prompt & ~(is_play & selected_prompt)
    )
    violations = violations.at[:, int(RuleKind.FINESSE_RESPONSE)].set(
        pre.active & finesse & ~(is_play & selected_finesse)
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

    rule_follow, rule_violation = _response_rule_bits(view, pre)
    clue_follow, clue_violation = _clue_rule_bits(view, pre, analysis)
    rule_follow |= clue_follow
    rule_violation |= clue_violation
    play, prompt, finesse, good_touch_play = _play_response_reasons(view, pre)
    legal_play = pre.active & (pre.action_kind == int(ActionKind.PLAY))
    play_violation = legal_play & ~(play | prompt | finesse | good_touch_play)
    discard_follow, discard_violation, known_trash, chop = classify_discard(view, pre)
    early_discard = view.early_game & chop & ~known_trash
    rows = (
        (RuleKind.PLAY_RESPONSE, play, play_violation),
        (RuleKind.GOOD_TOUCH, good_touch_play, jnp.zeros_like(play)),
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
    active = variant_work.pre.active.reshape(shape)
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
        variant_work.pre.active
        & (variant_work.pre.action_kind >= int(ActionKind.REVEAL_COLOR))
        & (variant_work.pre.focus_card_id >= 0)
        & jnp.any(variant_work.pre.touched_card_mask, axis=1)
    )
    overflow = variant_work.pre.active & (
        variant_work.flat_view.capacity_overflow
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
    other_outer_only: bool = False,
    variant_limit: int = MAX_OBSERVER_VARIANTS,
) -> _ClassificationWork:
    """Classify one native batch/action/variant catalogue."""

    views, actions = _project_safe_actions(
        state,
        authority_state,
        action_ids,
        topology,
        all_outer=all_outer,
        other_outer_only=other_outer_only,
        variant_limit=variant_limit,
    )
    pre = _build_pre(views, actions, legal_mask)
    qualifying = _qualifying_by_variant(views, actions, topology)
    qualifying = jnp.broadcast_to(
        qualifying[:, None],
        (action_ids.shape[0], action_ids.shape[1], variant_limit),
    ).reshape(-1)
    context = good_touch_context(pre.view, pre)
    analysis = analyze_clue(pre.view, pre, topology, context)
    rule_follow, rule_violation, known_trash, chop = _variant_rules(
        pre.view, pre, analysis, qualifying
    )
    variants = _VariantWork(
        pre.view, pre, analysis, rule_follow, rule_violation, known_trash, chop
    )
    shape = action_ids.shape + (variant_limit,)
    return _ClassificationWork(variants, shape, _reduce_variants(variants, shape))


def _variant_any(value: jax.Array, work: _ClassificationWork) -> jax.Array:
    """Reduce a flattened Boolean projection over active variants."""

    shape = work.shape + value.shape[1:]
    active = work.variants.pre.active.reshape(work.shape)
    mask = active.reshape(active.shape + (1,) * (value.ndim - 1))
    return jnp.any(mask & value.reshape(shape), axis=2)


def _belief_evidence(work: _ClassificationWork) -> tuple[jax.Array, ...]:
    """Project all modeled self-beliefs across the acting observer's variants."""

    batch_size, action_width, variants = work.shape
    view = work.variants.flat_view
    hands = view.hand_card_ids.reshape(
        batch_size, action_width, variants, *view.hand_card_ids.shape[1:]
    )[:, 0]
    card_owner, _ = card_owner_and_slot(view.hand_card_ids)
    self_masks = jnp.where(
        card_owner == view.outer_observer[:, None],
        view.identity_masks,
        view.literal_masks,
    )
    identities = self_masks.reshape(batch_size, action_width, variants, MAX_CARDS)[:, 0]
    reasons = view.meaning_masks.reshape(
        batch_size, action_width, variants, MAX_CARDS, NUM_MEANINGS
    )[:, 0]
    active = view.variant_active.reshape(batch_size, action_width, variants)[:, 0]
    safe_cards = jnp.clip(hands, 0, MAX_CARDS - 1)
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None, None, None]
    variant = jnp.arange(variants, dtype=jnp.int32)[None, :, None, None]
    gathered_identities = identities[batch, variant, safe_cards]
    gathered_reasons = reasons[batch, variant, safe_cards]
    gotten = view.gotten.reshape(batch_size, action_width, variants, MAX_CARDS)[:, 0]
    gathered_gotten = gotten[batch, variant, safe_cards]
    valid = active[:, :, None, None] & (hands >= 0)
    belief_masks = jnp.bitwise_or.reduce(
        jnp.where(valid, gathered_identities, jnp.uint32(0)), axis=1
    )
    reason_masks = jnp.bitwise_or.reduce(
        jnp.where(valid[..., None], gathered_reasons, jnp.uint32(0)), axis=1
    )
    gotten_masks = jnp.any(valid & gathered_gotten, axis=1)
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32))
    exact = (belief_masks != 0) & (belief_masks & (belief_masks - jnp.uint32(1)) == 0)
    copies = jnp.sum(
        gotten_masks[..., None] & exact[..., None] & (belief_masks[..., None] == bits),
        axis=2,
    )
    duplicate = jnp.bitwise_or.reduce(
        jnp.where(copies >= 2, bits, jnp.uint32(0)), axis=2
    )
    fireworks = view.public_fireworks.reshape(batch_size, action_width, variants, 5)[
        :, 0, 0
    ]
    discards = view.public_discards.reshape(
        batch_size, action_width, variants, NUM_IDENTITIES
    )[:, 0, 0]
    trash = unreachable_identity_mask(fireworks, discards)[:, None] | duplicate
    identities_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    ranks = identities_axis % 5
    played = fireworks[:, identities_axis // 5] > ranks[None, :]
    remaining = (
        jnp.asarray([3, 2, 2, 2, 1], dtype=jnp.int8)[ranks][None, :]
        - discards
        - played.astype(jnp.int8)
    )
    playable = fireworks[:, identities_axis // 5] == ranks[None, :]
    critical_membership = (
        (remaining[:, None, :] == 1)
        & (ranks[None, None, :] != 4)
        & ~playable[:, None, :]
        & ((trash[..., None] & bits) == 0)
    )
    critical = jnp.bitwise_or.reduce(
        jnp.where(critical_membership, bits, jnp.uint32(0)), axis=2
    )
    return belief_masks, reason_masks, trash, critical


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
    flat_hands = variant.flat_view.hand_card_ids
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
    belief_masks, reason_masks, belief_trash, belief_critical = _belief_evidence(work)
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
        _variant_any(variant.known_trash, work),
        _variant_any(variant.chop, work),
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
        belief_masks,
        reason_masks,
        belief_trash,
        belief_critical,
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


def _follows_by_outer(work: _ClassificationWork, num_players: int) -> jax.Array:
    """Resolve selected rule evidence independently for each outer observer."""

    batch_size, action_width, variants = work.shape
    assert action_width == 1
    variant = work.variants
    active = variant.pre.active.reshape(work.shape)[:, 0]
    outer = variant.flat_view.outer_observer.reshape(work.shape)[:, 0]
    rule_shape = work.shape + (len(RuleKind),)
    follows = variant.rule_follows.reshape(rule_shape)[:, 0]
    violations = variant.rule_violations.reshape(rule_shape)[:, 0]
    results = []
    for player in range(num_players):
        applies = active & (outer == player)
        universal = jnp.all(~applies[..., None] | follows, axis=1)
        universal &= jnp.any(applies, axis=1)[:, None]
        established = jnp.any(applies[..., None] & violations, axis=1)
        reduced = reduce_hierarchy(universal, established)
        focused = (variant.pre.focus_card_id.reshape(work.shape)[:, 0] >= 0) & jnp.any(
            variant.pre.touched_card_mask.reshape(work.shape + (MAX_CARDS,))[:, 0],
            axis=2,
        )
        capacity_ok = variant.analysis.capacity_ok.reshape(work.shape)[:, 0]
        overflow = jnp.any(applies & focused & ~capacity_ok, axis=1)
        results.append(reduced.follows & ~overflow)
    return jnp.stack(results, axis=1)


def _slice_selected_variant(
    tree: object, variant: int, shape: tuple[int, int, int]
) -> object:
    """Select one variant from flattened selected-action work."""

    batch_size, action_width, variants = shape
    assert action_width == 1

    def select(value: jax.Array) -> jax.Array:
        reshaped = value.reshape((batch_size, action_width, variants) + value.shape[1:])
        return reshaped[:, 0, variant]

    return jax.tree.map(select, tree)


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

    batch_size, action_width, variants = work.shape
    assert action_width == 1
    active = work.variants.pre.active.reshape(work.shape)[:, 0]
    known_trash = work.variants.known_trash.reshape(work.shape)[:, 0]
    chop = work.variants.chop.reshape(work.shape)[:, 0]
    ended = accepted[:, None] & active & chop & ~known_trash
    assert ended.shape == (batch_size, variants)
    ended = jnp.pad(
        ended, ((0, 0), (0, MAX_OBSERVER_VARIANTS - variants)), constant_values=False
    )
    return state.replace(variant_early_game=state.variant_early_game & ~ended)


def _apply_following_views(
    state: HSMState,
    work: _ClassificationWork,
    follows_by_outer: jax.Array,
    selected_follows: jax.Array,
    topology: Topology,
) -> HSMState:
    """Insert selected clue semantics for every universally following outer."""

    batch_size, action_width, variants = work.shape
    assert action_width == 1
    flat_pre = work.variants.pre
    flat_outer = flat_pre.view.outer_observer.astype(jnp.int32)
    flat_batch = jnp.repeat(jnp.arange(batch_size, dtype=jnp.int32), variants)
    valid_outer = (flat_outer >= 0) & (flat_outer < topology.num_players)
    flat_follows = (
        selected_follows[flat_batch]
        & valid_outer
        & follows_by_outer[
            flat_batch, jnp.clip(flat_outer, 0, topology.num_players - 1)
        ]
    )
    follows = flat_follows.reshape(batch_size, variants)
    prepared, memberships, filters = prepare_following_clue_variants(
        state, flat_pre, work.variants.analysis, flat_follows, batch_size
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
        return apply_following_clue(
            current,
            pre,
            analysis,
            valid & follows[batch, parent],
            flat_memberships[batch, safe_candidate],
            filters[batch, parent, group],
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


_FAST_VARIANT_LIMIT = 10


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


def _apply_selected_semantics(
    lifecycle: HSMState,
    work: _ClassificationWork,
    other_work: _ClassificationWork,
    follows_by_outer: jax.Array,
    transition: object,
    selected_pre: _PreAction,
    topology: Topology,
) -> HSMState:
    """Apply both observer passes only for a real following clue."""

    def apply(current: HSMState) -> HSMState:
        current = _apply_following_views(
            current, work, follows_by_outer, work.result.follows[:, 0], topology
        )
        return _apply_following_views(
            current,
            other_work,
            follows_by_outer,
            work.result.follows[:, 0],
            topology,
        )

    following_clue = (
        transition.accepted
        & work.result.follows[:, 0]
        & (selected_pre.action_kind >= int(ActionKind.REVEAL_COLOR))
    )
    return jax.lax.cond(
        jnp.any(following_clue), apply, lambda current: current, lifecycle
    )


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
    other_work = _classify_action_matrix(
        state,
        authority_before,
        selected_action_ids[:, None],
        selected_legal[:, None],
        machine.topology,
        other_outer_only=True,
        variant_limit=variant_limit,
    )
    follows_by_outer = _follows_by_outer(other_work, machine.topology.num_players)
    selected_pre = _slice_selected_variant(work.variants.pre, 0, work.shape)
    batch = jnp.arange(state.hand_card_ids.shape[0], dtype=jnp.int32)
    actor = selected_pre.actor.astype(jnp.int32)
    follows_by_outer = follows_by_outer.at[
        batch, jnp.clip(actor, 0, machine.topology.num_players - 1)
    ].set(work.result.follows[:, 0])
    lifecycle = advance_route_lifecycle(
        state,
        selected_pre.actor,
        selected_pre.action_kind,
        selected_pre.card_id,
        transition,
    )
    lifecycle = _advance_variant_early_game(lifecycle, work, transition.accepted)
    lifecycle = _advance_variant_early_game(lifecycle, other_work, transition.accepted)
    semantic = _apply_selected_semantics(
        lifecycle,
        work,
        other_work,
        follows_by_outer,
        transition,
        selected_pre,
        machine.topology,
    )
    allocation_failed = (
        (semantic.capacity_overflow & ~state.capacity_overflow)
        | work.result.capacity_overflow[:, 0]
        | other_work.result.capacity_overflow[:, 0]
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

        operands = (
            state,
            authority_before,
            authority_after,
            selected_action_ids,
            selected_legal,
            reset_mask,
        )

        def run(values: tuple[object, ...], variant_limit: int) -> HSMUpdate:
            return _step_selected_width(self, *values, variant_limit)

        return jax.lax.cond(
            jnp.any(state.variant_outer[:, _FAST_VARIANT_LIMIT:] >= 0),
            lambda values: run(values, MAX_OBSERVER_VARIANTS),
            lambda values: run(values, _FAST_VARIANT_LIMIT),
            operands,
        )
