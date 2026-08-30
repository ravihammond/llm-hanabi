"""Bounded forward H-Group Semantic Model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .authority import (
    _ActionFacts,
    _BoundaryFacts,
    _initialize_state,
    _project_actions,
    _project_outcome,
)
from .clue_analysis import ClueAnalysis, analyze_clue
from .clue_update import apply_accepted_clue
from .discard_semantics import classify_discard
from .early_game_semantics import qualifying_clue_remains
from .good_touch_semantics import GoodTouchContext, good_touch_context
from .hierarchy import RuleKind, empty_rule_bits, reduce_hierarchy
from .meaning_state import (
    MeaningKind,
    clear_card_reasons,
    pack_identity_lanes,
    rebuild_good_touch_reasons,
    refresh_relationship_reasons,
)
from .relationship_lifecycle import advance_route_lifecycle, retract_impossible_routes
from .save_semantics import critical_identity_membership
from .source_state import (
    allocate_clue_source,
    clear_card_sources,
    clear_source_note_cards,
    reclaim_unreferenced_sources,
)
from .topology import Topology
from .trash_semantics import observer_trash_identity_mask
from .types import (
    FULL_IDENTITY_MASK,
    MAX_CARDS,
    NUM_IDENTITIES,
    ROUTE_IS_SAVE_TABLE,
    ActionKind,
    CardZone,
    HSMClassification,
    HSMState,
    HSMUpdate,
    RouteKind,
    _PostAction,
    _PreAction,
)


class _ClassificationWork(NamedTuple):
    """Private shared projection and classification for one action matrix."""

    flat_state: HSMState
    pre: _PreAction
    analysis: ClueAnalysis
    rules: _RuleWork
    result: HSMClassification


class _RuleWork(NamedTuple):
    """Facts already computed while reducing one action's rule hierarchy."""

    follows: jax.Array
    violations: jax.Array
    rule_follows: jax.Array
    rule_violations: jax.Array
    known_trash: jax.Array
    chop: jax.Array


class _ProfilerEvidence(NamedTuple):
    """Profiler-only rich projection retained from the shared classifier."""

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
    belief_trash_identity_mask: jax.Array
    belief_critical_identity_mask: jax.Array
    capacity_overflow: jax.Array


class _ProfiledClassification(NamedTuple):
    """Narrow classification plus evidence exclusive to profiler inspection."""

    result: HSMClassification
    evidence: _ProfilerEvidence


def _known_playable_masks(state: HSMState, masks: jax.Array) -> jax.Array:
    """Return whether every supported identity in each mask is playable."""

    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    supported = (masks[..., None] & bits) != 0
    playable = state.fireworks[:, identities // 5] == identities % 5
    query = playable.reshape(
        (playable.shape[0],) + (1,) * (masks.ndim - 1) + (NUM_IDENTITIES,)
    )
    return jnp.any(supported, axis=-1) & jnp.all(~supported | query, axis=-1)


def _play_response_reasons(
    state: HSMState,
    actor: jax.Array,
    card_id: jax.Array,
    action_kind: jax.Array,
    active: jax.Array,
) -> tuple[jax.Array, ...]:
    """Return independent Play, Prompt, Finesse, and Good Touch reasons."""

    candidate_dims = card_id.ndim - 1
    batch = jnp.arange(state.early_game.shape[0], dtype=jnp.int32).reshape(
        (state.early_game.shape[0],) + (1,) * candidate_dims
    )
    safe_actor = jnp.clip(actor.astype(jnp.int32), 0, state.hand_card_ids.shape[1] - 1)
    safe_card = jnp.clip(card_id.astype(jnp.int32), 0, MAX_CARDS - 1)
    meanings = state.meaning_identity_masks[batch, safe_actor, safe_card]
    route_shape = (state.early_game.shape[0],) + (1,) * candidate_dims + (-1,)
    route_active = state.route_active.reshape(route_shape)
    selected_route = (
        route_active
        & (state.route_owner.reshape(route_shape) == actor[..., None])
        & (state.route_candidate_card_id.reshape(route_shape) == card_id[..., None])
    )
    route_kind = state.route_kind.reshape(route_shape)
    eligible = (
        active
        & (action_kind == int(ActionKind.PLAY))
        & (card_id >= 0)
        & ~state.capacity_overflow.reshape(
            (state.early_game.shape[0],) + (1,) * candidate_dims
        )
    )
    play = (meanings[..., int(MeaningKind.PLAY_READY)] != 0) | jnp.any(
        selected_route & (route_kind == int(RouteKind.PLAY)), axis=-1
    )
    prompt = jnp.any(selected_route & (route_kind == int(RouteKind.PROMPT)), axis=-1)
    finesse = jnp.any(selected_route & (route_kind == int(RouteKind.FINESSE)), axis=-1)
    good_touch = _known_playable_masks(
        state, meanings[..., int(MeaningKind.GOOD_TOUCH)]
    )
    return tuple(eligible & reason for reason in (play, prompt, finesse, good_touch))


def _classify_active_routes(
    state: HSMState, pre: _PreAction
) -> tuple[jax.Array, jax.Array]:
    """Emit response-rule bits from the highest-priority live routes."""

    owned = state.route_active & (state.route_owner == pre.actor[:, None])
    is_save = ROUTE_IS_SAVE_TABLE[state.route_kind.astype(jnp.int32)]
    hard_response = state.route_kind >= int(RouteKind.PROMPT)
    selected = (pre.action_kind[:, None] == int(ActionKind.PLAY)) & (
        pre.card_id[:, None] == state.route_candidate_card_id
    )
    play_ready = selected
    saved_discard = (
        is_save
        & (pre.action_kind[:, None] == int(ActionKind.DISCARD))
        & (pre.card_id[:, None] == state.route_focus_card_id)
    )
    applicable = owned & (hard_response | play_ready | saved_discard)
    priority = jnp.max(jnp.where(applicable, state.route_priority, jnp.int8(0)), axis=1)
    highest = applicable & (state.route_priority == priority[:, None])
    any_highest = jnp.any(highest, axis=1)
    follows = any_highest & jnp.all(~highest | (~is_save & selected), axis=1)
    violations = any_highest & jnp.all(
        ~highest | (hard_response & ~selected) | saved_discard, axis=1
    )
    route_rule = jnp.asarray([1, 5, 1, 2, 3], dtype=jnp.int8)
    selected_rule = jnp.max(
        jnp.where(highest, route_rule[state.route_kind.astype(jnp.int32)], 0), axis=1
    )
    rules = jnp.arange(len(RuleKind), dtype=jnp.int8)
    return (
        follows[:, None] & (rules[None, :] == selected_rule[:, None]),
        violations[:, None] & (rules[None, :] == selected_rule[:, None]),
    )


def _classify_clue(
    state: HSMState, pre: _PreAction, analysis: ClueAnalysis
) -> tuple[jax.Array, jax.Array]:
    """Emit independent Focused-Clue and Good-Touch rule evidence."""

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
    follows, violations = empty_rule_bits(state.early_game.shape[0])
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


def _classify(
    state: HSMState,
    pre: _PreAction,
    analysis: ClueAnalysis,
    qualifying_action_remains: jax.Array,
) -> _RuleWork:
    """Collect applicable rule contributions and reduce them exactly once."""

    rule_follow, rule_violation = _classify_active_routes(state, pre)
    play, prompt, finesse, good_touch_play = _play_response_reasons(
        state, pre.actor, pre.card_id, pre.action_kind, pre.active
    )
    legal_play = pre.active & (pre.action_kind == int(ActionKind.PLAY))
    play_violation = legal_play & ~(play | prompt | finesse | good_touch_play)
    discard_follow, discard_violation, known_trash, chop = classify_discard(state, pre)
    early_discard = state.early_game & chop & ~known_trash
    clue_follow, clue_violation = _classify_clue(state, pre, analysis)
    rule_follow |= clue_follow
    rule_violation |= clue_violation
    rows = (
        (RuleKind.PLAY_RESPONSE, play, play_violation),
        (RuleKind.PROMPT_RESPONSE, prompt, jnp.zeros_like(prompt)),
        (RuleKind.FINESSE_RESPONSE, finesse, jnp.zeros_like(finesse)),
        (RuleKind.GOOD_TOUCH, good_touch_play, jnp.zeros_like(good_touch_play)),
        (RuleKind.TRASH_BEFORE_CHOP, discard_follow, discard_violation),
        (
            RuleKind.EARLY_GAME,
            early_discard & ~qualifying_action_remains,
            early_discard & qualifying_action_remains,
        ),
    )
    for rule, follows, violations in rows:
        row = int(rule)
        rule_follow = rule_follow.at[:, row].set(rule_follow[:, row] | follows)
        rule_violation = rule_violation.at[:, row].set(
            rule_violation[:, row] | violations
        )
    causal = pre.active & ~state.capacity_overflow
    rule_follow &= causal[:, None]
    rule_violation &= causal[:, None]
    reduced = reduce_hierarchy(rule_follow, rule_violation)
    return _RuleWork(
        reduced.follows,
        reduced.violates,
        rule_follow,
        rule_violation,
        known_trash,
        chop,
    )


def _qualifying_action_remains(
    state: HSMState,
    boundary_pre: _PreAction,
    context: GoodTouchContext,
    actions: _ActionFacts,
    legal_mask: jax.Array,
    topology: Topology,
) -> jax.Array:
    """Compute the Early Game gate once on the unbroadcast boundary."""

    batch_size = state.early_game.shape[0]
    clue = jax.lax.cond(
        jnp.any(state.early_game),
        lambda _: qualifying_clue_remains(state, boundary_pre, topology, context),
        lambda _: jnp.zeros((batch_size,), dtype=jnp.bool_),
        operand=None,
    )
    responses = _play_response_reasons(
        state,
        actions.actor,
        actions.card_id,
        actions.action_kind,
        legal_mask,
    )
    return clue | jnp.any(jnp.stack(responses, axis=-1), axis=(1, 2))


def _boundary_pre(state: HSMState, boundary: _BoundaryFacts) -> _PreAction:
    """Build the transient current-actor projection for one boundary."""

    batch_size = state.early_game.shape[0]
    return _PreAction(
        active=jnp.ones((batch_size,), dtype=jnp.bool_),
        actor=boundary.actor,
        action_kind=jnp.full((batch_size,), -1, dtype=jnp.int8),
        card_id=jnp.full((batch_size,), -1, dtype=jnp.int8),
        target_player=jnp.full((batch_size,), -1, dtype=jnp.int8),
        clue_value=jnp.full((batch_size,), -1, dtype=jnp.int8),
        clue_is_color=jnp.zeros((batch_size,), dtype=jnp.bool_),
        touched_card_mask=jnp.zeros((batch_size, MAX_CARDS), dtype=jnp.bool_),
        focus_card_id=jnp.full((batch_size,), -1, dtype=jnp.int8),
        focus_visible_identity_mask=jnp.zeros((batch_size,), dtype=jnp.uint32),
        observer_identity_masks=boundary.observer_identity_masks,
        observer_meaning_masks=boundary.observer_meaning_masks,
    )


def _broadcast_tree(tree: object, action_width: int) -> object:
    """Symbolically broadcast shared boundary facts over action-local lanes."""

    def broadcast(value: jax.Array) -> jax.Array:
        shape = (value.shape[0], action_width) + value.shape[1:]
        return jnp.broadcast_to(value[:, None], shape).reshape(
            (value.shape[0] * action_width,) + value.shape[1:]
        )

    return jax.tree.map(broadcast, tree)


def _flatten_pre(
    boundary: _BoundaryFacts,
    actions: _ActionFacts,
    legal_mask: jax.Array,
) -> _PreAction:
    """Flatten action-local facts while keeping boundary facts symbolic."""

    batch_size, action_width = legal_mask.shape
    identities = jnp.broadcast_to(
        boundary.observer_identity_masks[:, None, :],
        (batch_size, action_width, MAX_CARDS),
    )
    meanings = jnp.broadcast_to(
        boundary.observer_meaning_masks[:, None, :, :],
        (batch_size, action_width) + boundary.observer_meaning_masks.shape[1:],
    )

    def flatten(value: jax.Array) -> jax.Array:
        return value.reshape((batch_size * action_width,) + value.shape[2:])

    return _PreAction(
        active=legal_mask.reshape(-1),
        actor=actions.actor.reshape(-1),
        action_kind=actions.action_kind.reshape(-1),
        card_id=actions.card_id.reshape(-1),
        target_player=actions.target_player.reshape(-1),
        clue_value=actions.clue_value.reshape(-1),
        clue_is_color=actions.clue_is_color.reshape(-1),
        touched_card_mask=flatten(actions.touched_card_mask),
        focus_card_id=actions.focus_card_id.reshape(-1),
        focus_visible_identity_mask=actions.focus_visible_identity_mask.reshape(-1),
        observer_identity_masks=flatten(identities),
        observer_meaning_masks=flatten(meanings),
    )


def _classify_action_matrix(
    state: HSMState,
    authority_state: object,
    action_ids: jax.Array,
    legal_mask: jax.Array,
    topology: Topology,
) -> _ClassificationWork:
    """Run the shared private projection and classification over `[B,A]`."""

    boundary, actions = _project_actions(state, authority_state, action_ids, topology)
    action_width = action_ids.shape[1]
    actor_pre = _boundary_pre(state, boundary)
    context = good_touch_context(state, actor_pre)
    qualifying = _qualifying_action_remains(
        state, actor_pre, context, actions, legal_mask, topology
    )
    flat_state = _broadcast_tree(state, action_width)
    flat_context = _broadcast_tree(context, action_width)
    pre = _flatten_pre(boundary, actions, legal_mask)
    analysis = analyze_clue(flat_state, pre, topology, flat_context)
    flat_qualifying = jnp.broadcast_to(qualifying[:, None], action_ids.shape).reshape(
        -1
    )
    rules = _classify(flat_state, pre, analysis, flat_qualifying)
    focused_clue = (
        pre.active
        & (pre.action_kind >= int(ActionKind.REVEAL_COLOR))
        & (pre.focus_card_id >= 0)
        & jnp.any(pre.touched_card_mask, axis=1)
    )
    overflow = focused_clue & ~flat_state.capacity_overflow & ~analysis.capacity_ok
    shape = action_ids.shape
    result = HSMClassification(
        (rules.follows & ~overflow).reshape(shape),
        (rules.violations & ~overflow).reshape(shape),
        overflow.reshape(shape),
    )
    return _ClassificationWork(flat_state, pre, analysis, rules, result)


def _profile_evidence(
    work: _ClassificationWork, shape: tuple[int, int]
) -> _ProfilerEvidence:
    """Reshape already-computed action facts for profiler presentation."""

    flat_size = work.pre.active.shape[0]
    flat = jnp.arange(flat_size, dtype=jnp.int32)
    safe_focus = jnp.clip(work.pre.focus_card_id.astype(jnp.int32), 0, MAX_CARDS - 1)
    focus_slot = jnp.where(
        work.pre.focus_card_id >= 0,
        work.flat_state.card_slot[flat, safe_focus],
        -1,
    )
    plan = work.analysis.connection_plan
    position = jnp.arange(plan.prerequisite_kinds.shape[2], dtype=jnp.int8)
    active_step = plan.valid[:, :, None] & (
        position[None, None, :] < plan.prerequisite_count[:, :, None]
    )
    prompt = jnp.any(
        active_step & (plan.prerequisite_kinds == int(RouteKind.PROMPT)), axis=(1, 2)
    )
    finesse = jnp.any(
        active_step & (plan.prerequisite_kinds == int(RouteKind.FINESSE)), axis=(1, 2)
    )
    direct = jnp.any(work.analysis.direct_play_lanes, axis=1)
    connected = jnp.any(work.analysis.connection_lanes, axis=1)
    representative = jnp.arange(shape[0], dtype=jnp.int32) * shape[1]
    profile_state = jax.tree.map(lambda value: value[representative], work.flat_state)
    trash_mask = observer_trash_identity_mask(
        profile_state, work.pre.actor[representative]
    )
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32))
    trash_lanes = (trash_mask[:, None] & bits[None, :]) != 0
    critical_mask = pack_identity_lanes(
        critical_identity_membership(profile_state, trash_lanes)
    )

    def matrix(value: jax.Array) -> jax.Array:
        return value.reshape(shape)

    return _ProfilerEvidence(
        work.rules.rule_follows.reshape(shape + (len(RuleKind),)),
        work.rules.rule_violations.reshape(shape + (len(RuleKind),)),
        matrix(work.rules.known_trash),
        matrix(work.rules.chop),
        matrix(work.pre.focus_card_id),
        matrix(focus_slot),
        matrix(direct),
        matrix(prompt),
        matrix(finesse),
        matrix(work.rules.rule_follows[:, int(RuleKind.GOOD_TOUCH)]),
        matrix(work.rules.rule_follows[:, int(RuleKind.SAVE_PRINCIPLE)]),
        matrix(direct | connected),
        matrix(jnp.any(work.analysis.save.five_save, axis=1)),
        matrix(jnp.any(work.analysis.save.two_save, axis=1)),
        matrix(jnp.any(work.analysis.save.critical_save, axis=1)),
        trash_mask,
        critical_mask,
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
    return _ProfiledClassification(
        work.result, _profile_evidence(work, action_ids.shape)
    )


def _advance_card_registry(
    state: HSMState, pre: _PreAction, post: _PostAction
) -> HSMState:
    """Apply one real card removal, compaction, reveal, and optional draw."""

    batch_size = state.early_game.shape[0]
    hand_size = state.hand_card_ids.shape[2]
    num_players = state.hand_card_ids.shape[1]
    batch = jnp.arange(batch_size, dtype=jnp.int32)
    actor = jnp.clip(pre.actor.astype(jnp.int32), 0, num_players - 1)
    removed_card = jnp.clip(pre.card_id.astype(jnp.int32), 0, MAX_CARDS - 1)
    card_action = pre.action_kind <= int(ActionKind.PLAY)
    apply = post.accepted & card_action & (pre.card_id >= 0)
    row = state.hand_card_ids[batch, actor]
    removed_slot = state.card_slot[batch, removed_card].astype(jnp.int32)
    slots = jnp.arange(hand_size, dtype=jnp.int32)
    source_slots = jnp.minimum(
        jnp.where(slots[None, :] < removed_slot[:, None], slots, slots + 1),
        hand_size - 1,
    )
    compacted = jnp.take_along_axis(row, source_slots, axis=1)
    compacted = compacted.at[:, hand_size - 1].set(-1)
    has_draw = post.drawn_card_id >= 0
    draw_slot = jnp.sum(compacted >= 0, axis=1).astype(jnp.int32)
    safe_draw_slot = jnp.clip(draw_slot, 0, hand_size - 1)
    compacted = compacted.at[batch, safe_draw_slot].set(
        jnp.where(
            has_draw,
            post.drawn_card_id,
            compacted[batch, safe_draw_slot],
        )
    )
    actor_row = jnp.arange(num_players)[None, :] == actor[:, None]
    hand_card_ids = jnp.where(
        apply[:, None, None] & actor_row[:, :, None],
        compacted[:, None, :],
        state.hand_card_ids,
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    membership = compacted[:, None, :] == card_axis[None, :, None]
    in_actor_hand = jnp.any(membership, axis=2)
    new_slot = jnp.argmax(membership.astype(jnp.int8), axis=2)
    old_actor_card = state.card_owner == actor[:, None]
    card_owner = jnp.where(apply[:, None] & old_actor_card, -1, state.card_owner)
    card_owner = jnp.where(
        apply[:, None] & in_actor_hand, actor[:, None], card_owner
    ).astype(jnp.int8)
    card_slot = jnp.where(apply[:, None] & old_actor_card, -1, state.card_slot)
    card_slot = jnp.where(apply[:, None] & in_actor_hand, new_slot, card_slot).astype(
        jnp.int8
    )
    removed = apply[:, None] & (card_axis[None, :] == removed_card[:, None])
    drawn_card = jnp.clip(post.drawn_card_id.astype(jnp.int32), 0, MAX_CARDS - 1)
    drawn = (
        apply[:, None] & has_draw[:, None] & (card_axis[None, :] == drawn_card[:, None])
    )
    destination = jnp.where(
        post.play_successful, int(CardZone.FIREWORK), int(CardZone.DISCARD)
    ).astype(jnp.int8)
    card_zone = jnp.where(removed, destination[:, None], state.card_zone)
    card_zone = jnp.where(drawn, int(CardZone.HAND), card_zone).astype(jnp.int8)
    identity = jnp.clip(post.revealed_identity, 0, NUM_IDENTITIES - 1)
    revealed_mask = jnp.left_shift(jnp.uint32(1), identity.astype(jnp.uint32))
    literal_masks = jnp.where(
        removed[:, None, :], revealed_mask[:, None, None], state.literal_identity_masks
    )
    literal_masks = jnp.where(drawn[:, None, :], FULL_IDENTITY_MASK, literal_masks)
    cleared = removed | drawn
    advanced = state.replace(
        hand_card_ids=hand_card_ids,
        card_valid=state.card_valid | drawn,
        card_zone=card_zone,
        card_owner=card_owner,
        card_slot=card_slot,
        literal_identity_masks=literal_masks,
        literal_gotten=jnp.where(drawn, False, state.literal_gotten),
        meaning_identity_masks=clear_card_reasons(
            state.meaning_identity_masks, cleared
        ),
        card_source_mask_words=clear_card_sources(
            state.card_source_mask_words, cleared
        ),
    )
    return clear_source_note_cards(advanced, cleared)


def _post_action(
    authority_before: object,
    authority_after: object,
    selected_action_ids: jax.Array,
    accepted: jax.Array,
    topology: Topology,
) -> _PostAction:
    """Add the selected legality coordinate to projected real outcomes."""

    outcome = _project_outcome(
        authority_before, authority_after, selected_action_ids, topology
    )
    return _PostAction(accepted, *outcome)


def _advance_selected(
    state: HSMState,
    pre: _PreAction,
    post: _PostAction,
    analysis: ClueAnalysis,
    topology: Topology,
) -> HSMState:
    """Advance persistent convention state after one real selected action."""

    _, _, known_trash, chop = classify_discard(state, pre)
    next_state = advance_route_lifecycle(state, pre, post)
    next_state, source_id, source_available = allocate_clue_source(
        next_state,
        pre,
        post.accepted,
        analysis.good_touch.source_accepted,
    )
    accepted_clue = post.accepted & (pre.action_kind >= int(ActionKind.REVEAL_COLOR))
    next_state = jax.lax.cond(
        jnp.any(accepted_clue & source_available),
        lambda current: apply_accepted_clue(
            current,
            pre,
            accepted_clue,
            source_id,
            source_available,
            topology,
            analysis,
        ),
        lambda current: current,
        next_state,
    )
    next_state = _advance_card_registry(next_state, pre, post)
    next_state = next_state.replace(
        information_tokens=jnp.where(
            post.accepted, post.information_tokens, state.information_tokens
        ),
        fireworks=jnp.where(post.accepted[:, None], post.fireworks, state.fireworks),
        discard_counts=jnp.where(
            post.accepted[:, None], post.discard_counts, state.discard_counts
        ),
        early_game=state.early_game & ~(post.accepted & chop & ~known_trash),
    )
    next_state = retract_impossible_routes(next_state)
    next_state = next_state.replace(
        meaning_identity_masks=refresh_relationship_reasons(
            next_state.meaning_identity_masks,
            route_active=next_state.route_active,
            route_kind=next_state.route_kind,
            route_candidate_card_id=next_state.route_candidate_card_id,
            route_prerequisite_identity_masks=(
                next_state.route_prerequisite_identity_masks
            ),
            route_cursor=next_state.route_cursor,
            topology=topology,
        )
    )
    next_state = reclaim_unreferenced_sources(next_state)
    return next_state.replace(
        meaning_identity_masks=rebuild_good_touch_reasons(next_state, topology)
    )


def _select_lanes(
    choose: jax.Array, selected: HSMState, otherwise: HSMState
) -> HSMState:
    """Select complete persistent states independently by game lane."""

    def select(left: jax.Array, right: jax.Array) -> jax.Array:
        mask = choose.reshape((choose.shape[0],) + (1,) * (left.ndim - 1))
        return jnp.where(mask, left, right)

    return jax.tree.map(select, selected, otherwise)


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
        """Classify and advance one real selected action per game."""

        work = _classify_action_matrix(
            state,
            authority_before,
            selected_action_ids[:, None],
            selected_legal[:, None],
            self.topology,
        )
        accepted = selected_legal & ~reset_mask
        post = _post_action(
            authority_before,
            authority_after,
            selected_action_ids,
            accepted,
            self.topology,
        )
        advanced = _advance_selected(
            work.flat_state, work.pre, post, work.analysis, self.topology
        )
        advanced = _select_lanes(selected_legal, advanced, state)
        reset_state = self.initialize(authority_after)
        next_state = _select_lanes(reset_mask, reset_state, advanced)
        return HSMUpdate(
            next_state,
            work.result.follows[:, 0],
            work.result.violations[:, 0],
            work.result.capacity_overflow[:, 0],
        )
