"""Bounded forward-only H-Group convention reward prototype."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from clue_analysis import ClueAnalysis, analyze_clue, empty_clue_analysis
from clue_update import apply_accepted_clue
from discard_semantics import classify_discard
from early_game_semantics import qualifying_clue_remains
from hierarchy import RuleKind, empty_rule_bits, reduce_hierarchy
from meaning_state import (
    MeaningKind,
    clear_card_reasons,
    empty_meaning_masks,
    rebuild_good_touch_reasons,
    refresh_relationship_reasons,
)
from relationship_lifecycle import advance_route_lifecycle, retract_impossible_routes
from route_store import empty_routes
from source_state import (
    allocate_clue_source,
    clear_card_sources,
    clear_source_note_cards,
    empty_sources,
    reclaim_unreferenced_sources,
)
from topology import DEFAULT_TOPOLOGY, TopologySpec
from trash_semantics import trash_identity_membership

from reward_types import (
    FULL_IDENTITY_MASK,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_PREREQUISITES,
    NUM_IDENTITIES,
    ActionKind,
    CardZone,
    InitialPublicState,
    PostActionEvidence,
    PreActionEvidence,
    PublicTurnEvidence,
    ROUTE_EXPECTS_PLAY_TABLE,
    ROUTE_IS_SAVE_TABLE,
    RewardSummary,
    RewardUpdate,
    RouteKind,
)


def _selected_literal_mask(
    summary: RewardSummary, pre: PreActionEvidence
) -> jnp.ndarray:
    """Gather the acting owner's literal domain for the selected Stable Card."""

    batch = jnp.arange(summary.turn.shape[0], dtype=jnp.int32)
    actor = jnp.clip(pre.actor.astype(jnp.int32), 0, MAX_PLAYERS - 1)
    card = jnp.clip(pre.card_id.astype(jnp.int32), 0, MAX_CARDS - 1)
    valid = (pre.card_id >= 0) & summary.card_valid[batch, card]
    return jnp.where(
        valid,
        summary.literal_identity_masks[batch, actor, card],
        jnp.uint32(0),
    )


def _selected_play_mask(summary: RewardSummary, pre: PreActionEvidence) -> jnp.ndarray:
    """Gather a semantic Play note, falling back to the literal domain."""

    batch = jnp.arange(summary.turn.shape[0], dtype=jnp.int32)
    card = jnp.clip(pre.card_id.astype(jnp.int32), 0, MAX_CARDS - 1)
    actor = jnp.clip(pre.actor.astype(jnp.int32), 0, MAX_PLAYERS - 1)
    play_note = (
        summary.meaning_identity_masks[batch, actor, card, int(MeaningKind.PLAY_READY)]
        | summary.meaning_identity_masks[
            batch, actor, card, int(MeaningKind.PLAY_WAITING)
        ]
    )
    literal = _selected_literal_mask(summary, pre)
    return jnp.where(play_note != 0, play_note, literal)


def _known_playable_masks(
    summary: RewardSummary, identity_masks: jnp.ndarray
) -> jnp.ndarray:
    """Return whether every supported identity in each mask is playable."""

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    supported = (identity_masks[..., None] & identity_bits) != 0
    playable = summary.fireworks[:, identity_axis // 5] == identity_axis % 5
    query = playable.reshape(
        (playable.shape[0],) + (1,) * (identity_masks.ndim - 1) + (NUM_IDENTITIES,)
    )
    return jnp.any(supported, axis=-1) & jnp.all(~supported | query, axis=-1)


def _classify_known_play(
    summary: RewardSummary, pre: PreActionEvidence
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Conservatively classify a play from pre-action literal knowledge."""

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    selected_mask = _selected_play_mask(summary, pre)
    supported = (selected_mask[:, None] & identity_bits[None, :]) != 0
    colors = identity_axis // 5
    ranks = identity_axis % 5
    playable = summary.fireworks[:, colors] == ranks[None, :]
    has_support = jnp.any(supported, axis=1)
    known_playable = _known_playable_masks(summary, selected_mask)
    known_unplayable = has_support & jnp.all(~supported | ~playable, axis=1)
    is_play = pre.action_kind == int(ActionKind.PLAY)
    eligible = pre.active & is_play & ~summary.overflow
    return eligible & known_playable, eligible & known_unplayable


def _classify_active_routes(
    summary: RewardSummary, pre: PreActionEvidence
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Emit response-rule bits from the highest-priority live routes."""

    owned = summary.route_active & (summary.route_owner == pre.actor[:, None])
    is_save = ROUTE_IS_SAVE_TABLE[summary.route_kind.astype(jnp.int32)]
    is_hard_response = summary.route_kind >= int(RouteKind.PROMPT)
    selected_prescription = (pre.action_kind[:, None] == int(ActionKind.PLAY)) & (
        pre.card_id[:, None] == summary.route_candidate_card_id
    )
    is_play_route = summary.route_kind == int(RouteKind.PLAY)
    selected_play_ready = selected_prescription & (
        ~is_play_route
        | _known_playable_masks(summary, _selected_play_mask(summary, pre))[:, None]
    )
    selected_saved_discard = (
        is_save
        & (pre.action_kind[:, None] == int(ActionKind.DISCARD))
        & (pre.card_id[:, None] == summary.route_focus_card_id)
    )
    applicable = owned & (
        is_hard_response | selected_play_ready | selected_saved_discard
    )
    highest_priority = jnp.max(
        jnp.where(applicable, summary.route_priority, jnp.uint8(0)), axis=1
    )
    highest = applicable & (summary.route_priority == highest_priority[:, None])
    any_highest = jnp.any(highest, axis=1)
    satisfies = ~is_save & selected_prescription
    contradicts = (is_hard_response & ~selected_prescription) | selected_saved_discard
    follows = any_highest & jnp.all(~highest | satisfies, axis=1)
    violates = any_highest & jnp.all(~highest | contradicts, axis=1)
    route_to_rule = jnp.asarray(
        [
            int(RuleKind.PLAY_RESPONSE),
            int(RuleKind.SAVE_PRINCIPLE),
            int(RuleKind.PLAY_RESPONSE),
            int(RuleKind.PROMPT_RESPONSE),
            int(RuleKind.FINESSE_RESPONSE),
        ],
        dtype=jnp.int8,
    )
    selected_rule = jnp.max(
        jnp.where(
            highest,
            route_to_rule[summary.route_kind.astype(jnp.int32)],
            jnp.int8(0),
        ),
        axis=1,
    )
    rule_axis = jnp.arange(len(RuleKind), dtype=jnp.int8)
    return (
        follows[:, None] & (rule_axis[None, :] == selected_rule[:, None]),
        violates[:, None] & (rule_axis[None, :] == selected_rule[:, None]),
    )


def _classify_clue(
    summary: RewardSummary,
    pre: PreActionEvidence,
    analysis: ClueAnalysis,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Emit independent Focused-Clue and Good-Touch rule evidence."""

    direct_valid = analysis.direct_play_lanes
    connection_valid = analysis.connection_lanes
    supported = analysis.supported_focus_lanes
    save_valid = analysis.save.valid
    is_clue = pre.action_kind >= int(ActionKind.REVEAL_COLOR)
    focus_valid = (pre.focus_card_id >= 0) & jnp.any(pre.touched_card_mask, axis=1)
    recognized = direct_valid | connection_valid | save_valid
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
    good_follow = (
        is_clue
        & focus_valid
        & jnp.any(supported, axis=1)
        & analysis.effective_gtp_follow
        & capacity_ok
    )
    good_violation = focus_valid & analysis.effective_gtp_violation & capacity_ok
    follows, violates = empty_rule_bits(summary.turn.shape[0])
    follows = follows.at[:, int(RuleKind.FOCUSED_CLUE)].set(focus_follow)
    follows = follows.at[:, int(RuleKind.GOOD_TOUCH)].set(good_follow)
    follows = follows.at[:, int(RuleKind.SAVE_PRINCIPLE)].set(
        jnp.any(save_valid, axis=1) & capacity_ok
    )
    violates = violates.at[:, int(RuleKind.FOCUSED_CLUE)].set(focus_violation)
    violates = violates.at[:, int(RuleKind.GOOD_TOUCH)].set(good_violation)
    return follows, violates


def _selected_action_matches(
    summary: RewardSummary,
    pre: PreActionEvidence,
    selected_action: jnp.ndarray,
    topology: TopologySpec,
) -> jnp.ndarray:
    """Match Canonical Action ID to topology-specific pre-action facts."""

    batch = jnp.arange(summary.turn.shape[0], dtype=jnp.int32)
    safe_card = jnp.clip(pre.card_id.astype(jnp.int32), 0, MAX_CARDS - 1)
    slot = summary.card_slot[batch, safe_card].astype(jnp.int32)
    relative_target = (pre.target_player - pre.actor) % topology.num_players - 1
    clue_offset = relative_target.astype(jnp.int32) * 5 + pre.clue_value
    hand_size = topology.hand_size
    color_axis_size = (topology.num_players - 1) * 5
    expected = jnp.where(
        pre.action_kind == int(ActionKind.DISCARD),
        slot,
        jnp.where(
            pre.action_kind == int(ActionKind.PLAY),
            hand_size + slot,
            jnp.where(
                pre.action_kind == int(ActionKind.REVEAL_COLOR),
                2 * hand_size + clue_offset,
                2 * hand_size + color_axis_size + clue_offset,
            ),
        ),
    )
    return selected_action.astype(jnp.int32) == expected.astype(jnp.int32)


def _classify(
    summary: RewardSummary,
    pre: PreActionEvidence,
    selected_action: jnp.ndarray,
    topology: TopologySpec,
    analysis: ClueAnalysis,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Collect every applicable rule contribution, then reduce exactly once."""

    rule_follow, rule_violation = _classify_active_routes(summary, pre)
    play_follow, play_violation = _classify_known_play(summary, pre)
    discard_follow, discard_violation, known_trash, chop = classify_discard(
        summary, pre
    )
    early_discard = summary.early_game & chop & ~known_trash
    clue_remains = jax.lax.cond(
        jnp.any(early_discard),
        lambda _: qualifying_clue_remains(summary, pre, topology),
        lambda _: jnp.zeros_like(early_discard),
        operand=None,
    )
    early_follow = early_discard & ~clue_remains
    early_violation = early_discard & clue_remains
    clue_follow, clue_violation = _classify_clue(summary, pre, analysis)
    rule_follow |= clue_follow
    rule_violation |= clue_violation
    play_row = int(RuleKind.PLAY_RESPONSE)
    discard_row = int(RuleKind.TRASH_BEFORE_CHOP)
    early_row = int(RuleKind.EARLY_GAME)
    rule_follow = rule_follow.at[:, play_row].set(
        rule_follow[:, play_row] | play_follow
    )
    rule_violation = rule_violation.at[:, play_row].set(
        rule_violation[:, play_row] | play_violation
    )
    rule_follow = rule_follow.at[:, discard_row].set(
        rule_follow[:, discard_row] | discard_follow
    )
    rule_violation = rule_violation.at[:, discard_row].set(
        rule_violation[:, discard_row] | discard_violation
    )
    rule_follow = rule_follow.at[:, early_row].set(
        rule_follow[:, early_row] | early_follow
    )
    rule_violation = rule_violation.at[:, early_row].set(
        rule_violation[:, early_row] | early_violation
    )
    hierarchy = reduce_hierarchy(rule_follow, rule_violation)
    causal_coordinate = (
        pre.active
        & (pre.generation_id == summary.generation_id)
        & (pre.turn == summary.turn)
        & (pre.actor == summary.current_player)
        & ~summary.terminal
        & ~summary.overflow
        & _selected_action_matches(summary, pre, selected_action, topology)
    )
    return (
        hierarchy.follows & causal_coordinate,
        hierarchy.violates & causal_coordinate,
    )


def _advance_card_registry(
    summary: RewardSummary,
    pre: PreActionEvidence,
    post: PostActionEvidence,
) -> RewardSummary:
    """Apply one public card removal, compaction, reveal, and optional draw."""

    batch_size = summary.turn.shape[0]
    batch = jnp.arange(batch_size, dtype=jnp.int32)
    actor = jnp.clip(pre.actor.astype(jnp.int32), 0, MAX_PLAYERS - 1)
    safe_removed = jnp.clip(pre.card_id.astype(jnp.int32), 0, MAX_CARDS - 1)
    card_action = pre.action_kind <= int(ActionKind.PLAY)
    apply = post.accepted & card_action & (pre.card_id >= 0)
    row = summary.hand_card_ids[batch, actor]
    removed_slot = summary.card_slot[batch, safe_removed].astype(jnp.int32)
    slots = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    source_slots = jnp.minimum(
        jnp.where(slots[None, :] < removed_slot[:, None], slots, slots + 1),
        MAX_HAND_SIZE - 1,
    )
    compacted = jnp.take_along_axis(row, source_slots, axis=1)
    compacted = compacted.at[:, MAX_HAND_SIZE - 1].set(-1)
    has_draw = post.drawn_card_id >= 0
    draw_slot = jnp.sum(compacted >= 0, axis=1).astype(jnp.int32)
    safe_draw_slot = jnp.clip(draw_slot, 0, MAX_HAND_SIZE - 1)
    current_draw_slot = compacted[batch, safe_draw_slot]
    compacted = compacted.at[batch, safe_draw_slot].set(
        jnp.where(has_draw, post.drawn_card_id, current_draw_slot)
    )
    owner_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int32)
    actor_row = owner_axis[None, :] == actor[:, None]
    hand_card_ids = jnp.where(
        apply[:, None, None] & actor_row[:, :, None],
        compacted[:, None, :],
        summary.hand_card_ids,
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    new_membership = compacted[:, None, :] == card_axis[None, :, None]
    new_in_actor_hand = jnp.any(new_membership, axis=2)
    new_slot = jnp.argmax(new_membership.astype(jnp.int8), axis=2)
    old_actor_card = summary.card_owner == actor[:, None]
    clear_old = apply[:, None] & old_actor_card
    install_new = apply[:, None] & new_in_actor_hand
    card_owner = jnp.where(clear_old, -1, summary.card_owner)
    card_owner = jnp.where(install_new, actor[:, None], card_owner).astype(jnp.int8)
    card_slot = jnp.where(clear_old, -1, summary.card_slot)
    card_slot = jnp.where(install_new, new_slot, card_slot).astype(jnp.int8)
    removed = apply[:, None] & (card_axis[None, :] == safe_removed[:, None])
    safe_draw = jnp.clip(post.drawn_card_id.astype(jnp.int32), 0, MAX_CARDS - 1)
    drawn = (
        apply[:, None] & has_draw[:, None] & (card_axis[None, :] == safe_draw[:, None])
    )
    destination = jnp.where(
        post.play_successful,
        int(CardZone.FIREWORK),
        int(CardZone.DISCARD),
    ).astype(jnp.uint8)
    card_zone = jnp.where(removed, destination[:, None], summary.card_zone)
    card_zone = jnp.where(drawn, int(CardZone.HAND), card_zone).astype(jnp.uint8)
    safe_revealed = jnp.clip(post.revealed_identity, 0, NUM_IDENTITIES - 1)
    revealed_mask = jnp.left_shift(jnp.uint32(1), safe_revealed.astype(jnp.uint32))
    literal_masks = jnp.where(
        removed[:, None, :],
        revealed_mask[:, None, None],
        summary.literal_identity_masks,
    )
    literal_masks = jnp.where(drawn[:, None, :], FULL_IDENTITY_MASK, literal_masks)
    meaning_identity_masks = clear_card_reasons(
        summary.meaning_identity_masks,
        removed | drawn,
    )
    card_source_mask_words = clear_card_sources(
        summary.card_source_mask_words,
        removed | drawn,
    )
    advanced = summary.replace(
        hand_card_ids=hand_card_ids,
        card_valid=summary.card_valid | drawn,
        card_zone=card_zone,
        card_owner=card_owner,
        card_slot=card_slot,
        literal_identity_masks=literal_masks,
        literal_gotten=jnp.where(drawn, False, summary.literal_gotten),
        meaning_identity_masks=meaning_identity_masks,
        card_source_mask_words=card_source_mask_words,
    )
    return clear_source_note_cards(advanced, removed | drawn)


@dataclass(frozen=True)
class HGroupRewardMachine:
    """Exploratory fixed-capacity forward convention transducer."""

    route_capacity: int = 64
    topology: TopologySpec = DEFAULT_TOPOLOGY

    def initialize(self, state: InitialPublicState) -> RewardSummary:
        """Initialize one batched Reward Summary from boundary-zero public state."""

        batch_size = state.generation_id.shape[0]
        return RewardSummary(
            generation_id=state.generation_id,
            turn=jnp.zeros((batch_size,), dtype=jnp.int16),
            current_player=state.current_player,
            information_tokens=state.information_tokens,
            life_tokens=state.life_tokens,
            fireworks=state.fireworks,
            discard_counts=state.discard_counts,
            terminal=state.terminal,
            early_game=jnp.ones((batch_size,), dtype=jnp.bool_),
            hand_card_ids=state.hand_card_ids,
            card_valid=state.card_valid,
            card_zone=state.card_zone,
            card_owner=state.card_owner,
            card_slot=state.card_slot,
            literal_identity_masks=state.literal_identity_masks,
            literal_gotten=state.literal_gotten,
            meaning_identity_masks=empty_meaning_masks(batch_size),
            **empty_sources(batch_size),
            **empty_routes(batch_size, self.route_capacity),
            overflow=jnp.zeros((batch_size,), dtype=jnp.bool_),
        )

    def update(
        self,
        previous_summary: RewardSummary,
        public_turn_evidence: PublicTurnEvidence,
        selected_action: jnp.ndarray,
    ) -> RewardUpdate:
        """Classify from pre-action state, then advance with accepted evidence."""

        pre = public_turn_evidence.pre_action
        post = public_turn_evidence.post_action
        is_clue = pre.action_kind >= int(ActionKind.REVEAL_COLOR)
        analysis = jax.lax.cond(
            jnp.any(is_clue),
            lambda _: analyze_clue(previous_summary, pre, self.topology),
            lambda _: empty_clue_analysis(previous_summary),
            operand=None,
        )
        follows, violates = _classify(
            previous_summary,
            pre,
            selected_action,
            self.topology,
            analysis,
        )
        accepted = public_turn_evidence.post_action.accepted
        _, _, known_trash, chop = classify_discard(previous_summary, pre)
        next_summary = advance_route_lifecycle(previous_summary, pre, post)
        next_summary, source_id, source_available = allocate_clue_source(
            next_summary,
            pre,
            accepted,
            analysis.good_touch.source_accepted,
        )
        is_accepted_clue = accepted & is_clue
        next_summary = jax.lax.cond(
            jnp.any(is_accepted_clue & source_available),
            lambda current: apply_accepted_clue(
                current,
                pre,
                is_accepted_clue,
                source_id,
                source_available,
                self.topology,
                analysis,
            ),
            lambda current: current,
            next_summary,
        )
        next_summary = _advance_card_registry(next_summary, pre, post)
        next_summary = next_summary.replace(
            turn=jnp.where(accepted, previous_summary.turn + 1, previous_summary.turn),
            current_player=jnp.where(
                accepted, post.next_player, previous_summary.current_player
            ),
            information_tokens=jnp.where(
                accepted, post.information_tokens, previous_summary.information_tokens
            ),
            life_tokens=jnp.where(
                accepted, post.life_tokens, previous_summary.life_tokens
            ),
            fireworks=jnp.where(
                accepted[:, None], post.fireworks, previous_summary.fireworks
            ),
            discard_counts=jnp.where(
                accepted[:, None], post.discard_counts, previous_summary.discard_counts
            ),
            terminal=jnp.where(accepted, post.terminal, previous_summary.terminal),
            early_game=previous_summary.early_game & ~(accepted & chop & ~known_trash),
        )
        next_summary = retract_impossible_routes(next_summary)
        next_summary = next_summary.replace(
            meaning_identity_masks=refresh_relationship_reasons(
                next_summary.meaning_identity_masks,
                route_active=next_summary.route_active,
                route_kind=next_summary.route_kind,
                route_candidate_card_id=next_summary.route_candidate_card_id,
                route_prerequisite_identity_masks=(
                    next_summary.route_prerequisite_identity_masks
                ),
                route_cursor=next_summary.route_cursor,
                topology=self.topology,
            )
        )
        next_summary = reclaim_unreferenced_sources(next_summary)
        next_summary = next_summary.replace(
            meaning_identity_masks=rebuild_good_touch_reasons(
                next_summary, self.topology
            )
        )
        return RewardUpdate(next_summary, follows, violates)
