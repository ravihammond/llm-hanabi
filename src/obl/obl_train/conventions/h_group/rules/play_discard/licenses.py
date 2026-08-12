"""Licenses ownership moved from the mature compiler."""

from __future__ import annotations


from typing import TYPE_CHECKING


import jax.numpy as jnp
from jax import lax


from ...replay.projection import (
    HSMEvaluationRequest,
    ObserverReplayProjection,
)
from ...replay.state import (
    ActionKind,
    CardZone,
)
from ...canonical_semantics import (
    canonical_clue_identity_bits,
    canonical_focused_save_meanings,
    canonical_gtp_duplicate_projection,
    canonical_gtp_payload,
    canonical_save_principle,
    canonical_two_save_visible_copy_eligibility,
    canonical_visible_copy_matches,
)
from ...replay.copy_evidence import unreachable_identity_mask
from ...replay.hand_geometry import select_chop_slot
from ...replay.limits import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)


from ..meaning import (
    Classifier,
    EvidenceFlag,
    FocusedMeaning,
)

from ...projections.semantic import HSMResult

from ...solver.capacities import license_contribution_count

if TYPE_CHECKING:
    from ...solver.capacities import RuntimeShape
from ...solver.program import (
    ActionLicenseTable,
    KnowledgeFrameKind,
    LicenseKind,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
from ...solver.license_opportunities import (
    ActionLicenseOpportunities,
    CORRELATED_DUPLICATE_PREDICATE_COUNT,
    CorrelatedGoodTouchDuplicateOpportunities,
    RootActionLicenseOpportunities,
)
from ..relationships.licenses import response_license_source_values
from ..clues.physical import (
    _compile_clue_physical_semantic_opportunities,
    _compile_guarded_clue_license_opportunities,
    _giver_visible_hand_geometry,
)
from ..relationships.projection import (
    HistoricalSemanticReplay,
    canonical_play_connection_projection,
    effective_or_observer_identity_domains,
    literal_owner_identity_domains,
)
from ...solver.knowledge_plan import build_clue_identity_mask


def compile_action_license_opportunities(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
    acting_player: jnp.ndarray,
    historical_replay: HistoricalSemanticReplay,
    *,
    retained_action_id: jnp.ndarray | None = None,
) -> RootActionLicenseOpportunities:
    """Compile exact action licenses for one semantic root.

    The selected outer observer determines the surviving physical domains, but
    the historical actor interprets the action in each such world. Ordinary
    projected rule rows and hindsight physical predicates are emitted through
    this one canonical compiler.
    """
    transition = request.target_boundary.astype(jnp.int32)
    action_id = archive.transition_action_id[transition]
    kind = archive.transition_action_kind[transition]
    clue = (kind == int(ActionKind.REVEAL_COLOR)) | (
        kind == int(ActionKind.REVEAL_RANK)
    )
    hindsight_visible = transition < request.evidence_boundary
    hand = archive.hand_card_ids[
        transition, archive.transition_target_player[transition].astype(jnp.int32)
    ]
    safe_hand = jnp.clip(hand, 0, MAX_CARDS - 1)
    safe_action = jnp.clip(action_id, 0, MAX_ACTIONS - 1)
    classification = result.action_classification
    projected_focus_slot = classification.clue_focus_slot[safe_action].astype(jnp.int32)
    literal_focus_card = archive.focus_card_id[transition].astype(jnp.int32)
    focus_card = jnp.where(
        projected_focus_slot >= 0,
        hand[jnp.clip(projected_focus_slot, 0, MAX_HAND_SIZE - 1)],
        literal_focus_card,
    ).astype(jnp.int32)
    safe_focus_card = jnp.clip(focus_card, 0, MAX_CARDS - 1)
    domain = archive.card_identity_mask[safe_focus_card]
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    colors = identity_axis // 5
    ranks = identity_axis % 5
    fireworks = archive.fireworks[transition]
    ready = fireworks[colors] == ranks
    historical_timeline = historical_replay.timeline
    already_gotten_by_card = historical_timeline.already_gotten_before[transition]
    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    chop_slot = select_chop_slot(hand >= 0, already_gotten_by_card[safe_hand])
    focus_slot = archive.card_slot[transition, safe_focus_card].astype(jnp.int32)
    focus_on_chop = (focus_card >= 0) & (focus_slot == chop_slot)
    clue_value = archive.transition_clue_value[transition].astype(jnp.int32)
    is_color = archive.transition_clue_is_color[transition]
    trash_identity_mask = unreachable_identity_mask(
        fireworks, archive.discard_counts[transition]
    )
    remaining_copies = _COPY_COUNTS[identity_axis] - archive.discard_counts[
        transition, identity_axis
    ].astype(jnp.uint8)
    critical = remaining_copies == 1
    visible_hands = archive.hand_card_ids[transition]
    visible_safe = jnp.clip(visible_hands, 0, MAX_CARDS - 1)
    visible_domains = archive.card_identity_mask[visible_safe]
    visible_to_actor = (visible_hands >= 0) & (
        jnp.arange(MAX_PLAYERS, dtype=jnp.int8)[:, None] != acting_player
    )
    matching_visible = canonical_visible_copy_matches(
        visible_to_giver=visible_to_actor[None, :, :],
        visible_identity_domains=visible_domains[None, :, :],
        visible_card_ids=visible_hands[None, :, :],
        identity_bits=identity_bits,
        focus_card_id=jnp.broadcast_to(focus_card, (NUM_IDENTITIES,)),
        focus_can_be_identity=domain & identity_bits != 0,
    )
    visible_previously_touched = already_gotten_by_card[visible_safe] & (
        visible_hands >= 0
    )
    ordinary_two_eligible = canonical_two_save_visible_copy_eligibility(
        matching_visible, visible_hands, visible_previously_touched
    )
    clue_matches_identity = jnp.where(
        is_color, colors == clue_value, ranks == clue_value
    )
    save_meanings = canonical_focused_save_meanings(
        focus_on_chop=focus_on_chop,
        clue_is_color=is_color,
        clue_value=clue_value,
        focus_rank=ranks,
        focus_ready=ready,
        focus_critical=critical,
        focus_trash=trash_identity_mask & identity_bits != 0,
        focus_firework_rank=fireworks[colors],
        two_save_visible_copy_eligible=ordinary_two_eligible,
        clue_matches_focus=clue_matches_identity,
    )
    two_save_structural = canonical_focused_save_meanings(
        focus_on_chop=focus_on_chop,
        clue_is_color=is_color,
        clue_value=clue_value,
        focus_rank=ranks,
        focus_ready=ready,
        focus_critical=critical,
        focus_trash=trash_identity_mask & identity_bits != 0,
        focus_firework_rank=fireworks[colors],
        two_save_visible_copy_eligible=jnp.ones_like(
            ordinary_two_eligible, dtype=jnp.bool_
        ),
        clue_matches_focus=clue_matches_identity,
    ).two_save
    five_save = save_meanings.five_save
    two_save = save_meanings.two_save
    critical_save = save_meanings.critical_save
    recipient = archive.transition_target_player[transition].astype(jnp.int32)
    effective_identity_masks = historical_timeline.effective_identity_mask_before[
        transition
    ]
    literal_by_player = archive.literal_identity_mask_before[transition]
    prompt_identity_domains = literal_owner_identity_domains(
        literal_by_player, archive.card_owner_seat[transition]
    )
    source_domains = effective_or_observer_identity_domains(
        effective_identity_masks,
        archive.observer_identity_mask_by_boundary[transition, acting_player],
    )
    blocked_finesse_owner = historical_timeline.blocked_finesse_owner_before[transition]
    exact_connections = canonical_play_connection_projection(
        focus_identity=identity_axis.astype(jnp.int16),
        focus_card_id=jnp.broadcast_to(focus_card, (NUM_IDENTITIES,)),
        giver=acting_player,
        recipient=jnp.broadcast_to(recipient, (NUM_IDENTITIES,)),
        num_players=archive.num_players,
        fireworks=fireworks,
        hand_card_ids=visible_hands,
        card_in_hand=archive.card_zone[transition] == int(CardZone.HAND),
        card_owner=archive.card_owner_seat[transition],
        card_slot=archive.card_slot[transition],
        already_gotten_by_card=already_gotten_by_card,
        prompt_candidate_gotten_by_card=archive.literal_gotten_before[transition],
        prompt_identity_domains=prompt_identity_domains,
        finesse_identity_domains=source_domains,
        blocked_finesse_owner=blocked_finesse_owner,
    )
    waiting_play = exact_connections.waiting_play
    literal_recipient_masks = literal_by_player[recipient]
    known_trash = (
        (hand >= 0)
        & (literal_recipient_masks[safe_hand] != 0)
        & (literal_recipient_masks[safe_hand] & ~trash_identity_mask == 0)
    )
    recipient_has_known_trash = jnp.any(known_trash)
    touched_now = (hand >= 0) & archive.touched_card_mask[transition, safe_hand]
    newly_touched = touched_now & ~already_gotten_by_card[safe_hand]
    side_new = newly_touched & (hand != focus_card)
    ready_source_by_card = historical_replay.ready_play_source_by_card
    clue_identity_mask = build_clue_identity_mask(clue_value, is_color)
    clue_restriction = jnp.where(
        archive.touched_card_mask[transition],
        clue_identity_mask,
        jnp.bitwise_xor(clue_identity_mask, jnp.uint32(_FULL_IDENTITY_MASK)),
    )
    card_in_hand = archive.card_zone[transition] == int(CardZone.HAND)
    card_owner = archive.card_owner_seat[transition]
    recipient_hand_card = card_in_hand & (card_owner == recipient)
    source_post_clue_domains = source_domains & jnp.where(
        recipient_hand_card, clue_restriction, jnp.uint32(_FULL_IDENTITY_MASK)
    )
    outer_observer = request.perspective_player.astype(jnp.int32)
    outer_domains = effective_or_observer_identity_domains(
        effective_identity_masks,
        archive.observer_identity_mask_by_boundary[transition, outer_observer],
    )
    outer_post_clue_domains = outer_domains & jnp.where(
        recipient_hand_card, clue_restriction, jnp.uint32(_FULL_IDENTITY_MASK)
    )
    hand_domains = source_post_clue_domains[safe_hand]
    post_clue_gotten_by_card = (
        already_gotten_by_card | archive.touched_card_mask[transition]
    )
    clue_identity_lanes = canonical_clue_identity_bits(clue_value, is_color)
    duplicate_projection = canonical_gtp_duplicate_projection(
        source_identity_domains=source_post_clue_domains,
        outer_identity_domains=outer_post_clue_domains,
        card_in_hand=card_in_hand,
        card_owner=card_owner,
        already_gotten_after_clue=post_clue_gotten_by_card,
        newly_touched_by_card=archive.touched_card_mask[transition]
        & ~already_gotten_by_card,
        candidate_card_ids=hand,
        outer_hand_card_ids=archive.hand_card_ids[transition, outer_observer],
        clue_identity_bits=clue_identity_lanes,
        giver=acting_player,
        outer_observer=outer_observer,
    )
    _, _, hand_good_touch_masks, hand_bad_touch_masks = canonical_gtp_payload(
        candidate_identity_mask=hand_domains,
        newly_touched=newly_touched,
        duplicate_or_already_gotten_identity_mask=duplicate_projection.unary_identity_mask,
        trash_identity_mask=trash_identity_mask,
    )
    focus_good_touch_domain = hand_good_touch_masks[
        jnp.clip(focus_slot, 0, MAX_HAND_SIZE - 1)
    ]
    focus_bad_touch_domain = hand_bad_touch_masks[
        jnp.clip(focus_slot, 0, MAX_HAND_SIZE - 1)
    ]
    side_good_touch_masks = hand_good_touch_masks
    side_bad_touch_masks = hand_bad_touch_masks
    correlated_duplicate_valid = duplicate_projection.correlated_valid.reshape(
        (CORRELATED_DUPLICATE_PREDICATE_COUNT,)
    )
    correlated_new_card_ids = duplicate_projection.correlated_new_card_id.reshape(
        (CORRELATED_DUPLICATE_PREDICATE_COUNT,)
    )
    correlated_gotten_card_ids = duplicate_projection.correlated_gotten_card_id.reshape(
        (CORRELATED_DUPLICATE_PREDICATE_COUNT,)
    )
    correlated_identity_masks = duplicate_projection.correlated_identity_mask.reshape(
        (CORRELATED_DUPLICATE_PREDICATE_COUNT,)
    )
    active = (
        clue
        & hindsight_visible
        & (focus_card >= 0)
        & (action_id >= 0)
        & (acting_player == archive.transition_actor[transition])
    )
    giver_visible_cards, giver_visible_is_chop = _giver_visible_hand_geometry(
        visible_hands, acting_player, already_gotten_by_card
    )
    clue_physical_semantics = _compile_clue_physical_semantic_opportunities(
        active=active,
        focus_card_id=focus_card,
        focus_identity_domain=domain,
        clue_identity_bits=clue_identity_lanes,
        giver=acting_player,
        recipient=recipient,
        num_players=archive.num_players,
        connection_projection=exact_connections,
        blocked_finesse_owner=blocked_finesse_owner,
        outer_identity_domains=outer_post_clue_domains,
        giver_visible_card_ids=giver_visible_cards,
        giver_visible_is_chop=giver_visible_is_chop,
        two_save_structural=two_save_structural,
    )
    guarded_two_save_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(
            clue_physical_semantics.two_save_valid,
            clue_physical_semantics.focus_identity_mask,
            jnp.uint32(0),
        )
    )
    conditional_two_save = guarded_two_save_identity_mask & identity_bits != 0
    two_save &= ~conditional_two_save
    peer_meaning = ready | waiting_play | five_save | two_save | critical_save
    follow_domain = domain & jnp.bitwise_or.reduce(
        jnp.where(peer_meaning, identity_bits, jnp.uint32(0))
    )
    violation_domain = domain & ~follow_domain
    if retained_action_id is None:
        rule_follow = classification.rule_follow_mask
        rule_violation = classification.rule_violation_mask
        focused_meaning_valid = classification.focused_meaning_mask
        opportunity_action_id = safe_action
        override_active = active
        response_action_ids = None
    else:
        safe_retained_action = jnp.clip(retained_action_id, 0, MAX_ACTIONS - 1)
        rule_follow = lax.dynamic_index_in_dim(
            classification.rule_follow_mask, safe_retained_action, axis=1, keepdims=True
        )
        rule_violation = lax.dynamic_index_in_dim(
            classification.rule_violation_mask,
            safe_retained_action,
            axis=1,
            keepdims=True,
        )
        focused_meaning_valid = lax.dynamic_index_in_dim(
            classification.focused_meaning_mask,
            safe_retained_action,
            axis=0,
            keepdims=True,
        )
        opportunity_action_id = jnp.asarray(0, dtype=jnp.int32)
        override_active = active & (safe_retained_action == safe_action)
        response_action_ids = jnp.reshape(safe_retained_action, (1,))
    focused_meaning_domains = jnp.stack(
        (
            domain
            & jnp.bitwise_or.reduce(
                jnp.where(ready | waiting_play, identity_bits, jnp.uint32(0))
            ),
            domain
            & jnp.bitwise_or.reduce(jnp.where(five_save, identity_bits, jnp.uint32(0))),
            domain
            & jnp.bitwise_or.reduce(jnp.where(two_save, identity_bits, jnp.uint32(0))),
            domain
            & jnp.bitwise_or.reduce(
                jnp.where(critical_save, identity_bits, jnp.uint32(0))
            ),
        )
    )
    focused_meaning_physical_card_id = jnp.full(
        focused_meaning_valid.shape, -1, dtype=jnp.int32
    )
    focused_meaning_identity_mask = jnp.zeros(
        focused_meaning_valid.shape, dtype=jnp.uint32
    )
    focused_meaning_valid = focused_meaning_valid.at[opportunity_action_id].set(
        jnp.where(
            override_active,
            focused_meaning_domains != 0,
            focused_meaning_valid[opportunity_action_id],
        )
    )
    focused_meaning_physical_card_id = focused_meaning_physical_card_id.at[
        opportunity_action_id
    ].set(jnp.where(override_active & (focused_meaning_domains != 0), focus_card, -1))
    focused_meaning_identity_mask = focused_meaning_identity_mask.at[
        opportunity_action_id
    ].set(jnp.where(override_active, focused_meaning_domains, jnp.uint32(0)))
    focus_newly_gotten = jnp.any(newly_touched & (hand == focus_card))
    focus_already_gotten = already_gotten_by_card[safe_focus_card]
    focus_known_trash = known_trash[jnp.clip(focus_slot, 0, MAX_HAND_SIZE - 1)]
    focus_bad_touch_by_identity = focus_bad_touch_domain & identity_bits != 0
    save_principle_by_identity = canonical_save_principle(
        clue_valid=active,
        focus_on_chop=focus_on_chop,
        focus_newly_gotten=focus_newly_gotten,
        focus_bad_touch=focus_bad_touch_by_identity,
        focus_already_gotten=focus_already_gotten,
        focus_known_trash=focus_known_trash,
        recipient_has_known_trash=recipient_has_known_trash,
        protective_meaning=peer_meaning,
    )
    guarded_save_principle_by_identity = canonical_save_principle(
        clue_valid=active,
        focus_on_chop=focus_on_chop,
        focus_newly_gotten=focus_newly_gotten,
        focus_bad_touch=focus_bad_touch_by_identity,
        focus_already_gotten=focus_already_gotten,
        focus_known_trash=focus_known_trash,
        recipient_has_known_trash=recipient_has_known_trash,
        protective_meaning=jnp.ones_like(peer_meaning, dtype=jnp.bool_),
    )
    guarded_save_principle_by_lane = jnp.any(
        (
            clue_physical_semantics.focus_identity_mask[:, None]
            & identity_bits[None, :]
            != 0
        )
        & guarded_save_principle_by_identity[None, :],
        axis=1,
    )
    clue_physical_semantics = clue_physical_semantics.replace(
        save_principle_valid=clue_physical_semantics.set_opportunities.set_valid.reshape(
            _MAX_HISTORICAL_FOCUS_LANES, _PHYSICAL_SEMANTIC_VARIANT_COUNT
        )
        & guarded_save_principle_by_lane[:, None]
    )
    guarded_clue_licenses = _compile_guarded_clue_license_opportunities(
        clue_semantics=clue_physical_semantics,
        action_id=action_id,
        save_principle_by_lane=guarded_save_principle_by_lane,
    )
    save_principle_domain = domain & jnp.bitwise_or.reduce(
        jnp.where(save_principle_by_identity, identity_bits, jnp.uint32(0))
    )
    rule_override = jnp.zeros(rule_follow.shape, dtype=jnp.bool_)
    rule_override = rule_override.at[
        int(Classifier.FOCUSED_CLUE), opportunity_action_id
    ].set(override_active)
    rule_override = rule_override.at[
        int(Classifier.SAVE_PRINCIPLE), opportunity_action_id
    ].set(override_active)
    follow_predicate = jnp.zeros_like(rule_override, dtype=jnp.uint32)
    violation_predicate = jnp.zeros_like(rule_override, dtype=jnp.uint32)
    follow_predicate = follow_predicate.at[
        int(Classifier.FOCUSED_CLUE), opportunity_action_id
    ].set(jnp.where(override_active, follow_domain, jnp.uint32(0)))
    follow_predicate = follow_predicate.at[
        int(Classifier.SAVE_PRINCIPLE), opportunity_action_id
    ].set(jnp.where(override_active, save_principle_domain, jnp.uint32(0)))
    violation_predicate = violation_predicate.at[
        int(Classifier.FOCUSED_CLUE), opportunity_action_id
    ].set(jnp.where(override_active, violation_domain, jnp.uint32(0)))
    follow_valid = jnp.where(rule_override, follow_predicate != 0, rule_follow)
    violation_valid = jnp.where(rule_override, violation_predicate != 0, rule_violation)
    valid = (
        jnp.zeros((_LICENSE_CONTRIBUTION_COUNT,) + follow_valid.shape, dtype=jnp.bool_)
        .at[0]
        .set(follow_valid)
        .at[1]
        .set(violation_valid)
    )
    physical_predicate_count = (
        jnp.zeros(valid.shape, dtype=jnp.int32)
        .at[0]
        .set(rule_override & (follow_predicate != 0))
        .at[1]
        .set(rule_override & (violation_predicate != 0))
    )
    physical_card_ids = jnp.full(valid.shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32)
    physical_card_ids = physical_card_ids.at[0, :, :, 0].set(
        jnp.where(rule_override, focus_card, -1)
    )
    physical_card_ids = physical_card_ids.at[1, :, :, 0].set(
        jnp.where(rule_override, focus_card, -1)
    )
    physical_identity_masks = jnp.zeros(
        valid.shape + (MAX_HAND_SIZE,), dtype=jnp.uint32
    )
    physical_identity_masks = physical_identity_masks.at[0, :, :, 0].set(
        follow_predicate
    )
    physical_identity_masks = physical_identity_masks.at[1, :, :, 0].set(
        violation_predicate
    )
    side_count = jnp.sum(side_new, dtype=jnp.int32)
    side_positions = jnp.cumsum(side_new.astype(jnp.int32))
    follow_clause_card_ids = (
        jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int32)
        .at[0]
        .set(focus_card)
        .at[jnp.where(side_new, side_positions, MAX_HAND_SIZE)]
        .set(hand, mode="drop")
    )
    follow_clause_identity_masks = (
        jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32)
        .at[0]
        .set(focus_good_touch_domain)
        .at[jnp.where(side_new, side_positions, MAX_HAND_SIZE)]
        .set(side_good_touch_masks, mode="drop")
    )
    every_side_has_good_identity = jnp.all(~side_new | (side_good_touch_masks != 0))
    good_touch_clause_valid = (
        jnp.zeros((_LICENSE_CONTRIBUTION_COUNT,), dtype=jnp.bool_)
        .at[0]
        .set(active & (focus_good_touch_domain != 0) & every_side_has_good_identity)
        .at[1]
        .set(active & (focus_bad_touch_domain != 0))
        .at[2 + slot_axis]
        .set(
            active
            & side_new
            & (focus_good_touch_domain != 0)
            & (side_bad_touch_masks != 0)
        )
    )
    good_touch_predicate_count = (
        jnp.zeros((_LICENSE_CONTRIBUTION_COUNT,), dtype=jnp.int32)
        .at[0]
        .set(1 + side_count)
        .at[1]
        .set(1)
        .at[2 + slot_axis]
        .set(2)
    )
    good_touch_card_ids = jnp.full(
        (_LICENSE_CONTRIBUTION_COUNT, MAX_HAND_SIZE), -1, dtype=jnp.int32
    )
    good_touch_card_ids = good_touch_card_ids.at[0].set(follow_clause_card_ids)
    good_touch_card_ids = good_touch_card_ids.at[1, 0].set(focus_card)
    good_touch_card_ids = good_touch_card_ids.at[2 + slot_axis, 0].set(focus_card)
    good_touch_card_ids = good_touch_card_ids.at[2 + slot_axis, 1].set(hand)
    good_touch_identity_masks = jnp.zeros(
        (_LICENSE_CONTRIBUTION_COUNT, MAX_HAND_SIZE), dtype=jnp.uint32
    )
    good_touch_identity_masks = good_touch_identity_masks.at[0].set(
        follow_clause_identity_masks
    )
    good_touch_identity_masks = good_touch_identity_masks.at[1, 0].set(
        focus_bad_touch_domain
    )
    good_touch_identity_masks = good_touch_identity_masks.at[2 + slot_axis, 0].set(
        focus_good_touch_domain
    )
    good_touch_identity_masks = good_touch_identity_masks.at[2 + slot_axis, 1].set(
        side_bad_touch_masks
    )
    good_touch_classifier = int(Classifier.GOOD_TOUCH)
    valid = valid.at[:, good_touch_classifier, opportunity_action_id].set(
        jnp.where(
            override_active,
            good_touch_clause_valid,
            valid[:, good_touch_classifier, opportunity_action_id],
        )
    )
    physical_predicate_count = physical_predicate_count.at[
        :, good_touch_classifier, opportunity_action_id
    ].set(
        jnp.where(
            override_active,
            jnp.where(good_touch_clause_valid, good_touch_predicate_count, 0),
            physical_predicate_count[:, good_touch_classifier, opportunity_action_id],
        )
    )
    physical_card_ids = physical_card_ids.at[
        :, good_touch_classifier, opportunity_action_id
    ].set(
        jnp.where(
            override_active & good_touch_clause_valid[:, None],
            good_touch_card_ids,
            physical_card_ids[:, good_touch_classifier, opportunity_action_id],
        )
    )
    physical_identity_masks = physical_identity_masks.at[
        :, good_touch_classifier, opportunity_action_id
    ].set(
        jnp.where(
            override_active & good_touch_clause_valid[:, None],
            good_touch_identity_masks,
            physical_identity_masks[:, good_touch_classifier, opportunity_action_id],
        )
    )
    duplicate_shape = (CORRELATED_DUPLICATE_PREDICATE_COUNT, follow_valid.shape[1])
    duplicate_clause_valid = override_active & correlated_duplicate_valid
    good_touch_duplicate_valid = (
        jnp.zeros(duplicate_shape, dtype=jnp.bool_)
        .at[:, opportunity_action_id]
        .set(duplicate_clause_valid)
    )
    good_touch_duplicate_new_card_id = (
        jnp.full(duplicate_shape, -1, dtype=jnp.int32)
        .at[:, opportunity_action_id]
        .set(jnp.where(duplicate_clause_valid, correlated_new_card_ids, -1))
    )
    good_touch_duplicate_gotten_card_id = (
        jnp.full(duplicate_shape, -1, dtype=jnp.int32)
        .at[:, opportunity_action_id]
        .set(jnp.where(duplicate_clause_valid, correlated_gotten_card_ids, -1))
    )
    good_touch_duplicate_identity_mask = (
        jnp.zeros(duplicate_shape, dtype=jnp.uint32)
        .at[:, opportunity_action_id]
        .set(
            jnp.where(duplicate_clause_valid, correlated_identity_masks, jnp.uint32(0))
        )
    )
    response_source_transition = response_license_source_values(
        archive=archive,
        request=request,
        result=result,
        semantic_actor=acting_player,
        connection_source_values=result.play_connections.source_transition_index,
        obligation_source_values=result.obligations.source_transition_index,
        missing_value=MAX_TRANSITIONS,
        action_ids=response_action_ids,
    ).astype(jnp.int16)
    focused_play = classification.focused_meaning_mask[:, int(FocusedMeaning.PLAY)]
    connection_action_ids = jnp.nonzero(
        focused_play, size=result.play_connections.valid.size, fill_value=0
    )[0]
    connection_axis = jnp.arange(result.play_connections.valid.size, dtype=jnp.int32)
    current_connection = (
        result.play_connections.valid
        & (result.play_connections.source_transition_index == request.target_boundary)
        & (connection_axis < jnp.sum(focused_play, dtype=jnp.int32))
    )
    prerequisite_axis = jnp.arange(
        result.play_connections.prerequisite_card_ids.shape[1], dtype=jnp.int32
    )
    prerequisite_valid = current_connection[:, None] & (
        prerequisite_axis[None, :] < result.play_connections.prerequisite_count[:, None]
    )
    prerequisite_cards = jnp.clip(
        result.play_connections.prerequisite_card_ids, 0, MAX_CARDS - 1
    )
    prerequisite_sources = ready_source_by_card[prerequisite_cards]
    every_prerequisite_has_source = jnp.all(
        ~prerequisite_valid | (prerequisite_sources >= 0), axis=1
    )
    connection_dependency_count = jnp.where(
        current_connection
        & (result.play_connections.prerequisite_count > 0)
        & every_prerequisite_has_source,
        result.play_connections.prerequisite_count,
        0,
    ).astype(jnp.int32)
    connection_dependencies = jnp.where(
        prerequisite_valid & every_prerequisite_has_source[:, None],
        prerequisite_sources,
        jnp.int16(-1),
    )[:, :_MAX_PLAY_PREREQUISITES]
    if retained_action_id is None:
        dependency_actions = jnp.where(
            current_connection, connection_action_ids, MAX_ACTIONS
        )
        opportunity_action_count = MAX_ACTIONS
        waiting_play = classification.semantic_evidence_mask[
            :, int(EvidenceFlag.PLAY_WAITING)
        ]
    else:
        selected_connection = current_connection & (
            connection_action_ids == safe_retained_action
        )
        dependency_actions = jnp.where(selected_connection, 0, 1)
        opportunity_action_count = 1
        waiting_play = lax.dynamic_index_in_dim(
            classification.semantic_evidence_mask[:, int(EvidenceFlag.PLAY_WAITING)],
            safe_retained_action,
            axis=0,
            keepdims=True,
        )
    action_dependency_count = (
        jnp.zeros((opportunity_action_count,), dtype=jnp.int32)
        .at[dependency_actions]
        .set(connection_dependency_count, mode="drop")
    )
    action_dependencies = (
        jnp.full(
            (opportunity_action_count, _MAX_PLAY_PREREQUISITES), -1, dtype=jnp.int16
        )
        .at[dependency_actions]
        .set(connection_dependencies, mode="drop")
    )
    dependent_waiting = waiting_play & (action_dependency_count > 0)
    source_transition_index = jnp.broadcast_to(
        response_source_transition[None, :, :], valid.shape
    )
    source_transition_index = source_transition_index.at[
        0, int(Classifier.FOCUSED_CLUE)
    ].set(
        jnp.where(
            dependent_waiting,
            jnp.int16(-1),
            source_transition_index[0, int(Classifier.FOCUSED_CLUE)],
        )
    )
    required_source_count = jnp.zeros(valid.shape, dtype=jnp.int32)
    required_source_count = required_source_count.at[
        0, int(Classifier.FOCUSED_CLUE)
    ].set(jnp.where(dependent_waiting, action_dependency_count, 0))
    required_source_count = required_source_count.at[
        3, int(Classifier.FOCUSED_CLUE)
    ].set(jnp.where(dependent_waiting, action_dependency_count, 0))
    required_source_transition_indices = jnp.full(
        valid.shape + (_MAX_PLAY_PREREQUISITES,), -1, dtype=jnp.int16
    )
    required_dependencies = jnp.where(
        dependent_waiting[:, None], action_dependencies, jnp.int16(-1)
    )
    required_source_transition_indices = required_source_transition_indices.at[
        0, int(Classifier.FOCUSED_CLUE)
    ].set(required_dependencies)
    required_source_transition_indices = required_source_transition_indices.at[
        3, int(Classifier.FOCUSED_CLUE)
    ].set(required_dependencies)
    fallback_violation = dependent_waiting & follow_valid[int(Classifier.FOCUSED_CLUE)]
    valid = valid.at[2, int(Classifier.FOCUSED_CLUE)].set(fallback_violation)
    valid = valid.at[3, int(Classifier.FOCUSED_CLUE)].set(fallback_violation)
    positive = valid.at[3, int(Classifier.FOCUSED_CLUE)].set(False)
    source_transition_index = source_transition_index.at[
        2:4, int(Classifier.FOCUSED_CLUE)
    ].set(jnp.int16(-1))
    physical_predicate_count = physical_predicate_count.at[
        2, int(Classifier.FOCUSED_CLUE)
    ].set(
        jnp.where(
            fallback_violation,
            physical_predicate_count[0, int(Classifier.FOCUSED_CLUE)],
            0,
        )
    )
    physical_predicate_count = physical_predicate_count.at[
        3, int(Classifier.FOCUSED_CLUE)
    ].set(
        jnp.where(
            fallback_violation,
            physical_predicate_count[0, int(Classifier.FOCUSED_CLUE)],
            0,
        )
    )
    physical_card_ids = physical_card_ids.at[2, int(Classifier.FOCUSED_CLUE)].set(
        jnp.where(
            fallback_violation[:, None],
            physical_card_ids[0, int(Classifier.FOCUSED_CLUE)],
            -1,
        )
    )
    physical_card_ids = physical_card_ids.at[3, int(Classifier.FOCUSED_CLUE)].set(
        jnp.where(
            fallback_violation[:, None],
            physical_card_ids[0, int(Classifier.FOCUSED_CLUE)],
            -1,
        )
    )
    physical_identity_masks = physical_identity_masks.at[
        2, int(Classifier.FOCUSED_CLUE)
    ].set(
        jnp.where(
            fallback_violation[:, None],
            physical_identity_masks[0, int(Classifier.FOCUSED_CLUE)],
            jnp.uint32(0),
        )
    )
    physical_identity_masks = physical_identity_masks.at[
        3, int(Classifier.FOCUSED_CLUE)
    ].set(
        jnp.where(
            fallback_violation[:, None],
            physical_identity_masks[0, int(Classifier.FOCUSED_CLUE)],
            jnp.uint32(0),
        )
    )
    reference_padding = jnp.full(valid.shape, -1, dtype=jnp.int32)
    return RootActionLicenseOpportunities(
        ordinary=ActionLicenseOpportunities(
            valid=valid,
            positive=positive,
            kind=jnp.broadcast_to(
                jnp.asarray(
                    (int(LicenseKind.FOLLOW),)
                    + (int(LicenseKind.VIOLATION),) * (_LICENSE_CONTRIBUTION_COUNT - 1),
                    dtype=jnp.uint8,
                )[:, None, None],
                valid.shape,
            ),
            decision_id=reference_padding,
            guard_id=reference_padding,
            source_transition_index=source_transition_index,
            required_source_count=required_source_count,
            required_source_transition_indices=required_source_transition_indices,
            physical_predicate_count=physical_predicate_count,
            physical_card_ids=physical_card_ids,
            physical_identity_masks=physical_identity_masks,
            physical_predicate_set_count=jnp.zeros(valid.shape, dtype=jnp.int32),
            physical_predicate_set_handle=jnp.full(
                valid.shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32
            ),
            physical_predicate_set_expected=jnp.ones(
                valid.shape + (MAX_HAND_SIZE,), dtype=jnp.bool_
            ),
            focused_meaning_valid=focused_meaning_valid,
            focused_meaning_physical_card_id=focused_meaning_physical_card_id,
            focused_meaning_identity_mask=focused_meaning_identity_mask,
        ),
        correlated_good_touch_duplicates=CorrelatedGoodTouchDuplicateOpportunities(
            valid=good_touch_duplicate_valid,
            new_card_id=good_touch_duplicate_new_card_id,
            gotten_card_id=good_touch_duplicate_gotten_card_id,
            identity_mask=good_touch_duplicate_identity_mask,
        ),
        clue_physical_semantics=clue_physical_semantics,
        guarded_clue_licenses=guarded_clue_licenses,
    )
