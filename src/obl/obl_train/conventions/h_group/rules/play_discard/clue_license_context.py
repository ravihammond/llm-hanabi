"""Prepare observer-legal physical context for historical clue licenses."""

from __future__ import annotations

import jax.numpy as jnp

from ...canonical_semantics import (
    canonical_clue_identity_bits,
    canonical_focused_save_meanings,
    canonical_gtp_duplicate_projection,
    canonical_gtp_payload,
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
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ...replay.state import ActionKind, CardZone
from ...solver.knowledge_plan import build_clue_identity_mask
from ...solver.license_opportunities import CORRELATED_DUPLICATE_PREDICATE_COUNT
from ..clues.physical import (
    _compile_clue_physical_semantic_opportunities,
    _giver_visible_hand_geometry,
)
from ..relationships.projection import (
    canonical_play_connection_projection,
    effective_or_observer_identity_domains,
    literal_owner_identity_domains,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)


def _prepare_historical_clue_license_context(
    archive,
    request,
    result,
    acting_player,
    historical_replay,
):
    """Prepare actor-relative physical and direct-meaning clue evidence."""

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
    return (
        action_id,
        active,
        already_gotten_by_card,
        classification,
        clue_physical_semantics,
        correlated_duplicate_valid,
        correlated_gotten_card_ids,
        correlated_identity_masks,
        correlated_new_card_ids,
        critical_save,
        domain,
        five_save,
        focus_bad_touch_domain,
        focus_card,
        focus_good_touch_domain,
        focus_on_chop,
        focus_slot,
        follow_domain,
        hand,
        identity_bits,
        known_trash,
        newly_touched,
        peer_meaning,
        ready,
        ready_source_by_card,
        recipient_has_known_trash,
        safe_action,
        safe_focus_card,
        side_bad_touch_masks,
        side_good_touch_masks,
        side_new,
        slot_axis,
        two_save,
        violation_domain,
        waiting_play,
    )
