"""Prepare observer-legal physical context for historical clue licenses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

from ..canonical import (
    canonical_clue_identity_bits,
    canonical_focused_save_meanings,
    canonical_gtp_duplicate_projection,
    canonical_gtp_payload,
    canonical_two_save_visible_copy_eligibility,
    canonical_visible_copy_matches,
)
from ...replay.hand_geometry import select_chop_slot
from ...replay.limits import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NUM_IDENTITIES,
)
from ...replay.preparation import PreparedReplayBoundary
from ...replay.state import ActionKind, CardZone
from ...solver.knowledge_plan import build_clue_identity_mask
from ...solver.license_opportunities import CORRELATED_DUPLICATE_PREDICATE_COUNT
from ...solver.license_opportunities import CluePhysicalSemanticOpportunities
from .physical import (
    compile_clue_physical_semantic_opportunities,
    giver_visible_hand_geometry,
)
from ..evidence import ActionClassification
from ..relationships.clue_context import prepare_historical_clue_relationship_context
from ..relationships.projection import (
    HistoricalSemanticReplay,
    apply_effective_identity_restrictions,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1


@dataclass(frozen=True)
class HistoricalClueLicenseContext:
    """Rule-ready evidence for one historical clue at its Replay Boundary.

    The value groups the focus meaning, Good Touch evidence, connection state,
    and response geometry that one Action License compilation consumes. Every
    physical field originates in ``PreparedReplayBoundary``; convention-derived
    fields originate in the historical semantic replay.

    Attributes:
        action_id: Accepted Canonical Action ID at the target boundary.
        active: Whether the target is a visible clue by the supplied actor.
        already_gotten_by_card: Pre-clue gotten state by Stable Card ID.
        classification: Projected peer rule classification for the clue.
        clue_physical_semantics: Exact focus and connection predicate candidates.
        correlated_duplicate_valid: Valid correlated Good Touch duplicate rows.
        correlated_gotten_card_ids: Previously gotten cards for duplicate rows.
        correlated_identity_masks: Identity guards for duplicate rows.
        correlated_new_card_ids: Newly touched cards for duplicate rows.
        critical_save: Focus identities licensed by Critical Save.
        domain: Actor-relative Candidate Identity Mask for the focus card.
        five_save: Focus identities licensed by 5 Save.
        focus_bad_touch_domain: Bad Touch identities for the focus card.
        focus_card: Stable Card ID selected as the literal/projected focus.
        focus_good_touch_domain: Good Touch identities for the focus card.
        focus_on_chop: Whether the focus occupies the recipient's chop slot.
        focus_slot: HSM Hand Slot occupied by the focus card.
        follow_domain: Focus identities supported by a peer clue meaning.
        hand: Recipient Stable Card IDs in HSM Hand Slot order.
        identity_bits: Canonical one-bit masks for all physical identities.
        known_trash: Recipient slots literally known to be Trash.
        newly_touched: Recipient slots first touched by this clue.
        peer_meaning: Per-identity direct clue meanings before Save Principle.
        ready: Focus identities immediately playable at this boundary.
        ready_source_by_card: Chronological ready-Play Source by Stable Card ID.
        recipient_has_known_trash: Whether any recipient slot is known Trash.
        safe_action: In-range action index used for fixed-shape reads.
        safe_focus_card: In-range Stable Card index used for fixed-shape reads.
        side_bad_touch_masks: Bad Touch domains for recipient side cards.
        side_good_touch_masks: Good Touch domains for recipient side cards.
        side_new: Newly touched non-focus recipient slots.
        slot_axis: Canonical fixed HSM Hand Slot axis.
        two_save: Focus identities licensed by ordinary 2 Save.
        violation_domain: Focus identities lacking a peer clue meaning.
        waiting_play: Focus identities supported by a waiting Play Connection.
    """

    action_id: jnp.ndarray
    active: jnp.ndarray
    already_gotten_by_card: jnp.ndarray
    classification: ActionClassification
    clue_physical_semantics: CluePhysicalSemanticOpportunities
    correlated_duplicate_valid: jnp.ndarray
    correlated_gotten_card_ids: jnp.ndarray
    correlated_identity_masks: jnp.ndarray
    correlated_new_card_ids: jnp.ndarray
    critical_save: jnp.ndarray
    domain: jnp.ndarray
    five_save: jnp.ndarray
    focus_bad_touch_domain: jnp.ndarray
    focus_card: jnp.ndarray
    focus_good_touch_domain: jnp.ndarray
    focus_on_chop: jnp.ndarray
    focus_slot: jnp.ndarray
    follow_domain: jnp.ndarray
    hand: jnp.ndarray
    identity_bits: jnp.ndarray
    known_trash: jnp.ndarray
    newly_touched: jnp.ndarray
    peer_meaning: jnp.ndarray
    ready: jnp.ndarray
    ready_source_by_card: jnp.ndarray
    recipient_has_known_trash: jnp.ndarray
    safe_action: jnp.ndarray
    safe_focus_card: jnp.ndarray
    side_bad_touch_masks: jnp.ndarray
    side_good_touch_masks: jnp.ndarray
    side_new: jnp.ndarray
    slot_axis: jnp.ndarray
    two_save: jnp.ndarray
    violation_domain: jnp.ndarray
    waiting_play: jnp.ndarray


def _known_trash_slots(
    hand: jnp.ndarray,
    literal_identity_masks: jnp.ndarray,
    trash_identity_mask: jnp.ndarray,
) -> jnp.ndarray:
    """Return recipient Hand Slots whose literal knowledge is all Trash.

    Args:
        hand: Stable Card IDs with shape ``[MAX_HAND_SIZE]`` and ``-1`` padding.
        literal_identity_masks: Literal masks indexed by Stable Card ID.
        trash_identity_mask: Public Trash identity subset at this boundary.

    Returns:
        Boolean ``[MAX_HAND_SIZE]`` mask. Empty knowledge and padded slots are
        false, so convention-derived inference cannot masquerade as literal
        recipient knowledge.
    """

    safe_hand = jnp.clip(hand, 0, MAX_CARDS - 1)
    hand_masks = literal_identity_masks[safe_hand]
    return (hand >= 0) & (hand_masks != 0) & (hand_masks & ~trash_identity_mask == 0)


def _historical_clue_active(
    action_kind: jnp.ndarray,
    target_boundary: jnp.ndarray,
    evidence_boundary: jnp.ndarray,
    focus_card: jnp.ndarray,
    action_id: jnp.ndarray,
    acting_player: jnp.ndarray,
    transition_actor: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether one archived clue owns a visible semantic root.

    Args:
        action_kind: Scalar archived ``ActionKind`` value.
        target_boundary: Scalar boundary containing the accepted action.
        evidence_boundary: Exclusive observer evidence boundary.
        focus_card: Scalar projected or literal Stable Card focus.
        action_id: Scalar accepted Canonical Action ID.
        acting_player: Scalar actor requested for historical semantics.
        transition_actor: Scalar authority actor at the target boundary.

    Returns:
        Whether the action is a hindsight-visible clue with valid action/focus
        coordinates owned by the requested historical actor.
    """

    is_clue = (action_kind == int(ActionKind.REVEAL_COLOR)) | (
        action_kind == int(ActionKind.REVEAL_RANK)
    )
    return (
        is_clue
        & (target_boundary < evidence_boundary)
        & (focus_card >= 0)
        & (action_id >= 0)
        & (acting_player == transition_actor)
    )


def prepare_historical_clue_license_context(
    boundary: PreparedReplayBoundary,
    request: Any,
    result: Any,
    acting_player: jnp.ndarray,
    historical_replay: HistoricalSemanticReplay,
) -> HistoricalClueLicenseContext:
    """Compile actor-relative physical and direct-meaning clue evidence.

    Args:
        boundary: Prepared observer boundary. Physical domains and visible hand
            geometry are read at ``request.target_boundary``; hidden identities
            outside that observer's legitimate view are never inspected.
        request: Evaluation coordinate containing scalar target/evidence Replay
            Boundaries and the outer perspective player.
        result: Fixed-shape semantic result whose clue classification, Play
            Connections, and obligations were produced by their owning slices.
        acting_player: Scalar historical semantic actor. The clue is active only
            when this actor matches the archived transition actor.
        historical_replay: Relationship projection with chronological gotten,
            ready-Play Source, connection, and obligation facts.

    Returns:
        An immutable clue-owned context. Identity fields use the canonical
        ``NUM_IDENTITIES`` bit axis, hand fields use ``MAX_HAND_SIZE`` padding,
        and correlated Good Touch fields use their fixed solver capacity.
        Invalid cards, actions, and relationship rows remain masked; physical
        predicates are outer-observer legal and convention meanings are kept
        separate from literal archive facts.
    """
    archive = boundary.replay
    transition = request.target_boundary.astype(jnp.int32)
    prepared_actor = boundary.actors
    action_id = archive.transition_action_id[transition]
    kind = archive.transition_action_kind[transition]
    hand = prepared_actor.hand_card_ids_by_player[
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
    actor_domains = prepared_actor.identity_domains[transition]
    domain = actor_domains[safe_focus_card]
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
    trash_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(
            prepared_actor.trash_identity_membership[transition],
            identity_bits,
            jnp.uint32(0),
        )
    )
    remaining_copies = prepared_actor.unplayed_identity_counts[transition].astype(
        jnp.uint8
    )
    critical = remaining_copies == 1
    visible_hands = prepared_actor.hand_card_ids_by_player[transition]
    visible_safe = jnp.clip(visible_hands, 0, MAX_CARDS - 1)
    visible_domains = actor_domains[visible_safe]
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
    relationship_context = prepare_historical_clue_relationship_context(
        boundary,
        historical_replay,
        transition=transition,
        acting_player=acting_player,
        focus_card=focus_card,
        actor_domains=actor_domains,
    )
    effective_identity_masks = relationship_context.effective_identity_masks
    source_domains = relationship_context.source_domains
    blocked_finesse_owner = relationship_context.blocked_finesse_owner
    exact_connections = relationship_context.connections
    waiting_play = relationship_context.waiting_play
    literal_recipient_masks = archive.literal_identity_mask_before[
        transition, recipient
    ]
    known_trash = _known_trash_slots(
        hand,
        literal_recipient_masks,
        trash_identity_mask,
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
    outer_domains = apply_effective_identity_restrictions(
        effective_identity_masks,
        prepared_actor.outer_identity_domains[transition],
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
        outer_hand_card_ids=prepared_actor.hand_card_ids_by_player[
            transition, outer_observer
        ],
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
    active = _historical_clue_active(
        kind,
        transition,
        request.evidence_boundary,
        focus_card,
        action_id,
        acting_player,
        archive.transition_actor[transition],
    )
    giver_visible_cards, giver_visible_is_chop = giver_visible_hand_geometry(
        visible_hands, acting_player, already_gotten_by_card
    )
    clue_physical_semantics = compile_clue_physical_semantic_opportunities(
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
    return HistoricalClueLicenseContext(
        action_id=action_id,
        active=active,
        already_gotten_by_card=already_gotten_by_card,
        classification=classification,
        clue_physical_semantics=clue_physical_semantics,
        correlated_duplicate_valid=correlated_duplicate_valid,
        correlated_gotten_card_ids=correlated_gotten_card_ids,
        correlated_identity_masks=correlated_identity_masks,
        correlated_new_card_ids=correlated_new_card_ids,
        critical_save=critical_save,
        domain=domain,
        five_save=five_save,
        focus_bad_touch_domain=focus_bad_touch_domain,
        focus_card=focus_card,
        focus_good_touch_domain=focus_good_touch_domain,
        focus_on_chop=focus_on_chop,
        focus_slot=focus_slot,
        follow_domain=follow_domain,
        hand=hand,
        identity_bits=identity_bits,
        known_trash=known_trash,
        newly_touched=newly_touched,
        peer_meaning=peer_meaning,
        ready=ready,
        ready_source_by_card=ready_source_by_card,
        recipient_has_known_trash=recipient_has_known_trash,
        safe_action=safe_action,
        safe_focus_card=safe_focus_card,
        side_bad_touch_masks=side_bad_touch_masks,
        side_good_touch_masks=side_good_touch_masks,
        side_new=side_new,
        slot_axis=slot_axis,
        two_save=two_save,
        violation_domain=violation_domain,
        waiting_play=waiting_play,
    )
