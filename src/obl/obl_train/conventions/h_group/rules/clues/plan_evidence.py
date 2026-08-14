"""Derive physical and relationship evidence for canonical clue plans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

from ..canonical import (
    canonical_gtp_duplicate_projection,
    canonical_gtp_payload,
)
from ...replay.limits import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NUM_IDENTITIES,
)
from ...replay.preparation import PreparedReplayBoundary
from ...replay.state import ActionKind, CardZone
from ...solver.license_opportunities import CORRELATED_DUPLICATE_PREDICATE_COUNT
from ...solver.license_opportunities import CluePhysicalSemanticOpportunities
from .physical import (
    compile_clue_physical_semantic_opportunities,
    giver_visible_hand_geometry,
)
from .context import ActionLocalClueContext, prepare_clue_context
from .direct_play import DirectPlayMeaning, direct_play_meaning
from .focused_saves import clue_identity_bits
from ..evidence import ActionClassification
from ..relationships.clue_context import prepare_historical_clue_relationship_context
from ..relationships.projection import HistoricalSemanticReplay


@dataclass(frozen=True)
class CluePlanEvidence:
    """Derived physical and relationship evidence for one clue plan.

    Literal clue geometry and direct/focused meaning inputs remain owned by
    ``clue``. This value adds only the evidence needed to emit Action Licenses;
    it never copies the action-local context into a parallel representation.

    Attributes:
        clue: Canonical action-local clue interpretation.
        classification: Projected peer rule classification for the clue.
        clue_physical_semantics: Exact focus and connection predicate candidates.
        correlated_duplicate_valid: Valid correlated Good Touch duplicate rows.
        correlated_gotten_card_ids: Previously gotten cards for duplicate rows.
        correlated_identity_masks: Identity guards for duplicate rows.
        correlated_new_card_ids: Newly touched cards for duplicate rows.
        direct_play: Direct Play identities split by ready/waiting evidence.
        focus_bad_touch_domain: Bad Touch identities for the focus card.
        focus_good_touch_domain: Good Touch identities for the focus card.
        follow_domain: Focus identities supported by a peer clue meaning.
        known_trash: Recipient slots literally known to be Trash.
        peer_meaning: Per-identity direct clue meanings before Save Principle.
        ready_source_by_card: Chronological ready-Play Source by Stable Card ID.
        recipient_has_known_trash: Whether any recipient slot is known Trash.
        side_bad_touch_masks: Bad Touch domains for recipient side cards.
        side_good_touch_masks: Good Touch domains for recipient side cards.
        side_new: Newly touched non-focus recipient slots.
        slot_axis: Canonical fixed HSM Hand Slot axis.
        ordinary_two_save: Focus identities licensed without guarded copy proof.
        violation_domain: Focus identities lacking a peer clue meaning.
    """

    clue: ActionLocalClueContext
    classification: ActionClassification
    clue_physical_semantics: CluePhysicalSemanticOpportunities
    correlated_duplicate_valid: jnp.ndarray
    correlated_gotten_card_ids: jnp.ndarray
    correlated_identity_masks: jnp.ndarray
    correlated_new_card_ids: jnp.ndarray
    direct_play: DirectPlayMeaning
    focus_bad_touch_domain: jnp.ndarray
    focus_good_touch_domain: jnp.ndarray
    follow_domain: jnp.ndarray
    known_trash: jnp.ndarray
    peer_meaning: jnp.ndarray
    ready_source_by_card: jnp.ndarray
    recipient_has_known_trash: jnp.ndarray
    side_bad_touch_masks: jnp.ndarray
    side_good_touch_masks: jnp.ndarray
    side_new: jnp.ndarray
    slot_axis: jnp.ndarray
    ordinary_two_save: jnp.ndarray
    violation_domain: jnp.ndarray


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


def prepare_clue_plan_evidence(
    boundary: PreparedReplayBoundary,
    request: Any,
    result: Any,
    acting_player: jnp.ndarray,
    historical_replay: HistoricalSemanticReplay,
) -> CluePlanEvidence:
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
        Derived license evidence paired with the one canonical action-local
        clue context. Invalid cards, actions, and relationship rows remain
        masked; physical predicates are outer-observer legal and convention
        meanings stay separate from literal archive facts.
    """
    archive = boundary.replay
    transition = request.target_boundary.astype(jnp.int32)
    action_id = archive.transition_action_id[transition]
    kind = archive.transition_action_kind[transition]
    classification = result.action_classification
    literal_focus_card = archive.focus_card_id[transition].astype(jnp.int32)
    historical_timeline = historical_replay.timeline
    already_gotten_by_card = historical_timeline.already_gotten_before[transition]
    effective_identity_masks = historical_timeline.effective_identity_mask_before[
        transition
    ]
    active = _historical_clue_active(
        kind,
        transition,
        request.evidence_boundary,
        literal_focus_card,
        action_id,
        acting_player,
        archive.transition_actor[transition],
    )
    context = prepare_clue_context(
        boundary,
        target_boundary=request.target_boundary,
        noop_action_id=request.noop_action_id,
        source_boundary=transition,
        action_id=action_id,
        giver=acting_player,
        active=active,
        already_gotten_by_card=already_gotten_by_card,
        effective_identity_domains=effective_identity_masks,
    )
    prepared_actor = boundary.actors
    hand = context.hand_card_ids
    safe_hand = context.safe_hand_card_ids
    focus_card = context.focus_card_id
    safe_focus_card = context.safe_focus_card_id
    focus_slot = context.focus_slot
    focus_on_chop = context.focus_on_chop
    actor_domains = prepared_actor.identity_domains[transition]
    domain = context.outer_focus_post_clue_identity_domain
    identity_bits = context.identity_bits
    ready = context.identity_ready
    five_save = context.identity_five_save
    two_save = context.identity_two_save
    critical_save = context.identity_critical_save
    two_save_structural = context.identity_two_save_structural
    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    clue_value = context.clue_value
    is_color = context.clue_is_color
    trash_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(
            prepared_actor.trash_identity_membership[transition],
            identity_bits,
            jnp.uint32(0),
        )
    )
    visible_hands = context.visible_card_ids
    recipient = context.recipient
    relationship_context = prepare_historical_clue_relationship_context(
        boundary,
        historical_replay,
        transition=transition,
        acting_player=acting_player,
        focus_card=focus_card,
        actor_domains=actor_domains,
    )
    blocked_finesse_owner = relationship_context.blocked_finesse_owner
    exact_connections = relationship_context.connections
    direct_play = direct_play_meaning(
        ready=ready,
        waiting=relationship_context.waiting_play,
    )
    waiting_play = direct_play.waiting
    literal_recipient_masks = archive.literal_identity_mask_before[
        transition, recipient
    ]
    known_trash = _known_trash_slots(
        hand,
        literal_recipient_masks,
        trash_identity_mask,
    )
    recipient_has_known_trash = jnp.any(known_trash)
    newly_touched = context.newly_touched
    side_new = newly_touched & (hand != focus_card)
    ready_source_by_card = historical_replay.ready_play_source_by_card
    card_in_hand = archive.card_zone[transition] == int(CardZone.HAND)
    card_owner = archive.card_owner_seat[transition]
    outer_observer = request.perspective_player.astype(jnp.int32)
    source_post_clue_domains = context.source_post_clue_identity_domains
    outer_post_clue_domains = context.outer_post_clue_identity_domains
    hand_domains = source_post_clue_domains[safe_hand]
    post_clue_gotten_by_card = already_gotten_by_card | context.touched_by_card
    clue_identity_lanes = clue_identity_bits(clue_value, is_color)
    duplicate_projection = canonical_gtp_duplicate_projection(
        source_identity_domains=source_post_clue_domains,
        outer_identity_domains=outer_post_clue_domains,
        card_in_hand=card_in_hand,
        card_owner=card_owner,
        already_gotten_after_clue=post_clue_gotten_by_card,
        newly_touched_by_card=context.touched_by_card & ~already_gotten_by_card,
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
        duplicate_or_already_gotten_identity_mask=(
            duplicate_projection.unary_identity_mask
        ),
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
    peer_meaning = direct_play.play | five_save | two_save | critical_save
    follow_domain = domain & jnp.bitwise_or.reduce(
        jnp.where(peer_meaning, identity_bits, jnp.uint32(0))
    )
    violation_domain = domain & ~follow_domain
    return CluePlanEvidence(
        clue=context,
        classification=classification,
        clue_physical_semantics=clue_physical_semantics,
        correlated_duplicate_valid=correlated_duplicate_valid,
        correlated_gotten_card_ids=correlated_gotten_card_ids,
        correlated_identity_masks=correlated_identity_masks,
        correlated_new_card_ids=correlated_new_card_ids,
        direct_play=direct_play,
        focus_bad_touch_domain=focus_bad_touch_domain,
        focus_good_touch_domain=focus_good_touch_domain,
        follow_domain=follow_domain,
        known_trash=known_trash,
        peer_meaning=peer_meaning,
        ready_source_by_card=ready_source_by_card,
        recipient_has_known_trash=recipient_has_known_trash,
        side_bad_touch_masks=side_bad_touch_masks,
        side_good_touch_masks=side_good_touch_masks,
        side_new=side_new,
        slot_axis=slot_axis,
        ordinary_two_save=two_save,
        violation_domain=violation_domain,
    )
