"""Prepare shared literal clue facts while preserving original giver knowledge."""

import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks


def recipient_with_giver_knowledge(recipient, giver, actor):
    """Use the giver's self-knowledge when judging their intended clue meaning.

    Args:
        recipient: Recipient-relative interpretation of the proposed clue.
        giver: Original actor-safe view before interpreting the clue.
        actor: Clue-giver seats for the flattened interpretation rows.

    Returns:
        Recipient interpretation whose stable-card domains for the giver's
        hand contain only what the giver knows. Recipient support, public
        facts, and owner-relative play permission remain unchanged.
    """
    # Seeing a giver's physical card cannot establish that they knew its
    # identity. Preserve recipient uncertainty in every other hand as well.
    rows = jnp.arange(actor.shape[0])
    hand = recipient.hand_card_ids[rows, actor]
    cards = jnp.where(hand >= 0, hand, hsm_types.MAX_CARDS)
    domains = recipient.subject_identity_masks.at[rows[:, None], cards].set(
        giver.subject_identity_masks[rows[:, None], jnp.maximum(hand, 0)],
        mode="drop",
    )
    return recipient.replace(subject_identity_masks=domains)


def prepare_clue_evidence(pre):
    """Prepare literal hand restrictions and Good Touch geometry together.

    Args:
        pre: Proposed action with its original safe hand view and focus.

    Returns:
        Action facts carrying shared literal evidence before recipient repair.
    """
    # Locate original stable cards once, including the untouched negative clues.
    view = pre.view
    rows = jnp.arange(pre.active.shape[0])
    hands = view.hand_card_ids
    cards = jnp.clip(hands, 0, hsm_types.MAX_CARDS - 1)
    touched = (hands >= 0) & pre.touched_card_mask[rows[:, None, None], cards]
    clue_mask = identity_masks.pack_membership(
        identity_masks.clue_membership(pre.clue_is_color, pre.clue_value)
    )
    restriction = jnp.where(
        touched, clue_mask[:, None, None],
        hsm_types.FULL_IDENTITY_MASK ^ clue_mask[:, None, None],
    )
    clue = pre.action_kind >= int(hsm_types.ActionKind.REVEAL_COLOR)
    recipient = (
        jnp.arange(hands.shape[1])[None, :, None] == pre.target_player[:, None, None]
    )
    literal = jnp.where(
        (pre.active & clue)[:, None, None] & recipient & (hands >= 0),
        restriction, hsm_types.FULL_IDENTITY_MASK,
    )

    # Good Touch keeps the original safe possibilities, not a chosen assignment.
    target = jnp.clip(pre.target_player.astype(jnp.int32), 0, hands.shape[1] - 1)
    hand = hands[rows, target]
    safe_hand = cards[rows, target]
    allowed = restriction[rows, target]
    touches = touched[rows, target]
    source = view.subject_identity_masks[rows[:, None], safe_hand]
    slots = jnp.arange(hands.shape[-1], dtype=jnp.int8)
    geometry = hsm_types.GoodTouchClueGeometry(
        valid=pre.active & clue & jnp.any(touches, axis=1),
        target_player=pre.target_player,
        card_ids=hand,
        source_identity_masks=jnp.where(hand >= 0, source & allowed, jnp.uint32(0)),
        recipient_identity_masks=jnp.where(
            hand >= 0, view.semantic_identity_masks[rows, target] & allowed, jnp.uint32(0)
        ),
        touched=touches,
        newly_touched=touches & ~view.gotten[rows[:, None], safe_hand],
        focus_slot=jnp.max(
            jnp.where(hand == pre.focus_card_id[:, None], slots, jnp.int8(-1)), axis=1
        ),
        clue_identity_mask=clue_mask,
    )
    return pre.replace(clue_evidence=hsm_types.ClueEvidence(geometry, literal))
