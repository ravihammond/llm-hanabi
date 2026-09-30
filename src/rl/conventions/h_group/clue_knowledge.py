"""Keep giver intent separate from the recipient's additional visibility."""

import jax.numpy as jnp

from rl.conventions.h_group import hsm_types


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
