# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check the Save meanings of a clue focused on Chop.

Compare the focus card's possible identities with the rules for Five Saves, Two
Saves, and critical cards. Combine these checks with Play meanings, the
recipient's Chop, and Good Touch facts to find the identities accepted by Save
Principle.
"""

from __future__ import annotations

from flax import struct
import jax
import jax.numpy as jnp

from rl.conventions.h_group import clue_knowledge
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import good_touch_semantics
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import trash_semantics


@struct.dataclass
class SaveProjection:
    """Store the Save checks for each possible focus identity.

    Keep the possible identities and their Five Save, Two Save, and critical-
    card checks separately. Record which protective meanings also pass the clue
    and recipient checks so the classifier can explain its Save decision.

    Attributes:
        valid: Supported focus identities satisfying Save Principle.
        supported: Focus identities present in the recipient's prepared view.
        protective: Identities protected by uniquely visible Play or named Saves.
        five_class: Identities eligible for the rank-five Save class.
        two_class: Identities eligible for the rank-two Save class.
        critical_class: Identities eligible for the critical Save class.
        five_save: Accepted supported identities with a five Save meaning.
        two_save: Accepted supported identities with a two Save meaning.
        critical_save: Accepted supported identities with a critical Save
            meaning.
    """

    valid: jax.Array
    supported: jax.Array
    protective: jax.Array
    five_class: jax.Array
    two_class: jax.Array
    critical_class: jax.Array
    five_save: jax.Array
    two_save: jax.Array
    critical_save: jax.Array


def _focus_on_chop(
    view: hsm_types.SafeProjection, pre: hsm_types.PreAction
) -> jax.Array:
    """Check whether the clue focuses on the recipient's Chop.

    Read the recipient's Chop slot and find the card in that slot. Compare its
    card ID with the clue's focus, returning false when the recipient has no
    Chop.

    Args:
        view: Flattened safe views with hands and positional Chop slots.
        pre: Matching clue inputs with recipient Seat IDs and focus Stable Card
            IDs.

    Returns:
        One Boolean per row, false when the recipient has no Chop.
    """

    # Read the recipient's Chop slot and find the card in that slot.
    batch = jnp.arange(view.early_game.shape[0], dtype=jnp.int32)
    hand_size = view.hand_card_ids.shape[2]
    target = jnp.clip(
        pre.target_player.astype(jnp.int32),
        0,
        view.hand_card_ids.shape[1] - 1,
    )
    hands = view.hand_card_ids[batch, target]
    chop_slot = view.chop_slots[batch, target]
    chop_card = jnp.take_along_axis(
        hands, jnp.clip(chop_slot, 0, hand_size - 1)[:, None], axis=1
    )[:, 0]
    return (chop_slot < hand_size) & (pre.focus_card_id == chop_card)


def critical_identity_membership(
    view: hsm_types.SafeProjection, trash: jax.Array
) -> jax.Array:
    """Find unplayable non-five identities with one copy left.

    Count the copies left after public plays and discards. Keep identities with
    exactly one remaining copy, then exclude fives, identities playable now, and
    identities marked as Trash.

    Args:
        view: Flattened safe views containing public firework and discard
            counts.
        trash: Boolean Trash membership shaped [rows, 25].

    Returns:
        Boolean critical-Save eligibility shaped [rows, 25], before intersecting
        with focus support or clue-kind requirements.
    """

    # Count the copies left after public plays and discards.
    playable = (
        view.public_fireworks[:, hsm_types.IDENTITY_COLORS]
        == hsm_types.IDENTITY_RANKS
    )
    return (
        (
            copy_grounding.public_copy_capacities(
                view.public_fireworks, view.public_discards
            )
            == 1
        )
        & (hsm_types.IDENTITY_RANKS[None, :] != 4)
        & ~playable
        & ~trash
    )


def _known_other_card_identities(view, focus_card_id):
    """Find exact known identities of current cards other than the focus.

    Args:
        view: Safe projection containing only the subject's available knowledge.
        focus_card_id: Stable focus card IDs shaped [rows].

    Returns:
        Identity masks shaped [rows, players * hand_size], zero for unknown or
        absent cards.
    """
    # Read the held cards directly, excluding empty slots and the focus itself.
    cards = view.hand_card_ids.reshape(view.hand_card_ids.shape[0], -1)
    domains = jnp.take_along_axis(
        view.subject_identity_masks, jnp.maximum(cards, 0), axis=1, mode="clip"
    )
    other_live = (cards >= 0) & (cards != focus_card_id[:, None])

    # A possible identity does not establish another observable copy.
    exact = (domains != 0) & ((domains & (domains - 1)) == 0)
    return jnp.where(other_live & exact, domains, jnp.uint32(0))


def unique_visible_focus_lanes(view, pre):
    """Find focus identities with no other copy known to the giver.

    Args:
        view: Original giver-safe projection before recipient interpretation.
        pre: Matching clue inputs containing the focus card ID.

    Returns:
        Boolean uniqueness for each identity, shaped [rows, 25].
    """
    # Include every other hand slot; Play protection has no double-chop exception.
    other = _known_other_card_identities(view, pre.focus_card_id)
    duplicates = mask_reductions.union(other, axis=1)
    return (duplicates[:, None] & hsm_types.IDENTITY_BITS) == 0


def two_save_duplicate_lanes(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    giver_view: hsm_types.SafeProjection,
) -> jax.Array:
    """Check whether known duplicates allow a Two Save.

    Find other current cards known to have the proposed identity and check
    whether they are on Chop. Allow the Save when there is no known duplicate,
    or when all known duplicates are on Chop and none is off Chop.

    Args:
        view: Recipient interpretation with identity masks and Chop slots.
        pre: Matching clue inputs whose focus is excluded from duplicate checks.
        giver_view: Original actor-safe view, including the giver's own knowledge.

    Returns:
        Boolean eligibility shaped [rows, identities]. A known duplicate
        disallows the Save unless all known duplicate copies are on Chop.
    """
    # A recipient can see the giver's physical cards, but an unknown duplicate
    # there cannot rule out a Save the giver intends. Use the giver's knowledge
    # for that hand while preserving the recipient's own uncertain identities.
    view = clue_knowledge.recipient_with_giver_knowledge(view, giver_view, pre.actor)
    # Match each held slot to chop without building another stable-card lookup.
    other = _known_other_card_identities(view, pre.focus_card_id)
    slots = jnp.arange(view.hand_card_ids.shape[2])[None, None, :]
    on_chop = slots == view.chop_slots[..., None]
    # The double-chop exception permits all duplicates on chop. Exactly the
    # identities with a known off-chop duplicate are therefore excluded.
    off_chop = mask_reductions.union(
        jnp.where(on_chop.reshape(other.shape), 0, other), axis=1
    )
    return (off_chop[:, None] & hsm_types.IDENTITY_BITS[None]) == 0


def _save_clue_eligible(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    good_touch: good_touch_semantics.GoodTouchProjection,
) -> jax.Array:
    """Check whether a clue can be considered as a Save.

    Require a clue focused on the recipient's current Chop, with no Known Trash
    card in that hand. Focus usefulness is checked separately per identity.

    Args:
        view: Flattened safe views at the pre-clue boundary.
        pre: Matching action inputs with recipient and focus coordinates.
        good_touch: Good Touch projection with focus-bad and recipient Known
            Trash facts.

    Returns:
        One Boolean per row, requiring a clue focused on Chop and no known-Trash
        card in the recipient hand.
    """

    # Require a clue focused on the recipient's current Chop, with no Known Trash card in
    # that hand.
    base = (
        (pre.action_kind >= int(hsm_types.ActionKind.REVEAL_COLOR))
        & _focus_on_chop(view, pre)
        & ~jnp.any(good_touch.known_trash_by_card, axis=-1)
    )
    return base


def _useful_focus_lanes(pre, good_touch):
    """Keep useful focus identities without rejecting their valid alternatives.

    Args:
        pre: Prepared recipient view and canonical focus geometry.
        good_touch: Shared recipient useful support from Good Touch analysis.

    Returns:
        Boolean focus usefulness shaped [rows, identities]. Giver violations
        remain separate classification evidence.
    """
    # An ambiguous color clue may include both trash and a valid critical Save.
    # Its bad possibilities cannot erase the useful identities in the same hand.
    rows = jnp.arange(pre.active.shape[0])
    target = jnp.clip(pre.target_player, 0, pre.view.hand_card_ids.shape[1] - 1)
    focus = pre.view.hand_card_ids[rows, target] == pre.focus_card_id[:, None]
    masks = mask_reductions.union(
        jnp.where(focus, good_touch.useful_identity_masks[:, 0], jnp.uint32(0)),
        axis=-1,
    )
    return (masks[:, None] & hsm_types.IDENTITY_BITS) != 0


def save_principle_lanes(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    play_lanes: jax.Array,
    good_touch: good_touch_semantics.GoodTouchProjection,
    delayed_play_lanes: jax.Array,
    unique_visible_lanes: jax.Array,
    duplicate_save_lanes: jax.Array,
) -> SaveProjection:
    """Check Save Principle for each possible focus identity.

    Read the focus identities, firework heights, remaining copies, and Trash
    facts. Check the Five Save, Two Save, and critical-card rules, and include
    Play meanings as protective choices. Preserve the named Save eligibility
    rules while protecting uniquely visible useful Play identities on Chop.

    Args:
        view: Flattened safe views with public copy and firework facts.
        pre: Matching clue inputs and their visible focus support.
        play_lanes: Boolean established Play support shaped [rows, 25].
        good_touch: Good Touch projection for the same proposed clues.
        delayed_play_lanes: Boolean delayed Play support shaped [rows, 25],
            excluding those identities from two-Save eligibility.
        unique_visible_lanes: Boolean giver-visible uniqueness shaped [rows, 25].
        duplicate_save_lanes: Boolean two-Save duplicate eligibility [rows, 25],
            respecting the giver's knowledge of their own hand.

    Returns:
        SaveProjection containing [rows, 25] Boolean fields. Class eligibility
        is kept separate from supported, clue-eligible Save meanings; valid
        combines eligible protective Play and Save identities.
    """

    # Read the focus identities, firework heights, remaining copies, and Trash facts.
    supported = (pre.focus_visible_identity_mask[:, None] & hsm_types.IDENTITY_BITS) != 0
    heights = view.public_fireworks[:, hsm_types.IDENTITY_COLORS]
    playable = heights == hsm_types.IDENTITY_RANKS
    trash = trash_semantics.trash_identity_membership(view, pre.focus_card_id)
    remaining = copy_grounding.public_copy_capacities(
        view.public_fireworks, view.public_discards
    )
    critical = critical_identity_membership(view, trash)
    five_save = (
        (hsm_types.IDENTITY_RANKS == 4)
        & ~playable
        & (pre.action_kind[:, None] == int(hsm_types.ActionKind.REVEAL_RANK))
        & (pre.clue_value[:, None] == 4)
    )
    two_save = (
        (hsm_types.IDENTITY_RANKS == 1)
        & (remaining == 2)
        & (heights < 1)
        & ~delayed_play_lanes
        & duplicate_save_lanes
        & (pre.action_kind[:, None] == int(hsm_types.ActionKind.REVEAL_RANK))
        & (pre.clue_value[:, None] == 1)
    )
    # Narrow protection without changing the underlying Play or named Save meanings.
    unique_play_lanes = play_lanes & unique_visible_lanes
    protective = unique_play_lanes | five_save | two_save | critical
    useful_focus = supported & ~trash & _useful_focus_lanes(pre, good_touch)
    eligible = _save_clue_eligible(view, pre, good_touch)[:, None] & useful_focus
    # Another trash discard never removes protection from a unique playable chop.
    on_chop = _focus_on_chop(view, pre)[:, None]
    play_protection = on_chop & unique_play_lanes & useful_focus
    valid = (eligible & protective) | play_protection
    return SaveProjection(
        valid=valid,
        supported=supported,
        protective=protective,
        five_class=five_save & ~trash,
        two_class=two_save & ~trash,
        critical_class=critical,
        five_save=eligible & five_save,
        two_save=eligible & two_save,
        critical_save=eligible & critical,
    )
