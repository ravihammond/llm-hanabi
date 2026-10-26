# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read public knowledge from the game authority without copying its world.

JAXMARL owns card identities and physical transitions. The tracker retains only
stable card IDs, literal clue restrictions, and identities publicly revealed by
real actions. Initializing cannot reconstruct convention history mid-game.
"""

import jax
import jax.numpy as jnp

from . import game_topology, hsm_types, records


def literal_clued_slots(authority_state):
    """Read positive public clue marks without borrowing convention evidence.

    Args:
        authority_state: Batched or unbatched game authority with clue indicators.

    Returns:
        One Boolean per hand slot, preserving any leading game axes.
    """
    # A positive color or rank clue marks a card. Negative exclusions alone do
    # not make it clued, and inferred identities never alter this public fact.
    return jnp.any((authority_state.colors_revealed != 0)
                   | (authority_state.ranks_revealed != 0), axis=-1)


def pack_identities(values: jax.Array) -> jax.Array:
    """Pack identity indicators into one uint32 word per card.

    Args:
        values: Indicators ending in either 25 identities or color/rank [5, 5].

    Returns:
        Masks with the preceding axes preserved; bit 5 * color + rank identifies
        a zero-based card identity.
    """
    # Both authority layouts describe the same color-major list of identities.
    if values.shape[-1] != hsm_types.NUM_IDENTITIES:
        values = values.reshape(values.shape[:-2] + (hsm_types.NUM_IDENTITIES,))
    bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(hsm_types.NUM_IDENTITIES, dtype=jnp.uint32)
    )

    return jnp.sum(jnp.where(values != 0, bits, jnp.uint32(0)), axis=-1,
                   dtype=jnp.uint32)


def legacy_visible_source_masks(hand_card_ids, physical):
    """Preserve the historical ordered padded-scatter source adapter.

    Args:
        hand_card_ids: Original stable IDs [B, P, H], with -1 padding.
        physical: Actual packed hand identities on the same axes.

    Returns:
        Source words for subsequent foreign-visible reads only. Literal matching,
        public clue touches and retained support must use the physical inputs.
    """
    # The old adapter scattered in seat/slot order. A padded -1 wrapped to the
    # final stable-card entry and wrote zero. Preserve that observable defect
    # explicitly, rather than depending on duplicate-index scatter ordering.
    cards = hand_card_ids.reshape((hand_card_ids.shape[0], -1))
    positions = jnp.arange(cards.shape[-1])
    final_padding = jnp.max(jnp.where(cards < 0, positions, -1), axis=-1)
    overwritten = (cards == hsm_types.MAX_CARDS - 1)
    overwritten &= positions < final_padding[:, None]
    enabled = ((cards >= 0) & ~overwritten).reshape(hand_card_ids.shape)

    # A real last-card write after every padding position survives unchanged.
    return jnp.where(enabled, physical, 0)


def initialize_records(
    authority_state: object, topology: game_topology.Topology
) -> hsm_types.InitialRecords:
    """Create the shared public registry for a fresh batch of games.

    Args:
        authority_state: Reset JAXMARL states whose card_knowledge has batch,
            player, hand-slot, and identity axes.
        topology: Static geometry matching the authority player and hand axes.

    Returns:
        Consecutive original card IDs, literal possibilities from the authority,
        and an empty public reveal ledger. No concealed identity is retained.
    """
    # Initial cards receive IDs in deal order; later draws will receive new IDs.
    owner_masks = pack_identities(authority_state.card_knowledge)
    batch_size = owner_masks.shape[0]
    dealt = topology.num_players * topology.hand_size
    initial_ids = jnp.arange(dealt, dtype=jnp.int32).reshape(
        topology.num_players, topology.hand_size
    )
    hand_card_ids = jnp.broadcast_to(initial_ids, (batch_size,) + initial_ids.shape)

    # Undealt cards have no clues. Only literal indicators populate dealt cards.
    literal_masks = jnp.full(
        (batch_size, hsm_types.MAX_CARDS), hsm_types.FULL_IDENTITY_MASK,
        dtype=jnp.uint32,
    ).at[:, :dealt].set(owner_masks.reshape(batch_size, dealt))
    revealed = jnp.full((batch_size, hsm_types.MAX_CARDS), -1, dtype=jnp.int32)
    positive = literal_clued_slots(authority_state)
    literal_positive = jnp.zeros((batch_size, hsm_types.MAX_CARDS), jnp.bool_)
    literal_positive = literal_positive.at[:, :dealt].set(
        positive.reshape(batch_size, dealt))

    return hsm_types.InitialRecords(
        hand_card_ids, literal_masks, literal_positive, revealed)


def reset_public(state, authority_state, reset_mask, topology):
    """Replace reset lanes' public history before preparing their new facts.

    Args:
        state: Ledger after the old game supplied its selected verdict.
        authority_state: Batched after-states, including actual reset games.
        reset_mask: Boolean [B] lanes beginning a new game.
        topology: Shared fixed player and hand dimensions.

    Returns:
        Ledger with reset games cleared and other games retained unchanged.
    """
    # Only cheap registry arrays are initialized here. Matching runs once on
    # the final combined batch after reset lanes have their fresh card IDs.
    fresh = initialize_records(authority_state, topology)
    return state.replace(
        hand_card_ids=jnp.where(reset_mask[:, None, None], fresh.hand_card_ids,
                               state.hand_card_ids),
        literal_masks=jnp.where(reset_mask[:, None], fresh.literal_masks,
                               state.literal_masks),
        literal_positive=jnp.where(reset_mask[:, None], fresh.literal_positive,
                                  state.literal_positive),
        revealed_identities=jnp.where(reset_mask[:, None], fresh.revealed_identities,
                                     state.revealed_identities),
        clues=records.reset(state.clues, reset_mask, topology),
        early_game=state.early_game | reset_mask[:, None],
        capacity_overflow=state.capacity_overflow & ~reset_mask,
        unresolved=state.unresolved & ~reset_mask,
    )


def _move_hand_ids(
    hand_card_ids: jax.Array,
    actor: jax.Array,
    slot: jax.Array,
    drawn_id: jax.Array,
    apply: jax.Array,
) -> jax.Array:
    """Close a removed slot and append any new original card ID.

    Args:
        hand_card_ids: Original card registry [B, P, H].
        actor: Acting seats [B].
        slot: Removed slots [B], already clipped for inactive lanes.
        drawn_id: Replacement IDs [B], or -1 when the deck is empty.
        apply: Boolean [B] selecting real legal card removals.

    Returns:
        Registry with only accepted actors' hands changed. Empty slots remain -1.
    """
    # Preserve surviving cards in order before assigning the new card its own ID.
    batch = jnp.arange(hand_card_ids.shape[0], dtype=jnp.int32)
    hand = hand_card_ids[batch, actor]
    slots = jnp.arange(hand.shape[-1], dtype=jnp.int32)
    source = jnp.minimum(
        slots[None, :] + (slots[None, :] >= slot[:, None]), hand.shape[-1] - 1
    )
    shifted = jnp.take_along_axis(hand, source, axis=1).at[:, -1].set(-1)
    draw_slot = jnp.minimum(jnp.sum(shifted >= 0, axis=1), hand.shape[-1] - 1)
    shifted = shifted.at[batch, draw_slot].set(
        jnp.where(drawn_id >= 0, drawn_id, shifted[batch, draw_slot])
    )

    # A rejected or inactive action leaves every registry entry untouched.
    changed = hand_card_ids.at[batch, actor].set(shifted)
    return jnp.where(apply[:, None, None], changed, hand_card_ids)


def project_card_event(state, before, after, action_ids, legal, topology):
    """Read a real public card reveal after the original verdict is frozen.

    Args:
        state: Original stable-card registry.
        before: Authority before the real action.
        after: Authority after the real action, including any replacement draw.
        action_ids: Canonical selected IDs [B].
        legal: Original authority legality [B].
        topology: Shared standard game geometry.

    Returns:
        PublicCardEvent identifying only the legally revealed original card.
    """
    # Stable IDs and selected slots identify the departing card before any draw.
    games = jnp.arange(state.hand_card_ids.shape[0], dtype=jnp.int32)
    actor = jnp.argmax(before.cur_player_idx, axis=-1).astype(jnp.int32)
    slot = jnp.clip(action_ids % topology.hand_size, 0, topology.hand_size - 1)
    card = state.hand_card_ids[games, actor, slot]
    active = (legal & ~before.terminal & (card >= 0) & (action_ids >= 0)
              & (action_ids < 2 * topology.hand_size))
    physical = before.player_hands[games, actor, slot].reshape((-1, 25))
    identity = jnp.argmax(physical, axis=-1).astype(jnp.int32)
    height = before.fireworks.sum(axis=-1)[games, identity // 5]
    successful = active & (action_ids >= topology.hand_size) & (height == identity % 5)
    drawn = jnp.where(active & (after.num_cards_dealt > before.num_cards_dealt),
                      before.num_cards_dealt, -1).astype(jnp.int32)

    # Inactive lanes expose no concealed identity to later lifecycle consumers.
    return hsm_types.PublicCardEvent(
        actor, slot, jnp.where(active, card, -1), jnp.where(active, identity, -1),
        drawn, active, successful)


def advance_public(
    state: hsm_types.HSMState,
    authority_before: object,
    authority_after: object,
    selected_action_ids: jax.Array,
    selected_legal: jax.Array,
    topology: game_topology.Topology,
) -> hsm_types.HSMState:
    """Retain public reveal and replacement facts after the verdict is frozen.

    Args:
        state: Tracker records at the original public boundary.
        authority_before: Authority before the real action, including its actor.
        authority_after: Authority after the same action, including dealt count.
        selected_action_ids: Canonical selected actions [B].
        selected_legal: Actual authority legality [B], independent of conventions.
        topology: Shared standard hand and action dimensions.

    Returns:
        Updated public ledger with unchanged cached facts. The caller prepares
        fresh facts after completing the public transition and convention update.
    """
    # Read the same public event used by obligation lifecycle, after judgement.
    event = project_card_event(state, authority_before, authority_after,
                               selected_action_ids, selected_legal, topology)
    batch = jnp.arange(state.hand_card_ids.shape[0], dtype=jnp.int32)
    index = jnp.maximum(event.card_id, 0)
    revealed = state.revealed_identities.at[batch, index].set(jnp.where(
        event.active, event.identity, state.revealed_identities[batch, index]))

    # A new deal count creates a fresh ID, with no clue information inherited
    # from the removed card. Without a draw, the final hand slot remains empty.
    drawn = event.drawn_card_id
    hand_ids = _move_hand_ids(state.hand_card_ids, event.actor, event.slot,
                              drawn, event.active)
    draw_index = jnp.maximum(drawn, 0)
    literal_masks = state.literal_masks.at[batch, draw_index].set(jnp.where(
        drawn >= 0, jnp.uint32(hsm_types.FULL_IDENTITY_MASK),
        state.literal_masks[batch, draw_index]))

    advanced = state.replace(hand_card_ids=hand_ids, literal_masks=literal_masks,
                             revealed_identities=revealed)
    clue = decode_clue(state, authority_before, selected_action_ids,
                       selected_legal, topology)
    return apply_clue_literals(advanced, clue)


def decode_clue(state, authority_state, action_ids, legal, topology):
    """Read one selected clue's public geometry without exposing other cards.

    Args:
        state: Tracker carrying the original stable hand IDs.
        authority_state: Original batched authority before clue interpretation.
        action_ids: Selected canonical IDs [B].
        legal: Authority legality [B].
        topology: Standard player and hand dimensions.

    Returns:
        PublicClue with the full recipient hand, touched original IDs, and clue
        identity mask. Inactive lanes cannot update public records.
    """
    # Clue blocks name relative recipients, first by color and then by rank.
    code = action_ids - 2 * topology.hand_size
    width = 5 * (topology.num_players - 1)
    bounded = jnp.clip(code, 0, 2 * width - 1)
    giver = jnp.argmax(authority_state.cur_player_idx, axis=-1).astype(jnp.int32)
    target = (giver + 1 + (bounded % width) // 5) % topology.num_players
    kind = (bounded >= width).astype(jnp.int8)
    value = (bounded % 5).astype(jnp.int8)
    identities = jnp.arange(hsm_types.NUM_IDENTITIES, dtype=jnp.int32)
    member = jnp.where(kind[:, None] == 0, identities[None, :] // 5,
                       identities[None, :] % 5) == value[:, None]
    identity_mask = pack_identities(member)

    # The actual giver sees the recipient's cards. Once given, the touched
    # positions are public information for every observer, including the owner.
    games = jnp.arange(action_ids.shape[0], dtype=jnp.int32)
    recipient_ids = state.hand_card_ids[games, target]
    visible = pack_identities(authority_state.player_hands[games, target])
    active = (legal & ~authority_state.terminal & (code >= 0) & (code < 2 * width))
    touched = ((visible & identity_mask[:, None]) != 0) & (recipient_ids >= 0)
    touched &= active[:, None]

    return hsm_types.PublicClue(
        giver, target, kind, value, identity_mask, recipient_ids, touched,
        jnp.where(touched, recipient_ids, -1), active)


def condition_literals(state, clue):
    """Apply positive and negative recipient clue restrictions to a ledger copy.

    Args:
        state: Original stable-card literal ledger.
        clue: Decoded public clue, including every original recipient slot.

    Returns:
        Updated uint32 literal masks [B, 50], without mutating the input state.
    """
    # Every occupied recipient slot learns something, including untouched cards.
    games = jnp.arange(state.literal_masks.shape[0], dtype=jnp.int32)[:, None]
    ids = clue.recipient_card_ids
    valid = clue.active[:, None] & (ids >= 0)
    safe_ids = jnp.maximum(ids, 0)
    restriction = jnp.where(clue.touched, clue.identity_mask[:, None],
                            ~clue.identity_mask[:, None])
    value = state.literal_masks[games, safe_ids] & restriction
    destinations = jnp.where(valid, ids, hsm_types.MAX_CARDS)

    return state.literal_masks.at[games, destinations].set(value, mode="drop")


def apply_clue_literals(state, clue):
    """Retain public clue information independently of convention acceptance.

    Args:
        state: Ledger after physical movement, if any.
        clue: Original decoded public clue for this selected action.

    Returns:
        New literal identity masks and persistent positive clue flags.
    """
    # Public touches belong to original IDs, so later draws inherit no clue flag.
    games = jnp.arange(state.literal_masks.shape[0], dtype=jnp.int32)[:, None]
    destinations = jnp.where(clue.touched, clue.touched_card_ids,
                             hsm_types.MAX_CARDS)
    positive = state.literal_positive.at[games, destinations].set(True, mode="drop")

    return state.replace(literal_masks=condition_literals(state, clue),
                         literal_positive=positive)
