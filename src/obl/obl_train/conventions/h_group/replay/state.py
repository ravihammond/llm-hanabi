"""Own Archive Generation identity and immutable replay-state schemas.

This module defines the authority-neutral inputs, Stable Card Registry state,
and generation-scoped Replay Boundary addresses consumed by archive replay.
All arrays use the fixed shapes and canonical padding established by the HSM
contract; no observer-relative or convention-derived semantics live here.
"""

from __future__ import annotations

from enum import IntEnum

import jax
import jax.numpy as jnp
from flax import struct


def generation_id_from_game_seed_key(game_seed_key: jnp.ndarray) -> jnp.ndarray:
    """Derive a nonzero Archive Generation ID from one JAX Game Seed key.

    Args:
        game_seed_key: Typed or legacy scalar JAX key used for authority reset.

    Returns:
        Nonzero generation-scoped identity for the initialized archive.

    Raises:
        ValueError: If the value is not one scalar JAX key.
    """

    if jax.dtypes.issubdtype(game_seed_key.dtype, jax.dtypes.prng_key):
        if game_seed_key.shape != ():
            raise ValueError("Game Seed key must be one scalar typed JAX key")
        key_data = jax.random.key_data(game_seed_key)
    else:
        key_data = game_seed_key
    if key_data.shape != (2,) or key_data.dtype != jnp.dtype(jnp.uint32):
        raise ValueError("Game Seed key must contain two uint32 words")
    candidate = key_data[1] + jnp.asarray(1, dtype=jnp.uint32)
    return jnp.where(
        candidate == 0,
        jnp.asarray(jnp.iinfo(jnp.uint32).max, dtype=jnp.uint32),
        candidate,
    )


class CardZone(IntEnum):
    """Physical locations occupied by born Stable Cards."""

    UNBORN = 0
    HAND = 1
    DISCARD = 2
    FIREWORK = 3


class ActionKind(IntEnum):
    """Accepted, turn-advancing Canonical Transition action kinds."""

    DISCARD = 0
    PLAY = 1
    REVEAL_COLOR = 2
    REVEAL_RANK = 3


@struct.dataclass
class BoundaryZeroGame:
    """Authority-neutral physical input for an Archive Generation.

    HSM Hand Slot zero is the oldest/rightmost card. Invalid hand and draw
    entries are canonical padding and their identity entries must be zero.

    Attributes:
        num_players: Number of seats in the standard Hanabi topology.
        hand_size: Live HSM Hand Slots per player for this topology.
        first_player: Seat that acts at Replay Boundary zero.
        initial_hand_valid: Validity mask over player and hand-slot axes.
        initial_hand_identity: Physical Card Identity for each initial slot.
        draw_pile_valid: Validity mask over the canonically padded draw pile.
        draw_pile_identity: Physical Card Identity for each draw-pile entry.
    """

    num_players: jnp.ndarray
    hand_size: jnp.ndarray
    first_player: jnp.ndarray
    initial_hand_valid: jnp.ndarray
    initial_hand_identity: jnp.ndarray
    draw_pile_valid: jnp.ndarray
    draw_pile_identity: jnp.ndarray


@struct.dataclass
class CanonicalTransition:
    """Minimal accepted action payload recorded between Replay Boundaries.

    Guarded fields name either one Stable Card ID or one clue target/value;
    the authority adapter establishes legality before archive reduction.

    Attributes:
        action_id: Canonical Action ID normalized by the authority adapter.
        action_kind: Numeric accepted-action kind.
        card_id: Stable Card ID for a guarded play or discard payload.
        target_player: Absolute clue-recipient seat for a guarded clue payload.
        clue_value: Zero-based color or rank value for a guarded clue payload.
        clue_is_color: Whether a guarded clue payload names a color.
    """

    action_id: jnp.ndarray
    action_kind: jnp.ndarray
    card_id: jnp.ndarray
    target_player: jnp.ndarray
    clue_value: jnp.ndarray
    clue_is_color: jnp.ndarray


@struct.dataclass
class GroundedRepair:
    """Card-local Physical Identity restriction available from one boundary.

    The repair is generation-scoped and cannot predate the Stable Card's birth.

    Attributes:
        generation_id: Archive Generation ID to which the repair applies.
        available_from_boundary: First evidence boundary admitting the repair.
        card_id: Stable Card ID constrained by the repair.
        allowed_identity_mask: Allowed Physical Card Identities.
        excluded_identity_mask: Excluded Physical Card Identities.
    """

    generation_id: jnp.ndarray
    available_from_boundary: jnp.ndarray
    card_id: jnp.ndarray
    allowed_identity_mask: jnp.ndarray
    excluded_identity_mask: jnp.ndarray


@struct.dataclass
class ReplayBoundaryRef:
    """Generation-scoped address of one persisted Replay Boundary.

    Attributes:
        generation_id: Archive Generation ID owning the boundary.
        boundary: Zero-based boundary within the recorded prefix.
    """

    generation_id: jnp.ndarray
    boundary: jnp.ndarray


@struct.dataclass
class ReplayBoundaryState:
    """Complete deterministic physical state at one Replay Boundary.

    Attributes:
        generation_id: Archive Generation ID owning the boundary.
        boundary: Zero-based boundary within the recorded prefix.
        current_player: Seat ID of the next actor.
        information_tokens: Available information-token count.
        life_tokens: Remaining life-token count.
        fireworks: Played rank count for each color.
        discard_counts: Discard multiplicity for each Physical Card Identity.
        terminal: Whether the generation ends at this boundary.
        final_turns_remaining: Turns left after the final draw, or minus one.
        terminal_life_exhausted: Whether life exhaustion ended the game.
        terminal_fireworks_complete: Whether completed fireworks ended the game.
        terminal_deck_exhausted: Whether the final round ended the game.
        hand_card_ids: Stable Card IDs in every HSM Hand Slot.
        card_valid: Whether each Stable Card ID has been born.
        card_identity: Physical Card Identity for each born card.
        card_zone: Physical zone occupied by each born card.
        card_owner_seat: Seat ID owning each card currently in hand.
        card_slot: HSM Hand Slot occupied by each card currently in hand.
        card_destination: Zone-local destination index for cards that left hands.
    """

    generation_id: jnp.ndarray
    boundary: jnp.ndarray
    current_player: jnp.ndarray
    information_tokens: jnp.ndarray
    life_tokens: jnp.ndarray
    fireworks: jnp.ndarray
    discard_counts: jnp.ndarray
    terminal: jnp.ndarray
    final_turns_remaining: jnp.ndarray
    terminal_life_exhausted: jnp.ndarray
    terminal_fireworks_complete: jnp.ndarray
    terminal_deck_exhausted: jnp.ndarray
    hand_card_ids: jnp.ndarray
    card_valid: jnp.ndarray
    card_identity: jnp.ndarray
    card_zone: jnp.ndarray
    card_owner_seat: jnp.ndarray
    card_slot: jnp.ndarray
    card_destination: jnp.ndarray


@struct.dataclass
class HSMArchiveState:
    """Fixed-shape physical history for one Archive Generation.

    The state is the sole Stable Card Registry and accepted Canonical
    Transition chronology. Every boundary-indexed field preserves earlier
    Replay Boundaries unchanged as the reducer appends the next boundary.

    Attributes:
        generation_id: Opaque nonzero Archive Generation ID.
        num_players: Number of live seats.
        hand_size: Live HSM Hand Slots per seat.
        transition_count: Length of the authoritative transition prefix.
        card_count: Number of born Stable Cards.
        boundary_valid: Validity mask for persisted Replay Boundaries.
        current_player: Next-actor Seat ID at each boundary.
        information_tokens: Information-token count at each boundary.
        life_tokens: Life-token count at each boundary.
        hand_card_ids: Stable Card IDs by boundary, seat, and HSM Hand Slot.
        card_zone: Physical card zones at each boundary.
        card_owner_seat: Owning Seat IDs at each boundary.
        card_slot: HSM Hand Slots at each boundary.
        card_destination: Zone-local destination indices at each boundary.
        card_birth_boundary: Immutable birth Replay Boundary per card.
        card_birth_seat: Immutable birth Seat ID per card.
        card_birth_slot: Immutable birth HSM Hand Slot per card.
        card_identity: Immutable Physical Card Identity per born card.
        draw_pile_identity: Canonically padded draw order.
        draw_count: Number of valid cards in the draw order.
        draw_cursor: Number of cards consumed from the draw order.
        fireworks: Played rank count by boundary and color.
        discard_counts: Discard multiplicity by boundary and identity.
        terminal: Terminal-state mask by boundary.
        final_turns_remaining: Final-round countdown by boundary.
        terminal_life_exhausted: Life-exhaustion terminal bit by boundary.
        terminal_fireworks_complete: Firework-completion terminal bit by boundary.
        terminal_deck_exhausted: Final-round terminal bit by boundary.
        transition_action_id: Canonical Action ID for each transition.
        transition_action_kind: Accepted action kind for each transition.
        transition_card_id: Guarded Stable Card ID action fact.
        transition_target_player: Guarded clue-recipient seat action fact.
        transition_clue_value: Guarded clue-value action fact.
        transition_clue_is_color: Guarded clue-kind action fact.
        transition_actor: Derived acting Seat ID.
        revealed_identity: Derived played or discarded identity.
        play_successful: Derived play outcome.
        drawn_card_id: Derived replacement-card Stable Card ID.
        touched_card_mask: Derived clue-touch mask over Stable Card IDs.
        focus_card_id: Derived clue-focus Stable Card ID.
        grounded_repair_valid: Cumulative Grounded Repair validity checkpoints.
        grounded_allowed_identity_mask: Cumulative grounded allowed identities.
        grounded_excluded_identity_mask: Cumulative grounded excluded identities.
        remembered_identity_mask_before: Physical identities remembered by each
            observer Seat ID before every boundary.
        literal_gotten_before: Cards touched by a clue before each boundary.
        literal_identity_mask_before: Positive and negative clue domains by
            boundary, clue-recipient Seat ID, and Stable Card ID.
    """

    generation_id: jnp.ndarray
    num_players: jnp.ndarray
    hand_size: jnp.ndarray
    transition_count: jnp.ndarray
    card_count: jnp.ndarray
    boundary_valid: jnp.ndarray
    current_player: jnp.ndarray
    information_tokens: jnp.ndarray
    life_tokens: jnp.ndarray
    hand_card_ids: jnp.ndarray
    card_zone: jnp.ndarray
    card_owner_seat: jnp.ndarray
    card_slot: jnp.ndarray
    card_destination: jnp.ndarray
    card_birth_boundary: jnp.ndarray
    card_birth_seat: jnp.ndarray
    card_birth_slot: jnp.ndarray
    card_identity: jnp.ndarray
    draw_pile_identity: jnp.ndarray
    draw_count: jnp.ndarray
    draw_cursor: jnp.ndarray
    fireworks: jnp.ndarray
    discard_counts: jnp.ndarray
    terminal: jnp.ndarray
    final_turns_remaining: jnp.ndarray
    terminal_life_exhausted: jnp.ndarray
    terminal_fireworks_complete: jnp.ndarray
    terminal_deck_exhausted: jnp.ndarray
    transition_action_id: jnp.ndarray
    transition_action_kind: jnp.ndarray
    transition_card_id: jnp.ndarray
    transition_target_player: jnp.ndarray
    transition_clue_value: jnp.ndarray
    transition_clue_is_color: jnp.ndarray
    transition_actor: jnp.ndarray
    revealed_identity: jnp.ndarray
    play_successful: jnp.ndarray
    drawn_card_id: jnp.ndarray
    touched_card_mask: jnp.ndarray
    focus_card_id: jnp.ndarray
    grounded_repair_valid: jnp.ndarray
    grounded_allowed_identity_mask: jnp.ndarray
    grounded_excluded_identity_mask: jnp.ndarray
    remembered_identity_mask_before: jnp.ndarray
    literal_gotten_before: jnp.ndarray
    literal_identity_mask_before: jnp.ndarray
