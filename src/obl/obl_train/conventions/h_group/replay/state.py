"""Archive Generation identity and immutable replay-state schemas."""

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
    """

    generation_id: jnp.ndarray
    available_from_boundary: jnp.ndarray
    card_id: jnp.ndarray
    allowed_identity_mask: jnp.ndarray
    excluded_identity_mask: jnp.ndarray


@struct.dataclass
class ReplayBoundaryRef:
    """Generation-scoped address of one persisted Replay Boundary."""

    generation_id: jnp.ndarray
    boundary: jnp.ndarray


@struct.dataclass
class ReplayBoundaryState:
    """Complete deterministic physical state at one Replay Boundary."""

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
