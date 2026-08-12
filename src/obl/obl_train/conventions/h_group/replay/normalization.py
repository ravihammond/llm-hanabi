"""Normalize supported JAXMARL authority inputs into canonical replay facts."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..contract import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NULL_CARD_ID,
    NULL_CLUE_VALUE,
    NULL_PLAYER_ID,
)
from .archive import ArchiveReplay
from .state import ActionKind, BoundaryZeroGame, CanonicalTransition, HSMArchiveState


def boundary_zero_from_jaxmarl_state(state: object) -> BoundaryZeroGame:
    """Normalize an authoritative JAXMARL reset state into Boundary zero.

    Args:
        state: Raw JAXMARL state returned by authority reset.

    Returns:
        Authority-neutral fixed-shape initial game facts.

    Raises:
        ValueError: If the state violates standard Hanabi geometry.
    """

    hands = state.player_hands
    deck = state.deck
    current_player = state.cur_player_idx
    if hands.ndim != 4 or hands.shape[-2:] != (5, 5):
        raise ValueError("JAXMARL player hands violate standard Hanabi geometry")
    num_players, hand_size = hands.shape[:2]
    if num_players < 2 or num_players > MAX_PLAYERS or hand_size not in (4, 5):
        raise ValueError("JAXMARL reset state is outside supported geometry")
    if deck.shape != (MAX_CARDS, 5, 5):
        raise ValueError("JAXMARL deck violates standard Hanabi geometry")
    if current_player.shape != (num_players,):
        raise ValueError("JAXMARL current-player axis violates game geometry")

    hand_valid_live = jnp.any(hands, axis=(-2, -1))
    hand_identity_live = jnp.argmax(
        hands.reshape((num_players, hand_size, 25)), axis=-1
    ).astype(jnp.uint8)
    hand_valid = (
        jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.bool_)
        .at[:num_players, :hand_size]
        .set(hand_valid_live)
    )
    hand_identity = (
        jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.uint8)
        .at[:num_players, :hand_size]
        .set(jnp.where(hand_valid_live, hand_identity_live, 0))
    )

    dealt = num_players * hand_size
    undealt = deck[dealt:]
    draw_valid_live = jnp.any(undealt, axis=(-2, -1))
    draw_identity_live = jnp.argmax(undealt.reshape((-1, 25)), axis=-1).astype(
        jnp.uint8
    )
    draw_valid = (
        jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
        .at[: undealt.shape[0]]
        .set(draw_valid_live)
    )
    draw_identity = (
        jnp.zeros((MAX_CARDS,), dtype=jnp.uint8)
        .at[: undealt.shape[0]]
        .set(jnp.where(draw_valid_live, draw_identity_live, 0))
    )
    return BoundaryZeroGame(
        num_players=jnp.asarray(num_players, dtype=jnp.int8),
        hand_size=jnp.asarray(hand_size, dtype=jnp.int8),
        first_player=jnp.argmax(current_player).astype(jnp.int8),
        initial_hand_valid=hand_valid,
        initial_hand_identity=hand_identity,
        draw_pile_valid=draw_valid,
        draw_pile_identity=draw_identity,
    )


class JAXMARLHSMAdapter:
    """Apply supported compiled JAXMARL inputs to canonical replay ownership.

    The adapter retains no authority state and delegates every accepted
    transition to the supplied replay owner.

    Attributes:
        _replay: Canonical archive reducer that owns accepted chronology.
    """

    def __init__(self, replay: ArchiveReplay) -> None:
        """Initialize the adapter with its canonical archive reducer.

        Args:
            replay: Reducer retained by reference for the adapter lifetime.
        """

        self._replay = replay

    def record_action_archive(
        self,
        archive: HSMArchiveState,
        action_id: int | jnp.ndarray,
    ) -> HSMArchiveState:
        """Normalize and record one authority-accepted action.

        Invalid traced sentinels and padding preserve the archive. Eager invalid
        inputs raise at the canonical normalizer.

        Args:
            archive: Archive at the authority's pre-action Replay Boundary.
            action_id: Authority action-space index accepted for the actor.

        Returns:
            The advanced archive, or the unchanged archive for a traced sentinel.

        Raises:
            ValueError: If an eager action is outside canonical geometry or
                names a padded HSM Hand Slot.
        """

        transition = canonical_transition_from_action_id(archive, action_id)
        if not isinstance(action_id, jax.core.Tracer):
            return self._replay.record_transition(archive, transition)
        accepted = transition.action_kind != jnp.asarray(255, dtype=jnp.uint8)
        return jax.lax.cond(
            accepted,
            lambda: self._replay.record_transition(archive, transition),
            lambda: archive,
        )

    def project_legal_actions_archive(
        self,
        archive: HSMArchiveState,
        authority_mask: jnp.ndarray,
    ) -> jnp.ndarray:
        """Pad one authority legal-action mask onto the canonical fixed axis.

        Args:
            archive: Archive supplying the live topology geometry.
            authority_mask: One-dimensional authority legality mask, including
                the authority NOOP position.

        Returns:
            Boolean legality on the fixed HSM action axis.

        Raises:
            ValueError: If the mask dtype, rank, or eager topology width is
                inconsistent with the archive.
        """

        if authority_mask.ndim != 1 or authority_mask.dtype != jnp.dtype(jnp.bool_):
            raise ValueError(
                "authority legal mask must be a one-dimensional boolean mask"
            )
        if not isinstance(archive.hand_size, jax.core.Tracer):
            expected = (
                2 * int(archive.hand_size) + 10 * (int(archive.num_players) - 1) + 1
            )
            if authority_mask.shape != (expected,):
                raise ValueError("authority legal mask does not match JAXMARL geometry")
        return (
            jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[: authority_mask.shape[0]]
            .set(authority_mask)
        )


def canonical_transition_from_action_id(
    archive: HSMArchiveState,
    action_id: int | jnp.ndarray,
) -> CanonicalTransition:
    """Normalize one canonical/JAXMARL action index into accepted facts.

    Args:
        archive: Archive at the pre-action boundary.
        action_id: Authority-accepted acting-player action index.

    Returns:
        Minimal Canonical Transition consumed by archive replay.

    Raises:
        ValueError: If an eager action is outside geometry or names padding.
    """

    if isinstance(archive.transition_count, jax.core.Tracer) or isinstance(
        action_id, jax.core.Tracer
    ):
        return _normalize_action_geometry(archive, action_id)

    num_players = int(archive.num_players)
    hand_size = int(archive.hand_size)
    action_count = 2 * hand_size + (num_players - 1) * 10 + 1
    action_id = int(action_id)
    if action_id < 0 or action_id >= action_count:
        raise ValueError("Canonical Action ID is outside the topology action axis")
    if action_id == action_count - 1:
        raise ValueError("acting-player NOOP never becomes a Canonical Transition")

    transition = _normalize_action_geometry(archive, action_id)
    if int(transition.card_id) == NULL_CARD_ID and action_id < 2 * hand_size:
        raise ValueError("Canonical Action ID names a padded hand slot")
    return transition


def _normalize_action_geometry(
    archive: HSMArchiveState,
    action_id: int | jnp.ndarray,
) -> CanonicalTransition:
    """Normalize action geometry for eager and transformed execution.

    This is the sole implementation of card-slot, clue-axis, relative-target,
    and Canonical Action ID geometry. Eager callers validate authority inputs
    before entering it; transformed callers receive invalid sentinels that the
    adapter prevents from reaching replay.

    Args:
        archive: Archive at the authority's pre-action Replay Boundary.
        action_id: Authority action-space index or transformed scalar.

    Returns:
        Canonical transition fields with fixed scalar dtypes.
    """

    action = jnp.asarray(action_id, dtype=jnp.int32)
    boundary = archive.transition_count
    actor = archive.current_player[boundary]
    hand_size = archive.hand_size.astype(jnp.int32)
    num_players = archive.num_players.astype(jnp.int32)
    action_count = 2 * hand_size + (num_players - 1) * 10 + 1
    is_accepted_action = (action >= 0) & (action < action_count - 1)
    is_discard = action < hand_size
    is_play = (action >= hand_size) & (action < 2 * hand_size)
    is_card = is_discard | is_play
    slot = jnp.mod(action, hand_size)
    safe_slot = jnp.clip(slot, 0, MAX_HAND_SIZE - 1)
    card_id = archive.hand_card_ids[boundary, actor, safe_slot]

    raw_clue_index = action - 2 * hand_size
    color_axis_size = (num_players - 1) * 5
    clue_is_color = raw_clue_index < color_axis_size
    clue_index = jnp.where(
        clue_is_color, raw_clue_index, raw_clue_index - color_axis_size
    )
    relative_target = clue_index // 5
    clue_value = clue_index % 5
    target = (actor.astype(jnp.int32) + relative_target + 1) % num_players
    action_kind = jnp.where(
        is_discard,
        int(ActionKind.DISCARD),
        jnp.where(
            is_play,
            int(ActionKind.PLAY),
            jnp.where(
                clue_is_color,
                int(ActionKind.REVEAL_COLOR),
                int(ActionKind.REVEAL_RANK),
            ),
        ),
    )
    return CanonicalTransition(
        action_id=jnp.where(is_accepted_action, action, -1).astype(jnp.int8),
        action_kind=jnp.where(is_accepted_action, action_kind, 255).astype(jnp.uint8),
        card_id=jnp.where(is_card, card_id, NULL_CARD_ID).astype(jnp.int8),
        target_player=jnp.where(is_card, NULL_PLAYER_ID, target).astype(jnp.int8),
        clue_value=jnp.where(is_card, NULL_CLUE_VALUE, clue_value).astype(jnp.int8),
        clue_is_color=(~is_card) & clue_is_color,
    )
