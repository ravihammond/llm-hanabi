"""Repository-owned authority adapters for normalized HSM histories."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp

from hanabi_live.layout import jaxmarl_color_from_hanabi_live_suit

from . import api
from .outcomes import require_full_diagnostic_success
from .archive import ArchiveReplaySpine, HSMArchiveState
from .config import SemanticProfile
from .contract import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NULL_CARD_ID,
    NULL_CLUE_VALUE,
    NULL_PLAYER_ID,
    ActionKind,
    BoundaryZeroGame,
    CanonicalTransition,
    GroundedRepair,
    HSMFullDiagnosticOutcome,
    HSMResult,
    HSMSelectedActionOutcome,
    SelectedActionMode,
)


@dataclass(frozen=True)
class ArchiveProvenance:
    """Non-semantic authority and audit metadata for an Archive Generation.

    Attributes:
        authority: Repository authority that produced the history.
        source_id: Authority-local game or environment-lane identifier.
        terminal_reason: Optional authority-specific ending reason.
        authority_ended: Whether the authority has ended this generation.
    """

    authority: str
    source_id: str
    terminal_reason: str | None = None
    authority_ended: bool = False


@dataclass(frozen=True)
class NormalizedHSMHistory:
    """One authority-neutral archive paired with non-semantic provenance.

    Attributes:
        archive: Authority-neutral physical and accepted-action history.
        provenance: Non-semantic metadata retained outside HSM meaning.
    """

    archive: HSMArchiveState
    provenance: ArchiveProvenance


@dataclass(frozen=True)
class JAXMARLStepNormalization:
    """A recorded step and, when terminal, its replacement generation.

    Attributes:
        active_history: History that remains active after the step.
        completed_history: Terminal pre-reset history, when auto-reset occurred.
        did_reset: Whether the step initialized a replacement generation.
    """

    active_history: NormalizedHSMHistory
    completed_history: NormalizedHSMHistory | None
    did_reset: bool


def canonical_action_count(num_players: int, hand_size: int) -> int:
    """Return the topology's real action count, including NOOP.

    Args:
        num_players: Number of seats in the game.
        hand_size: Live hand slots per seat.

    Returns:
        Number of topology actions including the NOOP sentinel.

    Raises:
        ValueError: If the values do not describe standard Hanabi geometry.
    """

    _validate_geometry(num_players, hand_size)
    return 2 * hand_size + (num_players - 1) * 10 + 1


def boundary_zero_from_deck_order(
    deck_order: Sequence[Sequence[int]],
    *,
    num_players: int,
    first_player: int = 0,
) -> BoundaryZeroGame:
    """Normalize a complete JAXMARL-colored Deck Order into Boundary 0.

    Args:
        deck_order: Complete deck in sequential deal and draw order.
        num_players: Number of seats in the game.
        first_player: Seat that acts at Boundary 0.

    Returns:
        Fixed-shape authority-neutral initial game state.

    Raises:
        ValueError: If the geometry, first player, or deck shape is invalid.
    """

    hand_size = 5 if num_players <= 3 else 4
    _validate_geometry(num_players, hand_size)
    if first_player < 0 or first_player >= num_players:
        raise ValueError("first player must name a live seat")
    if len(deck_order) != MAX_CARDS:
        raise ValueError(f"Deck Order must contain {MAX_CARDS} cards")

    identities: list[int] = []
    for raw_card in deck_order:
        if len(raw_card) != 2:
            raise ValueError("Deck Order cards must contain color and rank")
        color, rank = int(raw_card[0]), int(raw_card[1])
        if color < 0 or color >= 5 or rank < 0 or rank >= 5:
            raise ValueError("Deck Order card is outside standard Hanabi")
        identities.append(color * 5 + rank)

    dealt = num_players * hand_size
    hand_valid = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.bool_)
    hand_identity = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.uint8)
    for seat in range(num_players):
        for slot in range(hand_size):
            deck_index = seat * hand_size + slot
            hand_valid = hand_valid.at[seat, slot].set(True)
            hand_identity = hand_identity.at[seat, slot].set(identities[deck_index])

    draw_valid = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    draw_identity = jnp.zeros((MAX_CARDS,), dtype=jnp.uint8)
    draw_count = MAX_CARDS - dealt
    draw_valid = draw_valid.at[:draw_count].set(True)
    draw_identity = draw_identity.at[:draw_count].set(
        jnp.asarray(identities[dealt:], dtype=jnp.uint8)
    )
    return BoundaryZeroGame(
        num_players=jnp.asarray(num_players, dtype=jnp.int8),
        hand_size=jnp.asarray(hand_size, dtype=jnp.int8),
        first_player=jnp.asarray(first_player, dtype=jnp.int8),
        initial_hand_valid=hand_valid,
        initial_hand_identity=hand_identity,
        draw_pile_valid=draw_valid,
        draw_pile_identity=draw_identity,
    )


def assert_hsm_archives_equal(
    actual: HSMArchiveState,
    expected: HSMArchiveState,
    *,
    ignore_generation_id: bool = False,
) -> None:
    """Compare every semantic archive leaf, optionally mapping opaque identity.

    Args:
        actual: Archive produced by one workflow.
        expected: Archive to compare against.
        ignore_generation_id: Whether to map the opaque generation identifier.

    Raises:
        AssertionError: If structures or correctness-bearing leaves differ.
    """

    if ignore_generation_id:
        expected = expected.replace(generation_id=actual.generation_id)
    actual_paths, actual_tree = jax.tree_util.tree_flatten_with_path(actual)
    expected_paths, expected_tree = jax.tree_util.tree_flatten_with_path(expected)
    if actual_tree != expected_tree:
        raise AssertionError("HSM Archive State structures differ")
    for (actual_path, actual_leaf), (expected_path, expected_leaf) in zip(
        actual_paths, expected_paths, strict=True
    ):
        if actual_path != expected_path or not bool(
            jnp.array_equal(actual_leaf, expected_leaf)
        ):
            path = jax.tree_util.keystr(actual_path)
            raise AssertionError(f"HSM Archive State differs at {path}")


class _AuthorityAdapter:
    """Shared normalization after an authority has accepted an action."""

    authority: str

    def __init__(self, implementation: ArchiveReplaySpine | None = None) -> None:
        self._implementation = implementation or ArchiveReplaySpine()

    def initialize_history(
        self,
        *,
        generation_id: int,
        deck_order: Sequence[Sequence[int]],
        num_players: int,
        source_id: str,
        first_player: int = 0,
    ) -> NormalizedHSMHistory:
        """Initialize one normalized Archive Generation.

        Args:
            generation_id: Nonzero opaque generation identifier.
            deck_order: Complete deck in sequential deal and draw order.
            num_players: Number of seats in the game.
            source_id: Authority-local game or lane identifier.
            first_player: Seat that acts at Boundary 0.

        Returns:
            Initialized normalized history with authority provenance.

        Raises:
            ValueError: If the generation or physical layout is invalid.
        """

        game = boundary_zero_from_deck_order(
            deck_order,
            num_players=num_players,
            first_player=first_player,
        )
        archive = api.initialize_archive(
            self._implementation,
            generation_id=jnp.asarray(generation_id, dtype=jnp.uint32),
            boundary_zero_game=game,
        )
        return NormalizedHSMHistory(
            archive=archive,
            provenance=ArchiveProvenance(
                authority=self.authority,
                source_id=str(source_id),
            ),
        )

    def evaluate(
        self,
        history: NormalizedHSMHistory,
        *,
        target_boundary: int,
        evidence_boundary: int,
        perspective_player: int,
        legal_action_mask: jnp.ndarray,
        semantic_profile: SemanticProfile,
    ) -> HSMResult:
        """Evaluate the normalized archive through the sole HSM operation.

        Args:
            history: Normalized history to evaluate.
            target_boundary: Replay boundary whose meaning is requested.
            evidence_boundary: Equal or later boundary supplying evidence.
            perspective_player: Observer seat for the result.
            legal_action_mask: Authority legal actions on the canonical axis.
            semantic_profile: Convention profile used by the HSM.

        Returns:
            Complete HSM result for the requested coordinate.

        Raises:
            ValueError: If the legal-action projection is malformed.
        """

        outcome = self.evaluate_full_diagnostic(
            history,
            target_boundary=target_boundary,
            evidence_boundary=evidence_boundary,
            perspective_player=perspective_player,
            legal_action_mask=legal_action_mask,
            semantic_profile=semantic_profile,
        )
        return require_full_diagnostic_success(
            outcome,
            consumer="authority workflow evaluation",
        )

    def evaluate_full_diagnostic(
        self,
        history: NormalizedHSMHistory,
        *,
        target_boundary: int,
        evidence_boundary: int,
        perspective_player: int,
        legal_action_mask: jnp.ndarray,
        semantic_profile: SemanticProfile,
    ) -> HSMFullDiagnosticOutcome:
        """Evaluate without discarding diagnoses, consensus, or typed failure.

        Args:
            history: Normalized history to evaluate.
            target_boundary: Replay boundary whose meaning is requested.
            evidence_boundary: Equal or later boundary supplying evidence.
            perspective_player: Observer seat for the result.
            legal_action_mask: Authority legal actions on the canonical axis.
            semantic_profile: Convention profile used by the HSM.

        Returns:
            Complete full-diagnostic success or typed failure.
        """

        num_players = int(history.archive.num_players)
        hand_size = int(history.archive.hand_size)
        action_count = canonical_action_count(num_players, hand_size)
        legal = _fixed_legal_mask(legal_action_mask, action_count=action_count)
        return api.evaluate_hsm(
            self._implementation,
            history.archive,
            target_boundary=jnp.asarray(target_boundary, dtype=jnp.int16),
            evidence_boundary=jnp.asarray(evidence_boundary, dtype=jnp.int16),
            perspective_player=jnp.asarray(perspective_player, dtype=jnp.int8),
            action_count=jnp.asarray(action_count, dtype=jnp.int8),
            noop_action_id=jnp.asarray(action_count - 1, dtype=jnp.int8),
            legal_action_mask=legal,
            semantic_profile=semantic_profile,
            output_mode=api.FullDiagnosticMode(),
        )

    def evaluate_selected_action(
        self,
        history: NormalizedHSMHistory,
        *,
        target_boundary: int,
        evidence_boundary: int,
        perspective_player: int,
        legal_action_mask: jnp.ndarray,
        selected_action_id: int,
        semantic_profile: SemanticProfile,
    ) -> HSMSelectedActionOutcome:
        """Evaluate only one authority-selected pre-transition action.

        Args:
            history: Normalized history to evaluate.
            target_boundary: Current pre-transition Replay Boundary.
            evidence_boundary: Equal action-time evidence boundary.
            perspective_player: Acting player at the boundary.
            legal_action_mask: Authority legal actions on the canonical axis.
            selected_action_id: Accepted Canonical Action ID.
            semantic_profile: Convention profile used by the HSM.

        Returns:
            Exact selected-action success or coordinate-local typed failure.
        """

        num_players = int(history.archive.num_players)
        hand_size = int(history.archive.hand_size)
        action_count = canonical_action_count(num_players, hand_size)
        legal = _fixed_legal_mask(legal_action_mask, action_count=action_count)
        return api.evaluate_hsm(
            self._implementation,
            history.archive,
            target_boundary=jnp.asarray(target_boundary, dtype=jnp.int16),
            evidence_boundary=jnp.asarray(evidence_boundary, dtype=jnp.int16),
            perspective_player=jnp.asarray(perspective_player, dtype=jnp.int8),
            action_count=jnp.asarray(action_count, dtype=jnp.int8),
            noop_action_id=jnp.asarray(action_count - 1, dtype=jnp.int8),
            legal_action_mask=legal,
            semantic_profile=semantic_profile,
            output_mode=SelectedActionMode(),
            selected_action_id=jnp.asarray(selected_action_id, dtype=jnp.int8),
        )

    def admit_grounded_repair(
        self,
        history: NormalizedHSMHistory,
        repair: GroundedRepair,
    ) -> NormalizedHSMHistory:
        """Submit one validated physical restriction from this authority.

        Args:
            history: History whose physical identity is restricted.
            repair: Authority-validated grounded restriction.

        Returns:
            History containing the admitted restriction.

        Raises:
            ValueError: If the repair is malformed or physically inconsistent.
        """

        archive = api.admit_grounded_repair(
            self._implementation,
            history.archive,
            repair,
        )
        return replace(history, archive=archive)

    def _record_transition(
        self,
        history: NormalizedHSMHistory,
        transition: CanonicalTransition,
    ) -> NormalizedHSMHistory:
        archive = api.record_transition(
            self._implementation,
            history.archive,
            transition,
        )
        return replace(history, archive=archive)


def boundary_zero_from_jaxmarl_state(state: object) -> BoundaryZeroGame:
    """Normalize an authoritative JAXMARL reset state into Boundary 0."""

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


class JAXMARLHSMAdapter(_AuthorityAdapter):
    """Normalize authority-validated JAXMARL actions into the HSM archive."""

    authority = "jaxmarl"

    def initialize_archive_from_state(
        self,
        *,
        generation_id: jnp.ndarray,
        state: object,
    ) -> HSMArchiveState:
        """Initialize Boundary 0 from an authoritative JAXMARL reset state.

        JAXMARL retains dealt cards in ``player_hands`` and the undealt suffix
        in ``deck``. Rejoining those arrays recovers its seeded initial Deck
        Order without consulting policy-visible observations.

        Args:
            generation_id: Nonzero identity for this environment generation.
            state: Raw JAXMARL state immediately after reset.

        Returns:
            Authority-neutral Boundary-0 archive.

        Raises:
            ValueError: If the raw state is outside standard Hanabi geometry.
        """

        game = boundary_zero_from_jaxmarl_state(state)
        return api.initialize_archive(
            self._implementation,
            generation_id=generation_id,
            boundary_zero_game=game,
        )

    def record_action(
        self,
        history: NormalizedHSMHistory,
        *,
        action_id: int,
    ) -> NormalizedHSMHistory:
        """Record one accepted JAXMARL action-space index.

        Args:
            history: History at the pre-action boundary.
            action_id: Accepted acting-player action index.

        Returns:
            History advanced by one canonical transition.

        Raises:
            ValueError: If the action is outside the canonical acting geometry.
        """

        archive = self.record_action_archive(history.archive, action_id)
        return replace(history, archive=archive)

    def record_action_archive(
        self,
        archive: HSMArchiveState,
        action_id: int | jnp.ndarray,
    ) -> HSMArchiveState:
        """Record an accepted action through the archive-only compiled path.

        Args:
            archive: Archive at the pre-action boundary.
            action_id: Authority-validated acting-player action index.

        Returns:
            Archive advanced by one canonical transition. Invalid traced
            sentinels and padding leave the archive unchanged.

        Raises:
            ValueError: If an eager action is invalid or physically impossible.
        """

        transition = canonical_transition_from_action_id(archive, action_id)
        return self._implementation.record_transition(archive, transition)

    def project_legal_actions_archive(
        self,
        archive: HSMArchiveState,
        authority_mask: jnp.ndarray,
    ) -> jnp.ndarray:
        """Project a JAXMARL mask through the compiled archive-only path.

        Args:
            archive: Current authority-neutral archive.
            authority_mask: Acting agent's one-dimensional boolean legal mask.

        Returns:
            Legal actions padded onto the fixed HSM action axis.

        Raises:
            ValueError: If the static authority mask schema is malformed.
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

    def project_legal_actions(
        self,
        history: NormalizedHSMHistory,
        authority_mask: jnp.ndarray,
    ) -> jnp.ndarray:
        """Project an acting seat's JAXMARL mask onto the fixed HSM axis.

        Args:
            history: Current normalized history.
            authority_mask: JAXMARL legal mask for the acting player.

        Returns:
            Boolean legal mask padded to the fixed HSM action axis.

        Raises:
            ValueError: If the mask schema, padding, or NOOP entry is invalid.
        """

        action_count = canonical_action_count(
            int(history.archive.num_players), int(history.archive.hand_size)
        )
        projected = _fixed_legal_mask(authority_mask, action_count=action_count)
        if bool(projected[action_count - 1]):
            raise ValueError("acting-player NOOP cannot be physically legal")
        return projected

    def record_step(
        self,
        history: NormalizedHSMHistory,
        *,
        action_id: int,
        auto_reset_generation_id: int | None = None,
        auto_reset_deck_order: Sequence[Sequence[int]] | None = None,
    ) -> JAXMARLStepNormalization:
        """Record a step before starting any auto-reset replacement generation.

        Args:
            history: Active pre-action history.
            action_id: Accepted acting-player action index.
            auto_reset_generation_id: Optional replacement generation identifier.
            auto_reset_deck_order: Optional replacement physical deck.

        Returns:
            Step normalization retaining any terminal pre-reset history.

        Raises:
            ValueError: If replacement inputs are incomplete or invalid.
        """

        if (auto_reset_generation_id is None) != (auto_reset_deck_order is None):
            raise ValueError(
                "auto-reset generation and Deck Order must be supplied together"
            )
        completed_step = self.record_action(history, action_id=action_id)
        boundary = int(completed_step.archive.transition_count)
        terminal = bool(completed_step.archive.terminal[boundary])
        if not terminal or auto_reset_generation_id is None:
            return JAXMARLStepNormalization(
                active_history=completed_step,
                completed_history=None,
                did_reset=False,
            )

        replacement = self.initialize_history(
            generation_id=auto_reset_generation_id,
            deck_order=auto_reset_deck_order,
            num_players=int(completed_step.archive.num_players),
            source_id=completed_step.provenance.source_id,
        )
        return JAXMARLStepNormalization(
            active_history=replacement,
            completed_history=completed_step,
            did_reset=True,
        )


class HanabiLiveHSMAdapter(_AuthorityAdapter):
    """Buffer Hanabi.live public traffic into complete accepted transitions."""

    authority = "hanabi_live"
    _IGNORED_EVENT_TYPES = frozenset(
        {
            "action_attempted",
            "action_rejected",
            "card_drawn",
            "game_started",
            "lifecycle",
            "noop",
            "padding",
            "turn_started",
        }
    )

    def consume_public_event(
        self,
        history: NormalizedHSMHistory,
        event: Mapping[str, Any],
    ) -> NormalizedHSMHistory:
        """Consume one event, recording only a complete accepted action.

        Args:
            history: Current normalized live history.
            event: One Canonical Public Event.

        Returns:
            Updated history or the unchanged history for non-actions.

        Raises:
            ValueError: If traffic is malformed, stale, or unsupported.
        """

        event_type = event.get("type")
        if event_type == "game_finished":
            reason = event.get("terminal_reason")
            return replace(
                history,
                provenance=replace(
                    history.provenance,
                    terminal_reason=None if reason is None else str(reason),
                    authority_ended=True,
                ),
            )
        if event_type in self._IGNORED_EVENT_TYPES:
            return history
        if event_type != "action_applied":
            raise ValueError(f"unsupported Hanabi.live public event {event_type!r}")
        if history.provenance.authority_ended:
            raise ValueError("Hanabi.live Archive Generation has already ended")

        expected_index = int(history.archive.transition_count)
        if event.get("turn_index") != expected_index:
            raise ValueError("Hanabi.live accepted-action index mismatches the archive")
        action = event.get("action")
        if not isinstance(action, Mapping):
            raise ValueError("Hanabi.live action_applied event is incomplete")
        transition = _transition_from_live_action(history.archive, action)
        return self._record_transition(history, transition)

    def project_legal_actions(
        self,
        history: NormalizedHSMHistory,
        legal_actions: Sequence[Mapping[str, Any] | str],
    ) -> jnp.ndarray:
        """Translate authority legal actions without enum or slot assumptions.

        Args:
            history: Current normalized live history.
            legal_actions: Hanabi.live action objects or encoded JSON objects.

        Returns:
            Boolean legal mask on the fixed canonical action axis.

        Raises:
            ValueError: If any live action is malformed or not acting-player legal.
        """

        action_count = canonical_action_count(
            int(history.archive.num_players), int(history.archive.hand_size)
        )
        projection = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        for encoded in legal_actions:
            action: Any = encoded
            if isinstance(encoded, str):
                try:
                    action = json.loads(encoded)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        "Hanabi.live legal action is malformed JSON"
                    ) from exc
            if not isinstance(action, Mapping):
                raise ValueError("Hanabi.live legal action must be an object")
            action_id = _canonical_action_id_from_live_action(history.archive, action)
            projection = projection.at[action_id].set(True)
        if bool(projection[action_count - 1]):
            raise ValueError("Hanabi.live must not expose acting-player NOOP")
        return projection


def canonical_transition_from_action_id(
    archive: HSMArchiveState,
    action_id: int | jnp.ndarray,
) -> CanonicalTransition:
    """Translate one canonical/JAXMARL action index into accepted action facts.

    Args:
        archive: Archive at the pre-action boundary.
        action_id: Canonical acting-player action index.

    Returns:
        Minimal accepted-action facts for the archive reducer.

    Raises:
        ValueError: If an eager action is outside acting geometry or names padding.
    """

    if isinstance(archive.transition_count, jax.core.Tracer) or isinstance(
        action_id, jax.core.Tracer
    ):
        return _canonical_transition_from_action_id_jax(archive, action_id)

    num_players = int(archive.num_players)
    hand_size = int(archive.hand_size)
    action_count = canonical_action_count(num_players, hand_size)
    action_id = int(action_id)
    if action_id < 0 or action_id >= action_count:
        raise ValueError("Canonical Action ID is outside the topology action axis")
    if action_id == action_count - 1:
        raise ValueError("acting-player NOOP never becomes a Canonical Transition")

    boundary = int(archive.transition_count)
    actor = int(archive.current_player[boundary])
    if action_id < 2 * hand_size:
        slot = action_id % hand_size
        card_id = int(archive.hand_card_ids[boundary, actor, slot])
        if card_id == NULL_CARD_ID:
            raise ValueError("Canonical Action ID names a padded hand slot")
        kind = ActionKind.DISCARD if action_id < hand_size else ActionKind.PLAY
        return _transition(kind=kind, card_id=card_id)

    clue_index = action_id - 2 * hand_size
    color_axis_size = (num_players - 1) * 5
    clue_is_color = clue_index < color_axis_size
    if not clue_is_color:
        clue_index -= color_axis_size
    relative_target, clue_value = divmod(clue_index, 5)
    target = (actor + relative_target + 1) % num_players
    kind = ActionKind.REVEAL_COLOR if clue_is_color else ActionKind.REVEAL_RANK
    return _transition(
        kind=kind,
        target_player=target,
        clue_value=clue_value,
        clue_is_color=clue_is_color,
    )


def _canonical_transition_from_action_id_jax(
    archive: HSMArchiveState,
    action_id: int | jnp.ndarray,
) -> CanonicalTransition:
    """Translate an authority-validated action using fixed-shape JAX operations."""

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
        clue_is_color,
        raw_clue_index,
        raw_clue_index - color_axis_size,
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
    # Eager callers raise for NOOP and padded IDs. Traced callers arrive after
    # authority validation, but keep an invalid kind as a final guard so an
    # accidental sentinel or padded entry can never become a transition.
    return CanonicalTransition(
        action_kind=jnp.where(is_accepted_action, action_kind, 255).astype(jnp.uint8),
        card_id=jnp.where(is_card, card_id, NULL_CARD_ID).astype(jnp.int8),
        target_player=jnp.where(is_card, NULL_PLAYER_ID, target).astype(jnp.int8),
        clue_value=jnp.where(is_card, NULL_CLUE_VALUE, clue_value).astype(jnp.int8),
        clue_is_color=(~is_card) & clue_is_color,
    )


def _transition_from_live_action(
    archive: HSMArchiveState,
    action: Mapping[str, Any],
) -> CanonicalTransition:
    action_id = _canonical_action_id_from_live_action(archive, action)
    return canonical_transition_from_action_id(archive, action_id)


def _canonical_action_id_from_live_action(
    archive: HSMArchiveState,
    action: Mapping[str, Any],
) -> int:
    """Translate one live legal action onto actor-relative canonical geometry."""

    if set(action) != {"type", "target", "value"}:
        raise ValueError("Hanabi.live legal action must have type, target, and value")
    try:
        action_type = int(action["type"])
        target = int(action["target"])
        value = int(action["value"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Hanabi.live legal action fields must be integers") from exc

    boundary = int(archive.transition_count)
    actor = int(archive.current_player[boundary])
    hand_size = int(archive.hand_size)
    num_players = int(archive.num_players)
    if action_type in (0, 1):
        hand = archive.hand_card_ids[boundary, actor].tolist()
        if target not in hand:
            raise ValueError("Hanabi.live legal action names a card outside the hand")
        slot = hand.index(target)
        return (hand_size if action_type == 0 else 0) + slot
    if target < 0 or target >= num_players or target == actor:
        raise ValueError("Hanabi.live clue target must name another live seat")
    relative_target = (target - actor - 1) % num_players
    clue_base = 2 * hand_size + relative_target * 5
    if action_type == 2:
        return clue_base + jaxmarl_color_from_hanabi_live_suit(value)
    if action_type == 3:
        if value < 1 or value > 5:
            raise ValueError("Hanabi.live rank clue must be one-based from 1 to 5")
        return 2 * hand_size + (num_players - 1) * 5 + relative_target * 5 + value - 1
    raise ValueError(f"unsupported Hanabi.live legal action type {action_type}")


def _transition(
    *,
    kind: ActionKind,
    card_id: int = NULL_CARD_ID,
    target_player: int = NULL_PLAYER_ID,
    clue_value: int = NULL_CLUE_VALUE,
    clue_is_color: bool = False,
) -> CanonicalTransition:
    return CanonicalTransition(
        action_kind=jnp.asarray(kind, dtype=jnp.uint8),
        card_id=jnp.asarray(card_id, dtype=jnp.int8),
        target_player=jnp.asarray(target_player, dtype=jnp.int8),
        clue_value=jnp.asarray(clue_value, dtype=jnp.int8),
        clue_is_color=jnp.asarray(clue_is_color, dtype=jnp.bool_),
    )


def _fixed_legal_mask(mask: jnp.ndarray, *, action_count: int) -> jnp.ndarray:
    mask = jnp.asarray(mask)
    if mask.dtype != jnp.dtype(jnp.bool_) or mask.shape not in {
        (action_count,),
        (MAX_ACTIONS,),
    }:
        raise ValueError("legal-action projection has the wrong fixed schema")
    if mask.shape == (MAX_ACTIONS,):
        if bool(jnp.any(mask[action_count:])):
            raise ValueError("legal-action projection populates padded actions")
        return mask
    return jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[:action_count].set(mask)


def _validate_geometry(num_players: int, hand_size: int) -> None:
    if num_players < 2 or num_players > 5:
        raise ValueError("standard Hanabi requires two to five players")
    expected_hand_size = 5 if num_players <= 3 else 4
    if hand_size != expected_hand_size:
        raise ValueError("hand size does not match standard Hanabi geometry")
