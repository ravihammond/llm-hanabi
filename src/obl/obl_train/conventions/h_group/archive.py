"""Deterministic physical replay spine for one HSM Archive Generation."""

from __future__ import annotations

from enum import IntEnum
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax import lax
from flax import struct

from .contract import (
    MAX_BOUNDARIES,
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
    BoundaryZeroGame,
    CanonicalTransition,
    FollowViolation,
    FullDiagnosticMode,
    GroundedRepair,
    HSMEvaluationRequest,
    HSMFullDiagnosticOutcome,
    HSMInvariantDefect,
    HSMProfiledCatalogueComputation,
    HSMSelectedActionOutcome,
    NULL_CARD_ID,
    NULL_PLAYER_ID,
    SelectedActionMode,
    ActionKind,
)
from .focused_clues import select_focus_slot
from .outcomes import (
    profiled_catalogue_preflight_failure,
    structural_preflight_failure_outcome,
)

if TYPE_CHECKING:
    from .config import SemanticProfile
    from .pipeline import HSMStageExecution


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
        grounded_repair_valid: Whether cumulative Grounded Repair evidence is
            available by each boundary and Stable Card ID.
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


@struct.dataclass
class ObserverReplayProjection:
    """Privacy-safe physical replay input for one HSM evaluation coordinate.

    The projection contains public chronology and only the Physical Card
    Identity domains available to the selected outer observer by the evidence
    Replay Boundary. It deliberately has no draw-order or omniscient scalar
    identity field.

    Attributes:
        generation_id: Archive Generation ID owning the projection.
        target_boundary: Replay Boundary whose semantics are evaluated.
        evidence_boundary: Replay Boundary supplying Observer-Legal Evidence.
        perspective_player: Selected outer observer seat.
        num_players: Number of live seats.
        hand_size: Number of live HSM Hand Slots per seat.
        current_player: Next actor at each legally visible boundary.
        hand_card_ids: Stable Card IDs by visible boundary, seat, and slot.
        card_zone: Physical card zones at visible boundaries.
        card_owner_seat: Card owners at visible boundaries.
        card_slot: HSM Hand Slots at visible boundaries.
        card_birth_boundary: Birth boundaries known by the evidence boundary.
        card_identity_mask: Evidence-pruned Physical Card Identity domains.
        information_tokens: Public clue-token count at visible boundaries.
        life_tokens: Public remaining-life count at visible boundaries.
        fireworks: Public firework progress at visible boundaries.
        discard_counts: Public discard multiplicities at visible boundaries.
        terminal: Public terminal state at visible boundaries.
        final_turns_remaining: Public final-round countdown at visible boundaries.
        transition_action_kind: Public action kinds before the evidence boundary.
        transition_card_id: Public acted-on Stable Card IDs.
        transition_target_player: Public clue-recipient seats.
        transition_clue_value: Public literal clue values.
        transition_clue_is_color: Whether each public clue names a color.
        transition_actor: Public acting seats.
        play_successful: Public play consequences.
        touched_card_mask: Public clue-touch geometry.
        focus_card_id: Literal clue-focus Stable Card IDs.
        grounded_repair_valid: Evidence-bounded cumulative Grounded Repair validity.
        grounded_allowed_identity_mask: Grounded allowed identity domains.
        grounded_excluded_identity_mask: Grounded excluded identity domains.
        remembered_identity_mask_before: Canonical remembered visible identities.
        literal_gotten_before: Canonical clue-touch chronology.
        literal_identity_mask_before: Canonical positive/negative clue domains.
    """

    generation_id: jnp.ndarray
    target_boundary: jnp.ndarray
    evidence_boundary: jnp.ndarray
    perspective_player: jnp.ndarray
    num_players: jnp.ndarray
    hand_size: jnp.ndarray
    current_player: jnp.ndarray
    hand_card_ids: jnp.ndarray
    card_zone: jnp.ndarray
    card_owner_seat: jnp.ndarray
    card_slot: jnp.ndarray
    card_birth_boundary: jnp.ndarray
    card_identity_mask: jnp.ndarray
    information_tokens: jnp.ndarray
    life_tokens: jnp.ndarray
    fireworks: jnp.ndarray
    discard_counts: jnp.ndarray
    terminal: jnp.ndarray
    final_turns_remaining: jnp.ndarray
    transition_action_kind: jnp.ndarray
    transition_card_id: jnp.ndarray
    transition_target_player: jnp.ndarray
    transition_clue_value: jnp.ndarray
    transition_clue_is_color: jnp.ndarray
    transition_actor: jnp.ndarray
    play_successful: jnp.ndarray
    touched_card_mask: jnp.ndarray
    focus_card_id: jnp.ndarray
    grounded_repair_valid: jnp.ndarray
    grounded_allowed_identity_mask: jnp.ndarray
    grounded_excluded_identity_mask: jnp.ndarray
    remembered_identity_mask_before: jnp.ndarray
    literal_gotten_before: jnp.ndarray
    literal_identity_mask_before: jnp.ndarray


def project_observer_replay(
    archive: HSMArchiveState,
    request: HSMEvaluationRequest,
) -> ObserverReplayProjection:
    """Build the sole privacy boundary between archive truth and semantics.

    Args:
        archive: Authority-neutral physical history for one Archive Generation.
        request: Complete observer-relative evaluation coordinate.

    Returns:
        The privacy-safe replay projection consumed by semantic stages.
    """

    full_identity_mask = jnp.asarray((1 << NUM_IDENTITIES) - 1, dtype=jnp.uint32)
    transition_axis = jnp.arange(MAX_BOUNDARIES - 1, dtype=jnp.int16)
    boundary_axis = jnp.arange(MAX_BOUNDARIES, dtype=jnp.int16)
    literal_domains = archive.literal_identity_mask_before[
        request.evidence_boundary, request.perspective_player
    ]

    evidence_boundaries = boundary_axis <= request.evidence_boundary
    remembered_identity = archive.remembered_identity_mask_before[
        request.evidence_boundary, request.perspective_player
    ]
    remembered_visible = remembered_identity != 0
    grounded_valid = archive.grounded_repair_valid[request.evidence_boundary]
    grounded_allowed = jnp.where(
        grounded_valid,
        archive.grounded_allowed_identity_mask[request.evidence_boundary],
        full_identity_mask,
    )
    grounded_excluded = jnp.where(
        grounded_valid,
        archive.grounded_excluded_identity_mask[request.evidence_boundary],
        jnp.uint32(0),
    )
    grounded_domains = grounded_allowed & ~grounded_excluded & full_identity_mask
    observer_domains = (
        jnp.where(remembered_visible, remembered_identity, literal_domains)
        & grounded_domains
    )

    transition_visible = transition_axis < request.evidence_boundary
    boundary_visible = evidence_boundaries
    repair_visible = archive.grounded_repair_valid & boundary_visible[:, None]

    return ObserverReplayProjection(
        generation_id=archive.generation_id,
        target_boundary=request.target_boundary,
        evidence_boundary=request.evidence_boundary,
        perspective_player=request.perspective_player,
        num_players=archive.num_players,
        hand_size=archive.hand_size,
        current_player=jnp.where(
            boundary_visible, archive.current_player, jnp.int8(-1)
        ),
        hand_card_ids=jnp.where(
            boundary_visible[:, None, None],
            archive.hand_card_ids,
            jnp.int8(-1),
        ),
        card_zone=jnp.where(
            boundary_visible[:, None],
            archive.card_zone,
            jnp.uint8(CardZone.UNBORN),
        ),
        card_owner_seat=jnp.where(
            boundary_visible[:, None],
            archive.card_owner_seat,
            jnp.int8(-1),
        ),
        card_slot=jnp.where(boundary_visible[:, None], archive.card_slot, jnp.int8(-1)),
        card_birth_boundary=jnp.where(
            archive.card_birth_boundary <= request.evidence_boundary,
            archive.card_birth_boundary,
            jnp.int16(-1),
        ),
        card_identity_mask=observer_domains,
        information_tokens=jnp.where(
            boundary_visible,
            archive.information_tokens,
            jnp.asarray(0, dtype=archive.information_tokens.dtype),
        ),
        life_tokens=jnp.where(
            boundary_visible,
            archive.life_tokens,
            jnp.asarray(0, dtype=archive.life_tokens.dtype),
        ),
        fireworks=jnp.where(
            boundary_visible[:, None],
            archive.fireworks,
            jnp.asarray(0, dtype=archive.fireworks.dtype),
        ),
        discard_counts=jnp.where(
            boundary_visible[:, None],
            archive.discard_counts,
            jnp.asarray(0, dtype=archive.discard_counts.dtype),
        ),
        terminal=jnp.where(boundary_visible, archive.terminal, False),
        final_turns_remaining=jnp.where(
            boundary_visible,
            archive.final_turns_remaining,
            jnp.int8(-1),
        ),
        transition_action_kind=jnp.where(
            transition_visible, archive.transition_action_kind, jnp.uint8(0)
        ),
        transition_card_id=jnp.where(
            transition_visible, archive.transition_card_id, jnp.int8(-1)
        ),
        transition_target_player=jnp.where(
            transition_visible, archive.transition_target_player, jnp.int8(-1)
        ),
        transition_clue_value=jnp.where(
            transition_visible, archive.transition_clue_value, jnp.int8(-1)
        ),
        transition_clue_is_color=jnp.where(
            transition_visible, archive.transition_clue_is_color, False
        ),
        transition_actor=jnp.where(
            transition_visible, archive.transition_actor, jnp.int8(-1)
        ),
        play_successful=jnp.where(transition_visible, archive.play_successful, False),
        touched_card_mask=jnp.where(
            transition_visible[:, None], archive.touched_card_mask, False
        ),
        focus_card_id=jnp.where(
            transition_visible, archive.focus_card_id, jnp.int8(-1)
        ),
        grounded_repair_valid=repair_visible,
        grounded_allowed_identity_mask=jnp.where(
            repair_visible,
            archive.grounded_allowed_identity_mask,
            full_identity_mask,
        ),
        grounded_excluded_identity_mask=jnp.where(
            repair_visible,
            archive.grounded_excluded_identity_mask,
            jnp.uint32(0),
        ),
        remembered_identity_mask_before=jnp.where(
            boundary_visible[:, None, None],
            archive.remembered_identity_mask_before,
            jnp.uint32(0),
        ),
        literal_gotten_before=jnp.where(
            boundary_visible[:, None], archive.literal_gotten_before, False
        ),
        literal_identity_mask_before=jnp.where(
            boundary_visible[:, None, None],
            archive.literal_identity_mask_before,
            jnp.uint32(0),
        ),
    )


class ArchiveReplaySpine:
    """Authority-neutral implementation of physical archive operations."""

    def __init__(
        self,
        *,
        stage_executor: HSMStageExecution | None = None,
        selected_action_num_players: int | None = None,
        semantic_profile: SemanticProfile | None = None,
    ) -> None:
        """Initialize the replay spine with the shared stage lifecycle.

        Args:
            stage_executor: Optional executor for canonical full-diagnostic
                stages. A fresh non-caching executor is created lazily when
                omitted.
            selected_action_num_players: Optional static topology for directly
                traced selected-action evaluation. Concrete eager evaluations
                infer the archive topology when this is omitted.
            semantic_profile: Static Level-1 training configuration.
        """

        from .manifests import generate_fixed_selected_action_manifest

        self._stage_executor = stage_executor
        if semantic_profile is None:
            from .config import semantic_profile_from_config

            semantic_profile = semantic_profile_from_config({})
        self._semantic_profile = semantic_profile
        self._selected_action_manifest = (
            generate_fixed_selected_action_manifest(selected_action_num_players)
            if selected_action_num_players is not None
            else None
        )

    def evaluate_selected(
        self,
        archive: HSMArchiveState,
        selected_action_id: jnp.ndarray,
    ) -> FollowViolation:
        """Classify one trusted selected action through the width-one projection.

        Args:
            archive: HSM Archive State at the pre-action Replay Boundary.
            selected_action_id: Already-authority-legal Canonical Action ID.

        Returns:
            The hierarchy-resolved Follow and Violation pair.

        Raises:
            TypeError: If traced evaluation has no configured static topology.
        """

        from .manifests import generate_fixed_selected_action_manifest
        from .pipeline import evaluate_selected_action_jax

        manifest = self._selected_action_manifest
        if manifest is None:
            if isinstance(archive.num_players, jax.core.Tracer):
                raise TypeError(
                    "traced selected-action evaluation requires a static topology"
                )
            manifest = generate_fixed_selected_action_manifest(int(archive.num_players))
        boundary = archive.transition_count.astype(jnp.int16)
        hand_size = archive.hand_size.astype(jnp.int8)
        num_players = archive.num_players.astype(jnp.int8)
        action_count = (2 * hand_size + 10 * (num_players - 1) + 1).astype(jnp.int8)
        request = HSMEvaluationRequest(
            target_boundary=boundary,
            evidence_boundary=boundary,
            perspective_player=archive.current_player[boundary].astype(jnp.int8),
            action_count=action_count,
            noop_action_id=(action_count - 1).astype(jnp.int8),
            legal_action_mask=(
                jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
                .at[selected_action_id.astype(jnp.int32)]
                .set(True)
            ),
            semantic_profile=self._semantic_profile,
        )
        return evaluate_selected_action_jax(
            archive,
            request,
            selected_action_id,
            capacity_manifest=manifest,
        )

    def initialize_archive(
        self,
        generation_id: jnp.ndarray,
        boundary_zero_game: BoundaryZeroGame,
    ) -> HSMArchiveState:
        """Validate and initialize Replay Boundary zero.

        Args:
            generation_id: Nonzero Archive Generation ID to assign.
            boundary_zero_game: Complete standard-Hanabi initial state.

        Returns:
            A fixed-shape archive containing Replay Boundary zero.

        Raises:
            ValueError: If the generation or initial game is malformed.
        """

        hand_valid = boundary_zero_game.initial_hand_valid
        hand_identity = boundary_zero_game.initial_hand_identity
        draw_valid = boundary_zero_game.draw_pile_valid
        draw_identity = boundary_zero_game.draw_pile_identity
        if hand_valid.shape != (MAX_PLAYERS, MAX_HAND_SIZE):
            raise ValueError("initial hand validity has the wrong fixed shape")
        if hand_identity.shape != (MAX_PLAYERS, MAX_HAND_SIZE):
            raise ValueError("initial hand identity has the wrong fixed shape")
        if draw_valid.shape != (MAX_CARDS,) or draw_identity.shape != (MAX_CARDS,):
            raise ValueError("draw pile has the wrong fixed shape")

        scalar_schema = (
            (generation_id, jnp.dtype(jnp.uint32)),
            (boundary_zero_game.num_players, jnp.dtype(jnp.int8)),
            (boundary_zero_game.hand_size, jnp.dtype(jnp.int8)),
            (boundary_zero_game.first_player, jnp.dtype(jnp.int8)),
        )
        if any(
            value.shape != () or value.dtype != dtype for value, dtype in scalar_schema
        ):
            raise ValueError("Boundary-0 input violates its fixed scalar schema")

        num_players = boundary_zero_game.num_players
        hand_size = boundary_zero_game.hand_size
        first_player = boundary_zero_game.first_player
        player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)[:, None]
        slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)[None, :]
        expected_hand_valid = (player_axis < num_players) & (slot_axis < hand_size)
        initial_card_count = num_players * hand_size
        draw_count = MAX_CARDS - initial_card_count
        expected_draw_valid = jnp.arange(MAX_CARDS) < draw_count

        # Eager calls fail synchronously with actionable input errors. Compiled
        # callers validate at their authority boundary and execute only the
        # fixed-shape reducer below.
        if not isinstance(generation_id, jax.core.Tracer):
            generation = int(generation_id)
            concrete_num_players = int(num_players)
            concrete_hand_size = int(hand_size)
            expected_hand_size = 5 if concrete_num_players in (2, 3) else 4
            if generation == 0:
                raise ValueError("Archive Generation ID must be nonzero")
            if concrete_num_players < 2 or concrete_num_players > MAX_PLAYERS:
                raise ValueError("standard Hanabi requires two to five players")
            if concrete_hand_size != expected_hand_size:
                raise ValueError(
                    f"{concrete_num_players}-player standard Hanabi requires hand "
                    f"size {expected_hand_size}"
                )
            if int(first_player) < 0 or int(first_player) >= concrete_num_players:
                raise ValueError("first player must name a live seat")
            if not bool(jnp.array_equal(hand_valid, expected_hand_valid)):
                raise ValueError(
                    "initial hands must be complete with canonical padding"
                )
            if not bool(jnp.array_equal(draw_valid, expected_draw_valid)):
                raise ValueError("draw pile must be complete and canonically padded")
            if bool(jnp.any(jnp.logical_and(~hand_valid, hand_identity != 0))):
                raise ValueError("padded initial-hand identities must be zero")
            if bool(jnp.any(jnp.logical_and(~draw_valid, draw_identity != 0))):
                raise ValueError("padded draw-pile identities must be zero")

            all_identities = jnp.concatenate(
                (hand_identity[hand_valid], draw_identity[draw_valid])
            ).astype(jnp.int32)
            if bool(jnp.any((all_identities < 0) | (all_identities >= NUM_IDENTITIES))):
                raise ValueError("physical card identity is outside standard Hanabi")
            expected_copies = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS)
            if not bool(
                jnp.array_equal(
                    jnp.bincount(all_identities, length=NUM_IDENTITIES),
                    expected_copies,
                )
            ):
                raise ValueError("cards must form one complete standard-Hanabi deck")

        initial_ids = jnp.where(
            expected_hand_valid,
            player_axis * hand_size + slot_axis,
            NULL_CARD_ID,
        )
        hands = (
            jnp.full(
                (MAX_BOUNDARIES, MAX_PLAYERS, MAX_HAND_SIZE),
                NULL_CARD_ID,
                dtype=jnp.int8,
            )
            .at[0]
            .set(initial_ids)
        )
        card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int8)
        initially_born = card_axis < initial_card_count
        zones = (
            jnp.zeros((MAX_BOUNDARIES, MAX_CARDS), dtype=jnp.uint8)
            .at[0]
            .set(jnp.where(initially_born, int(CardZone.HAND), int(CardZone.UNBORN)))
        )
        owners = (
            jnp.full((MAX_BOUNDARIES, MAX_CARDS), NULL_PLAYER_ID, dtype=jnp.int8)
            .at[0]
            .set(jnp.where(initially_born, card_axis // hand_size, NULL_PLAYER_ID))
        )
        initial_slots = jnp.where(initially_born, card_axis % hand_size, -1)
        slots = (
            jnp.full((MAX_BOUNDARIES, MAX_CARDS), -1, dtype=jnp.int8)
            .at[0]
            .set(initial_slots)
        )
        birth_seats = jnp.where(initially_born, card_axis // hand_size, NULL_PLAYER_ID)
        birth_slots = initial_slots
        birth_boundary = jnp.where(initially_born, 0, -1).astype(jnp.int16)
        identity_players = jnp.clip(card_axis // hand_size, 0, MAX_PLAYERS - 1)
        identity_slots = jnp.clip(card_axis % hand_size, 0, MAX_HAND_SIZE - 1)
        identities = jnp.where(
            initially_born,
            hand_identity[identity_players, identity_slots],
            0,
        ).astype(jnp.uint8)
        observer_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
        physical_identity_bits = jnp.left_shift(
            jnp.asarray(1, dtype=jnp.uint32), identities.astype(jnp.uint32)
        )
        initially_visible = initially_born[None, :] & (
            owners[0][None, :] != observer_axis[:, None]
        )
        remembered_identity = (
            jnp.zeros(
                (MAX_BOUNDARIES, MAX_PLAYERS, MAX_CARDS), dtype=jnp.uint32
            )
            .at[0]
            .set(jnp.where(initially_visible, physical_identity_bits[None, :], 0))
        )

        return HSMArchiveState(
            generation_id=generation_id,
            num_players=num_players,
            hand_size=hand_size,
            transition_count=jnp.asarray(0, dtype=jnp.int16),
            card_count=initial_card_count.astype(jnp.int8),
            boundary_valid=jnp.zeros((MAX_BOUNDARIES,), dtype=jnp.bool_)
            .at[0]
            .set(True),
            current_player=jnp.full((MAX_BOUNDARIES,), NULL_PLAYER_ID, dtype=jnp.int8)
            .at[0]
            .set(first_player),
            information_tokens=jnp.zeros((MAX_BOUNDARIES,), dtype=jnp.int8)
            .at[0]
            .set(8),
            life_tokens=jnp.zeros((MAX_BOUNDARIES,), dtype=jnp.int8).at[0].set(3),
            hand_card_ids=hands,
            card_zone=zones,
            card_owner_seat=owners,
            card_slot=slots,
            card_destination=jnp.full((MAX_BOUNDARIES, MAX_CARDS), -1, dtype=jnp.int8),
            card_birth_boundary=birth_boundary,
            card_birth_seat=birth_seats,
            card_birth_slot=birth_slots,
            card_identity=identities,
            draw_pile_identity=draw_identity,
            draw_count=draw_count.astype(jnp.int8),
            draw_cursor=jnp.asarray(0, dtype=jnp.int8),
            fireworks=jnp.zeros((MAX_BOUNDARIES, 5), dtype=jnp.int8),
            discard_counts=jnp.zeros((MAX_BOUNDARIES, NUM_IDENTITIES), dtype=jnp.int8),
            terminal=jnp.zeros((MAX_BOUNDARIES,), dtype=jnp.bool_),
            final_turns_remaining=jnp.full((MAX_BOUNDARIES,), -1, dtype=jnp.int8),
            terminal_life_exhausted=jnp.zeros((MAX_BOUNDARIES,), dtype=jnp.bool_),
            terminal_fireworks_complete=jnp.zeros((MAX_BOUNDARIES,), dtype=jnp.bool_),
            terminal_deck_exhausted=jnp.zeros((MAX_BOUNDARIES,), dtype=jnp.bool_),
            transition_action_kind=jnp.zeros((MAX_BOUNDARIES - 1,), dtype=jnp.uint8),
            transition_card_id=jnp.full(
                (MAX_BOUNDARIES - 1,), NULL_CARD_ID, dtype=jnp.int8
            ),
            transition_target_player=jnp.full(
                (MAX_BOUNDARIES - 1,), NULL_PLAYER_ID, dtype=jnp.int8
            ),
            transition_clue_value=jnp.full((MAX_BOUNDARIES - 1,), -1, dtype=jnp.int8),
            transition_clue_is_color=jnp.zeros((MAX_BOUNDARIES - 1,), dtype=jnp.bool_),
            transition_actor=jnp.full(
                (MAX_BOUNDARIES - 1,), NULL_PLAYER_ID, dtype=jnp.int8
            ),
            revealed_identity=jnp.full((MAX_BOUNDARIES - 1,), -1, dtype=jnp.int8),
            play_successful=jnp.zeros((MAX_BOUNDARIES - 1,), dtype=jnp.bool_),
            drawn_card_id=jnp.full((MAX_BOUNDARIES - 1,), NULL_CARD_ID, dtype=jnp.int8),
            touched_card_mask=jnp.zeros(
                (MAX_BOUNDARIES - 1, MAX_CARDS), dtype=jnp.bool_
            ),
            focus_card_id=jnp.full((MAX_BOUNDARIES - 1,), NULL_CARD_ID, dtype=jnp.int8),
            grounded_repair_valid=jnp.zeros(
                (MAX_BOUNDARIES, MAX_CARDS), dtype=jnp.bool_
            ),
            grounded_allowed_identity_mask=jnp.zeros(
                (MAX_BOUNDARIES, MAX_CARDS), dtype=jnp.uint32
            ),
            grounded_excluded_identity_mask=jnp.zeros(
                (MAX_BOUNDARIES, MAX_CARDS), dtype=jnp.uint32
            ),
            remembered_identity_mask_before=remembered_identity,
            literal_gotten_before=jnp.zeros(
                (MAX_BOUNDARIES, MAX_CARDS), dtype=jnp.bool_
            ),
            literal_identity_mask_before=jnp.full(
                (MAX_BOUNDARIES, MAX_PLAYERS, MAX_CARDS),
                (1 << NUM_IDENTITIES) - 1,
                dtype=jnp.uint32,
            ),
        )

    def replay_boundary(
        self,
        archive: HSMArchiveState,
        reference: ReplayBoundaryRef,
    ) -> ReplayBoundaryState:
        """Resolve one exact generation-scoped boundary without clamping.

        Args:
            archive: Archive containing the requested boundary.
            reference: Exact generation-scoped Replay Boundary coordinate.

        Returns:
            The deterministic physical state at the requested boundary.

        Raises:
            ValueError: If the reference is malformed or outside the archive.
        """

        scalar_schema = (
            (reference.generation_id, jnp.dtype(jnp.uint32)),
            (reference.boundary, jnp.dtype(jnp.int16)),
        )
        if any(
            value.shape != () or value.dtype != dtype for value, dtype in scalar_schema
        ):
            raise ValueError(
                "Replay Boundary reference violates its fixed scalar schema"
            )
        if not isinstance(reference.boundary, jax.core.Tracer):
            if int(reference.generation_id) != int(archive.generation_id):
                raise ValueError("Archive Generation ID does not match the archive")
            if int(reference.boundary) < 0 or int(reference.boundary) > int(
                archive.transition_count
            ):
                raise ValueError("Replay Boundary is outside the recorded prefix")
        boundary = reference.boundary
        card_valid = (archive.card_birth_boundary >= 0) & (
            archive.card_birth_boundary <= boundary
        )
        return ReplayBoundaryState(
            generation_id=archive.generation_id,
            boundary=boundary,
            current_player=archive.current_player[boundary],
            information_tokens=archive.information_tokens[boundary],
            life_tokens=archive.life_tokens[boundary],
            fireworks=archive.fireworks[boundary],
            discard_counts=archive.discard_counts[boundary],
            terminal=archive.terminal[boundary],
            final_turns_remaining=archive.final_turns_remaining[boundary],
            terminal_life_exhausted=archive.terminal_life_exhausted[boundary],
            terminal_fireworks_complete=archive.terminal_fireworks_complete[boundary],
            terminal_deck_exhausted=archive.terminal_deck_exhausted[boundary],
            hand_card_ids=archive.hand_card_ids[boundary],
            card_valid=card_valid,
            card_identity=jnp.where(card_valid, archive.card_identity, 0),
            card_zone=archive.card_zone[boundary],
            card_owner_seat=archive.card_owner_seat[boundary],
            card_slot=archive.card_slot[boundary],
            card_destination=archive.card_destination[boundary],
        )

    def record_transition(
        self, archive: HSMArchiveState, transition: CanonicalTransition
    ) -> HSMArchiveState:
        """Record one accepted transition.

        Args:
            archive: Archive whose recorded prefix is extended.
            transition: Minimal accepted Canonical Transition facts.

        Returns:
            A new archive containing the complete post-action boundary.

        Raises:
            ValueError: If the action is malformed, rejected, or impossible.
        """

        scalar_schema = (
            (transition.action_kind, jnp.dtype(jnp.uint8)),
            (transition.card_id, jnp.dtype(jnp.int8)),
            (transition.target_player, jnp.dtype(jnp.int8)),
            (transition.clue_value, jnp.dtype(jnp.int8)),
            (transition.clue_is_color, jnp.dtype(jnp.bool_)),
        )
        if any(
            value.shape != () or value.dtype != dtype for value, dtype in scalar_schema
        ):
            raise ValueError("Canonical Transition violates its fixed scalar schema")

        if isinstance(archive.transition_count, jax.core.Tracer):
            index = archive.transition_count
            valid = self._transition_is_valid_jax(archive, transition, index)
            reduced = lax.cond(
                transition.action_kind >= int(ActionKind.REVEAL_COLOR),
                lambda operands: self._record_clue_jax(*operands),
                lambda operands: self._record_card_jax(*operands),
                (archive, transition, index),
            )
            return lax.cond(valid, lambda: reduced, lambda: archive)

        index = int(archive.transition_count)
        if index >= MAX_BOUNDARIES - 1:
            raise ValueError("Canonical Transition capacity exhausted")
        if bool(archive.terminal[index]):
            raise ValueError("cannot append after a terminal Replay Boundary")

        kind = int(transition.action_kind)
        if kind in (int(ActionKind.REVEAL_COLOR), int(ActionKind.REVEAL_RANK)):
            return self._record_clue(archive, transition, index)
        if kind not in (int(ActionKind.DISCARD), int(ActionKind.PLAY)):
            raise ValueError("unsupported Canonical Transition action kind")
        if (
            kind == int(ActionKind.DISCARD)
            and int(archive.information_tokens[index]) == 8
        ):
            raise ValueError("cannot discard at maximum information tokens")
        if (
            int(transition.target_player) != NULL_PLAYER_ID
            or int(transition.clue_value) != -1
            or bool(transition.clue_is_color)
        ):
            raise ValueError("card transition contains noncanonical guarded fields")

        actor = int(archive.current_player[index])
        card_id = int(transition.card_id)
        if card_id < 0 or card_id >= int(archive.card_count):
            raise ValueError("action Stable Card ID has not been born")
        if int(archive.card_owner_seat[index, card_id]) != actor:
            raise ValueError("action card is not in the acting seat")
        slot = int(archive.card_slot[index, card_id])
        if slot < 0:
            raise ValueError("action card is not in a live HSM Hand Slot")
        return self._record_card_jax(
            archive,
            transition,
            jnp.asarray(index, dtype=jnp.int16),
        )

    def _transition_is_valid_jax(
        self,
        archive: HSMArchiveState,
        transition: CanonicalTransition,
        index: jnp.ndarray,
    ) -> jnp.ndarray:
        """Return physical validity for a compiled transition reduction."""

        kind = transition.action_kind
        actor = archive.current_player[index]
        safe_card_id = jnp.clip(transition.card_id, 0, MAX_CARDS - 1)
        is_card_action = (kind == int(ActionKind.DISCARD)) | (
            kind == int(ActionKind.PLAY)
        )
        is_clue = (kind == int(ActionKind.REVEAL_COLOR)) | (
            kind == int(ActionKind.REVEAL_RANK)
        )
        guarded_card_fields = (
            (transition.target_player == NULL_PLAYER_ID)
            & (transition.clue_value == -1)
            & ~transition.clue_is_color
        )
        valid_card = (
            is_card_action
            & guarded_card_fields
            & (transition.card_id >= 0)
            & (transition.card_id < archive.card_count)
            & (archive.card_owner_seat[index, safe_card_id] == actor)
            & (archive.card_slot[index, safe_card_id] >= 0)
            & (
                (kind != int(ActionKind.DISCARD))
                | (archive.information_tokens[index] < 8)
            )
        )

        target = transition.target_player
        safe_target = jnp.clip(target, 0, MAX_PLAYERS - 1)
        target_cards = archive.hand_card_ids[index, safe_target]
        safe_target_cards = jnp.clip(target_cards, 0, MAX_CARDS - 1)
        identities = archive.card_identity[safe_target_cards]
        attributes = jnp.where(
            transition.clue_is_color,
            identities // 5,
            identities % 5,
        )
        touches_card = (target_cards != NULL_CARD_ID) & (
            attributes == transition.clue_value
        )
        valid_clue = (
            is_clue
            & (transition.card_id == NULL_CARD_ID)
            & (target >= 0)
            & (target < archive.num_players)
            & (target != actor)
            & (transition.clue_value >= 0)
            & (transition.clue_value < 5)
            & (transition.clue_is_color == (kind == int(ActionKind.REVEAL_COLOR)))
            & (archive.information_tokens[index] > 0)
            & jnp.any(touches_card)
        )
        return (
            (index < MAX_BOUNDARIES - 1)
            & ~archive.terminal[index]
            & (valid_card | valid_clue)
        )

    def _record_card_jax(
        self,
        archive: HSMArchiveState,
        transition: CanonicalTransition,
        index: jnp.ndarray,
    ) -> HSMArchiveState:
        """Reduce one validated play or discard with fixed-shape JAX operations."""

        post = index + 1
        actor = archive.current_player[index]
        card_id = jnp.clip(transition.card_id, 0, MAX_CARDS - 1)
        slot = archive.card_slot[index, card_id]
        slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)
        row = archive.hand_card_ids[index, actor]
        source_slots = jnp.minimum(
            jnp.where(slot_axis < slot, slot_axis, slot_axis + 1),
            MAX_HAND_SIZE - 1,
        )
        compacted = jnp.where(
            slot_axis < archive.hand_size - 1,
            row[source_slots],
            NULL_CARD_ID,
        )

        hands = archive.hand_card_ids.at[post].set(archive.hand_card_ids[index])
        zones = archive.card_zone.at[post].set(archive.card_zone[index])
        owners = archive.card_owner_seat.at[post].set(archive.card_owner_seat[index])
        slots = archive.card_slot.at[post].set(archive.card_slot[index])
        destinations = archive.card_destination.at[post].set(
            archive.card_destination[index]
        )
        fireworks = archive.fireworks.at[post].set(archive.fireworks[index])
        discards = archive.discard_counts.at[post].set(archive.discard_counts[index])

        revealed = archive.card_identity[card_id]
        color, rank = revealed // 5, revealed % 5
        play_successful = (transition.action_kind == int(ActionKind.PLAY)) & (
            archive.fireworks[index, color] == rank
        )
        destination = jnp.where(
            play_successful,
            rank,
            jnp.sum(archive.discard_counts[index]),
        ).astype(jnp.int8)
        destination_zone = jnp.where(
            play_successful,
            int(CardZone.FIREWORK),
            int(CardZone.DISCARD),
        )
        zones = zones.at[post, card_id].set(destination_zone)
        owners = owners.at[post, card_id].set(NULL_PLAYER_ID)
        slots = slots.at[post, card_id].set(-1)
        destinations = destinations.at[post, card_id].set(destination)
        fireworks = fireworks.at[post, color].add(play_successful.astype(jnp.int8))
        discards = discards.at[post, revealed].add((~play_successful).astype(jnp.int8))

        has_draw = archive.draw_cursor < archive.draw_count
        safe_draw_id = jnp.minimum(archive.card_count, MAX_CARDS - 1)
        drawn_card_id = jnp.where(has_draw, archive.card_count, NULL_CARD_ID).astype(
            jnp.int8
        )
        draw_slot = archive.hand_size - 1
        new_identity = archive.draw_pile_identity[archive.draw_cursor]
        compacted = compacted.at[draw_slot].set(
            jnp.where(has_draw, drawn_card_id, compacted[draw_slot])
        )
        identities = archive.card_identity.at[safe_draw_id].set(
            jnp.where(has_draw, new_identity, archive.card_identity[safe_draw_id])
        )
        birth_boundary = archive.card_birth_boundary.at[safe_draw_id].set(
            jnp.where(has_draw, post, archive.card_birth_boundary[safe_draw_id])
        )
        birth_seats = archive.card_birth_seat.at[safe_draw_id].set(
            jnp.where(has_draw, actor, archive.card_birth_seat[safe_draw_id])
        )
        birth_slots = archive.card_birth_slot.at[safe_draw_id].set(
            jnp.where(has_draw, draw_slot, archive.card_birth_slot[safe_draw_id])
        )
        zones = zones.at[post, safe_draw_id].set(
            jnp.where(has_draw, int(CardZone.HAND), zones[post, safe_draw_id])
        )
        hands = hands.at[post, actor].set(compacted)

        card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int8)
        occupancy = compacted[:, None] == card_axis[None, :]
        in_hand = jnp.any(occupancy, axis=0)
        occupied_slot = jnp.argmax(occupancy, axis=0).astype(jnp.int8)
        owners = owners.at[post].set(jnp.where(in_hand, actor, owners[post]))
        slots = slots.at[post].set(jnp.where(in_hand, occupied_slot, slots[post]))

        gains_token = (transition.action_kind == int(ActionKind.DISCARD)) | (
            play_successful & (rank == 4)
        )
        information_tokens = jnp.minimum(
            8,
            archive.information_tokens[index] + gains_token.astype(jnp.int8),
        )
        loses_life = (transition.action_kind == int(ActionKind.PLAY)) & (
            ~play_successful
        )
        life_tokens = archive.life_tokens[index] - loses_life.astype(jnp.int8)
        next_draw_cursor = archive.draw_cursor + has_draw.astype(jnp.int8)
        last_draw = has_draw & (next_draw_cursor == archive.draw_count)
        prior_final_turns = archive.final_turns_remaining[index]
        final_turns = jnp.where(
            last_draw,
            archive.num_players,
            jnp.where(prior_final_turns > 0, prior_final_turns - 1, prior_final_turns),
        ).astype(jnp.int8)
        life_exhausted = life_tokens == 0
        fireworks_complete = jnp.all(fireworks[post] == 5)
        deck_exhausted = final_turns == 0
        remembered_identity = archive.remembered_identity_mask_before.at[post].set(
            archive.remembered_identity_mask_before[index]
        )
        revealed_bit = jnp.left_shift(jnp.uint32(1), revealed.astype(jnp.uint32))
        remembered_identity = remembered_identity.at[post, :, card_id].set(
            revealed_bit
        )
        observer_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
        draw_identity_bit = jnp.left_shift(
            jnp.uint32(1), new_identity.astype(jnp.uint32)
        )
        draw_memory = jnp.where(
            has_draw & (observer_axis != actor), draw_identity_bit, jnp.uint32(0)
        )
        remembered_identity = remembered_identity.at[post, :, safe_draw_id].set(
            jnp.where(
                has_draw,
                draw_memory,
                remembered_identity[post, :, safe_draw_id],
            )
        )

        return archive.replace(
            transition_count=post.astype(jnp.int16),
            card_count=(archive.card_count + has_draw.astype(jnp.int8)),
            boundary_valid=archive.boundary_valid.at[post].set(True),
            current_player=archive.current_player.at[post].set(
                (actor + 1) % archive.num_players
            ),
            information_tokens=archive.information_tokens.at[post].set(
                information_tokens
            ),
            life_tokens=archive.life_tokens.at[post].set(life_tokens),
            hand_card_ids=hands,
            card_zone=zones,
            card_owner_seat=owners,
            card_slot=slots,
            card_destination=destinations,
            card_birth_boundary=birth_boundary,
            card_birth_seat=birth_seats,
            card_birth_slot=birth_slots,
            card_identity=identities,
            draw_cursor=next_draw_cursor,
            fireworks=fireworks,
            discard_counts=discards,
            terminal=archive.terminal.at[post].set(
                life_exhausted | fireworks_complete | deck_exhausted
            ),
            final_turns_remaining=archive.final_turns_remaining.at[post].set(
                final_turns
            ),
            terminal_life_exhausted=archive.terminal_life_exhausted.at[post].set(
                life_exhausted
            ),
            terminal_fireworks_complete=archive.terminal_fireworks_complete.at[
                post
            ].set(fireworks_complete),
            terminal_deck_exhausted=archive.terminal_deck_exhausted.at[post].set(
                deck_exhausted
            ),
            transition_action_kind=archive.transition_action_kind.at[index].set(
                transition.action_kind
            ),
            transition_card_id=archive.transition_card_id.at[index].set(
                transition.card_id
            ),
            transition_target_player=archive.transition_target_player.at[index].set(
                transition.target_player
            ),
            transition_clue_value=archive.transition_clue_value.at[index].set(
                transition.clue_value
            ),
            transition_clue_is_color=archive.transition_clue_is_color.at[index].set(
                transition.clue_is_color
            ),
            transition_actor=archive.transition_actor.at[index].set(actor),
            revealed_identity=archive.revealed_identity.at[index].set(
                revealed.astype(jnp.int8)
            ),
            play_successful=archive.play_successful.at[index].set(play_successful),
            drawn_card_id=archive.drawn_card_id.at[index].set(drawn_card_id),
            remembered_identity_mask_before=remembered_identity,
            literal_gotten_before=archive.literal_gotten_before.at[post].set(
                archive.literal_gotten_before[index]
            ),
            literal_identity_mask_before=(
                archive.literal_identity_mask_before.at[post].set(
                    archive.literal_identity_mask_before[index]
                )
            ),
        )

    def _record_clue_jax(
        self,
        archive: HSMArchiveState,
        transition: CanonicalTransition,
        index: jnp.ndarray,
    ) -> HSMArchiveState:
        """Reduce one validated clue with fixed-shape JAX operations."""

        post = index + 1
        actor = archive.current_player[index]
        target = jnp.clip(transition.target_player, 0, MAX_PLAYERS - 1)
        target_cards = archive.hand_card_ids[index, target]
        safe_cards = jnp.clip(target_cards, 0, MAX_CARDS - 1)
        identities = archive.card_identity[safe_cards]
        attributes = jnp.where(
            transition.clue_is_color,
            identities // 5,
            identities % 5,
        )
        touched_slots = (target_cards != NULL_CARD_ID) & (
            attributes == transition.clue_value
        )
        card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int8)
        touched = jnp.any(
            touched_slots[:, None] & (target_cards[:, None] == card_axis[None, :]),
            axis=0,
        )
        previously_touched_by_card = archive.literal_gotten_before[index]
        previously_touched_slots = previously_touched_by_card[safe_cards] & (
            target_cards != NULL_CARD_ID
        )
        focus_slot = select_focus_slot(
            touched_slots,
            previously_touched_slots,
            target_cards != NULL_CARD_ID,
            archive.hand_size,
        )
        focus = target_cards[jnp.clip(focus_slot, 0, MAX_HAND_SIZE - 1)]
        prior_final_turns = archive.final_turns_remaining[index]
        final_turns = jnp.where(
            prior_final_turns > 0,
            prior_final_turns - 1,
            prior_final_turns,
        ).astype(jnp.int8)
        deck_exhausted = final_turns == 0
        full_identity_mask = jnp.uint32((1 << NUM_IDENTITIES) - 1)
        identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int16)
        clue_matches_identity = jnp.where(
            transition.clue_is_color,
            identity_axis // 5 == transition.clue_value,
            identity_axis % 5 == transition.clue_value,
        )
        clue_identity_mask = jnp.bitwise_or.reduce(
            jnp.where(
                clue_matches_identity,
                jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32)),
                jnp.uint32(0),
            )
        )
        event_allowed_mask = jnp.where(
            touched,
            clue_identity_mask,
            jnp.bitwise_xor(clue_identity_mask, full_identity_mask),
        )
        target_card = jnp.any(
            target_cards[:, None] == card_axis[None, :], axis=0
        )
        # A clue intersects every card in the recipient's current hand with
        # either the named identity set or its complement. Other seats and
        # cards keep their previously accumulated Literal Fact domains.
        target_literal = archive.literal_identity_mask_before[index, target] & (
            jnp.where(target_card, event_allowed_mask, full_identity_mask)
        )
        literal_identity = archive.literal_identity_mask_before.at[post].set(
            archive.literal_identity_mask_before[index]
        )
        literal_identity = literal_identity.at[post, target].set(target_literal)

        return archive.replace(
            transition_count=post.astype(jnp.int16),
            boundary_valid=archive.boundary_valid.at[post].set(True),
            current_player=archive.current_player.at[post].set(
                (actor + 1) % archive.num_players
            ),
            information_tokens=archive.information_tokens.at[post].set(
                archive.information_tokens[index] - 1
            ),
            life_tokens=archive.life_tokens.at[post].set(archive.life_tokens[index]),
            hand_card_ids=archive.hand_card_ids.at[post].set(
                archive.hand_card_ids[index]
            ),
            card_zone=archive.card_zone.at[post].set(archive.card_zone[index]),
            card_owner_seat=archive.card_owner_seat.at[post].set(
                archive.card_owner_seat[index]
            ),
            card_slot=archive.card_slot.at[post].set(archive.card_slot[index]),
            card_destination=archive.card_destination.at[post].set(
                archive.card_destination[index]
            ),
            fireworks=archive.fireworks.at[post].set(archive.fireworks[index]),
            discard_counts=archive.discard_counts.at[post].set(
                archive.discard_counts[index]
            ),
            terminal=archive.terminal.at[post].set(deck_exhausted),
            final_turns_remaining=archive.final_turns_remaining.at[post].set(
                final_turns
            ),
            terminal_deck_exhausted=archive.terminal_deck_exhausted.at[post].set(
                deck_exhausted
            ),
            transition_action_kind=archive.transition_action_kind.at[index].set(
                transition.action_kind
            ),
            transition_card_id=archive.transition_card_id.at[index].set(
                transition.card_id
            ),
            transition_target_player=archive.transition_target_player.at[index].set(
                transition.target_player
            ),
            transition_clue_value=archive.transition_clue_value.at[index].set(
                transition.clue_value
            ),
            transition_clue_is_color=archive.transition_clue_is_color.at[index].set(
                transition.clue_is_color
            ),
            transition_actor=archive.transition_actor.at[index].set(actor),
            touched_card_mask=archive.touched_card_mask.at[index].set(touched),
            focus_card_id=archive.focus_card_id.at[index].set(focus),
            remembered_identity_mask_before=(
                archive.remembered_identity_mask_before.at[post].set(
                    archive.remembered_identity_mask_before[index]
                )
            ),
            literal_gotten_before=archive.literal_gotten_before.at[post].set(
                archive.literal_gotten_before[index] | touched
            ),
            literal_identity_mask_before=literal_identity,
        )

    def _record_clue(
        self,
        archive: HSMArchiveState,
        transition: CanonicalTransition,
        index: int,
    ) -> HSMArchiveState:
        """Derive one clue's complete physical consequences."""

        kind = int(transition.action_kind)
        actor = int(archive.current_player[index])
        target = int(transition.target_player)
        clue_value = int(transition.clue_value)
        is_color = bool(transition.clue_is_color)
        if int(transition.card_id) != NULL_CARD_ID:
            raise ValueError("clue transition must guard its Stable Card ID")
        if target < 0 or target >= int(archive.num_players) or target == actor:
            raise ValueError("clue target must be a different live seat")
        if clue_value < 0 or clue_value >= 5:
            raise ValueError("clue value is outside standard Hanabi")
        if is_color != (kind == int(ActionKind.REVEAL_COLOR)):
            raise ValueError("clue kind and clue-is-color guard disagree")
        if int(archive.information_tokens[index]) <= 0:
            raise ValueError("cannot record a clue without an information token")

        target_cards = archive.hand_card_ids[index, target]
        touches_card = False
        for slot in range(int(archive.hand_size)):
            card_id = int(target_cards[slot])
            if card_id == NULL_CARD_ID:
                continue
            identity = int(archive.card_identity[card_id])
            attribute = identity // 5 if is_color else identity % 5
            if attribute == clue_value:
                touches_card = True
        if not touches_card:
            raise ValueError("a standard-Hanabi clue must touch at least one card")
        return self._record_clue_jax(
            archive,
            transition,
            jnp.asarray(index, dtype=jnp.int16),
        )

    def admit_grounded_repair(
        self, archive: HSMArchiveState, repair: GroundedRepair
    ) -> HSMArchiveState:
        """Admit one Grounded Repair.

        Args:
            archive: Archive whose dense repair table is refined.
            repair: Generation- and boundary-scoped identity restriction.

        Returns:
            A new archive with the repair monotonically accumulated.

        Raises:
            ValueError: If the repair is malformed or physically inconsistent.
        """

        scalar_schema = (
            (repair.generation_id, jnp.dtype(jnp.uint32)),
            (repair.available_from_boundary, jnp.dtype(jnp.int16)),
            (repair.card_id, jnp.dtype(jnp.int8)),
            (repair.allowed_identity_mask, jnp.dtype(jnp.uint32)),
            (repair.excluded_identity_mask, jnp.dtype(jnp.uint32)),
        )
        if any(
            value.shape != () or value.dtype != dtype for value, dtype in scalar_schema
        ):
            raise ValueError("Grounded Repair violates its fixed scalar schema")

        if isinstance(repair.generation_id, jax.core.Tracer):
            boundary = repair.available_from_boundary
            safe_boundary = jnp.clip(boundary, 0, MAX_BOUNDARIES - 1)
            safe_card_id = jnp.clip(repair.card_id, 0, MAX_CARDS - 1)
            full_domain = jnp.asarray((1 << NUM_IDENTITIES) - 1, dtype=jnp.uint32)
            boundary_axis = jnp.arange(MAX_BOUNDARIES, dtype=jnp.int16)
            prior_valid = archive.grounded_repair_valid[safe_boundary, safe_card_id]
            prior_allowed = jnp.where(
                prior_valid,
                archive.grounded_allowed_identity_mask[safe_boundary, safe_card_id],
                full_domain,
            )
            prior_excluded = jnp.where(
                prior_valid,
                archive.grounded_excluded_identity_mask[safe_boundary, safe_card_id],
                jnp.uint32(0),
            )
            allowed = prior_allowed & repair.allowed_identity_mask
            excluded = prior_excluded | repair.excluded_identity_mask
            accumulated = allowed & ~excluded & full_domain
            physical_identity_bit = jnp.left_shift(
                jnp.asarray(1, dtype=jnp.uint32),
                archive.card_identity[safe_card_id],
            )
            valid = (
                (repair.generation_id == archive.generation_id)
                & (boundary >= 0)
                & (boundary <= archive.transition_count)
                & (repair.card_id >= 0)
                & (repair.card_id < MAX_CARDS)
                & (archive.card_birth_boundary[safe_card_id] >= 0)
                & (boundary >= archive.card_birth_boundary[safe_card_id])
                & (repair.allowed_identity_mask != 0)
                & ((repair.allowed_identity_mask & ~full_domain) == 0)
                & ((repair.excluded_identity_mask & ~full_domain) == 0)
                & (accumulated != 0)
                & ((accumulated & physical_identity_bit) != 0)
            )
            applicable = boundary_axis >= boundary
            repaired = archive.replace(
                grounded_repair_valid=archive.grounded_repair_valid.at[
                    :, safe_card_id
                ].set(
                    archive.grounded_repair_valid[:, safe_card_id] | applicable
                ),
                grounded_allowed_identity_mask=(
                    archive.grounded_allowed_identity_mask.at[:, safe_card_id].set(
                        jnp.where(
                            applicable,
                            jnp.where(
                                archive.grounded_repair_valid[:, safe_card_id],
                                archive.grounded_allowed_identity_mask[:, safe_card_id],
                                full_domain,
                            )
                            & repair.allowed_identity_mask,
                            archive.grounded_allowed_identity_mask[:, safe_card_id],
                        )
                    )
                ),
                grounded_excluded_identity_mask=(
                    archive.grounded_excluded_identity_mask.at[:, safe_card_id].set(
                        jnp.where(
                            applicable,
                            archive.grounded_excluded_identity_mask[:, safe_card_id]
                            | repair.excluded_identity_mask,
                            archive.grounded_excluded_identity_mask[:, safe_card_id],
                        )
                    )
                ),
            )
            return lax.cond(valid, lambda: repaired, lambda: archive)

        if int(repair.generation_id) != int(archive.generation_id):
            raise ValueError("Grounded Repair Archive Generation ID does not match")
        boundary = int(repair.available_from_boundary)
        if boundary < 0 or boundary > int(archive.transition_count):
            raise ValueError("Grounded Repair boundary is outside the recorded prefix")
        card_id = int(repair.card_id)
        if card_id < 0 or card_id >= MAX_CARDS:
            raise ValueError("Grounded Repair Stable Card ID is invalid")
        birth_boundary = int(archive.card_birth_boundary[card_id])
        if birth_boundary < 0 or boundary < birth_boundary:
            raise ValueError("Grounded Repair cannot precede Stable Card birth")

        full_domain = (1 << NUM_IDENTITIES) - 1
        allowed = int(repair.allowed_identity_mask)
        excluded = int(repair.excluded_identity_mask)
        if allowed == 0 or allowed & ~full_domain or excluded & ~full_domain:
            raise ValueError("Grounded Repair contains an invalid identity mask")

        if bool(archive.grounded_repair_valid[boundary, card_id]):
            allowed &= int(archive.grounded_allowed_identity_mask[boundary, card_id])
            excluded |= int(archive.grounded_excluded_identity_mask[boundary, card_id])

        accumulated = allowed & ~excluded & full_domain
        physical_identity_bit = 1 << int(archive.card_identity[card_id])
        if accumulated == 0 or not accumulated & physical_identity_bit:
            raise ValueError("Grounded Repair creates an inconsistent empty domain")

        boundary_axis = jnp.arange(MAX_BOUNDARIES, dtype=jnp.int16)
        applicable = boundary_axis >= boundary
        prior_valid = archive.grounded_repair_valid[:, card_id]
        prior_allowed = jnp.where(
            prior_valid,
            archive.grounded_allowed_identity_mask[:, card_id],
            jnp.uint32(full_domain),
        )
        return archive.replace(
            grounded_repair_valid=archive.grounded_repair_valid.at[:, card_id].set(
                prior_valid | applicable
            ),
            grounded_allowed_identity_mask=(
                archive.grounded_allowed_identity_mask.at[:, card_id].set(
                    jnp.where(
                        applicable,
                        prior_allowed & repair.allowed_identity_mask,
                        archive.grounded_allowed_identity_mask[:, card_id],
                    )
                )
            ),
            grounded_excluded_identity_mask=(
                archive.grounded_excluded_identity_mask.at[:, card_id].set(
                    jnp.where(
                        applicable,
                        archive.grounded_excluded_identity_mask[:, card_id]
                        | repair.excluded_identity_mask,
                        archive.grounded_excluded_identity_mask[:, card_id],
                    )
                )
            ),
        )

    def grounded_identity_domain(
        self,
        archive: HSMArchiveState,
        reference: ReplayBoundaryRef,
        *,
        card_id: int,
    ) -> jnp.ndarray:
        """Return the accumulated grounded domain at one evidence boundary.

        Args:
            archive: Archive containing admitted Grounded Repairs.
            reference: Generation-scoped evidence boundary.
            card_id: Stable Card ID whose identity domain is requested.

        Returns:
            A bit mask of identities allowed by all applicable repairs.

        Raises:
            ValueError: If the card does not exist at the evidence boundary.
        """

        boundary_state = self.replay_boundary(archive, reference)
        if card_id < 0 or card_id >= MAX_CARDS:
            raise ValueError("Stable Card does not exist at the evidence boundary")
        if not isinstance(reference.boundary, jax.core.Tracer) and not bool(
            boundary_state.card_valid[card_id]
        ):
            raise ValueError("Stable Card does not exist at the evidence boundary")
        full_domain = jnp.asarray((1 << NUM_IDENTITIES) - 1, dtype=jnp.uint32)
        valid = archive.grounded_repair_valid[reference.boundary, card_id]
        allowed = archive.grounded_allowed_identity_mask[reference.boundary, card_id]
        excluded = archive.grounded_excluded_identity_mask[reference.boundary, card_id]
        return jnp.where(valid, allowed & ~excluded & full_domain, full_domain)

    def evaluate_hsm(
        self,
        archive: HSMArchiveState,
        request: HSMEvaluationRequest,
        *,
        output_mode: FullDiagnosticMode | SelectedActionMode,
        selected_action_id: jnp.ndarray | None,
    ) -> HSMFullDiagnosticOutcome | HSMSelectedActionOutcome:
        """Evaluate one request through its canonical static output path.

        Args:
            archive: Archive selected for semantic evaluation.
            request: Complete observer-relative evaluation coordinate.
            output_mode: Static output contract compiled for this evaluation.
            selected_action_id: Selected Canonical Action ID for projection mode.
        Returns:
            Fixed-shape success-or-failure outcome. Selected-action evaluation
            is one pure-JAX composition; full diagnostics retain their
            separately observed host stages.

        Raises:
            ValueError: If request arrays violate the fixed compiled schema.
            TypeError: If selected-action evaluation is traced without a
                configured static topology.
        """

        from .manifests import (
            OutputMode,
            generate_capacity_manifest,
            generate_fixed_selected_action_manifest,
        )

        if request.legal_action_mask.shape != (MAX_ACTIONS,) or (
            request.legal_action_mask.dtype != jnp.dtype(jnp.bool_)
        ):
            raise ValueError("legal action mask violates its fixed schema")
        scalar_schema = (
            (request.target_boundary, jnp.dtype(jnp.int16)),
            (request.evidence_boundary, jnp.dtype(jnp.int16)),
            (request.perspective_player, jnp.dtype(jnp.int8)),
            (request.action_count, jnp.dtype(jnp.int8)),
            (request.noop_action_id, jnp.dtype(jnp.int8)),
        )
        if any(
            value.shape != () or value.dtype != dtype for value, dtype in scalar_schema
        ):
            raise ValueError("evaluation request violates its fixed scalar schema")
        selected_capacity_manifest = None
        if isinstance(output_mode, SelectedActionMode):
            if selected_action_id is None:
                raise ValueError("selected-action mode requires a selected action ID")
            selected_capacity_manifest = self._selected_action_manifest
            if selected_capacity_manifest is None:
                if isinstance(archive.num_players, jax.core.Tracer):
                    raise TypeError(
                        "traced selected-action evaluation requires "
                        "selected_action_num_players to configure a static topology"
                    )
                selected_capacity_manifest = generate_fixed_selected_action_manifest(
                    int(archive.num_players)
                )
            manifest_output_mode = OutputMode.SELECTED_ACTION
            max_transitions = jnp.asarray(
                selected_capacity_manifest.topology.max_transitions,
                dtype=jnp.int16,
            )
            topology_supported = archive.num_players == jnp.asarray(
                selected_capacity_manifest.topology.num_players,
                dtype=archive.num_players.dtype,
            )
        else:
            manifest_output_mode = OutputMode.FULL_DIAGNOSTIC
            reachable_bounds = jnp.asarray(
                tuple(
                    generate_capacity_manifest(
                        players,
                        output_mode=manifest_output_mode,
                    ).topology.max_transitions
                    for players in range(2, 6)
                ),
                dtype=jnp.int16,
            )
            max_transitions = jnp.select(
                (
                    archive.num_players == 2,
                    archive.num_players == 3,
                    archive.num_players == 4,
                    archive.num_players == 5,
                ),
                tuple(reachable_bounds),
                default=jnp.asarray(-1, dtype=jnp.int16),
            )
            topology_supported = max_transitions >= 0
        expected_action_count = (
            2 * archive.hand_size + 10 * (archive.num_players - 1) + 1
        ).astype(jnp.int8)
        coordinate_valid = (
            (request.target_boundary >= 0)
            & (request.evidence_boundary >= request.target_boundary)
            & (request.evidence_boundary <= archive.transition_count)
            & (request.perspective_player >= 0)
            & (request.perspective_player < archive.num_players)
        )
        manifest_matches = (request.action_count == expected_action_count) & (
            request.noop_action_id == request.action_count - 1
        )
        within_capacity = (request.evidence_boundary <= max_transitions) & (
            request.target_boundary <= max_transitions
        )
        preflight_valid = (
            topology_supported & coordinate_valid & manifest_matches & within_capacity
        )
        preflight_defect = jnp.where(
            ~topology_supported,
            int(HSMInvariantDefect.UNSUPPORTED_TOPOLOGY),
            jnp.where(
                ~coordinate_valid,
                int(HSMInvariantDefect.EVALUATION_COORDINATE_INVALID),
                jnp.where(
                    ~manifest_matches,
                    int(HSMInvariantDefect.CAPACITY_MANIFEST_MISMATCH),
                    int(HSMInvariantDefect.CAPACITY_EXCEEDED),
                ),
            ),
        ).astype(jnp.uint8)

        def reject_preflight(
            _: None,
        ) -> HSMFullDiagnosticOutcome | HSMSelectedActionOutcome:
            return structural_preflight_failure_outcome(
                generation_id=archive.generation_id,
                request=request,
                output_mode=output_mode,
                selected_action_id=selected_action_id,
                defect=preflight_defect,
                topology_id=archive.num_players,
            )

        if isinstance(output_mode, SelectedActionMode):
            from .pipeline import evaluate_selected_action_jax

            assert selected_action_id is not None
            assert selected_capacity_manifest is not None
            capacity_manifest = selected_capacity_manifest

            def reject_selected_preflight(
                _: None,
            ) -> HSMSelectedActionOutcome:
                outcome = structural_preflight_failure_outcome(
                    generation_id=archive.generation_id,
                    request=request,
                    output_mode=output_mode,
                    selected_action_id=selected_action_id,
                    defect=preflight_defect,
                    topology_id=archive.num_players,
                    capacity_manifest=capacity_manifest,
                )
                assert isinstance(outcome, HSMSelectedActionOutcome)
                return outcome

            def evaluate_selected(
                _: None,
            ) -> HSMSelectedActionOutcome:
                return evaluate_selected_action_jax(
                    archive,
                    request,
                    selected_action_id,
                    capacity_manifest=capacity_manifest,
                )

            if isinstance(preflight_valid, jax.core.Tracer):
                return jax.lax.cond(
                    preflight_valid,
                    evaluate_selected,
                    reject_selected_preflight,
                    operand=None,
                )
            if not bool(preflight_valid):
                return reject_selected_preflight(None)
            return evaluate_selected(None)

        if isinstance(preflight_valid, jax.core.Tracer):
            raise TypeError(
                "full diagnostics own four host-orchestrated stage executables "
                "and cannot be enclosed in one outer JAX transformation"
            )
        if not bool(preflight_valid):
            return reject_preflight(None)
        from .pipeline import HSMStageExecutor, evaluate_hsm_staged

        capacity_manifest = generate_capacity_manifest(
            int(archive.num_players),
            output_mode=manifest_output_mode,
            target_boundary=int(request.target_boundary),
            evidence_boundary=int(request.evidence_boundary),
        )
        executor = self._stage_executor
        if executor is None:
            executor = HSMStageExecutor()
            self._stage_executor = executor
        return evaluate_hsm_staged(
            archive,
            request,
            output_mode=output_mode,
            selected_action_id=selected_action_id,
            executor=executor,
            capacity_manifest=capacity_manifest,
        )

    def evaluate_hsm_profiled_catalogue(
        self,
        archive: HSMArchiveState,
        request: HSMEvaluationRequest,
        *,
        include_decisions: bool,
    ) -> HSMProfiledCatalogueComputation:
        """Evaluate every legal action without requiring a selected action.

        Args:
            archive: Canonical archive at the inspected Replay Boundary.
            request: Observer-relative catalogue coordinate and legal-action mask.
            include_decisions: Whether to retain the bounded search-choice ledger.

        Returns:
            The complete catalogue computation. Its telemetry omits the decision
            ledger when ``include_decisions`` is false.
        """

        from .contract import empty_hsm_profile_telemetry
        from .manifests import generate_fixed_profile_catalogue_manifest
        from .pipeline import evaluate_profiled_catalogue_jax

        if request.legal_action_mask.shape != (MAX_ACTIONS,) or (
            request.legal_action_mask.dtype != jnp.dtype(jnp.bool_)
        ):
            raise ValueError("legal action mask violates its fixed schema")
        scalar_schema = (
            (request.target_boundary, jnp.dtype(jnp.int16)),
            (request.evidence_boundary, jnp.dtype(jnp.int16)),
            (request.perspective_player, jnp.dtype(jnp.int8)),
            (request.action_count, jnp.dtype(jnp.int8)),
            (request.noop_action_id, jnp.dtype(jnp.int8)),
        )
        if any(
            value.shape != () or value.dtype != dtype for value, dtype in scalar_schema
        ):
            raise ValueError("evaluation request violates its fixed scalar schema")

        selected_manifest = self._selected_action_manifest
        if selected_manifest is not None:
            catalogue_num_players = selected_manifest.topology.num_players
        elif isinstance(archive.num_players, jax.core.Tracer):
            raise TypeError(
                "traced catalogue evaluation requires "
                "selected_action_num_players to configure a static topology"
            )
        else:
            catalogue_num_players = int(archive.num_players)
        # The detailed manifest is profiler-owned and is constructed only when
        # the profiler projection is requested, never by the training route.
        capacity_manifest = generate_fixed_profile_catalogue_manifest(
            catalogue_num_players
        )

        max_transitions = jnp.asarray(
            capacity_manifest.topology.max_transitions,
            dtype=jnp.int16,
        )
        topology_supported = archive.num_players == jnp.asarray(
            capacity_manifest.topology.num_players,
            dtype=archive.num_players.dtype,
        )
        expected_action_count = (
            2 * archive.hand_size + 10 * (archive.num_players - 1) + 1
        ).astype(jnp.int8)
        coordinate_valid = (
            (request.target_boundary >= 0)
            & (request.evidence_boundary >= request.target_boundary)
            & (request.evidence_boundary <= archive.transition_count)
            & (request.perspective_player >= 0)
            & (request.perspective_player < archive.num_players)
        )
        manifest_matches = (request.action_count == expected_action_count) & (
            request.noop_action_id == request.action_count - 1
        )
        within_capacity = (request.evidence_boundary <= max_transitions) & (
            request.target_boundary <= max_transitions
        )
        preflight_valid = (
            topology_supported & coordinate_valid & manifest_matches & within_capacity
        )
        preflight_defect = jnp.where(
            ~topology_supported,
            int(HSMInvariantDefect.UNSUPPORTED_TOPOLOGY),
            jnp.where(
                ~coordinate_valid,
                int(HSMInvariantDefect.EVALUATION_COORDINATE_INVALID),
                jnp.where(
                    ~manifest_matches,
                    int(HSMInvariantDefect.CAPACITY_MANIFEST_MISMATCH),
                    int(HSMInvariantDefect.CAPACITY_EXCEEDED),
                ),
            ),
        ).astype(jnp.uint8)

        def reject(_: None) -> HSMProfiledCatalogueComputation:
            failure = profiled_catalogue_preflight_failure(
                generation_id=archive.generation_id,
                request=request,
                defect=preflight_defect,
                topology_id=archive.num_players,
                capacity_manifest=capacity_manifest,
            )
            telemetry = empty_hsm_profile_telemetry(
                include_decisions=include_decisions
            ).replace(
                failure_category=failure.category,
                failure_phase=failure.phase,
                outer_observer_seat=request.perspective_player,
                independent_outer_perspective_evaluations=jnp.asarray(
                    1,
                    dtype=jnp.int8,
                ),
            )
            return HSMProfiledCatalogueComputation(
                success_valid=jnp.asarray(False, dtype=jnp.bool_),
                failure_valid=jnp.asarray(True, dtype=jnp.bool_),
                failure=failure,
                telemetry=telemetry,
            )

        def evaluate(_: None) -> HSMProfiledCatalogueComputation:
            return evaluate_profiled_catalogue_jax(
                archive,
                request,
                capacity_manifest=capacity_manifest,
                include_decisions=include_decisions,
            )

        if isinstance(preflight_valid, jax.core.Tracer):
            return jax.lax.cond(
                preflight_valid,
                evaluate,
                reject,
                operand=None,
            )
        if not bool(preflight_valid):
            return reject(None)
        return evaluate(None)
