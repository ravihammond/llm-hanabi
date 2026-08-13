"""Build Observer Replay Projections and Observer-Legal Evidence domains.

This module owns the privacy boundary between omniscient HSM Archive State and
semantic execution. Its fixed-shape projection preserves public chronology but
exposes Physical Card Identities only through evidence-bounded Candidate
Identity Masks; it never carries draw order or scalar hidden identity truth.
"""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from .limits import NUM_IDENTITIES
from .state import HSMArchiveState


@struct.dataclass
class HSMEvaluationRequest:
    """Coordinate selecting one observer-relative prepared Replay Boundary.

    The target selects chronology while the equal-or-later evidence boundary
    limits grounded evidence. The perspective player is the sole outer
    observer whose accessible physical facts may enter semantics.

    Attributes:
        target_boundary: Replay Boundary whose meaning is interpreted.
        evidence_boundary: Equal-or-later boundary supplying grounded evidence.
        perspective_player: Player whose Observer Replay Projection is used.
        action_count: Number of Canonical Action IDs in the selected topology.
        noop_action_id: Topology's Canonical NOOP Action ID.
        legal_action_mask: Sole physical-legality mask over the fixed action axis.
        mcvp_enabled: Static, default-off Minimum Clue Value Principle option.
    """

    target_boundary: jnp.ndarray
    evidence_boundary: jnp.ndarray
    perspective_player: jnp.ndarray
    action_count: jnp.ndarray
    noop_action_id: jnp.ndarray
    legal_action_mask: jnp.ndarray
    mcvp_enabled: bool = struct.field(pytree_node=False, default=False)


@struct.dataclass
class ObserverReplayProjection:
    """Privacy-safe physical replay input for one HSM evaluation coordinate.

    Physical chronology is preserved, but identity access is replaced by one
    evidence-pruned Candidate Identity Mask per Stable Card ID. This schema
    deliberately contains no draw order or omniscient scalar Physical Card
    Identity field.

    Attributes:
        generation_id: Archive Generation ID owning the projection.
        target_boundary: Replay Boundary whose semantics are evaluated.
        evidence_boundary: Replay Boundary supplying Observer-Legal Evidence.
        perspective_player: Selected outer observer seat.
        num_players: Number of live seats.
        hand_size: Number of live HSM Hand Slots per seat.
        current_player: Next actor at each maintained boundary checkpoint.
        hand_card_ids: Stable Card IDs by boundary checkpoint, seat, and slot.
        card_zone: Physical card zones at each boundary checkpoint.
        card_owner_seat: Card owners at each boundary checkpoint.
        card_slot: HSM Hand Slots at each boundary checkpoint.
        card_birth_boundary: Immutable birth boundary for each Stable Card ID;
            consumers must filter births by the requested evidence boundary.
        card_identity_mask: Evidence-pruned Physical Card Identity domains.
        observer_identity_mask_by_boundary: Prepared evidence domains for every
            Replay Boundary and historical observer seat.
        information_tokens: Public clue-token count by boundary checkpoint.
        life_tokens: Public remaining-life count by boundary checkpoint.
        fireworks: Public firework progress by boundary checkpoint.
        discard_counts: Public discard multiplicities by boundary checkpoint.
        terminal: Public terminal state by boundary checkpoint.
        final_turns_remaining: Public final-round countdown by checkpoint.
        transition_action_id: Public Canonical Action IDs.
        transition_action_kind: Maintained public action kinds.
        transition_card_id: Public acted-on Stable Card IDs.
        transition_target_player: Public clue-recipient seats.
        transition_clue_value: Public literal clue values.
        transition_clue_is_color: Whether each public clue names a color.
        transition_actor: Public acting seats.
        play_successful: Public play consequences.
        touched_card_mask: Public clue-touch geometry.
        focus_card_id: Literal clue-focus Stable Card IDs.
        grounded_repair_valid: Cumulative Grounded Repair validity checkpoints;
            consumers must index no later than the evidence boundary.
        grounded_allowed_identity_mask: Grounded allowed identity domains.
        grounded_excluded_identity_mask: Grounded excluded identity domains.
        remembered_identity_mask_before: Remembered-identity checkpoints.
        literal_gotten_before: Canonical clue-touch chronology checkpoints.
        literal_identity_mask_before: Positive/negative clue-domain checkpoints.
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
    observer_identity_mask_by_boundary: jnp.ndarray
    information_tokens: jnp.ndarray
    life_tokens: jnp.ndarray
    fireworks: jnp.ndarray
    discard_counts: jnp.ndarray
    terminal: jnp.ndarray
    final_turns_remaining: jnp.ndarray
    transition_action_id: jnp.ndarray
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


def observer_identity_domains(
    replay: HSMArchiveState | ObserverReplayProjection,
    *,
    evidence_boundary: jnp.ndarray,
    perspective_player: jnp.ndarray,
) -> jnp.ndarray:
    """Prepare Observer-Legal Evidence domains at one Replay Boundary.

    The same operation serves the outer observer and every historical actor.
    It combines literal clue knowledge, remembered visible identities, and
    Grounded Repairs available at the requested evidence boundary without
    consulting convention-derived state or Physical Truth Overlay data.

    Args:
        replay: Archive or privacy-safe projection containing prepared facts.
        evidence_boundary: Latest Replay Boundary whose evidence is available.
        perspective_player: Observer whose physical knowledge is represented.

    Returns:
        Packed Candidate Identity Masks indexed by Stable Card ID.
    """

    if isinstance(replay, ObserverReplayProjection):
        return replay.observer_identity_mask_by_boundary[
            evidence_boundary, perspective_player
        ]

    full_identity_mask = jnp.asarray((1 << NUM_IDENTITIES) - 1, dtype=jnp.uint32)
    literal_domains = replay.literal_identity_mask_before[
        evidence_boundary, perspective_player
    ]
    remembered_identity = replay.remembered_identity_mask_before[
        evidence_boundary, perspective_player
    ]
    grounded_valid = replay.grounded_repair_valid[evidence_boundary]
    grounded_allowed = jnp.where(
        grounded_valid,
        replay.grounded_allowed_identity_mask[evidence_boundary],
        full_identity_mask,
    )
    grounded_excluded = jnp.where(
        grounded_valid,
        replay.grounded_excluded_identity_mask[evidence_boundary],
        jnp.uint32(0),
    )
    grounded_domains = grounded_allowed & ~grounded_excluded & full_identity_mask
    return (
        jnp.where(remembered_identity != 0, remembered_identity, literal_domains)
        & grounded_domains
    )


def _mask_checkpoint_suffix(
    values: jnp.ndarray,
    evidence_boundary: jnp.ndarray,
) -> jnp.ndarray:
    """Clear checkpoint rows unavailable at the evidence Replay Boundary.

    Args:
        values: Fixed-capacity array whose leading axis is a Replay Boundary.
        evidence_boundary: Greatest checkpoint available to the observer.

    Returns:
        ``values`` through the evidence checkpoint and zero-filled later rows.
    """

    available = jnp.arange(values.shape[0], dtype=jnp.int16) <= evidence_boundary
    return jnp.where(
        available.reshape((values.shape[0],) + (1,) * (values.ndim - 1)),
        values,
        jnp.zeros((), dtype=values.dtype),
    )


def _mask_transition_suffix(
    values: jnp.ndarray,
    evidence_boundary: jnp.ndarray,
) -> jnp.ndarray:
    """Clear transition rows unavailable at the evidence Replay Boundary.

    Args:
        values: Fixed-capacity array whose leading axis is a transition index.
        evidence_boundary: Number of accepted transitions available as evidence.

    Returns:
        ``values`` before the evidence boundary and zero-filled later rows.
    """

    available = jnp.arange(values.shape[0], dtype=jnp.int16) < evidence_boundary
    return jnp.where(
        available.reshape((values.shape[0],) + (1,) * (values.ndim - 1)),
        values,
        jnp.zeros((), dtype=values.dtype),
    )


def build_observer_projection(
    archive: HSMArchiveState,
    request: HSMEvaluationRequest,
) -> ObserverReplayProjection:
    """Build the sole privacy boundary between archive truth and semantics.

    Args:
        archive: Authority-neutral physical history for one Archive Generation.
        request: Complete observer-relative evaluation coordinate.

    Returns:
        The replay projection consumed by evidence-bounded semantic stages.
    """

    observer_domains = observer_identity_domains(
        archive,
        evidence_boundary=request.evidence_boundary,
        perspective_player=request.perspective_player,
    )
    full_identity_mask = jnp.asarray((1 << NUM_IDENTITIES) - 1, dtype=jnp.uint32)
    grounded_allowed = jnp.where(
        archive.grounded_repair_valid,
        archive.grounded_allowed_identity_mask,
        full_identity_mask,
    )
    grounded_excluded = jnp.where(
        archive.grounded_repair_valid,
        archive.grounded_excluded_identity_mask,
        jnp.uint32(0),
    )
    grounded_domains = grounded_allowed & ~grounded_excluded & full_identity_mask
    outer_memory = archive.remembered_identity_mask_before[
        :, request.perspective_player
    ]
    outer_literal = archive.literal_identity_mask_before[:, request.perspective_player]
    outer_domains_by_boundary = (
        jnp.where(outer_memory != 0, outer_memory, outer_literal) & grounded_domains
    )
    observer_axis = jnp.arange(
        archive.remembered_identity_mask_before.shape[1], dtype=jnp.int8
    )
    visible_to_historical_actor = (
        archive.card_owner_seat[:, None, :] != observer_axis[None, :, None]
    )
    # Privacy invariant: a historical actor receives their own literal domains
    # and the outer observer's domain only for cards that actor could see. The
    # archive's omniscient per-player remembered identities are never consulted.
    observer_safe_memory = jnp.where(
        visible_to_historical_actor,
        outer_domains_by_boundary[:, None, :],
        jnp.uint32(0),
    )
    observer_domains_by_boundary = (
        jnp.where(
            observer_safe_memory != 0,
            observer_safe_memory,
            archive.literal_identity_mask_before,
        )
        & grounded_domains[:, None, :]
    )

    def mask_checkpoint_suffix(values: jnp.ndarray) -> jnp.ndarray:
        """Hide checkpoint rows later than the observer evidence boundary."""

        return _mask_checkpoint_suffix(values, request.evidence_boundary)

    def mask_transition_suffix(values: jnp.ndarray) -> jnp.ndarray:
        """Hide transition rows later than the observer evidence boundary."""

        return _mask_transition_suffix(values, request.evidence_boundary)

    born_by_evidence = (archive.card_birth_boundary >= 0) & (
        archive.card_birth_boundary <= request.evidence_boundary
    )

    # Physical and literal chronology is persisted incrementally at each Replay
    # Boundary. Clearing fixed-capacity suffixes makes the prepared value itself
    # invariant to unavailable later history, even before semantic consumers
    # apply their target/evidence loop bounds.
    return ObserverReplayProjection(
        generation_id=archive.generation_id,
        target_boundary=request.target_boundary,
        evidence_boundary=request.evidence_boundary,
        perspective_player=request.perspective_player,
        num_players=archive.num_players,
        hand_size=archive.hand_size,
        current_player=mask_checkpoint_suffix(archive.current_player),
        hand_card_ids=mask_checkpoint_suffix(archive.hand_card_ids),
        card_zone=mask_checkpoint_suffix(archive.card_zone),
        card_owner_seat=mask_checkpoint_suffix(archive.card_owner_seat),
        card_slot=mask_checkpoint_suffix(archive.card_slot),
        card_birth_boundary=jnp.where(
            born_by_evidence, archive.card_birth_boundary, jnp.int16(-1)
        ),
        card_identity_mask=observer_domains,
        observer_identity_mask_by_boundary=mask_checkpoint_suffix(
            observer_domains_by_boundary
        ),
        information_tokens=mask_checkpoint_suffix(archive.information_tokens),
        life_tokens=mask_checkpoint_suffix(archive.life_tokens),
        fireworks=mask_checkpoint_suffix(archive.fireworks),
        discard_counts=mask_checkpoint_suffix(archive.discard_counts),
        terminal=mask_checkpoint_suffix(archive.terminal),
        final_turns_remaining=mask_checkpoint_suffix(archive.final_turns_remaining),
        transition_action_id=mask_transition_suffix(archive.transition_action_id),
        transition_action_kind=mask_transition_suffix(archive.transition_action_kind),
        transition_card_id=mask_transition_suffix(archive.transition_card_id),
        transition_target_player=mask_transition_suffix(
            archive.transition_target_player
        ),
        transition_clue_value=mask_transition_suffix(archive.transition_clue_value),
        transition_clue_is_color=mask_transition_suffix(
            archive.transition_clue_is_color
        ),
        transition_actor=mask_transition_suffix(archive.transition_actor),
        play_successful=mask_transition_suffix(archive.play_successful),
        touched_card_mask=mask_transition_suffix(archive.touched_card_mask),
        focus_card_id=mask_transition_suffix(archive.focus_card_id),
        grounded_repair_valid=mask_checkpoint_suffix(archive.grounded_repair_valid),
        grounded_allowed_identity_mask=mask_checkpoint_suffix(
            archive.grounded_allowed_identity_mask
        ),
        grounded_excluded_identity_mask=mask_checkpoint_suffix(
            archive.grounded_excluded_identity_mask
        ),
        remembered_identity_mask_before=mask_checkpoint_suffix(observer_safe_memory),
        literal_gotten_before=mask_checkpoint_suffix(archive.literal_gotten_before),
        literal_identity_mask_before=mask_checkpoint_suffix(
            archive.literal_identity_mask_before
        ),
    )
