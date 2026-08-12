"""Build Observer Replay Projections and Observer-Legal Evidence domains.

This module owns the privacy boundary between omniscient HSM Archive State and
semantic execution. Its fixed-shape projection preserves public chronology but
exposes Physical Card Identities only through evidence-bounded Candidate
Identity Masks; it never carries draw order or scalar hidden identity truth.
"""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from ..contract import NUM_IDENTITIES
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


def _observer_identity_domains_by_boundary(
    archive: HSMArchiveState,
    perspective_player: jnp.ndarray,
) -> jnp.ndarray:
    """Return one outer observer's evidence domain at every checkpoint."""

    full_identity_mask = jnp.asarray((1 << NUM_IDENTITIES) - 1, dtype=jnp.uint32)
    literal_domains = archive.literal_identity_mask_before[:, perspective_player]
    remembered_identity = archive.remembered_identity_mask_before[
        :, perspective_player
    ]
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
    return (
        jnp.where(remembered_identity != 0, remembered_identity, literal_domains)
        & grounded_domains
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
    outer_domains_by_boundary = _observer_identity_domains_by_boundary(
        archive,
        request.perspective_player,
    )
    outer_singleton_evidence = (outer_domains_by_boundary != 0) & (
        (outer_domains_by_boundary & (outer_domains_by_boundary - 1)) == 0
    )
    observer_safe_memory = jnp.where(
        outer_singleton_evidence[:, None, :],
        archive.remembered_identity_mask_before,
        jnp.uint32(0),
    )

    # Physical and literal chronology is already persisted incrementally at each
    # Replay Boundary. Semantic consumers index or loop only through the request
    # coordinate, so forwarding those checkpoints avoids rebuilding a masked
    # prefix while the single evidence-bounded identity domain remains the
    # privacy barrier.
    return ObserverReplayProjection(
        generation_id=archive.generation_id,
        target_boundary=request.target_boundary,
        evidence_boundary=request.evidence_boundary,
        perspective_player=request.perspective_player,
        num_players=archive.num_players,
        hand_size=archive.hand_size,
        current_player=archive.current_player,
        hand_card_ids=archive.hand_card_ids,
        card_zone=archive.card_zone,
        card_owner_seat=archive.card_owner_seat,
        card_slot=archive.card_slot,
        card_birth_boundary=archive.card_birth_boundary,
        card_identity_mask=observer_domains,
        information_tokens=archive.information_tokens,
        life_tokens=archive.life_tokens,
        fireworks=archive.fireworks,
        discard_counts=archive.discard_counts,
        terminal=archive.terminal,
        final_turns_remaining=archive.final_turns_remaining,
        transition_action_id=archive.transition_action_id,
        transition_action_kind=archive.transition_action_kind,
        transition_card_id=archive.transition_card_id,
        transition_target_player=archive.transition_target_player,
        transition_clue_value=archive.transition_clue_value,
        transition_clue_is_color=archive.transition_clue_is_color,
        transition_actor=archive.transition_actor,
        play_successful=archive.play_successful,
        touched_card_mask=archive.touched_card_mask,
        focus_card_id=archive.focus_card_id,
        grounded_repair_valid=archive.grounded_repair_valid,
        grounded_allowed_identity_mask=archive.grounded_allowed_identity_mask,
        grounded_excluded_identity_mask=archive.grounded_excluded_identity_mask,
        remembered_identity_mask_before=observer_safe_memory,
        literal_gotten_before=archive.literal_gotten_before,
        literal_identity_mask_before=archive.literal_identity_mask_before,
    )
