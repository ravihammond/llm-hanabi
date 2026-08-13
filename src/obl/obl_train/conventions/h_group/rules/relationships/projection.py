"""Own immutable current and historical Play Connection projections."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
from flax import struct
from jax import lax

from ...projections.profile_result import MAX_HSM_PROFILE_DECISIONS
from ...projections.semantic import HSMResult
from ...replay.hand_geometry import select_finesse_position_slot
from ...replay.limits import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ...replay.projection import ObserverReplayProjection
from ...replay.state import ActionKind
from ...solver.capacities import license_contribution_count
from ..evidence import CardNotes
from .connections import (
    compile_prompt_connections,
    finesse_qualifying_owner_mask,
    select_finesse_owner,
)

if TYPE_CHECKING:
    pass
from ...solver.vocabulary import KnowledgeFrameKind

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1


def pack_public_play_prerequisites(
    prerequisite_card_ids: jnp.ndarray,
    prerequisite_identities: jnp.ndarray,
    prerequisite_count: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Pack compact prerequisite facts into the public Stable Card width.

    Internal Play semantics need at most one prerequisite per hand slot. The
    public contract retains a ``MAX_CARDS`` axis, so every producer crosses
    that representation boundary through this adapter. Invalid internal and
    public suffixes are canonicalized before any identity bit is shifted.

    Args:
        prerequisite_card_ids: Compact Stable Card IDs ending in the internal
            prerequisite axis.
        prerequisite_identities: Compact identity indices with the same shape.
        prerequisite_count: Number of valid prerequisites per leading row.

    Returns:
        Public-width prerequisite Stable Card IDs and packed identity masks.
    """

    internal_axis = jnp.arange(_MAX_PLAY_PREREQUISITES, dtype=jnp.int16)
    internal_valid = internal_axis < prerequisite_count[..., None]
    internal_cards = jnp.where(internal_valid, prerequisite_card_ids, -1)
    internal_identity_masks = jnp.where(
        internal_valid,
        jnp.left_shift(
            jnp.uint32(1),
            jnp.clip(
                prerequisite_identities,
                0,
                NUM_IDENTITIES - 1,
            ).astype(jnp.uint32),
        ),
        jnp.uint32(0),
    )
    public_shape = prerequisite_card_ids.shape[:-1] + (MAX_CARDS,)
    public_cards = jnp.full(public_shape, -1, dtype=prerequisite_card_ids.dtype)
    public_identity_masks = jnp.zeros(public_shape, dtype=jnp.uint32)
    return (
        public_cards.at[..., :_MAX_PLAY_PREREQUISITES].set(internal_cards),
        public_identity_masks.at[..., :_MAX_PLAY_PREREQUISITES].set(
            internal_identity_masks
        ),
    )


def pad_profile_decision_axis(
    values: jnp.ndarray,
    *,
    fill_value: int | bool = 0,
) -> jnp.ndarray:
    """Pad a shape-sized Decision axis to the profiler's fixed capacity."""

    retained = min(values.shape[0], MAX_HSM_PROFILE_DECISIONS)
    padded = jnp.full(
        (MAX_HSM_PROFILE_DECISIONS,) + values.shape[1:],
        fill_value,
        dtype=values.dtype,
    )
    return padded.at[:retained].set(values[:retained])


def map_valid_prefix(
    valid: jnp.ndarray,
    empty_value: Any,
    map_row: Callable[[jnp.ndarray], Any],
) -> Any:
    """Map only a runtime-valid prefix into fixed-capacity output storage.

    Compiler-owned root tables use a contiguous valid prefix. Keeping the
    capacity axis in the returned PyTree preserves one executable across Replay
    Boundaries, while the dynamic loop bound prevents padded rows from
    performing semantic or exact-knowledge work.

    Args:
        valid: One-dimensional contiguous-prefix validity mask.
        empty_value: Canonical padding value for one output row.
        map_row: Pure JAX function producing one row from its scalar index.

    Returns:
        ``empty_value`` batched to the capacity of ``valid``, with its active
        prefix replaced by the mapped rows.
    """

    capacity = valid.shape[0]
    output = jax.tree.map(
        lambda value: jnp.broadcast_to(value, (capacity,) + value.shape),
        empty_value,
    )

    def store_row(row: jnp.ndarray, current: Any) -> Any:
        mapped = map_row(row)
        return jax.tree.map(
            lambda values, value: values.at[row].set(value),
            current,
            mapped,
        )

    return lax.fori_loop(
        0,
        jnp.sum(valid, dtype=jnp.int32),
        store_row,
        output,
    )


def representative_identity(
    projection: ObserverReplayProjection,
    card_ids: jnp.ndarray,
) -> jnp.ndarray:
    """Return a stable index for calculations separately guarded by a domain.

    The lowest possible identity is only an array-indexing representative. It
    is not evidence that the represented card has that identity; callers whose
    output depends on one concrete identity must separately prove the domain is
    a singleton or that every possible identity yields the same conclusion.
    """

    safe_card_ids = jnp.clip(card_ids, 0, MAX_CARDS - 1)
    domains = projection.card_identity_mask[safe_card_ids]
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
    possible = (domains[..., None] & identity_bits) != 0
    return jnp.argmax(possible, axis=-1).astype(jnp.int16)


def literal_owner_identity_domains(
    literal_identity_masks_by_player: jnp.ndarray,
    card_owner: jnp.ndarray,
) -> jnp.ndarray:
    """Return each card's literal domain from its current owner's perspective.

    Args:
        literal_identity_masks_by_player: Literal domains on player and Stable
            Card axes at one Replay Boundary.
        card_owner: Owner seat on the Stable Card axis. Non-hand sentinels are
            clipped because callers mask them structurally.

    Returns:
        Literal identity masks on the Stable Card axis.
    """

    safe_owner = jnp.clip(card_owner, 0, MAX_PLAYERS - 1)
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    return literal_identity_masks_by_player[safe_owner, card_axis]


def effective_or_observer_identity_domains(
    effective_identity_domains: jnp.ndarray,
    observer_identity_domains: jnp.ndarray,
) -> jnp.ndarray:
    """Apply convention-derived domains without weakening observer privacy.

    Args:
        effective_identity_domains: Convention-derived Candidate Identity Masks
            keyed by Stable Card ID. Zero means no semantic restriction exists.
        observer_identity_domains: Observer-legal replay domains at the same
            Replay Boundary and for the relevant observer.

    Returns:
        Effective domains where present and observer-legal replay domains
        otherwise. The fallback is never archive Physical Card Identity truth.
    """

    return jnp.where(
        effective_identity_domains != 0,
        effective_identity_domains,
        observer_identity_domains,
    )


def canonical_play_connection_projection(
    *,
    focus_identity: jnp.ndarray,
    focus_card_id: jnp.ndarray,
    giver: jnp.ndarray,
    recipient: jnp.ndarray,
    num_players: jnp.ndarray,
    fireworks: jnp.ndarray,
    hand_card_ids: jnp.ndarray,
    card_in_hand: jnp.ndarray,
    card_owner: jnp.ndarray,
    card_slot: jnp.ndarray,
    already_gotten_by_card: jnp.ndarray,
    prompt_candidate_gotten_by_card: jnp.ndarray,
    prompt_identity_domains: jnp.ndarray,
    finesse_identity_domains: jnp.ndarray,
    blocked_finesse_owner: jnp.ndarray,
) -> CanonicalPlayConnectionProjection:
    """Project canonical Level-1 connectors for each focused identity.

    The leading axis enumerates alternative focused identities. Prompt
    candidates use the prospective owner's literal clue domain, Prompt has
    precedence, and a Finesse requires one qualifying owner strictly between
    giver and recipient.

    Args:
        focus_identity: Candidate focused identities on one leading axis.
        focus_card_id: Focused Stable Card ID aligned with ``focus_identity``.
        giver: Clue giver seat.
        recipient: Clue recipient aligned with ``focus_identity``.
        num_players: Active topology player count.
        fireworks: Next playable rank by color.
        hand_card_ids: Current hands on player and hand-slot axes.
        card_in_hand: In-hand membership by Stable Card ID.
        card_owner: Current owner by Stable Card ID.
        card_slot: Current hand slot by Stable Card ID.
        already_gotten_by_card: Canonical literal-plus-obligation state.
        prompt_candidate_gotten_by_card: Literal clue-touch membership eligible
            to establish Prompt ownership in this migration slice.
        prompt_identity_domains: Identity domain understood by each candidate
            card's owner.
        finesse_identity_domains: Identity domain visible to the clue source
            for each owner's finesse-position card.
        blocked_finesse_owner: Owners with an unresolved Finesse already.

    Returns:
        Shared prerequisite, Prompt, Finesse, and waiting-Play facts.
    """

    prompt = compile_prompt_connections(
        focus_identity=focus_identity,
        focus_card_id=focus_card_id,
        fireworks=fireworks,
        card_in_hand=card_in_hand,
        card_owner=card_owner,
        card_slot=card_slot,
        literal_gotten_by_card=prompt_candidate_gotten_by_card,
        prompt_identity_domains=prompt_identity_domains,
    )
    prerequisite_count = prompt.prerequisite_count
    prerequisite_needed = prompt.prerequisite_needed
    prerequisite_identities = prompt.prerequisite_identities
    candidate_card_ids = prompt.candidate_card_ids
    candidate_counts = prompt.candidate_counts
    prompt_owner_count = prompt.prompt_owner_count
    prompt_owner = prompt.prompt_owner
    prompt_found = prompt.prompt_found

    safe_hands = jnp.clip(hand_card_ids, 0, MAX_CARDS - 1)
    finesse_slot = select_finesse_position_slot(
        hand_card_ids >= 0,
        already_gotten_by_card[safe_hands],
    )
    finesse_card_by_owner = jnp.take_along_axis(
        hand_card_ids,
        jnp.clip(finesse_slot, 0, MAX_HAND_SIZE - 1)[:, None],
        axis=1,
    )[:, 0]
    safe_finesse_card = jnp.clip(
        finesse_card_by_owner,
        0,
        MAX_CARDS - 1,
    )
    qualifying_finesse_owner = finesse_qualifying_owner_mask(
        finesse_card_by_owner=finesse_card_by_owner[None, :],
        finesse_identity_mask_by_owner=(
            finesse_identity_domains[safe_finesse_card][None, :]
        ),
        prerequisite_identity=prerequisite_identities[:, 0],
        blocked_owner_mask=blocked_finesse_owner[None, :],
    )
    finesse_owner, finesse_established = select_finesse_owner(
        giver=giver,
        recipient=recipient,
        num_players=num_players,
        qualifying_owner_mask=qualifying_finesse_owner,
        prompt_candidate_exists=prompt_owner_count[:, 0] != 0,
    )
    finesse_card = finesse_card_by_owner[jnp.clip(finesse_owner, 0, MAX_PLAYERS - 1)]
    prerequisite_axis = jnp.arange(_MAX_PLAY_PREREQUISITES, dtype=jnp.int16)
    finesse_found = (
        prerequisite_needed
        & (prerequisite_axis[None, :] == 0)
        & finesse_established[:, None]
    )
    candidate_slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)
    candidate_card_ids = jnp.where(
        finesse_found[:, :, None] & (candidate_slot_axis[None, None, :] == 0),
        finesse_card[:, None, None],
        candidate_card_ids,
    )
    candidate_counts = jnp.where(
        finesse_found,
        jnp.asarray(1, dtype=jnp.int8),
        candidate_counts,
    )
    candidate_card_ids = jnp.where(
        candidate_slot_axis[None, None, :] < candidate_counts[:, :, None],
        candidate_card_ids,
        jnp.asarray(-1, dtype=jnp.int8),
    )
    prerequisite_card_ids = jnp.where(
        prerequisite_needed & (candidate_counts > 0),
        candidate_card_ids[:, :, 0],
        jnp.asarray(MAX_CARDS, dtype=jnp.int8),
    )
    found = prompt_found | finesse_found
    waiting_play = (prerequisite_count > 0) & jnp.all(
        ~prerequisite_needed | found,
        axis=1,
    )
    return CanonicalPlayConnectionProjection(
        prerequisite_count=prerequisite_count,
        prerequisite_identities=prerequisite_identities,
        candidate_card_ids=candidate_card_ids,
        candidate_counts=candidate_counts,
        prerequisite_card_ids=prerequisite_card_ids,
        prompt_owner_count=prompt_owner_count,
        prompt_owner=prompt_owner,
        finesse_card_by_owner=finesse_card_by_owner,
        finesse_owner=finesse_owner,
        finesse_found=finesse_found,
        waiting_play=waiting_play,
        prompt_connection=waiting_play & (prompt_owner_count[:, 0] == 1),
        finesse_connection=waiting_play & finesse_found[:, 0],
    )


def identity_lanes(
    identity_domain: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Expand a clue-compatible domain into fixed singleton identity lanes.

    A color or rank clue can leave at most five possible identities. Padding
    remains structurally invalid instead of acquiring the first identity as a
    representative value.

    Args:
        identity_domain: Observer-safe Physical Card Identity domain.

    Returns:
        Lane validity, singleton identity indices, and singleton masks.
    """

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int16)
    identity_bits = jnp.left_shift(
        jnp.uint32(1),
        identity_axis.astype(jnp.uint32),
    )
    possible = (identity_domain & identity_bits) != 0
    identity_count = jnp.sum(possible, dtype=jnp.int8)
    identities = jnp.nonzero(
        possible,
        size=_MAX_HISTORICAL_FOCUS_LANES,
        fill_value=0,
    )[
        0
    ].astype(jnp.int16)
    lane_valid = (
        jnp.arange(_MAX_HISTORICAL_FOCUS_LANES, dtype=jnp.int8) < identity_count
    )
    identity_masks = jnp.where(
        lane_valid,
        jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32)),
        jnp.uint32(0),
    )
    return lane_valid, identities, identity_masks


def _historical_new_side_card_source_mask(
    archive: ObserverReplayProjection,
    boundary: jnp.ndarray,
    current_cards: jnp.ndarray,
    card_valid: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
    timeline: HistoricalSemanticTimeline,
) -> jnp.ndarray:
    """Return active source clues that newly touched each current side card."""

    source_count = timeline.focus_card_id.shape[0]
    source_slice = slice(0, source_count)
    transition_axis = jnp.arange(source_count, dtype=jnp.int16)
    clue = (
        (transition_axis < boundary)
        & ~disabled_source_transitions[source_slice]
        & (
            (
                archive.transition_action_kind[source_slice]
                == int(ActionKind.REVEAL_COLOR)
            )
            | (
                archive.transition_action_kind[source_slice]
                == int(ActionKind.REVEAL_RANK)
            )
        )
    )
    safe_current_cards = jnp.clip(current_cards, 0, MAX_CARDS - 1)
    return (
        clue[:, None]
        & card_valid[None, :]
        & archive.touched_card_mask[source_slice, safe_current_cards]
        & ~timeline.already_gotten_before[:source_count, safe_current_cards]
        & (timeline.focus_card_id[:, None] != current_cards[None, :])
    )


def historical_side_good_touch_identity_masks(
    archive: ObserverReplayProjection,
    boundary: jnp.ndarray,
    card_notes: CardNotes,
    disabled_source_transitions: jnp.ndarray,
    timeline: HistoricalSemanticTimeline,
) -> jnp.ndarray:
    """Return source-faithful side-card Good Touch contributions.

    The returned axes are source transition and current hand slot. The tape
    owns the source-boundary GTP calculation; this materializer only filters
    those cached domains by current Card Notes and source retraction.
    """

    current_cards = card_notes.stable_card_id
    source_side_card = _historical_new_side_card_source_mask(
        archive,
        boundary,
        current_cards,
        card_notes.valid,
        disabled_source_transitions,
        timeline,
    )
    safe_current_cards = jnp.clip(current_cards, 0, MAX_CARDS - 1)
    cached_domains = timeline.good_touch_identity_mask_by_source_card[
        :, safe_current_cards
    ]
    return jnp.where(
        source_side_card,
        cached_domains & card_notes.candidate_identity_mask[None, :],
        jnp.uint32(0),
    )


@struct.dataclass
class CanonicalPlayConnectionProjection:
    """Phase-independent Prompt/Finesse connector facts for focused identities.

    Attributes:
        prerequisite_count: Owned prerequisite count value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        prerequisite_identities: Owned prerequisite identities value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        candidate_card_ids: Owned candidate card ids value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        candidate_counts: Owned candidate counts value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        prerequisite_card_ids: Owned prerequisite card ids value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        prompt_owner_count: Owned prompt owner count value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        prompt_owner: Owned prompt owner value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        finesse_card_by_owner: Owned finesse card by owner value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        finesse_owner: Owned finesse owner value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        finesse_found: Owned finesse found value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        waiting_play: Owned waiting play value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        prompt_connection: Owned prompt connection value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        finesse_connection: Owned finesse connection value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    prerequisite_count: jnp.ndarray
    prerequisite_identities: jnp.ndarray
    candidate_card_ids: jnp.ndarray
    candidate_counts: jnp.ndarray
    prerequisite_card_ids: jnp.ndarray
    prompt_owner_count: jnp.ndarray
    prompt_owner: jnp.ndarray
    finesse_card_by_owner: jnp.ndarray
    finesse_owner: jnp.ndarray
    finesse_found: jnp.ndarray
    waiting_play: jnp.ndarray
    prompt_connection: jnp.ndarray
    finesse_connection: jnp.ndarray


@struct.dataclass
class HistoricalSemanticTimeline:
    """Canonical historical focus and effective-clue geometry.

    Attributes:
        focus_card_id: Owned focus card id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        good_touch_identity_mask_by_source_card: Owned good touch identity mask by source card value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        already_gotten_before: Owned already gotten before value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        effective_identity_mask_before: Owned effective identity mask before value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        blocked_finesse_owner_before: Owned blocked finesse owner before value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    focus_card_id: jnp.ndarray
    good_touch_identity_mask_by_source_card: jnp.ndarray
    already_gotten_before: jnp.ndarray
    effective_identity_mask_before: jnp.ndarray
    blocked_finesse_owner_before: jnp.ndarray


@struct.dataclass
class HistoricalSourceFacts:
    """Source-boundary semantics for every historical clue transition.

    Attributes:
        active: Owned active value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        play_established: Owned play established value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        good_touch_accepted: Owned good touch accepted value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        focus_card_id: Owned focus card id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        focus_identity_mask: Owned focus identity mask value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        prerequisite_count: Owned prerequisite count value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        prerequisite_identities: Owned prerequisite identities value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        prerequisite_kinds: Owned prerequisite kinds value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        prerequisite_owners: Owned prerequisite owners value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        candidate_card_ids: Owned candidate card ids value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        candidate_counts: Owned candidate counts value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    active: jnp.ndarray
    play_established: jnp.ndarray
    good_touch_accepted: jnp.ndarray
    focus_card_id: jnp.ndarray
    focus_identity_mask: jnp.ndarray
    prerequisite_count: jnp.ndarray
    prerequisite_identities: jnp.ndarray
    prerequisite_kinds: jnp.ndarray
    prerequisite_owners: jnp.ndarray
    candidate_card_ids: jnp.ndarray
    candidate_counts: jnp.ndarray


@struct.dataclass
class HistoricalBoundaryProjection:
    """Surviving historical meanings projected at one Replay Boundary.

    Attributes:
        connection_supported: Owned connection supported value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        focus_identity_mask: Owned focus identity mask value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        current_prerequisite: Owned current prerequisite value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        obligation_valid: Owned obligation valid value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        obligation_kind: Owned obligation kind value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        obligation_owner: Owned obligation owner value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        candidate_card_ids: Owned candidate card ids value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        candidate_count: Owned candidate count value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        current_candidate_index: Owned current candidate index value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        current_candidate_card_id: Owned current candidate card id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        current_candidate_card_ids_by_prerequisite: Owned current candidate card ids by prerequisite value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    connection_supported: jnp.ndarray
    focus_identity_mask: jnp.ndarray
    current_prerequisite: jnp.ndarray
    obligation_valid: jnp.ndarray
    obligation_kind: jnp.ndarray
    obligation_owner: jnp.ndarray
    candidate_card_ids: jnp.ndarray
    candidate_count: jnp.ndarray
    current_candidate_index: jnp.ndarray
    current_candidate_card_id: jnp.ndarray
    current_candidate_card_ids_by_prerequisite: jnp.ndarray


@struct.dataclass
class HistoricalSemanticTape:
    """Root-independent historical chronology compiled through one boundary.

    Attributes:
        built_through_boundary: Owned built through boundary value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        sources: Owned sources value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        boundary_projections: Owned boundary projections value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        timeline: Owned timeline value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    built_through_boundary: jnp.ndarray
    sources: HistoricalSourceFacts
    boundary_projections: HistoricalBoundaryProjection
    timeline: HistoricalSemanticTimeline


@struct.dataclass
class HistoricalSemanticReplay:
    """One boundary view shared by every historical semantic consumer.

    Attributes:
        result: Owned result value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        sources: Owned sources value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        target: Owned target value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        timeline: Owned timeline value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        ready_play_source_by_card: Owned ready play source by card value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    result: HSMResult
    sources: HistoricalSourceFacts
    target: HistoricalBoundaryProjection
    timeline: HistoricalSemanticTimeline
    ready_play_source_by_card: jnp.ndarray
