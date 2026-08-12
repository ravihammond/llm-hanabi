"""Card Notes ownership moved from the mature compiler."""

from __future__ import annotations


from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax import jit


from ..replay.projection import (
    HSMEvaluationRequest,
    ObserverReplayProjection,
)
from ..replay.state import ActionKind
from ..canonical_semantics import (
    canonical_focused_save_meanings,
    canonical_gtp_identity_domain,
    canonical_two_save_visible_copy_eligibility,
    canonical_visible_copy_matches,
)
from ..replay.copy_evidence import (
    known_duplicate_identity_mask,
    unreachable_identity_mask,
)
from ..replay.hand_geometry import select_chop_slot
from ..replay.limits import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)


from ..rules.evidence import CardNotes


from ..solver.capacities import license_contribution_count

if TYPE_CHECKING:
    from ..solver.capacities import RuntimeShape
from ..solver.program import KnowledgeFrameKind

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
from ..rules.relationships.projection import (
    HistoricalSemanticReplay,
    historical_side_good_touch_identity_masks,
)
from ..solver.knowledge_plan import build_clue_identity_mask


@jit
def project_historical_card_notes(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    card_notes: CardNotes,
    disabled_source_transitions: jnp.ndarray,
    semantic_actor: jnp.ndarray,
    replay: HistoricalSemanticReplay,
) -> CardNotes:
    """Replay accepted focused meanings onto the observer's current hand."""

    timeline = replay.timeline
    source_count = replay.sources.active.shape[0]
    source_slice = slice(0, source_count)
    transition_axis = jnp.arange(source_count, dtype=jnp.int16)
    past = transition_axis < request.target_boundary
    clue = (
        past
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
    targets = jnp.clip(
        archive.transition_target_player[source_slice],
        0,
        MAX_PLAYERS - 1,
    )
    hands = archive.hand_card_ids[transition_axis, targets]
    hand_valid = hands >= 0
    safe_hands = jnp.clip(hands, 0, MAX_CARDS - 1)

    previously_touched = timeline.already_gotten_before[
        transition_axis[:, None], safe_hands
    ]
    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)
    chop_slot = select_chop_slot(hand_valid, previously_touched)
    source_focus = timeline.focus_card_id
    safe_focus = jnp.clip(source_focus, 0, MAX_CARDS - 1)
    focus_slot = archive.card_slot[transition_axis, safe_focus]
    focus_on_chop = (source_focus >= 0) & (focus_slot == chop_slot)

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int16)
    colors = identity_axis // 5
    ranks = identity_axis % 5
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    boundary_fireworks = archive.fireworks[transition_axis]
    identity_ready = boundary_fireworks[:, colors] == ranks[None, :]
    source_trash_identity_mask = unreachable_identity_mask(
        boundary_fireworks,
        archive.discard_counts[transition_axis],
    )
    remaining = _COPY_COUNTS[None, :].astype(jnp.int16) - archive.discard_counts[
        transition_axis
    ].astype(jnp.int16)
    critical = remaining == 1
    visible_hands = archive.hand_card_ids[transition_axis]
    visible_safe = jnp.clip(visible_hands, 0, MAX_CARDS - 1)
    visible_domains = archive.card_identity_mask[visible_safe]
    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    visible_to_giver = (visible_hands >= 0) & (
        player_axis[None, :, None] != archive.transition_actor[source_slice, None, None]
    )
    source_focus_domain = archive.card_identity_mask[
        jnp.clip(source_focus, 0, MAX_CARDS - 1)
    ]
    focus_can_be_identity = (source_focus_domain[:, None] & identity_bits[None, :]) != 0
    matching_visible_copy = canonical_visible_copy_matches(
        visible_to_giver=visible_to_giver[:, None, :, :],
        visible_identity_domains=visible_domains[:, None, :, :],
        visible_card_ids=visible_hands[:, None, :, :],
        identity_bits=jnp.broadcast_to(
            identity_bits[None, :],
            (source_count, NUM_IDENTITIES),
        ),
        focus_card_id=source_focus[:, None],
        focus_can_be_identity=focus_can_be_identity,
    )
    visible_previously_touched = timeline.already_gotten_before[
        transition_axis[:, None, None], visible_safe
    ]
    ordinary_two_eligible = canonical_two_save_visible_copy_eligibility(
        matching_visible_copy,
        visible_hands,
        visible_previously_touched,
    )
    clue_matches_identity = jnp.where(
        archive.transition_clue_is_color[source_slice, None],
        colors[None, :] == archive.transition_clue_value[source_slice, None],
        ranks[None, :] == archive.transition_clue_value[source_slice, None],
    )
    save_meanings = canonical_focused_save_meanings(
        focus_on_chop=focus_on_chop[:, None],
        clue_is_color=archive.transition_clue_is_color[source_slice, None],
        clue_value=archive.transition_clue_value[source_slice, None],
        focus_rank=ranks[None, :],
        focus_ready=identity_ready,
        focus_critical=critical,
        focus_trash=(source_trash_identity_mask[:, None] & identity_bits[None, :]) != 0,
        focus_firework_rank=boundary_fireworks[:, colors],
        two_save_visible_copy_eligible=ordinary_two_eligible,
        clue_matches_focus=clue_matches_identity,
    )
    five_save = save_meanings.five_save
    two_save = save_meanings.two_save
    critical_save = save_meanings.critical_save
    source_play = (
        replay.sources.play_established
        & replay.sources.good_touch_accepted
        & replay.target.connection_supported
    )
    source_ready = source_play & (
        replay.target.current_prerequisite >= replay.sources.prerequisite_count
    )
    source_waiting = source_play & ~source_ready

    def source_identity_masks_by_transition(
        selected_source: jnp.ndarray,
    ) -> jnp.ndarray:
        """Merge guarded lane domains for their owning source clue."""

        return jnp.bitwise_or.reduce(
            jnp.where(
                selected_source,
                replay.target.focus_identity_mask,
                jnp.uint32(0),
            ),
            axis=1,
        )

    ready_bits = source_identity_masks_by_transition(source_ready)
    waiting_bits = source_identity_masks_by_transition(source_waiting)
    five_bits = jnp.bitwise_or.reduce(
        jnp.where(five_save, identity_bits[None, :], jnp.uint32(0)), axis=1
    )
    two_bits = jnp.bitwise_or.reduce(
        jnp.where(two_save, identity_bits[None, :], jnp.uint32(0)), axis=1
    )
    critical_bits = jnp.bitwise_or.reduce(
        jnp.where(critical_save, identity_bits[None, :], jnp.uint32(0)), axis=1
    )
    current_cards = card_notes.stable_card_id
    applies = (
        clue[:, None]
        & (archive.transition_target_player[source_slice, None] == semantic_actor)
        & (source_focus[:, None] == current_cards[None, :])
        & card_notes.valid[None, :]
    )

    def collect(masks: jnp.ndarray) -> jnp.ndarray:
        return (
            jnp.bitwise_or.reduce(
                jnp.where(applies, masks[:, None], jnp.uint32(0)), axis=0
            )
            & card_notes.candidate_identity_mask
        )

    ready_masks = collect(ready_bits)
    waiting_masks = collect(waiting_bits)
    five_masks = collect(five_bits)
    two_masks = collect(two_bits)
    critical_masks = collect(critical_bits)
    play_masks = ready_masks | waiting_masks
    source_clue_identity_mask = jax.vmap(build_clue_identity_mask)(
        jnp.clip(archive.transition_clue_value[source_slice], 0, 4),
        archive.transition_clue_is_color[source_slice],
    )
    focus_good_touch_bits, _ = canonical_gtp_identity_domain(
        source_clue_identity_mask,
        source_trash_identity_mask,
    )
    focus_good_touch_masks = collect(focus_good_touch_bits)
    source_side_good_touch = historical_side_good_touch_identity_masks(
        archive,
        request.target_boundary,
        card_notes,
        disabled_source_transitions,
        timeline,
    )
    side_good_touch_masks = jnp.bitwise_or.reduce(
        source_side_good_touch,
        axis=0,
    )
    trash_bits = unreachable_identity_mask(
        archive.fireworks[request.target_boundary],
        archive.discard_counts[request.target_boundary],
    )
    trash_bits |= known_duplicate_identity_mask(
        archive,
        request.target_boundary,
        semantic_actor,
        card_notes.candidate_identity_mask,
        archive.card_identity_mask,
        timeline.already_gotten_before[request.target_boundary],
    )
    return card_notes.replace(
        play_identity_mask=card_notes.play_identity_mask | play_masks,
        ready_play_identity_mask=(card_notes.ready_play_identity_mask | ready_masks),
        waiting_play_identity_mask=(
            card_notes.waiting_play_identity_mask | waiting_masks
        ),
        five_save_identity_mask=card_notes.five_save_identity_mask | five_masks,
        two_save_identity_mask=card_notes.two_save_identity_mask | two_masks,
        critical_save_identity_mask=(
            card_notes.critical_save_identity_mask | critical_masks
        ),
        good_touch_identity_mask=(
            card_notes.good_touch_identity_mask
            | focus_good_touch_masks
            | side_good_touch_masks
        ),
        trash_identity_mask=card_notes.candidate_identity_mask & trash_bits,
    )


def project_observer_card_notes(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    template: CardNotes,
    disabled_source_transitions: jnp.ndarray,
    replay: HistoricalSemanticReplay,
) -> CardNotes:
    """Build historical Card Notes for the profiler's outer observer.

    Action classification is interpreted by the historical actor, whereas the
    profiled hand belongs to ``perspective_player``. Keeping this
    projection at the output boundary prevents either role from leaking into
    the other's semantic calculation.
    """

    observer = request.perspective_player.astype(jnp.int32)
    cards = archive.hand_card_ids[request.target_boundary, observer]
    valid = cards >= 0
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    empty_masks = jnp.zeros_like(template.candidate_identity_mask)
    notes = template.replace(
        valid=valid,
        stable_card_id=jnp.where(valid, cards, -1).astype(jnp.int8),
        candidate_identity_mask=jnp.where(
            valid,
            archive.card_identity_mask[safe_cards],
            jnp.uint32(0),
        ),
        play_identity_mask=empty_masks,
        ready_play_identity_mask=empty_masks,
        waiting_play_identity_mask=empty_masks,
        five_save_identity_mask=empty_masks,
        two_save_identity_mask=empty_masks,
        critical_save_identity_mask=empty_masks,
        prompt_identity_mask=empty_masks,
        finesse_identity_mask=empty_masks,
        good_touch_identity_mask=empty_masks,
        trash_identity_mask=empty_masks,
    )
    return project_historical_card_notes(
        archive,
        request,
        notes,
        disabled_source_transitions,
        request.perspective_player,
        replay,
    )
