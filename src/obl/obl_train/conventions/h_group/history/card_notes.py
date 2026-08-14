"""Project literal and convention-derived Card Notes across chronology."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import jit

from ..rules.canonical import canonical_gtp_identity_domain
from ..replay.limits import (
    MAX_CARDS,
    MAX_PLAYERS,
    NUM_IDENTITIES,
)
from ..replay.preparation import PreparedReplayBoundary
from ..replay.projection import HSMEvaluationRequest
from ..replay.state import ActionKind
from ..rules.evidence import CardNotes
from ..rules.relationships.projection import (
    HistoricalSemanticReplay,
    historical_side_good_touch_identity_masks,
)
from ..solver.knowledge_plan import build_clue_identity_mask


@jit
def project_historical_card_notes(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    card_notes: CardNotes,
    disabled_source_transitions: jnp.ndarray,
    semantic_actor: jnp.ndarray,
    replay: HistoricalSemanticReplay,
) -> CardNotes:
    """Replay accepted meanings from canonical prepared actor evidence."""

    archive = boundary.replay
    prepared = boundary.actors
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

    source_focus = timeline.focus_card_id

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int16)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    source_trash_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(
            prepared.trash_identity_membership[transition_axis],
            identity_bits[None, :],
            jnp.uint32(0),
        ),
        axis=1,
    )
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
    current_cards = card_notes.stable_card_id
    applies = (
        clue[:, None]
        & (archive.transition_target_player[source_slice, None] == semantic_actor)
        & (source_focus[:, None] == current_cards[None, :])
        & card_notes.valid[None, :]
    )

    def collect(masks: jnp.ndarray) -> jnp.ndarray:
        """Reduce applicable clue evidence into each stable card lane."""

        return (
            jnp.bitwise_or.reduce(
                jnp.where(applies, masks[:, None], jnp.uint32(0)), axis=0
            )
            & card_notes.candidate_identity_mask
        )

    ready_masks = collect(ready_bits)
    waiting_masks = collect(waiting_bits)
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
    trash_bits = jnp.bitwise_or.reduce(
        jnp.where(
            prepared.trash_identity_membership[request.target_boundary],
            identity_bits,
            jnp.uint32(0),
        )
    )
    return card_notes.replace(
        ready_play_identity_mask=(card_notes.ready_play_identity_mask | ready_masks),
        waiting_play_identity_mask=(
            card_notes.waiting_play_identity_mask | waiting_masks
        ),
        good_touch_identity_mask=(
            card_notes.good_touch_identity_mask
            | focus_good_touch_masks
            | side_good_touch_masks
        ),
        trash_identity_mask=card_notes.candidate_identity_mask & trash_bits,
    )


def project_observer_card_notes(
    boundary: PreparedReplayBoundary,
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

    archive = boundary.replay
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
            boundary.actors.outer_identity_domains[request.target_boundary, safe_cards],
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
        boundary,
        request,
        notes,
        disabled_source_transitions,
        request.perspective_player,
        replay,
    )
