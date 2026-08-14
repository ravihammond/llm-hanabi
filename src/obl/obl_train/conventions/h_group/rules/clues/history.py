"""Build the immutable chronological tape of literal and semantic Sources."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax import jit, lax

from ..canonical import (
    canonical_gtp,
    canonical_gtp_payload,
    canonical_gtp_unary_duplicate_identity_masks,
)
from ...replay.limits import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ...replay.preparation import PreparedReplayBoundary
from ...replay.projection import ObserverReplayProjection
from ...replay.state import ActionKind, CardZone
from ...solver.capacities import license_contribution_count
from ...solver.executable import GuardedTemporalConstraintProgram
from ..relationships.state import ObligationKind
from .context import ActionLocalClueContext, prepare_clue_context
from .direct_play import direct_play_meaning

if TYPE_CHECKING:
    pass
from ...solver.vocabulary import KnowledgeFrameKind

_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
from ..relationships.projection import (
    HistoricalSemanticTape,
    HistoricalSemanticTimeline,
    HistoricalSourceFacts,
    canonical_play_connection_projection,
    identity_lanes,
)
from ...history.source_projection import (
    batch_historical_source_facts,
    effective_geometry_from_projection,
    empty_historical_source_facts,
    project_historical_sources_at_boundary,
    successful_play_by_boundary,
)


def install_clue_sources(
    program: GuardedTemporalConstraintProgram,
    archive: ObserverReplayProjection,
    target_boundary: jnp.ndarray,
    *,
    transition_capacity: int,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray, jnp.ndarray]:
    """Install accepted historical clue Sources into the canonical program."""

    transition_axis = jnp.arange(transition_capacity, dtype=jnp.int16)
    source_transition_valid = (transition_axis < target_boundary) & (
        (
            archive.transition_action_kind[:transition_capacity]
            == int(ActionKind.REVEAL_COLOR)
        )
        | (
            archive.transition_action_kind[:transition_capacity]
            == int(ActionKind.REVEAL_RANK)
        )
    )
    source_capacity = program.sources.valid.size
    source_axis = jnp.arange(source_capacity, dtype=jnp.int32)
    source_count = jnp.sum(source_transition_valid, dtype=jnp.int32)
    within_capacity = source_count <= source_capacity
    source_transition_indices = jnp.nonzero(
        source_transition_valid,
        size=source_capacity,
        fill_value=0,
    )[0]
    source_valid = within_capacity & (source_axis < source_count)
    sources = program.sources.replace(
        count=jnp.where(within_capacity, source_count, 0),
        valid=source_valid,
        literal=jnp.zeros_like(program.sources.literal),
        source_transition_index=jnp.where(
            source_valid, source_transition_indices, 0
        ).astype(jnp.int16),
        available_from_boundary=jnp.where(
            source_valid, source_transition_indices + 1, 0
        ).astype(jnp.int16),
    )
    source_by_transition = (
        jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int32)
        .at[jnp.where(source_valid, source_transition_indices, MAX_TRANSITIONS)]
        .set(source_axis, mode="drop")
    )
    return (
        program.replace(sources=sources),
        source_by_transition,
        within_capacity,
    )


def _historical_source_facts(
    boundary: PreparedReplayBoundary,
    archive: ObserverReplayProjection,
    card_axis: jnp.ndarray,
    literal_gotten_before: jnp.ndarray,
    source: jnp.ndarray,
    already_gotten_by_card: jnp.ndarray,
    blocked_finesse_owner: jnp.ndarray,
    clue: ActionLocalClueContext,
) -> tuple[HistoricalSourceFacts, jnp.ndarray]:
    """Compile one clue from canonical prepared actor evidence."""

    actor = archive.transition_actor[source]
    target = clue.recipient
    focus = clue.focus_card_id
    safe_focus = jnp.clip(focus, 0, MAX_CARDS - 1)
    fireworks = archive.fireworks[source]
    in_hand = archive.card_zone[source] == int(CardZone.HAND)
    owner = archive.card_owner_seat[source]
    touched_before = already_gotten_by_card
    prepared = boundary.actors
    focus_domain = clue.source_focus_post_clue_identity_domain
    lane_valid, identities, identity_masks = identity_lanes(focus_domain)
    prompt_identity_domains = prepared.literal_owner_identity_domains[source]
    source_visible_domain = clue.source_identity_domains
    source_post_clue_domain = clue.source_post_clue_identity_domains
    connection_projection = canonical_play_connection_projection(
        focus_identity=identities,
        focus_card_id=jnp.broadcast_to(focus, (_MAX_HISTORICAL_FOCUS_LANES,)),
        giver=actor,
        recipient=jnp.broadcast_to(target, (_MAX_HISTORICAL_FOCUS_LANES,)),
        num_players=archive.num_players,
        fireworks=fireworks,
        hand_card_ids=archive.hand_card_ids[source],
        card_in_hand=in_hand,
        card_owner=owner,
        card_slot=archive.card_slot[source],
        already_gotten_by_card=touched_before,
        prompt_candidate_gotten_by_card=literal_gotten_before[source],
        prompt_identity_domains=prompt_identity_domains,
        finesse_identity_domains=source_visible_domain,
        blocked_finesse_owner=blocked_finesse_owner,
    )
    prerequisite_count = connection_projection.prerequisite_count
    prerequisite_identity = connection_projection.prerequisite_identities
    owner_count = connection_projection.prompt_owner_count
    prompt_owner = connection_projection.prompt_owner
    prompt_found = owner_count == 1
    finesse_owner = connection_projection.finesse_owner
    finesse_found = connection_projection.finesse_found
    selected_owner = jnp.where(prompt_found, prompt_owner, finesse_owner[:, None])
    ordered_candidates = connection_projection.candidate_card_ids
    candidate_count = connection_projection.candidate_counts
    ready = prerequisite_count == 0
    waiting = connection_projection.waiting_play
    direct_play = direct_play_meaning(ready=ready, waiting=waiting)
    identity_bits = clue.identity_bits
    trash_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(
            prepared.trash_identity_membership[source],
            identity_bits,
            jnp.uint32(0),
        )
    )
    newly_touched = clue.touched_by_card & ~touched_before
    post_clue_gotten = touched_before | newly_touched
    outer_post_clue_domain = clue.outer_post_clue_identity_domains
    duplicate_identity_masks = canonical_gtp_unary_duplicate_identity_masks(
        source_identity_domains=source_post_clue_domain,
        outer_identity_domains=outer_post_clue_domain,
        card_in_hand=in_hand,
        card_owner=owner,
        already_gotten_after_clue=post_clue_gotten,
        candidate_card_ids=card_axis,
        giver=actor,
    )
    _, _, source_useful_domains, _ = canonical_gtp_payload(
        candidate_identity_mask=source_post_clue_domain,
        newly_touched=newly_touched,
        duplicate_or_already_gotten_identity_mask=duplicate_identity_masks,
        trash_identity_mask=trash_identity_mask,
    )
    no_good_touch_world = jnp.any(newly_touched & (source_useful_domains == 0))
    good_touch, _ = canonical_gtp(clue.valid, no_good_touch_world)
    focus_useful_domain = source_useful_domains[safe_focus]
    focus_lane_is_good_touch = focus_useful_domain & identity_masks != 0
    play_established = (
        clue.valid & (focus >= 0) & lane_valid & direct_play.play
    )
    good_touch_accepted = (
        clue.valid & lane_valid & good_touch & focus_lane_is_good_touch
    )
    prerequisite_kind = jnp.where(
        prompt_found, int(ObligationKind.PROMPT), int(ObligationKind.FINESSE)
    ).astype(jnp.uint8)
    prerequisite_valid = (
        jnp.arange(_MAX_PLAY_PREREQUISITES, dtype=jnp.int16)
        < prerequisite_count[:, None]
    )
    bounded_candidate_count = jnp.where(
        prerequisite_valid,
        candidate_count,
        jnp.asarray(0, dtype=candidate_count.dtype),
    )
    candidate_valid = (
        jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)[None, None, :]
        < bounded_candidate_count[:, :, None]
    )
    facts = HistoricalSourceFacts(
        active=clue.valid & lane_valid,
        play_established=play_established,
        good_touch_accepted=good_touch_accepted,
        focus_card_id=jnp.where(lane_valid, focus.astype(jnp.int8), jnp.int8(-1)),
        focus_identity_mask=identity_masks,
        prerequisite_count=jnp.where(lane_valid, prerequisite_count, jnp.int16(0)),
        prerequisite_identities=jnp.where(
            lane_valid[:, None] & prerequisite_valid,
            prerequisite_identity,
            jnp.int16(-1),
        ),
        prerequisite_kinds=jnp.where(
            lane_valid[:, None] & prerequisite_valid,
            prerequisite_kind,
            jnp.uint8(0),
        ),
        prerequisite_owners=jnp.where(
            lane_valid[:, None] & prerequisite_valid, selected_owner, jnp.int8(-1)
        ),
        candidate_card_ids=jnp.where(
            lane_valid[:, None, None] & candidate_valid,
            ordered_candidates,
            jnp.int8(-1),
        ),
        candidate_counts=jnp.where(
            lane_valid[:, None], bounded_candidate_count, jnp.int8(0)
        ),
    )
    source_good_touch_domains = jnp.where(
        newly_touched, source_useful_domains, jnp.uint32(0)
    )
    return facts, source_good_touch_domains


def _prepare_historical_clue_context(
    boundary: PreparedReplayBoundary,
    target_boundary: jnp.ndarray,
    source_boundary: jnp.ndarray,
    active: jnp.ndarray,
    already_gotten_by_card: jnp.ndarray,
    effective_identity_domains: jnp.ndarray,
) -> ActionLocalClueContext:
    """Prepare the sole action-local context for one historical clue Source."""

    archive = boundary.replay
    noop_action_id = (
        2 * archive.hand_size.astype(jnp.int32)
        + 10 * (archive.num_players.astype(jnp.int32) - 1)
    )
    return prepare_clue_context(
        boundary,
        target_boundary=target_boundary,
        noop_action_id=noop_action_id,
        source_boundary=source_boundary,
        action_id=archive.transition_action_id[source_boundary],
        giver=archive.transition_actor[source_boundary],
        active=active,
        already_gotten_by_card=already_gotten_by_card,
        effective_identity_domains=effective_identity_domains,
    )


@partial(jit, static_argnames=("transition_capacity",))
def compile_historical_semantic_tape(
    boundary: PreparedReplayBoundary,
    target_boundary: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
    *,
    transition_capacity: int,
) -> HistoricalSemanticTape:
    """Compile root-independent historical semantics through one boundary.

    Args:
        boundary: Prepared replay and actor-relative physical evidence.
        target_boundary: Greatest Replay Boundary represented by the tape.
        disabled_source_transitions: Historical sources removed by universal
            violation proofs.
        transition_capacity: Static historical transition prefix represented
            by this compilation's semantic roots.

    Returns:
        Canonical sources, boundary projections, and effective-clue timeline.
    """
    archive = boundary.replay
    transition_slice = slice(0, transition_capacity)
    boundary_capacity = transition_capacity + 1
    transition_axis = jnp.arange(transition_capacity, dtype=jnp.int16)
    past_clue = (transition_axis < target_boundary) & (
        (
            archive.transition_action_kind[transition_slice]
            == int(ActionKind.REVEAL_COLOR)
        )
        | (
            archive.transition_action_kind[transition_slice]
            == int(ActionKind.REVEAL_RANK)
        )
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    literal_identity_masks = archive.literal_identity_mask_before[:boundary_capacity]
    successful_play_before = successful_play_by_boundary(archive, transition_capacity)

    empty_source_lanes = jax.tree.map(
        lambda value: jnp.broadcast_to(
            value, (_MAX_HISTORICAL_FOCUS_LANES,) + value.shape
        ),
        empty_historical_source_facts(),
    )
    empty_source_good_touch_domains = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)
    literal_gotten_before = archive.literal_gotten_before[:boundary_capacity]
    empty_context = _prepare_historical_clue_context(
        boundary,
        target_boundary,
        jnp.asarray(0, dtype=jnp.int16),
        jnp.asarray(False),
        literal_gotten_before[0],
        jnp.zeros((MAX_CARDS,), dtype=jnp.uint32),
    )
    empty_contexts = jax.tree.map(
        lambda value: jnp.broadcast_to(value, (transition_capacity,) + value.shape),
        empty_context,
    )

    def compile_source(source_boundary, state):
        """Compile one chronological Source into the immutable tape state."""

        (
            sources,
            projections,
            gotten_before,
            effective_identity_before,
            blocked_finesse_owner_before,
            good_touch_domains_by_source_card,
            clue_contexts,
        ) = state
        projection = project_historical_sources_at_boundary(
            archive,
            source_boundary,
            sources,
            literal_identity_masks,
            successful_play_before,
        )
        gotten, effective_identity, blocked_finesse_owner = (
            effective_geometry_from_projection(
                literal_gotten_before[source_boundary], sources, projection
            )
        )
        gotten_before = gotten_before.at[source_boundary].set(gotten)
        effective_identity_before = effective_identity_before.at[source_boundary].set(
            effective_identity
        )
        blocked_finesse_owner_before = blocked_finesse_owner_before.at[
            source_boundary
        ].set(blocked_finesse_owner)
        projections = jax.tree.map(
            lambda values, value: values.at[source_boundary].set(value),
            projections,
            projection,
        )
        active_source = (
            past_clue[source_boundary] & ~disabled_source_transitions[source_boundary]
        )
        clue_context = _prepare_historical_clue_context(
            boundary,
            target_boundary,
            source_boundary,
            active_source,
            gotten,
            effective_identity,
        )
        lanes, source_good_touch_domains = lax.cond(
            active_source,
            lambda _: _historical_source_facts(
                boundary,
                archive,
                card_axis,
                literal_gotten_before,
                source_boundary,
                gotten,
                blocked_finesse_owner,
                clue_context,
            ),
            lambda _: (empty_source_lanes, empty_source_good_touch_domains),
            operand=None,
        )
        sources = jax.tree.map(
            lambda values, value: values.at[source_boundary].set(value), sources, lanes
        )
        good_touch_domains_by_source_card = good_touch_domains_by_source_card.at[
            source_boundary
        ].set(source_good_touch_domains)
        clue_contexts = jax.tree.map(
            lambda values, value: values.at[source_boundary].set(value),
            clue_contexts,
            clue_context,
        )
        return (
            sources,
            projections,
            gotten_before,
            effective_identity_before,
            blocked_finesse_owner_before,
            good_touch_domains_by_source_card,
            clue_contexts,
        )

    empty_sources = batch_historical_source_facts(transition_capacity)
    empty_projection = project_historical_sources_at_boundary(
        archive,
        jnp.asarray(0, dtype=jnp.int16),
        empty_sources,
        literal_identity_masks,
        successful_play_before,
    )
    empty_projections = jax.tree.map(
        lambda value: jnp.broadcast_to(value, (boundary_capacity,) + value.shape),
        empty_projection,
    )
    (
        source_facts_by_transition,
        boundary_projections,
        already_gotten_before,
        effective_identity_before,
        blocked_finesse_owner_before,
        good_touch_domains_by_source_card,
        historical_clue_contexts,
    ) = lax.fori_loop(
        0,
        target_boundary.astype(jnp.int32),
        compile_source,
        (
            empty_sources,
            empty_projections,
            literal_gotten_before,
            jnp.zeros((boundary_capacity, MAX_CARDS), dtype=jnp.uint32),
            jnp.zeros((boundary_capacity, MAX_PLAYERS), dtype=jnp.bool_),
            jnp.zeros((transition_capacity, MAX_CARDS), dtype=jnp.uint32),
            empty_contexts,
        ),
    )
    target_projection = project_historical_sources_at_boundary(
        archive,
        target_boundary,
        source_facts_by_transition,
        literal_identity_masks,
        successful_play_before,
    )
    target_gotten, target_effective_identity, target_blocked_finesse_owner = (
        effective_geometry_from_projection(
            literal_gotten_before[target_boundary],
            source_facts_by_transition,
            target_projection,
        )
    )
    boundary_projections = jax.tree.map(
        lambda values, value: values.at[target_boundary].set(value),
        boundary_projections,
        target_projection,
    )
    already_gotten_before = already_gotten_before.at[target_boundary].set(target_gotten)
    effective_identity_before = effective_identity_before.at[target_boundary].set(
        target_effective_identity
    )
    blocked_finesse_owner_before = blocked_finesse_owner_before.at[target_boundary].set(
        target_blocked_finesse_owner
    )
    grouped_active_sources = source_facts_by_transition.active
    grouped_source_focus = source_facts_by_transition.focus_card_id
    source_focus_by_transition = jnp.max(
        jnp.where(grouped_active_sources, grouped_source_focus, jnp.int8(-1)), axis=1
    )
    canonical_focus = jnp.where(
        jnp.any(grouped_active_sources, axis=1),
        source_focus_by_transition,
        archive.focus_card_id[transition_slice],
    )
    timeline = HistoricalSemanticTimeline(
        focus_card_id=canonical_focus,
        good_touch_identity_mask_by_source_card=good_touch_domains_by_source_card,
        already_gotten_before=already_gotten_before,
        effective_identity_mask_before=effective_identity_before,
        blocked_finesse_owner_before=blocked_finesse_owner_before,
    )
    return HistoricalSemanticTape(
        built_through_boundary=target_boundary,
        sources=source_facts_by_transition,
        boundary_projections=boundary_projections,
        timeline=timeline,
        contexts=historical_clue_contexts,
    )
