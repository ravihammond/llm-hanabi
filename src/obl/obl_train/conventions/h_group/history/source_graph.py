"""Build the immutable chronological Source graph for accepted actions."""

from __future__ import annotations

from functools import partial
import jax
import jax.numpy as jnp
from jax import jit, lax

from ..replay.limits import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
)
from ..replay.preparation import PreparedReplayBoundary
from ..replay.projection import ObserverReplayProjection
from ..replay.state import ActionKind, CardZone
from ..solver.executable import GuardedTemporalConstraintProgram
from ..rules.clues.context import ActionLocalClueContext, prepare_clue_context
from ..rules.clues.direct_play import direct_play_meaning
from ..rules.clues.good_touch import project_source_good_touch

_FOCUS_IDENTITY_LANES = 5
from .source_types import (
    ChronologicalSourceGraph,
    SourceChronology,
    ConventionSourceNodes,
    SourceNodeKind,
)
from ..rules.relationships.ownership import (
    create_play_connections,
    identity_lanes,
)
from ..rules.relationships.schema import (
    CanonicalPlayConnectionProjection,
    ObligationKind,
)
from .source_advancement import (
    batch_convention_source_nodes,
    effective_geometry_from_projection,
    empty_convention_source_nodes,
    project_source_graph_boundary,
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


def _convention_source_nodes(
    projection: CanonicalPlayConnectionProjection,
    *,
    clue_valid: jnp.ndarray,
    focus_card_id: jnp.ndarray,
    lane_valid: jnp.ndarray,
    identity_masks: jnp.ndarray,
    play_meaning: jnp.ndarray,
    good_touch: jnp.ndarray,
    focus_useful_domain: jnp.ndarray,
) -> ConventionSourceNodes:
    """Attach one accepted clue's derived nodes to its chronological Source."""

    prerequisite_count = projection.prerequisite_count
    prompt_found = projection.prompt_owner_count == 1
    selected_owner = jnp.where(
        prompt_found,
        projection.prompt_owner,
        projection.finesse_owner[:, None],
    )
    prerequisite_kind = jnp.where(
        prompt_found,
        int(ObligationKind.PROMPT),
        int(ObligationKind.FINESSE),
    ).astype(jnp.uint8)
    prerequisite_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int16)
    prerequisite_valid = prerequisite_axis < prerequisite_count[:, None]
    bounded_candidate_count = jnp.where(
        prerequisite_valid,
        projection.candidate_counts,
        jnp.asarray(0, dtype=projection.candidate_counts.dtype),
    )
    candidate_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)
    candidate_valid = (
        candidate_axis[None, None, :] < bounded_candidate_count[:, :, None]
    )
    return ConventionSourceNodes(
        relationship_id=jnp.where(lane_valid, projection.relationship_id, -1),
        active=clue_valid & lane_valid,
        play_established=clue_valid & lane_valid & play_meaning,
        good_touch_accepted=(
            clue_valid
            & lane_valid
            & good_touch
            & ((focus_useful_domain & identity_masks) != 0)
        ),
        focus_card_id=jnp.where(lane_valid, focus_card_id, -1).astype(jnp.int8),
        focus_identity_mask=identity_masks,
        prerequisite_count=jnp.where(lane_valid, prerequisite_count, 0).astype(
            jnp.int16
        ),
        prerequisite_identities=jnp.where(
            lane_valid[:, None] & prerequisite_valid,
            projection.prerequisite_identities,
            jnp.int16(-1),
        ),
        prerequisite_kinds=jnp.where(
            lane_valid[:, None] & prerequisite_valid,
            prerequisite_kind,
            jnp.uint8(0),
        ),
        prerequisite_owners=jnp.where(
            lane_valid[:, None] & prerequisite_valid,
            selected_owner,
            jnp.int8(-1),
        ),
        candidate_card_ids=jnp.where(
            lane_valid[:, None, None] & candidate_valid,
            projection.candidate_card_ids,
            jnp.int8(-1),
        ),
        candidate_counts=jnp.where(
            lane_valid[:, None], bounded_candidate_count, jnp.int8(0)
        ),
    )


def _dependency_rows(
    sources: ConventionSourceNodes,
) -> tuple[jnp.ndarray, ...]:
    """Build deterministic transition/lane-major nodes and dependency edges."""

    active = sources.active.reshape(-1)
    belief = sources.good_touch_accepted.reshape(-1)
    connection = active & (sources.relationship_id.reshape(-1) >= 0)
    obligation = connection & (sources.prerequisite_count.reshape(-1) > 0)
    justification = active & (
        sources.play_established | sources.good_touch_accepted
    ).reshape(-1)
    meaning = active
    node_valid = jnp.stack(
        (active, belief, connection, obligation, justification, meaning), axis=1
    ).reshape(-1)
    node_kind = jnp.broadcast_to(
        jnp.arange(len(SourceNodeKind), dtype=jnp.uint8),
        (active.size, len(SourceNodeKind)),
    ).reshape(-1)
    transition = jnp.repeat(
        jnp.arange(sources.active.shape[0], dtype=jnp.int16),
        sources.active.shape[1] * len(SourceNodeKind),
    )
    relationship = jnp.repeat(
        sources.relationship_id.reshape(-1), len(SourceNodeKind)
    ).astype(jnp.int32)

    lane = jnp.arange(active.size, dtype=jnp.int32)
    node_base = lane * len(SourceNodeKind)
    convention_node = node_base + int(SourceNodeKind.CONVENTION_APPLICATION)
    belief_node = node_base + int(SourceNodeKind.DERIVED_BELIEF)
    connection_node = node_base + int(SourceNodeKind.PLAY_CONNECTION)
    obligation_node = node_base + int(SourceNodeKind.CONNECTION_OBLIGATION)
    justification_node = node_base + int(SourceNodeKind.JUSTIFICATION_FORMULA)
    meaning_node = node_base + int(SourceNodeKind.MEANING_CONSTRAINT)
    edge_valid = jnp.stack(
        (
            belief,
            connection,
            obligation,
            belief & justification,
            connection & justification,
            justification & meaning,
        ),
        axis=1,
    ).reshape(-1)
    edge_from = jnp.stack(
        (
            convention_node,
            convention_node,
            connection_node,
            belief_node,
            connection_node,
            justification_node,
        ),
        axis=1,
    ).reshape(-1)
    edge_to = jnp.stack(
        (
            belief_node,
            connection_node,
            obligation_node,
            justification_node,
            justification_node,
            meaning_node,
        ),
        axis=1,
    ).reshape(-1)
    return (
        node_valid,
        node_kind,
        transition,
        relationship,
        edge_valid,
        edge_from,
        edge_to,
    )


def _compile_source_node(
    boundary: PreparedReplayBoundary,
    archive: ObserverReplayProjection,
    card_axis: jnp.ndarray,
    literal_gotten_before: jnp.ndarray,
    source: jnp.ndarray,
    already_gotten_by_card: jnp.ndarray,
    blocked_finesse_owner: jnp.ndarray,
    clue: ActionLocalClueContext,
) -> ConventionSourceNodes:
    """Compose clue context with the canonical relationship creation owner."""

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
    connection_projection = create_play_connections(
        source_boundary=source,
        action_id=clue.action_id,
        focus_identity=identities,
        focus_card_id=jnp.broadcast_to(focus, (_FOCUS_IDENTITY_LANES,)),
        giver=actor,
        recipient=jnp.broadcast_to(target, (_FOCUS_IDENTITY_LANES,)),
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
    ready = connection_projection.prerequisite_count == 0
    waiting = connection_projection.waiting_play
    direct_play = direct_play_meaning(ready=ready, waiting=waiting)
    good_touch, source_useful_domains = project_source_good_touch(
        boundary,
        clue,
        card_axis,
        touched_before,
    )
    focus_useful_domain = source_useful_domains[safe_focus]
    return _convention_source_nodes(
        connection_projection,
        clue_valid=clue.valid & (focus >= 0),
        focus_card_id=focus,
        lane_valid=lane_valid,
        identity_masks=identity_masks,
        play_meaning=direct_play.play,
        good_touch=good_touch,
        focus_useful_domain=focus_useful_domain,
    )


@partial(jit, static_argnames=("transition_capacity",))
def compile_source_graph(
    boundary: PreparedReplayBoundary,
    target_boundary: jnp.ndarray,
    disabled_sources: jnp.ndarray,
    source_by_transition: jnp.ndarray,
    *,
    transition_capacity: int,
) -> ChronologicalSourceGraph:
    """Compile convention-derived chronology through one Replay Boundary.

    Args:
        boundary: Prepared replay and actor-relative physical evidence.
        target_boundary: Greatest Replay Boundary represented by the graph.
        disabled_sources: Canonical nonliteral Source rows removed by universal
            violation proofs.
        source_by_transition: Canonical Source row for each accepted transition,
            or ``-1`` when the transition emits no Convention Application.
        transition_capacity: Static historical transition prefix represented
            by this compilation's semantic roots.

    Returns:
        The canonical chronological Source graph.
    """
    archive = boundary.replay
    transition_slice = slice(0, transition_capacity)
    boundary_capacity = transition_capacity + 1
    transition_axis = jnp.arange(transition_capacity, dtype=jnp.int16)
    transition_source = source_by_transition[:transition_capacity]
    source_in_range = (transition_source >= 0) & (
        transition_source < disabled_sources.size
    )
    safe_transition_source = jnp.clip(
        transition_source,
        0,
        disabled_sources.size - 1,
    )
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
        lambda value: jnp.broadcast_to(value, (_FOCUS_IDENTITY_LANES,) + value.shape),
        empty_convention_source_nodes(),
    )
    literal_gotten_before = archive.literal_gotten_before[:boundary_capacity]

    def compile_source(source_boundary, state):
        """Compile one chronological Source into the immutable graph state."""

        (
            sources,
            projections,
            gotten_before,
            effective_identity_before,
            blocked_finesse_owner_before,
        ) = state
        projection = project_source_graph_boundary(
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
        active_source = past_clue[source_boundary] & ~(
            source_in_range[source_boundary]
            & disabled_sources[safe_transition_source[source_boundary]]
        )
        noop_action_id = 2 * archive.hand_size.astype(jnp.int32) + 10 * (
            archive.num_players.astype(jnp.int32) - 1
        )
        clue_context = prepare_clue_context(
            boundary,
            target_boundary=target_boundary,
            noop_action_id=noop_action_id,
            source_boundary=source_boundary,
            action_id=archive.transition_action_id[source_boundary],
            giver=archive.transition_actor[source_boundary],
            active=active_source,
            already_gotten_by_card=gotten,
            effective_identity_domains=effective_identity,
        )
        lanes = lax.cond(
            active_source,
            lambda _: _compile_source_node(
                boundary,
                archive,
                card_axis,
                literal_gotten_before,
                source_boundary,
                gotten,
                blocked_finesse_owner,
                clue_context,
            ),
            lambda _: empty_source_lanes,
            operand=None,
        )
        sources = jax.tree.map(
            lambda values, value: values.at[source_boundary].set(value), sources, lanes
        )
        return (
            sources,
            projections,
            gotten_before,
            effective_identity_before,
            blocked_finesse_owner_before,
        )

    empty_sources = batch_convention_source_nodes(transition_capacity)
    empty_projection = project_source_graph_boundary(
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
        ),
    )
    target_projection = project_source_graph_boundary(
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
    chronology = SourceChronology(
        focus_card_id=canonical_focus,
        already_gotten_before=already_gotten_before,
        effective_identity_mask_before=effective_identity_before,
        blocked_finesse_owner_before=blocked_finesse_owner_before,
    )
    (
        node_valid,
        node_kind,
        node_source_transition,
        node_relationship_id,
        edge_valid,
        edge_from,
        edge_to,
    ) = _dependency_rows(source_facts_by_transition)
    return ChronologicalSourceGraph(
        built_through_boundary=target_boundary,
        sources=source_facts_by_transition,
        boundary_projections=boundary_projections,
        chronology=chronology,
        node_valid=node_valid,
        node_kind=node_kind,
        node_source_transition=node_source_transition,
        node_relationship_id=node_relationship_id,
        edge_valid=edge_valid,
        edge_from=edge_from,
        edge_to=edge_to,
    )
