# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read game engine state for H-group action checks and updates.

Build the starting convention records with initialize_state. Read public action
facts and each observer's allowed card knowledge with project_safe_actions, and
read a real action's result with project_public_transition. Use
project_physical_truth only to show unhidden hands in the profiler.

Use B games, A actions, V variants, P players, H hand slots, and C = MAX_CARDS
Stable Card IDs to read the array shapes. Store 25 identity possibilities in
uint32 masks. Return new values without changing the game engine state.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import authority_actions
from rl.conventions.h_group import batching
from rl.conventions.h_group import belief_projection
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hand_geometry
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_relationships
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import promise_preparation
from rl.conventions.h_group import route_state
from rl.conventions.h_group import route_store

# Keep the established public record import available to action projection.
ActionFacts = authority_actions.ActionFacts


class _PreparedActionBoundary(NamedTuple):
    """Keep unchanged engine facts private to authority-safe projection.

    Attributes:
        literal: Seat-indexed literal assignment support and witnesses.
        physical: Exact physical identity masks; never expose as player beliefs.
        owner_gotten: Literal clue flags indexed by Stable Card ID.
        chop: Positional chop slot for each hand.
        fireworks: Public completed-rank counts for each color.
        discards: Public discarded-copy counts for each identity.
        tokens: Public clue-token count for each game.
        subject: Acting seat for each game.
        recipient: Modeled recipient seat for the requested action geometry.
        actions: Decoded public action facts.
    """

    literal: belief_projection._PreparedLiteralBoundary
    physical: jax.Array
    owner_gotten: jax.Array
    chop: jax.Array
    fireworks: jax.Array
    discards: jax.Array
    tokens: jax.Array
    subject: jax.Array
    recipient: jax.Array
    actions: ActionFacts


def project_physical_truth(authority_state: object) -> jax.Array:
    """Return the actual hands for the profiler's display.

    Read player_hands directly from the game engine state and return that same
    array. It includes cards hidden from their owners, so the profiler displays
    it separately from the players' card knowledge.

    Args:
        authority_state: Game engine state exposing player_hands, usually shaped
            [B, P, H, 5, 5] with color and rank identity axes.

    Returns:
        The existing player_hands array, without masking or copying. This
        display-only projection includes cards hidden from their owners.
    """
    # Keep unhidden display data separate from the convention views below.
    return authority_state.player_hands


def _pack_identities(values: jax.Array) -> jax.Array:
    """Convert identity indicators into one bit mask per card.

    Flatten a final color-and-rank pair of axes into the 25 card identities when
    needed. Mark each nonzero indicator as possible and pack those flags into a
    uint32 mask.

    Args:
        values: Identity indicators with final axis 25, or final color/rank axes
            [5, 5]. Nonzero values mark supported identities.

    Returns:
        uint32 masks preserving preceding axes. Bit 5 * color + rank denotes
        each zero-based identity.
    """
    # Normalize both authority layouts before assigning one bit per identity.
    lanes = (
        values
        if values.shape[-1] == hsm_types.NUM_IDENTITIES
        else values.reshape(values.shape[:-2] + (hsm_types.NUM_IDENTITIES,))
    )
    return identity_masks.pack_membership(lanes != 0)


def _initial_hand_ids(
    batch_size: int, topology: game_topology.Topology
) -> jax.Array:
    """Assign the starting Stable Card IDs in player and slot order.

    Create consecutive IDs for the initially dealt cards and reshape them into
    players' hands. Repeat the same ID layout for each independent game in the
    batch.

    Args:
        batch_size: Number B of independent games.
        topology: Static player count P and hand size H.

    Returns:
        int8 IDs shaped [B, P, H]. Each game starts with IDs 0 through P*H-1 in
        player-major, then slot-major order.
    """
    # Number the original deal once and share that layout across games.
    born = topology.num_players * topology.hand_size
    ids = jnp.arange(born, dtype=jnp.int8).reshape(
        topology.num_players, topology.hand_size
    )
    return jnp.broadcast_to(ids, (batch_size,) + ids.shape)


def initialize_state(
    authority_state: object,
    topology: game_topology.Topology,
    route_capacity: int,
) -> hsm_types.HSMState:
    """Create H-group records from a reset game engine state.

    Read literal card knowledge and create one starting variant per player.
    Assign the initial card IDs, allocate empty Good Touch and Route tables, and
    set Early Game true and capacity overflow false.

    Args:
        authority_state: Batched reset authority with player_hands shaped [B, P,
            H, 5, 5] and card_knowledge shaped [B, P, H, 25].
        topology: Static geometry matching the authority player and hand axes.
        route_capacity: Number of fixed Route slots to reserve per game.

    Returns:
        A new HSMState with standard hand IDs, one guarded variant per player,
        empty convention tables, Early Game enabled, and overflow cleared. Call
        only at reset: existing history cannot be reconstructed here.
    """
    # Start from literal knowledge before allocating any convention history.
    batch_size = authority_state.player_hands.shape[0]
    owner_masks = _pack_identities(authority_state.card_knowledge)
    return hsm_types.HSMState(
        hand_card_ids=_initial_hand_ids(batch_size, topology),
        early_game_active=jnp.ones((batch_size,), dtype=jnp.bool_),
        **observer_state.initialize_variants(owner_masks),
        **observer_state.empty_good_touch_facts(batch_size),
        relation_words=identity_relationships.empty_relationships(
            batch_size, topology.num_players
        ),
        **candidate_storage.pack_fields(route_store.empty_routes(
            batch_size, route_capacity, topology.hand_size
        )),
        capacity_overflow=jnp.zeros((batch_size,), dtype=jnp.bool_),
    )


def literal_clued_slots(authority_state: object) -> jax.Array:
    """Find slots that have received a positive color or rank clue.

    Read the color and rank reveal indicators for each hand slot. Return true
    when any indicator is nonzero, without adding information from H-group
    convention meanings.

    Args:
        authority_state: Game engine state for the batch with color and rank
            reveal indicators shaped [B, P, H, 5].

    Returns:
        Boolean [B, P, H] flags, true if any color or rank has been revealed.
    """
    # A positive reveal marks the physical slot without adding convention meaning.
    return jnp.any(
        (authority_state.colors_revealed != 0)
        | (authority_state.ranks_revealed != 0),
        axis=-1,
    )


def _current_hand_facts(
    state: hsm_types.HSMState, authority_state: object
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Read current card knowledge, clue marks, actual cards, and chop.

    Pack the literal knowledge and actual card identities into separate masks.
    Place clue marks at their Stable Card IDs and find the first occupied,
    literally unclued slot in each hand for chop.

    Args:
        state: Batched stable-card registry aligned with authority_state.
        authority_state: Current game engine state before the action with hands
            and literal clues.

    Returns:
        A tuple (owner_domains, gotten, physical, chop). owner_domains and
        physical are uint32 [B, P, H] masks from literal knowledge and actual
        cards. gotten is boolean [B, C] positive-clue membership. chop is [B, P]
        with the lowest occupied literally unclued slot, or H if absent.
    """
    # Keep literal knowledge and actual identities separate as slots become IDs.
    owner_domains = _pack_identities(authority_state.card_knowledge)
    revealed = literal_clued_slots(authority_state)
    gotten = belief_projection.scatter_hand_values(
        state.hand_card_ids, revealed, fill=False
    )
    physical = _pack_identities(authority_state.player_hands)
    chop = hand_geometry.select_chop_slots(state.hand_card_ids, revealed)
    return owner_domains, gotten, physical, chop


def _broadcast_literal_fallbacks(
    beliefs: object, batch_size: int, variant_limit: int
) -> tuple[jax.Array, jax.Array]:
    """Repeat literal card knowledge and trash for every variant.

    Add a variant axis to the stored literal Grounded and Trash masks. Repeat
    the same masks across that axis, including variants whose convention
    meanings are no longer possible.

    Args:
        beliefs: Belief projection with literal_grounded_masks and
            literal_trash_masks shaped [B, P, H].
        batch_size: Number B of games matching those arrays.
        variant_limit: Number V of observer rows to produce.

    Returns:
        A tuple (grounded, trash) of uint32 masks shaped [B, V, P, H], repeating
        the same literal fallback across every variant, including inactive ones.
    """
    # Every interpretation retains the same fallback to public clue knowledge.
    shape = (batch_size, variant_limit) + beliefs.literal_grounded_masks.shape[
        1:
    ]
    grounded = jnp.broadcast_to(beliefs.literal_grounded_masks[:, None], shape)
    trash = jnp.broadcast_to(beliefs.literal_trash_masks[:, None], shape)
    return grounded, trash


def _public_card_counts(
    authority_state: object,
) -> tuple[jax.Array, jax.Array]:
    """Count publicly played and discarded cards.

    Sum completed ranks to get each color's firework height. Sum the discard
    pile and flatten its color and rank axes to get one discarded-copy count for
    each of the 25 identities.

    Args:
        authority_state: Game engine state for the batch with one-hot fireworks
            and discard pile cards on color/rank axes.

    Returns:
        A tuple (fireworks, discards) of int8 counts shaped [B, 5] and [B, 25].
        Firework entries count completed ranks; discard entries count physical
        discarded copies in color-major, then rank-major identity order.
    """
    # Read completed stacks and discarded copies directly from the public board.
    fireworks = jnp.sum(authority_state.fireworks, axis=-1).astype(jnp.int8)
    discards = (
        jnp.sum(authority_state.discard_pile, axis=1)
        .reshape(fireworks.shape[0], hsm_types.NUM_IDENTITIES)
        .astype(jnp.int8)
    )
    return fireworks, discards


def _masked_card_notes(
    notes: hsm_types.CardNoteProjection,
    active: jax.Array,
    literal_active: jax.Array,
) -> hsm_types.CardNoteProjection:
    """Clear card-note fields where their views are not active.

    Keep concrete note masks for selected occupied observers. Keep
    response-ready masks and possible/useful trash comparisons only where both
    observer and subject assignments are possible; replace other entries with
    zero.

    Args:
        notes: Projection whose note masks have shape [B, V, P, H, kinds],
            readiness has [B, V, P, H, 3], and redundancy masks [B, V, P, H].
        active: Boolean [B, V] flags for feasible observer-and-subject frames.
        literal_active: Boolean [B, V] flags for selected occupied observers.

    Returns:
        A new CardNoteProjection. Concrete notes use literal_active; readiness
        and both redundancy fields use active. Masked entries become zero.
    """
    # Clear unusable convention evidence while preserving literal observations.
    return notes.replace(
        lanes=tuple(
            jnp.where(literal_active[..., None, None], lane, 0) for lane in notes.lanes
        ),
        ready_masks=jnp.where(
            active[..., None, None, None], notes.ready_masks, 0
        ),
        redundancy_possible_masks=jnp.where(
            active[..., None, None], notes.redundancy_possible_masks, 0
        ),
        redundancy_useful_masks=jnp.where(
            active[..., None, None], notes.redundancy_useful_masks, 0
        ),
    )


def _variant_belief_fields(
    state: hsm_types.HSMState,
    beliefs: hsm_types.BeliefProjection,
    gotten: jax.Array,
    subject: jax.Array,
    all_outer: bool,
    variant_limit: int,
) -> dict[str, object]:
    """Build the belief fields for the requested observer variants.

    Choose all observers or just the actor's observers, then combine their
    stored and possible-assignment flags. Fill the SafeProjection fields,
    clearing inactive convention results while keeping literal knowledge and
    saved assignments.

    Args:
        state: Batched state supplying observer seats and current hand IDs.
        beliefs: Solved beliefs with leading [B, V] axes and literal fallbacks.
        gotten: Effective clue flags shaped [B, V, C].
        subject: Acting subject seats shaped [B].
        all_outer: Whether to include all observers instead of only the subject.
        variant_limit: Number V of leading observer variants in beliefs.

    Returns:
        SafeProjection field mapping with leading [B, V] axes. Convention fields
        require feasible observer and subject frames; literal fields only
        require a selected occupied observer. Literal fallbacks and grounding
        card assignments remain available even for inactive semantic rows.
    """
    # Select the requested observers before attaching their supported beliefs.
    outer = state.variant_outer[:, :variant_limit]
    selected = all_outer | (outer == subject[:, None])
    live = selected & (beliefs.variant_feasible | beliefs.capacity_overflow)
    active = live & (beliefs.grounding.subject_feasible | beliefs.capacity_overflow)
    literal_active = (outer >= 0) & selected
    literal_grounded, literal_trash = _broadcast_literal_fallbacks(
        beliefs, state.hand_card_ids.shape[0], variant_limit
    )
    return dict(
        outer_observer=outer,
        subject_player=jnp.broadcast_to(subject[:, None], outer.shape),
        variant_index=jnp.broadcast_to(
            jnp.arange(variant_limit, dtype=jnp.int8)[None, :], outer.shape
        ),
        variant_live=live,
        variant_active=active,
        hand_card_ids=jnp.broadcast_to(
            state.hand_card_ids[:, None],
            outer.shape + state.hand_card_ids.shape[1:],
        ),
        observer_identity_masks=jnp.where(
            live[..., None], beliefs.observer_identity_masks, 0
        ),
        subject_identity_masks=jnp.where(
            active[..., None], beliefs.subject_identity_masks, 0
        ),
        grounded_masks=jnp.where(
            literal_active[..., None, None], beliefs.grounded_masks, 0
        ),
        semantic_identity_masks=jnp.where(
            active[..., None, None], beliefs.semantic_identity_masks, 0
        ),
        literal_grounded_masks=literal_grounded,
        literal_trash_masks=literal_trash,
        effective_route_indices=beliefs.effective_route_indices,
        gotten=jnp.where(active[..., None], gotten, False),
        card_notes=_masked_card_notes(beliefs.card_notes, active, literal_active),
        conditional_finesses=beliefs.conditional_finesses,
        grounding=beliefs.grounding,
        observation_masks=beliefs.observation_masks,
    )


def _public_view_fields(
    state: hsm_types.HSMState,
    public_tokens: jax.Array,
    chop: jax.Array,
    public_fireworks: jax.Array,
    public_discards: jax.Array,
    variant_limit: int,
) -> dict[str, jax.Array]:
    """Repeat public board facts and free storage counts across variants.

    Read chop slots, Early Game, tokens, fireworks, discards, and overflow.
    Count unused Route and Good Touch rows, then repeat each game's values for
    all of its requested observer variants.

    Args:
        state: Batched stored H-group state with variant and storage for
            convention records.
        public_tokens: Public clue-token counts shaped [B].
        chop: Current positional chop slots shaped [B, P].
        public_fireworks: Completed-rank counts shaped [B, 5].
        public_discards: Discarded-copy counts shaped [B, 25].
        variant_limit: Number V of leading observer rows to produce.

    Returns:
        SafeProjection public-field mapping with [B, V] leading axes. Hand chop
        adds P, fireworks adds 5, and discards adds 25. Public values and free
        semantic-slot counts repeat across variants without activity masking.
    """
    # Public counters repeat unchanged for each observer interpretation.
    shape = state.variant_outer[:, :variant_limit].shape
    return dict(
        chop_slots=jnp.broadcast_to(
            chop[:, None], shape + (state.hand_card_ids.shape[1],)
        ),
        early_game=jnp.broadcast_to(state.early_game_active[:, None], shape),
        route_slots_available=jnp.broadcast_to(
            jnp.sum(state.route_variant_bits == 0, axis=1)[:, None], shape
        ),
        good_touch_slots_available=jnp.broadcast_to(
            jnp.sum(state.good_touch_variant_bits == 0, axis=1)[:, None], shape
        ),
        capacity_overflow=jnp.broadcast_to(
            state.capacity_overflow[:, None], shape
        ),
        public_fireworks=jnp.broadcast_to(
            public_fireworks[:, None], shape + (5,)
        ),
        public_discards=jnp.broadcast_to(
            public_discards[:, None], shape + (hsm_types.NUM_IDENTITIES,)
        ),
        public_tokens=jnp.broadcast_to(public_tokens[:, None], shape),
    )


def prepare_action_boundary(
    state: hsm_types.HSMState,
    authority_state: object,
    action_ids: jax.Array,
    topology: game_topology.Topology,
) -> _PreparedActionBoundary:
    """Prepare unchanged literal knowledge and requested action geometry.

    Args:
        state: State supplying Stable Card IDs at this engine boundary.
        authority_state: Matching game engine hands, literal clues, and board.
        action_ids: Nonnegative canonical requested IDs shaped [B, A].
        topology: Static player, hand, and action geometry.

    Returns:
        Opaque authority facts reusable while guards, memberships, and observer
        allocation change. Hands, board, literal clues, actor, and requested
        actions must remain unchanged. Pass this record back to projection;
        its physical facts are not convention-visible evidence.
    """
    # Literal solving is local to each game, including a singleton batch.
    return batching.map_games(
        functools.partial(_prepare_action_boundary_one_game, topology=topology),
        state, authority_state, action_ids,
    )


def _prepare_action_boundary_one_game(state, authority_state, action_ids, topology):
    """Prepare literal facts inside the caller's existing independent-game map.

    Args:
        state: One game's convention memory with its singleton game axis.
        authority_state: Matching engine boundary with the same game axis.
        action_ids: Requested canonical actions shaped [1, A].
        topology: Static player, hand, and action geometry.

    Returns:
        Opaque literal and physical facts for this unchanged game boundary.
    """
    # Pack boundary facts once, before considering any convention interpretation.
    owner_domains, owner_gotten, physical, chop = _current_hand_facts(
        state, authority_state
    )
    fireworks, discards = _public_card_counts(authority_state)
    literal = belief_projection.prepare_literal_boundary(
        state, owner_domains, physical,
        copy_grounding.public_copy_capacities(fireworks, discards),
        fireworks, discards,
    )
    subject = jnp.argmax(authority_state.cur_player_idx, axis=1).astype(jnp.int8)
    actions = authority_actions.decode_actions(
        state, authority_state, action_ids, topology
    )
    # A single clue projects its recipient directly; catalogues keep all owners.
    recipient = subject
    if action_ids.shape[1] == 1:
        recipient = jnp.where(
            actions.target_player[:, 0] >= 0,
            actions.target_player[:, 0], subject,
        )
    tokens = jnp.sum(authority_state.info_tokens, axis=1).astype(jnp.int8)
    return _PreparedActionBoundary(
        literal, physical, owner_gotten, chop, fireworks, discards, tokens,
        subject, recipient, actions,
    )


def project_prepared_actions(
    state: hsm_types.HSMState,
    prepared: _PreparedActionBoundary,
    *,
    all_outer: bool = False,
    variant_limit: int = hsm_types.MAX_OBSERVER_VARIANTS,
    prepared_promises: promise_preparation.PreparedPromises | None = None,
) -> tuple[hsm_types.SafeProjection, ActionFacts]:
    """Project current convention interpretations at a prepared boundary.

    Args:
        state: Current guards, memberships, row mapping, and retained meanings.
        prepared: Opaque boundary with unchanged hands, literal clues, board,
            actor, and requested actions from prepare_action_boundary.
        all_outer: Whether to retain every observer or only subject observers.
        variant_limit: Number V of leading stored variants to project.
        prepared_promises: Optional guard-only bank; memberships, cursors,
            contents, hand IDs, row mapping, and variant width must still match.

    Returns:
        Fresh observer-safe views and the unchanged decoded action facts.
    """
    # Ordinary callers keep their existing pair without retaining solver results.
    _, result = project_prepared_actions_with_cache(
        state, prepared, all_outer=all_outer, variant_limit=variant_limit,
        prepared_promises=prepared_promises,
    )
    return result


def project_prepared_actions_with_cache(
    state: hsm_types.HSMState,
    prepared: _PreparedActionBoundary,
    *,
    all_outer: bool = False,
    variant_limit: int = hsm_types.MAX_OBSERVER_VARIANTS,
    prepared_promises: promise_preparation.PreparedPromises | None = None,
    query_cache=None,
    project_observer_finesses: bool = False,
):
    """Project current convention interpretations at a prepared boundary.

    Args:
        state: Current guards, memberships, row mapping, and retained meanings.
        prepared: Opaque boundary with unchanged hands, literal clues, board,
            actor, and requested actions from prepare_action_boundary.
        all_outer: Whether to retain every observer or only subject observers.
        variant_limit: Number V of leading stored variants to project.
        prepared_promises: Optional guard-only bank; memberships, cursors,
            contents, hand IDs, row mapping, and variant width must still match.
        query_cache: Complete previous owner queries at this unchanged boundary.
        project_observer_finesses: Whether to retain observer certainty for reports.

    Returns:
        Updated owner-query cache and the existing (views, action facts) pair.
    """
    # Observer selection and cache evidence belong to their own mapped game.
    observers = jnp.broadcast_to(
        all_outer, state.variant_outer[:, :variant_limit].shape
    )
    operation = functools.partial(
        _project_prepared_actions_one_game_with_cache,
        variant_limit=variant_limit,
        project_observer_finesses=project_observer_finesses,
    )
    cache, (views, actions) = batching.map_games(
        operation, state, prepared, observers, prepared_promises, query_cache,
    )
    return cache, (_restore_query_coordinates(views), actions)


def _project_prepared_actions_one_game_with_cache(
    state, prepared, all_outer=False, prepared_promises=None, query_cache=None,
    *, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    project_observer_finesses=False,
):
    """Project one game's current meanings inside its owning outer map.

    Args:
        state: One game's current convention bank.
        prepared: Matching unchanged literal and physical boundary.
        all_outer: Scalar or [1, V] observer selection flags.
        prepared_promises: Optional matching guard-independent promise bank.
        query_cache: Optional complete owner proofs for this game.
        variant_limit: Static number of observer rows to project.
        project_observer_finesses: Whether the report needs observer certainty.

    Returns:
        Updated cache and observer-safe views with their decoded actions.
    """
    # Literal assignments are reusable, but semantic support belongs to state.
    query_cache, beliefs = belief_projection.project_prepared_beliefs_with_cache(
        state, prepared.literal, prepared.physical, prepared.subject,
        prepared.recipient, variant_limit,
        prepared_promises=prepared_promises, query_cache=query_cache,
        project_observer_finesses=project_observer_finesses,
    )
    # Clue calculations use the same owner support as the projected meanings.
    gotten = route_state.effective_gotten(
        state, prepared.owner_gotten,
        beliefs.card_notes.lanes[int(hsm_types.CardNoteKind.FINESSE)],
    )
    views = hsm_types.SafeProjection(
        **_variant_belief_fields(
            state, beliefs, gotten, prepared.subject, all_outer, variant_limit
        ),
        **_public_view_fields(
            state,
            prepared.tokens,
            prepared.chop,
            prepared.fireworks,
            prepared.discards,
            variant_limit,
        ),
    ).replace(
        capacity_overflow=beliefs.capacity_overflow | state.capacity_overflow[:, None]
    )
    return query_cache, (views, prepared.actions)


def _restore_query_coordinates(views):
    """Restore global game indices after independently mapping each projection.

    Args:
        views: Combined observer-safe projections from the outer game map.

    Returns:
        Views whose later restricted queries index the original combined bank.
    """
    # Later restricted queries index the combined bank, not each local game zero.
    coordinates = jnp.stack(
        jnp.indices(views.variant_active.shape, dtype=jnp.int32), axis=-1
    )
    return views.replace(grounding=views.grounding.replace(
        query_coordinates=coordinates
    ))


def project_safe_actions(
    state: hsm_types.HSMState,
    authority_state: object,
    action_ids: jax.Array,
    topology: game_topology.Topology,
    *,
    all_outer: bool = False,
    variant_limit: int = hsm_types.MAX_OBSERVER_VARIANTS,
    prepared_promises: promise_preparation.PreparedPromises | None = None,
) -> tuple[hsm_types.SafeProjection, ActionFacts]:
    """Read safe player views and public facts for candidate actions.

    Decode the action IDs and identify the current actor. For a single clue,
    prepare its recipient's assignment directly; otherwise prepare the actor's
    assignment and keep the owner table for later recipient selection.

    Args:
        state: Batched stored H-group state aligned with the game engine state
            before the action.
        authority_state: Current raw game engine state for B games.
        action_ids: Nonnegative canonical requested IDs shaped [B, A].
        topology: Static player, hand, and action geometry.
        all_outer: Whether to retain all outer observers; the default keeps only
            variants whose observer is the acting subject.
        variant_limit: Number V of leading stored variants to project.
        prepared_promises: Optional constraints prepared for this exact state.

    Returns:
        A tuple (views, actions). views has leading [B, V] axes, independent of
        action width; actions has leading [B, A] axes. A single clue prepares
        its recipient card assignment directly; wider catalogues prepare the
        subject card assignment and retain the saved owner assignments for later
        recipient selection. Neither result applies legality supplied by the
        game engine to the requested actions.
    """
    # Prepare and project complete games together so no internal loop owns B.
    observers = jnp.broadcast_to(
        all_outer, state.variant_outer[:, :variant_limit].shape
    )
    operation = functools.partial(
        _project_safe_actions_one_game, topology=topology, variant_limit=variant_limit,
    )
    views, actions = batching.map_games(
        operation, state, authority_state, action_ids, observers, prepared_promises,
    )
    return _restore_query_coordinates(views), actions


def _project_safe_actions_one_game(
    state, authority_state, action_ids, all_outer, prepared_promises, *,
    topology, variant_limit,
):
    """Prepare and project one game without adding another game map.

    Args:
        state: Current convention memory for one game.
        authority_state: Matching engine boundary.
        action_ids: Requested actions with their singleton game axis.
        all_outer: Observer selection flags for this game.
        prepared_promises: Optional unchanged promise bank for this game.
        topology: Static player, hand, and action geometry.
        variant_limit: Number of stored observer rows to project.

    Returns:
        Observer-safe current views and decoded action facts.
    """
    # Preparation and semantic projection share this one game's unchanged facts.
    prepared = _prepare_action_boundary_one_game(
        state, authority_state, action_ids, topology,
    )
    _, result = _project_prepared_actions_one_game_with_cache(
        state, prepared, all_outer, prepared_promises, variant_limit=variant_limit,
    )
    return result


def alternative_action_facts(
    state: hsm_types.HSMState,
    authority_state: object,
    topology: game_topology.Topology,
) -> tuple[jax.Array, ActionFacts, jax.Array]:
    """List legal play and clue alternatives in the current game.

    Decode every play and clue ID. Allow plays on occupied slots and clues that
    have a token and touch an occupied card, then disable every action in
    terminal games.

    Args:
        state: Batched state supplying current Stable Card IDs.
        authority_state: Authority boundary supplying hands, tokens, and
            terminal flags; it must align with state.
        topology: Static game and action geometry.

    Returns:
        A tuple (ids, facts, legal). ids is [B, A] and covers all plays and
        clues, excluding discards and no-op. facts is the matching ActionFacts.
        legal is boolean [B, A]: plays require an occupied slot; clues require a
        token and an occupied touched card. Terminal games have no legal rows.
    """
    # Enumerate the fixed public action layout and apply its authority constraints.
    ids = jnp.arange(
        topology.hand_size, topology.noop_action_id, dtype=jnp.int32
    )
    ids = jnp.broadcast_to(ids, (state.hand_card_ids.shape[0], ids.shape[0]))
    actions = authority_actions.decode_actions(
        state, authority_state, ids, topology
    )
    is_play = actions.action_kind == int(hsm_types.ActionKind.PLAY)
    touched = actions.touched_slots & (actions.target_card_ids >= 0)
    tokens = jnp.sum(authority_state.info_tokens, axis=-1) > 0
    legal = jnp.where(
        is_play,
        actions.card_id >= 0,
        tokens[:, None] & jnp.any(touched, axis=-1),
    )
    return ids, actions, legal & ~authority_state.terminal[:, None]


def _advance_hand_ids(
    state: hsm_types.HSMState,
    actor: jax.Array,
    slot: jax.Array,
    drawn_card_id: jax.Array,
    apply: jax.Array,
) -> jax.Array:
    """Remove a selected hand ID and put any draw in the next free slot.

    Shift cards after the removed slot one position left and clear the final
    slot. If a card was drawn, place its new ID in the first empty slot. Apply
    the updated hand only to the selected actor in accepted games.

    Args:
        state: Batched state containing pre-removal hand IDs [B, P, H].
        actor: Acting seats shaped [B].
        slot: Removed hand slots shaped [B], valid wherever apply is true.
        drawn_card_id: New Stable Card IDs shaped [B], or -1 without a draw.
        apply: Boolean [B] flags selecting accepted card-removal lanes.

    Returns:
        New hand IDs shaped [B, P, H]. Applied hands shift left after the
        removed slot and place any draw in the first resulting empty slot. Other
        hands and games retain their registry values.
    """
    # Close the removed slot first so a new draw receives its own stable ID.
    batch = jnp.arange(state.hand_card_ids.shape[0], dtype=jnp.int32)
    row = state.hand_card_ids[batch, actor]
    hand_size = row.shape[1]
    slots = jnp.arange(hand_size, dtype=jnp.int32)
    sources = jnp.minimum(
        jnp.where(slots[None, :] < slot[:, None], slots, slots + 1),
        hand_size - 1,
    )
    compacted = jnp.take_along_axis(row, sources, axis=1)
    compacted = compacted.at[:, -1].set(-1)
    draw_slot = jnp.clip(jnp.sum(compacted >= 0, axis=1), 0, hand_size - 1)
    compacted = compacted.at[batch, draw_slot].set(
        jnp.where(
            drawn_card_id >= 0, drawn_card_id, compacted[batch, draw_slot]
        )
    )
    owner = jnp.arange(state.hand_card_ids.shape[1])[None, :] == actor[:, None]
    return jnp.where(
        apply[:, None, None] & owner[:, :, None],
        compacted[:, None, :],
        state.hand_card_ids,
    )


def _removed_card_facts(
    state: hsm_types.HSMState,
    authority_before: object,
    actor: jax.Array,
    slot: jax.Array,
    card_action: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Read the selected card's ID, revealed identity, and clue status.

    Find the selected slot in the actor's old hand and read its physical
    identity and positive clue marks. Return absent card and identity values for
    actions that neither play nor discard a card.

    Args:
        state: Batched pre-removal stable-card registry.
        authority_before: Raw game engine state before the action before the
            selected action.
        actor: Acting seats shaped [B].
        slot: Selected pre-removal hand slots shaped [B], clipped for gathering.
        card_action: Boolean play-or-discard flags shaped [B].

    Returns:
        A tuple (removed_id, revealed_identity, selected_clued), each [B]. The
        first two are int8 and become -1 for non-card actions. The boolean clue
        flag is gathered even for non-card actions and must be enabled by the
        caller. These facts are not masked by transition acceptance.
    """
    # Read the old hand before compaction changes the selected card position.
    batch = jnp.arange(actor.shape[0], dtype=jnp.int32)
    selected_slot = jnp.clip(slot, 0, state.hand_card_ids.shape[-1] - 1)
    removed_id = state.hand_card_ids[batch, actor, selected_slot]
    physical = authority_before.player_hands[batch, actor, selected_slot]
    revealed = jnp.argmax(
        physical.reshape(physical.shape[0], hsm_types.NUM_IDENTITIES), axis=1
    )
    selected_clued = literal_clued_slots(authority_before)[
        batch, actor, selected_slot
    ]
    return (
        jnp.where(card_action, removed_id, -1).astype(jnp.int8),
        jnp.where(card_action, revealed, -1).astype(jnp.int8),
        selected_clued,
    )


def _transition_hand_ids(
    state: hsm_types.HSMState,
    authority_before: object,
    authority_after: object,
    actor: jax.Array,
    slot: jax.Array,
    accepted_card_action: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Update hand IDs when a real action removes and draws cards.

    Compare the before and after dealt-card counts to detect a draw and assign
    its Stable Card ID. Pass that ID and the removed slot to the hand updater,
    applying changes only to accepted card actions.

    Args:
        state: Batched pre-transition hand registry.
        authority_before: Authority before the real step, including dealt count.
        authority_after: Authority after that same step, including dealt count.
        actor: Acting seats shaped [B].
        slot: Removed pre-transition slots shaped [B].
        accepted_card_action: Boolean [B] flags controlling registry
            advancement.

    Returns:
        A tuple (next_hands, drawn_id), shaped [B, P, H] and [B]. A dealt-count
        increase gives the previous dealt count as the draw's Stable Card ID;
        otherwise drawn_id is -1. Only next_hands is applied only where accepted
        is true here.
    """
    # A larger dealt count identifies a new physical card independently of slots.
    drew = authority_after.num_cards_dealt > authority_before.num_cards_dealt
    drawn = jnp.where(drew, authority_before.num_cards_dealt, -1).astype(
        jnp.int8
    )
    next_hands = _advance_hand_ids(
        state, actor, slot, drawn, accepted_card_action
    )
    return next_hands, drawn


def _selected_card_action(
    selected_action_ids: jax.Array, topology: game_topology.Topology
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Identify selected plays and discards and their hand slots.

    Compare each ID with the discard and play ranges determined by hand size.
    Subtract the play offset for play IDs and return the action flags with the
    resulting slot values.

    Args:
        selected_action_ids: Nonnegative canonical action IDs shaped [B].
        topology: Static hand size and authority action geometry.

    Returns:
        A tuple (is_discard, is_play, slot), each [B]. Flags are boolean and
        slots int32. Non-card actions retain their action ID as a placeholder
        slot; callers must gate its use with the class flags.
    """
    # Only play and discard ranges select a removable hand position.
    is_discard = selected_action_ids < topology.hand_size
    is_play = (selected_action_ids >= topology.hand_size) & (
        selected_action_ids < 2 * topology.hand_size
    )
    slot = jnp.where(
        is_play, selected_action_ids - topology.hand_size, selected_action_ids
    ).astype(jnp.int32)
    return is_discard, is_play, slot


def project_public_transition(
    state: hsm_types.HSMState,
    authority_before: object,
    authority_after: object,
    selected_action_ids: jax.Array,
    accepted: jax.Array,
    topology: game_topology.Topology,
) -> hsm_types.PublicTransition:
    """Read the public result of a real selected action.

    Find the actor and removed card, update Stable Card IDs for any draw, and
    read the new public board. Compare scores to detect a successful play and
    clue marks to detect an accepted unclued discard, then return all public
    transition facts.

    Args:
        state: Batched stored H-group state aligned with authority_before.
        authority_before: Raw authority immediately before the selected step.
        authority_after: Raw authority after that same step, before any reset.
        selected_action_ids: Nonnegative canonical selected IDs shaped [B].
        accepted: Boolean [B] flags identifying accepted environment actions.
        topology: Static geometry matching both authority boundaries.

    Returns:
        PublicTransition with [B] event fields, next hand IDs [B, P, H], owner
        knowledge [B, P, H], fireworks [B, 5], and discards [B, 25]. Registry
        changes and discarded_unclued are applied only where accepted is true.
        Removal identities, draw IDs, and play-success observations still
        require callers to honor accepted. No state is mutated and no convention
        meaning is inferred.
    """
    # Read the selected action against the old hand, then expose its public result.
    actor = jnp.argmax(authority_before.cur_player_idx, axis=1).astype(
        jnp.int32
    )
    is_discard, is_play, slot = _selected_card_action(
        selected_action_ids, topology
    )
    card_action = is_discard | is_play
    removed_id, revealed, selected_clued = _removed_card_facts(
        state, authority_before, actor, slot, card_action
    )
    next_hands, drawn = _transition_hand_ids(
        state,
        authority_before,
        authority_after,
        actor,
        slot,
        accepted & card_action,
    )
    before_score = jnp.sum(authority_before.fireworks, axis=(1, 2))
    after_score = jnp.sum(authority_after.fireworks, axis=(1, 2))
    fireworks, discards = _public_card_counts(authority_after)
    removed_unclued = (slot >= 0) & (removed_id >= 0) & ~selected_clued
    discarded_unclued = accepted & is_discard & removed_unclued
    return hsm_types.PublicTransition(
        accepted,
        jnp.argmax(authority_after.cur_player_idx, axis=1).astype(jnp.int8),
        next_hands,
        _pack_identities(authority_after.card_knowledge),
        removed_id,
        jnp.where(card_action, slot, -1).astype(jnp.int8),
        fireworks,
        discards,
        jnp.sum(authority_after.info_tokens, axis=1).astype(jnp.int8),
        authority_after.terminal,
        revealed,
        is_play & (after_score > before_score),
        drawn,
        discarded_unclued,
        _pack_identities(authority_before.card_knowledge),
    )
