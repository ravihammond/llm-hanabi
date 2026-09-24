# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Update stored Routes after a player acts.

Use the played or discarded card and the new firework heights to move Routes
forward. Try the next Prompt candidate when allowed, remove meanings that ended
in an observer's view, and clear Routes whose cards are no longer available.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rl.conventions.h_group import conditional_finesse
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import play_semantics
from rl.conventions.h_group import route_state
from rl.conventions.h_group import route_store


def _fulfilled_prerequisites(
    state: hsm_types.HSMState, fireworks: jax.Array
) -> jax.Array:
    """Check which required identities have already been played.

    Read the identity set for each required step and compare its ranks with the
    firework heights. Mark a step complete only when it has an identity and
    every allowed identity is already on its stack.

    Args:
        state: Batched state with uint32 prerequisite masks shaped [B, R, K].
        fireworks: Public completed-card counts shaped [B, 5], one per color.

    Returns:
        Boolean [B, R, K] flags. A nonempty prerequisite is fulfilled only when
        every identity allowed by its mask has already been played.
    """
    # Match each prerequisite against publicly completed ranks.
    masks = state.route_prerequisite_identity_masks
    supported = (masks[..., None] & hsm_types.IDENTITY_BITS) != 0
    heights = fireworks[:, None, None, hsm_types.IDENTITY_COLORS]
    complete = heights > hsm_types.IDENTITY_RANKS[None, None, None, :]
    return (masks != 0) & jnp.all(~supported | complete, axis=3)


def _public_cursor(
    state: hsm_types.HSMState, fireworks: jax.Array
) -> jax.Array:
    """Find the first required play still missing from each Route.

    Check the required steps against the current fireworks. Choose the first
    unfinished step, or the Route's step count when every required play is
    complete.

    Args:
        state: Batched state containing prerequisite masks and counts.
        fireworks: Public completed-card counts shaped [B, 5].

    Returns:
        int8 cursors shaped [B, R]. A fully fulfilled Route receives its
        prerequisite_count; Route activity and previous cursors are not gates.
    """
    # Stop at the first prerequisite that public fireworks have not met.
    positions = jnp.arange(hsm_types.MAX_PREREQUISITES, dtype=jnp.int8)
    required = positions < state.route_prerequisite_count[..., None]
    pending = required & ~_fulfilled_prerequisites(state, fireworks)
    first = jnp.min(
        jnp.where(pending, positions, hsm_types.MAX_PREREQUISITES), axis=2
    )
    return jnp.minimum(first, state.route_prerequisite_count).astype(jnp.int8)


def _required_identity(state: hsm_types.HSMState) -> jax.Array:
    """Read the required identity at each Route's current step.

    Use each stored Route cursor to select its current required-identity entry.
    Clamp the cursor to the stored step range before looking up the identity
    bits.

    Args:
        state: Batched state containing prerequisite masks and Route cursors.

    Returns:
        uint32 masks shaped [B, R], gathered after clipping cursors to [0, K).
        Completed and inactive Routes are not masked; callers gate their use.
    """
    # Read the identity at the current stored stage.
    cursor = jnp.clip(
        state.route_cursor.astype(jnp.int32),
        0,
        hsm_types.MAX_PREREQUISITES - 1,
    )
    return jnp.take_along_axis(
        state.route_prerequisite_identity_masks, cursor[..., None], axis=2, mode="clip"
    )[..., 0]


def _candidate_progress(
    state: hsm_types.HSMState,
    routes: route_state.CurrentRoutes,
    applicable: jax.Array,
    selected: jax.Array,
    transition: hsm_types.PublicTransition,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Move a wrong successful Prompt to its next candidate.

    Compare the revealed identity with the identity required by the Route. When
    the expected Prompt card was played successfully but was the wrong identity,
    advance its candidate index if another candidate remains. Return the updated
    indices and the match flags.

    Args:
        state: Batched state with pre-transition candidate indices and cursors.
        routes: Current prescriptions with fields shaped [B, R].
        applicable: Boolean [B, R] flags for accepted actions by Route owners.
        selected: Boolean [B, R] flags for playing each prescribed candidate.
        transition: Public event with revealed identities and play success [B].

    Returns:
        A tuple (advance, indices, matches). advance is boolean [B, R] and
        requires another retained Prompt candidate after the successful wrong
        play. indices is int8 [B, R, K] with only those current stages advanced.
        matches is boolean [B, R], comparing the reveal to the required mask,
        without applicability masking. No state is changed here.
    """
    # Only a successful wrong Prompt can try another candidate.
    safe_identity = jnp.clip(
        transition.revealed_identity.astype(jnp.int32),
        0,
        hsm_types.NUM_IDENTITIES - 1,
    )
    revealed_bit = jnp.left_shift(jnp.uint32(1), safe_identity)
    matches = (_required_identity(state) & revealed_bit[:, None]) != 0
    prompt = routes.kind == int(hsm_types.RouteKind.PROMPT)
    wrong = (
        applicable & selected & prompt & transition.play_successful[:, None]
    )
    wrong &= ~matches
    cursor = jnp.clip(
        state.route_cursor.astype(jnp.int32),
        0,
        hsm_types.MAX_PREREQUISITES - 1,
    )
    index = jnp.take_along_axis(
        state.route_candidate_indices, cursor[..., None], axis=2, mode="clip"
    )[..., 0]
    count = jnp.take_along_axis(
        state.route_candidate_counts, cursor[..., None], axis=2, mode="clip"
    )[..., 0]
    advance = wrong & (index + 1 < count)
    positions = jnp.arange(hsm_types.MAX_PREREQUISITES, dtype=jnp.int32)
    update = advance[..., None] & (positions == cursor[..., None])
    indices = jnp.where(
        update,
        state.route_candidate_indices + jnp.int8(1),
        state.route_candidate_indices,
    )
    return advance, indices.astype(jnp.int8), matches


def _ended_routes(
    kind: jax.Array,
    focus_selected: jax.Array,
    applicable: jax.Array,
    selected: jax.Array,
    candidate_advance: jax.Array,
    matches: jax.Array,
    play_successful: jax.Array,
) -> jax.Array:
    """Check which Routes end because of the selected action.

    End a Save when its focus is used and a direct Play when its focus is
    played. End a connection after a failed play, a wrong Finesse, or a wrong
    Prompt with no next candidate. Acting elsewhere defers a surviving Prompt
    or Finesse without ending its connection.

    Args:
        kind: Current Route kinds, broadcastable to applicable.shape.
        focus_selected: Flags that the selected card is the Route focus.
        applicable: Boolean flags for accepted actions by prescription owners,
            shaped [B, R] or [B, V, R].
        selected: Flags that the action plays the prescribed candidate.
        candidate_advance: Flags that a wrong Prompt can try another candidate.
        matches: Flags that the revealed identity meets the prescription.
        play_successful: Public success flags broadcastable to applicable.shape.

    Returns:
        Boolean endings with applicable.shape. Applicable focus removals end
        Saves; selected focus plays end direct Plays. Failed or exhausted
        connections end. Unrelated actions leave surviving connections intact.
        All argument flags broadcast to the same shape.
    """
    # End only meanings fulfilled or invalidated by the selected card itself.
    connection = kind >= int(hsm_types.RouteKind.PROMPT)
    selected_save = (
        applicable & (kind == int(hsm_types.RouteKind.SAVE)) & focus_selected
    )
    direct = (
        applicable
        & (kind == int(hsm_types.RouteKind.PLAY))
        & selected
        & focus_selected
    )
    bad_connection = (
        applicable
        & connection
        & selected
        & (
            ~play_successful
            | ((kind == int(hsm_types.RouteKind.FINESSE)) & ~matches)
            | (
                (kind == int(hsm_types.RouteKind.PROMPT))
                & ~matches
                & ~candidate_advance
            )
        )
    )
    # Acting elsewhere leaves the connection available for a later turn.
    return selected_save | direct | bad_connection


def advance_route_lifecycle(
    state: hsm_types.HSMState,
    actor: jax.Array,
    action_kind: jax.Array,
    card_id: jax.Array,
    transition: hsm_types.PublicTransition,
    effective_indices: jax.Array | None = None,
    variant_active: jax.Array | None = None,
    response: play_semantics.ResponsePriority | None = None,
) -> hsm_types.HSMState:
    """Advance or remove Routes after the current public action.

    Use observer-specific candidate choices when they are supplied. Otherwise
    read each Route's current card, check whether its owner played it, and try
    the next Prompt candidate when needed. Move surviving Routes to their first
    missing rank and clear the Routes that ended.

    Args:
        state: Batched state with hand IDs and Routes before the public event.
        actor: Acting seats shaped [B].
        action_kind: Canonical ActionKind values shaped [B].
        card_id: Selected Stable Card IDs shaped [B], or -1 for clues.
        transition: Public transition with acceptance and post-action fireworks.
        effective_indices: Optional supported candidate indices shaped [B, V,
            R].
            Supply together with variant_active for observer-specific updates.
        variant_active: Optional boolean feasible-observer flags shaped [B, V].
        response: Shared [B, V] priority for observer-specific advancement.

    Returns:
        A new state with candidate progress, public prerequisite cursors, and
        resolved memberships updated. With both optional arrays, each variant
        uses its supported candidate and unprojectable owner-acted memberships
        are removed. Otherwise stored candidates govern whole-Route endings.
        Empty Routes are reclaimed; the hand registry is unchanged.
    """
    if effective_indices is not None and variant_active is not None:
        # Advance conditional waiting without releasing established duties.
        if response is not None:
            state = conditional_finesse.advance_waiting(
                state,
                actor,
                transition.accepted,
                response.required_finesse_card_ids,
                variant_active,
            )
        return _advance_variant_routes(
            state,
            actor,
            action_kind,
            card_id,
            transition,
            effective_indices,
            variant_active,
        )

    return _advance_stored_routes(
        state, actor, action_kind, card_id, transition
    )


def _advance_stored_routes(
    state: hsm_types.HSMState,
    actor: jax.Array,
    action_kind: jax.Array,
    card_id: jax.Array,
    transition: hsm_types.PublicTransition,
) -> hsm_types.HSMState:
    """Advance stored candidates when no observer projection was supplied.

    Args:
        state: Batched Route state before the public action.
        actor: Acting seats shaped [B].
        action_kind: Canonical action kinds shaped [B].
        card_id: Selected stable IDs shaped [B], or -1 for clues.
        transition: Accepted public event and resulting fireworks.

    Returns:
        State with stored candidate progress and completed Route stages.
    """
    # Resolve the recorded cards through the same public-event rules.
    zero_variant = jnp.zeros((state.hand_card_ids.shape[0],), dtype=jnp.int32)
    routes = route_state.current_routes(state, zero_variant)
    active = state.route_variant_bits != 0
    applicable = (
        active
        & transition.accepted[:, None]
        & (routes.owner == actor[:, None])
    )
    selected = (action_kind[:, None] == int(hsm_types.ActionKind.PLAY)) & (
        routes.candidate_card_id == card_id[:, None]
    )
    advance, indices, matches = _candidate_progress(
        state, routes, applicable, selected, transition
    )
    ended = _ended_routes(
        routes.kind,
        state.route_focus_card_id == card_id[:, None],
        applicable,
        selected,
        advance,
        matches,
        transition.play_successful[:, None],
    )
    cursor = _public_cursor(state, transition.public_fireworks)
    cursor = jnp.where(active & ~ended, cursor, state.route_cursor)
    changed = state.replace(
        route_candidate_indices=indices, route_cursor=cursor
    )
    return route_store.clear_route_rows(changed, ended)


def _effective_candidate_cards(
    state: hsm_types.HSMState, effective_indices: jax.Array
) -> jax.Array:
    """Read the current Route card for each observer interpretation.

    Take the candidate list at each Route's current required step and select the
    index chosen in each observer view. Use the focus card instead when the
    Route has no required steps left.

    Args:
        state: Batched state containing candidate lists, cursors, and focuses.
        effective_indices: Candidate indices shaped [B, V, R], clipped to the
            candidate axis before gathering.

    Returns:
        Stable Card IDs shaped [B, V, R]. Pending Routes use the effective
        candidate of their current stage; completed Routes use the focus.
        Route membership and feasibility are not masked here.
    """
    # Read each interpretation's supported current card by stable ID.
    cursor = jnp.clip(
        state.route_cursor.astype(jnp.int32),
        0,
        hsm_types.MAX_PREREQUISITES - 1,
    )
    candidates = jnp.take_along_axis(
        state.route_candidate_card_ids, cursor[..., None, None], axis=2, mode="clip"
    )[..., 0, :]
    candidates = jnp.broadcast_to(
        candidates[:, None], effective_indices.shape + (candidates.shape[2],)
    )
    selected = jnp.take_along_axis(
        candidates,
        jnp.clip(effective_indices, 0, candidates.shape[3] - 1)[..., None],
        axis=3, mode="clip",
    )[..., 0]
    pending = state.route_cursor < state.route_prerequisite_count
    return jnp.where(
        pending[:, None], selected, state.route_focus_card_id[:, None]
    )


def _variant_route_events(
    state: hsm_types.HSMState,
    routes: route_state.CurrentRoutes,
    applicable: jax.Array,
    action_kind: jax.Array,
    card_id: jax.Array,
    transition: hsm_types.PublicTransition,
    effective_indices: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Check Prompt progress and Route endings in each observer view.

    Compare the played card with each view's chosen Route candidate and compare
    its revealed identity with the required identity. Mark successful wrong
    Prompts that have another candidate, then check which Routes end under the
    same event.

    Args:
        state: Batched state with pre-transition Route candidates and cursors.
        routes: Current prescriptions shaped [B, R], before variant masking.
        applicable: Boolean accepted owner-action flags shaped [B, V, R].
        action_kind: Canonical ActionKind values shaped [B].
        card_id: Selected Stable Card IDs shaped [B], or -1 for clues.
        transition: Public event containing revealed identities and play
            success.
        effective_indices: Supported current candidate indices shaped [B, V, R].

    Returns:
        A tuple (advance, ended) of boolean [B, V, R] masks. advance identifies
        successful wrong Prompt plays with another candidate; ended identifies
        resolved or invalidated memberships. State is unchanged.
    """
    # Compare the actual play with the observer's retained instruction.
    selected = (
        action_kind[:, None, None] == int(hsm_types.ActionKind.PLAY)
    ) & (
        _effective_candidate_cards(state, effective_indices)
        == card_id[:, None, None]
    )
    safe_identity = jnp.clip(
        transition.revealed_identity.astype(jnp.int32),
        0,
        hsm_types.NUM_IDENTITIES - 1,
    )
    revealed = jnp.left_shift(jnp.uint32(1), safe_identity.astype(jnp.uint32))
    matches = (routes.identity_mask[:, None] & revealed[:, None, None]) != 0
    prompt = routes.kind[:, None] == int(hsm_types.RouteKind.PROMPT)
    wrong = (
        applicable
        & selected
        & prompt
        & transition.play_successful[:, None, None]
    )
    count = jnp.take_along_axis(
        state.route_candidate_counts,
        jnp.clip(state.route_cursor, 0, hsm_types.MAX_PREREQUISITES - 1)[
            ..., None
        ],
        axis=2, mode="clip",
    )[..., 0]
    advance = wrong & ~matches & (effective_indices + 1 < count[:, None])
    ended = _ended_routes(
        routes.kind[:, None],
        state.route_focus_card_id[:, None] == card_id[:, None, None],
        applicable,
        selected,
        advance,
        matches,
        transition.play_successful[:, None, None],
    )
    return advance, ended


def _advance_candidate_indices(
    state: hsm_types.HSMState,
    advance: jax.Array,
    effective_indices: jax.Array,
) -> jax.Array:
    """Keep the furthest candidate index reached by any member view.

    Find the largest next-candidate index among views that advanced a Route.
    Update only that Route's current required step, keeping its stored index
    when no view advances it and never moving an index backward.

    Args:
        state: Batched state containing stored [B, R, K] candidate indices.
        advance: Boolean [B, V, R] flags selecting advancing memberships.
        effective_indices: Current supported indices shaped [B, V, R].

    Returns:
        int8 indices shaped [B, R, K]. Each advancing Route's current stage gets
        the maximum of its stored index and every advancing effective index
        plus one; other stages and Routes keep their existing indices.
    """
    # Keep shared candidate progress monotonic across surviving memberships.
    next_index = jnp.max(
        jnp.where(advance, effective_indices + 1, jnp.int8(0)), axis=1
    )
    cursor = jnp.clip(
        state.route_cursor.astype(jnp.int32),
        0,
        hsm_types.MAX_PREREQUISITES - 1,
    )
    positions = jnp.arange(hsm_types.MAX_PREREQUISITES, dtype=jnp.int32)
    update = jnp.any(advance, axis=1)[..., None] & (
        positions == cursor[..., None]
    )
    return jnp.where(
        update,
        jnp.maximum(state.route_candidate_indices, next_index[..., None]),
        state.route_candidate_indices,
    ).astype(jnp.int8)


def _finish_variant_routes(
    changed: hsm_types.HSMState,
    route_bits: jax.Array,
    transition: hsm_types.PublicTransition,
) -> hsm_types.HSMState:
    """Update surviving Route steps and clear unused Route records.

    Find the first required play still missing from the fireworks. Set that
    cursor on Routes that still belong to an observer view, then clear every
    Route with no remaining memberships.

    Args:
        changed: Batched state after candidate and membership updates.
        route_bits: Updated membership bitsets shaped [B, R], already installed
            in changed.
        transition: Public event containing post-action fireworks [B, 5].

    Returns:
        A new state with live Route cursors recomputed from fireworks and
        zero-membership Routes restored to canonical empty storage.
    """
    # Advance live routes from public fireworks before reclaiming empty rows.
    public_cursor = _public_cursor(changed, transition.public_fireworks)
    changed = changed.replace(
        route_cursor=jnp.where(
            route_bits != 0, public_cursor, changed.route_cursor
        )
    )
    return route_store.clear_route_rows(changed, route_bits == 0)


def _advance_variant_routes(
    state: hsm_types.HSMState,
    actor: jax.Array,
    action_kind: jax.Array,
    card_id: jax.Array,
    transition: hsm_types.PublicTransition,
    effective_indices: jax.Array,
    variant_active: jax.Array,
) -> hsm_types.HSMState:
    """Apply the public action to each observer's Route meanings.

    Find the member views whose Route owner acted and check their chosen
    candidates. Remove Route memberships where the meaning ended or the acting
    owner's view could not be used. Keep candidate progress from surviving
    checks, update the public steps, and clear unused Routes.

    Args:
        state: Batched state with Routes and pre-transition hand IDs.
        actor: Acting seats shaped [B].
        action_kind: Canonical ActionKind values shaped [B].
        card_id: Selected Stable Card IDs shaped [B], or -1 for clues.
        transition: Public event with acceptance, reveals, and post-action
            board.
        effective_indices: Supported current candidate indices shaped [B, V, R].
        variant_active: Boolean observer-feasibility flags shaped [B, V].

    Returns:
        A new state with ended and unprojectable owner-acted memberships
        removed, shared candidate indices advanced to the furthest supported
        successor, and cursors advanced from public fireworks. Empty Routes
        are reclaimed; unrelated memberships remain.
    """
    # Match the public action against each applicable observer membership.
    variants = jnp.arange(effective_indices.shape[1], dtype=jnp.uint32)
    bits = jnp.left_shift(jnp.uint32(1), variants)
    membership = (state.route_variant_bits[:, None] & bits[None, :, None]) != 0
    routes = route_state.current_routes(
        state, jnp.zeros((state.hand_card_ids.shape[0],), dtype=jnp.int32)
    )
    owner_acted = (
        membership
        & transition.accepted[:, None, None]
        & (routes.owner[:, None] == actor[:, None, None])
    )
    applicable = owner_acted & variant_active[..., None]
    advance, ended = _variant_route_events(
        state,
        routes,
        applicable,
        action_kind,
        card_id,
        transition,
        effective_indices,
    )
    unprojectable = owner_acted & ~variant_active[..., None]
    removed_bits = mask_reductions.union(
        jnp.where(ended | unprojectable, bits[None, :, None], jnp.uint32(0)),
        axis=1,
    )
    route_bits = state.route_variant_bits & ~removed_bits
    changed = state.replace(
        route_variant_bits=route_bits,
        route_candidate_indices=_advance_candidate_indices(
            state, advance, effective_indices
        ),
    )
    return _finish_variant_routes(changed, route_bits, transition)


def _remaining_candidate_exists(
    state: hsm_types.HSMState, owner_masks: jax.Array | None = None,
) -> jax.Array:
    """Check whether each required step still has an available card.

    Look up the current owner of every stored candidate card. Keep candidates at
    or after the stored candidate index that are still in the expected owner's
    hand, or in any original candidate's hand for a conditional response.
    Report whether each step has any candidate left.

    Args:
        state: Batched state containing current hand IDs, candidate lists,
            prerequisite owners, and retained candidate indices.
        owner_masks: Optional public literal identity masks for current hands.

    Returns:
        Boolean [B, R, K] flags indicating at least one nonnegative candidate
        at or after the stored index remains in its expected owner's hand.
        Finished stages and inactive Routes are not filtered here.
    """
    cards = state.route_candidate_card_ids
    owner, _ = route_state.card_owner_and_slot(state.hand_card_ids)
    safe_cards = jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
    batch = jnp.arange(state.hand_card_ids.shape[0], dtype=jnp.int32)[
        :, None, None, None
    ]
    card_owner = owner[batch, safe_cards]
    expected = state.route_prerequisite_owners[..., None]
    conditional = state.route_prerequisite_kinds[..., None] == int(
        hsm_types.RouteKind.CONDITIONAL_FINESSE
    )
    owner_matches = jnp.where(
        conditional, card_owner >= 0, card_owner == expected
    )
    candidate = jnp.arange(cards.shape[3], dtype=jnp.int8)
    not_tried = candidate >= state.route_candidate_indices[..., None]
    retained = candidate < state.route_candidate_counts[..., None]
    # A pending response keeps its original live cards without naming an owner.
    valid = (cards >= 0) & owner_matches & not_tried & retained
    if owner_masks is not None:
        # A later clue can rule out the supplier without moving its card.
        literal = route_state.gather_card_values(state.hand_card_ids, owner_masks, cards)
        valid &= (literal & state.route_prerequisite_identity_masks[..., None]) != 0
    return jnp.any(valid, axis=3)


def retract_impossible_routes(
    state: hsm_types.HSMState,
    owner_masks: jax.Array | None = None,
) -> hsm_types.HSMState:
    """Remove Routes disproved by card removal or public literal knowledge.

    Check whether each Route's focus card is still in a hand. For every
    unfinished required step, check whether an untried candidate is still held
    by its owner and compatible with public clues. Clear an active Route if
    either its focus or a needed supplier can no longer explain the connection.

    Args:
        state: Batched state with the hand registry already advanced after the
            public transition and existing Route cursors retained.
        owner_masks: Optional public literal identity masks for current hands.

    Returns:
        A new state with each occupied Route cleared when its focus is absent
        or any unfinished stage has no untried candidate still held by its
        prescribed owner with compatible literal knowledge. Surviving focus
        identities retain only their literal possibilities.
    """
    # Retire relationships whose focus or required original cards are gone.
    owner, _ = route_state.card_owner_and_slot(state.hand_card_ids)
    safe_focus = jnp.clip(
        state.route_focus_card_id, 0, hsm_types.MAX_CARDS - 1
    )
    batch = jnp.arange(state.hand_card_ids.shape[0], dtype=jnp.int32)[:, None]
    focus_live = owner[batch, safe_focus] >= 0
    if owner_masks is not None:
        # Narrow only public identity facts; independent alternative roles survive.
        literal = route_state.gather_card_values(
            state.hand_card_ids, owner_masks, state.route_focus_card_id
        )
        state = state.replace(route_identity_mask=state.route_identity_mask & literal)
        focus_live &= state.route_identity_mask != 0
    positions = jnp.arange(hsm_types.MAX_PREREQUISITES, dtype=jnp.int8)
    remaining = (positions >= state.route_cursor[..., None]) & (
        positions < state.route_prerequisite_count[..., None]
    )
    missing = jnp.any(remaining & ~_remaining_candidate_exists(state, owner_masks), axis=2)
    impossible = (state.route_variant_bits != 0) & (~focus_live | missing)
    return route_store.clear_route_rows(state, impossible)
