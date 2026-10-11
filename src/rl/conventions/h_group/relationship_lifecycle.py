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

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import conditional_finesse
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import play_semantics
from rl.conventions.h_group import route_constraints
from rl.conventions.h_group import route_state
from rl.conventions.h_group import route_store
from rl.conventions.h_group import trash_semantics


def retire_public_roles(state, public_fireworks, public_discards):
    """Retire unusable roles while retaining their original identity relation.

    Args:
        state: Compact Route records and original candidate memberships.
        public_fireworks: Current completed ranks by game and colour.
        public_discards: Current public discarded-copy counts by identity.

    Returns:
        State retaining certified identities while clearing expired planning links.
    """
    # Public uselessness changes what a clue asks players to do, not which
    # original cards could have explained that clue.
    unavailable = trash_semantics.unreachable_identity_mask(
        public_fireworks, public_discards
    )
    focus = state.route_identity_mask
    dead_focus = (focus != 0) & ((focus & ~unavailable[:, None]) == 0)
    final_kind = state.route_final_kind | jnp.where(
        dead_focus, hsm_types.ROUTE_IDENTITY_ONLY_FLAG, 0
    ).astype(jnp.int8)
    required = state.route_prerequisite_identity_masks
    dead_stage = (required != 0) & ((required & ~unavailable[:, None, None]) == 0)
    established = route_constraints.established_identity_stages(state)
    expired = route_state.evidence_prerequisites(state)
    expired &= dead_stage | dead_focus[..., None]
    retire = expired & established
    stage_kind = state.route_prerequisite_kinds | jnp.where(
        retire, hsm_types.ROUTE_IDENTITY_ONLY_FLAG, 0
    ).astype(jnp.int8)
    # A blocked planning link or an unsupported conditional response cannot
    # outlive its focus. Certified original responses retain their identities.
    kind = stage_kind & hsm_types.ROUTE_KIND_MASK
    planning = (kind == int(hsm_types.RouteKind.PLAY)) | (
        kind == int(hsm_types.RouteKind.CONDITIONAL_FINESSE)
    )
    stage_kind = jnp.where(
        expired & planning & ~established, int(hsm_types.RouteKind.NONE), stage_kind
    ).astype(jnp.int8)
    return state.replace(
        route_final_kind=final_kind, route_prerequisite_kinds=stage_kind
    )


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
    played = identity_masks.played_mask(fireworks)
    return (masks != 0) & ((masks & ~played[:, None, None]) == 0)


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
    required &= ~route_state.retained_identity_stages(state)
    required &= state.route_prerequisite_kinds != int(hsm_types.RouteKind.NONE)
    pending = required & ~_fulfilled_prerequisites(state, fireworks)
    first = jnp.min(
        jnp.where(pending, positions, hsm_types.MAX_PREREQUISITES), axis=2
    )
    return jnp.minimum(first, state.route_prerequisite_count).astype(jnp.int8)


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
    selected, matches, successful = route_state.response_event(
        routes.identity_mask[:, None],
        route_state.effective_candidate_cards(state, effective_indices),
        action_kind, card_id, transition,
    )
    prompt = routes.kind[:, None] == int(hsm_types.RouteKind.PROMPT)
    wrong = applicable & selected & prompt & successful
    count = route_state.stage_values(state.route_candidate_counts, state.route_cursor)
    advance = wrong & ~matches & (effective_indices + 1 < count[:, None])
    ended = _ended_routes(
        routes.kind[:, None],
        state.route_focus_card_id[:, None] == card_id[:, None, None],
        applicable,
        selected,
        advance,
        matches,
        successful,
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
    # Retain original supplier identity conditions before the public cursor
    # passes them. Reveals condition the original relation through exact facts.
    changed = retire_public_roles(
        changed, transition.public_fireworks, transition.public_discards
    )
    public_cursor = _public_cursor(changed, transition.public_fireworks)
    changed = changed.replace(
        route_cursor=jnp.where(
            route_bits != 0, public_cursor, changed.route_cursor
        )
    )
    return route_store.clear_route_rows(changed, route_bits == 0)


def advance_route_lifecycle(
    state: hsm_types.HSMState,
    actor: jax.Array,
    action_kind: jax.Array,
    card_id: jax.Array,
    transition: hsm_types.PublicTransition,
    effective_indices: jax.Array,
    variant_active: jax.Array,
    response: play_semantics.ResponsePriority | None = None,
) -> hsm_types.HSMState:
    """Apply the public action to each observer's Route meanings.

    Find the member views whose Route owner acted and check their chosen
    candidates. Remove Route memberships where the meaning ended. Keep an
    inactive interpretation's complete constraints until public evidence or
    exact owner support disproves them. Update public progress and clear unused
    Routes.

    Args:
        state: Batched state with Routes and pre-transition hand IDs.
        actor: Acting seats shaped [B].
        action_kind: Canonical ActionKind values shaped [B].
        card_id: Selected Stable Card IDs shaped [B], or -1 for clues.
        transition: Public event with acceptance, reveals, and post-action
            board.
        effective_indices: Supported current candidate indices shaped [B, V, R].
        variant_active: Boolean observer-feasibility flags shaped [B, V].
        response: Shared response priority for advancing conditional waiting.

    Returns:
        A new state with ended memberships removed, shared candidate indices
        advanced to the furthest supported successor, and cursors advanced from
        public fireworks. Dormant interpretations retain their original focus
        conditions. Empty Routes are reclaimed.
    """
    # Advance conditional waiting without releasing established duties.
    if response is not None:
        state = conditional_finesse.advance_waiting(
            state, actor, transition.accepted,
            response.required_finesse_card_ids, variant_active,
        )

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
    # SELF can be inactive while another owner still supports the explanation.
    # Deleting only its Route would leave its guard without the focus condition
    # that justified it, allowing an impossible interpretation to become live.
    removed_bits = mask_reductions.union(
        jnp.where(ended, bits[None, :, None], jnp.uint32(0)),
        axis=1,
    )
    route_bits = state.route_variant_bits & ~removed_bits
    changed = candidate_storage.update(state,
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
    # Retired certified windows still describe identity-compatible suppliers;
    # their role flag must not turn an unspecified owner into a contradiction.
    conditional = (
        state.route_prerequisite_kinds[..., None] & hsm_types.ROUTE_KIND_MASK
    ) == int(hsm_types.RouteKind.CONDITIONAL_FINESSE)
    owner_matches = jnp.where(
        conditional, card_owner >= 0, card_owner == expected
    )
    retained = route_state.retained_candidates(
        cards, route_constraints.starts(state), state.route_candidate_counts
    ) & route_constraints.eligible(state)
    # A pending response keeps its original live cards without naming an owner.
    constants = observer_state.retained_public_constants(state)[batch, safe_cards]
    historical = route_constraints.stages(state)[..., None]
    valid = (owner_matches | (historical & (constants != 0))) & retained
    if owner_masks is not None:
        # A later clue can rule out the supplier without moving its card.
        literal = route_state.gather_card_values(state.hand_card_ids, owner_masks, cards)
        literal |= constants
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
    original = state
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
    remaining = route_state.evidence_prerequisites(state)
    missing = jnp.any(remaining & ~_remaining_candidate_exists(state, owner_masks), axis=2)
    impossible = (state.route_variant_bits != 0) & (~focus_live | missing)
    changed = route_store.clear_route_rows(state, impossible)
    return conditional_finesse.retain_explanations(original, changed)
