# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read stored meanings and turn them into card notes.

Use compile_promises to collect the identity restrictions attached to cards,
then condition_card_notes to keep identities supported by the current card
assignments. project_card_notes does both steps when no separate duplicate
comparison is needed. Shapes use B games, V variants, P players, H hand slots, R
records, and N note kinds; state is unchanged.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import promise_ledger
from rl.conventions.h_group import promise_records
from rl.conventions.h_group import route_projection
from rl.conventions.h_group import trash_semantics


def compile_promises(
    state: hsm_types.HSMState,
    variant_limit: int,
    omitted_card_ids: jax.Array | None = None,
    *,
    defer_conditional: bool = True,
    initial_promises: promise_ledger.PreparedPromises | None = None,
) -> hsm_types.PromiseProjection:
    """Collect stored card restrictions through the shared promise ledger.

    Args:
        state: Current hands, retained records, memberships, and Route cursors.
        variant_limit: Number of leading observer variants to include.
        omitted_card_ids: Optional Stable Card target per game.
        defer_conditional: Whether grouped prerequisites await complete choices.
        initial_promises: Optional original touch facts, supplier geometry, and
            certified choice restrictions from unchanged hands and Route records.

    Returns:
        Exact direct meanings and useful-copy constraints for this query.
    """
    # Ordinary and omitted queries share the same record interpretation.
    ledger = promise_ledger.build_ledger(
        state, variant_limit, defer_conditional=defer_conditional,
        initial_promises=initial_promises,
    )
    return promise_ledger.derive_promises(ledger, omitted_card_ids)


def retain_supported_focus_notes(state, projection, focus_masks):
    """Keep a focus meaning only when its own Route has a joint explanation.

    Args:
        state: Current stable focuses, final meanings, and Route cursors.
        projection: Compiled notes with hand coordinates [B, V, P, H].
        focus_masks: Route identities from each focus owner's frame [B, V, R].

    Returns:
        PromiseProjection with supported focus notes and immediate readiness.
    """
    # Save support and Play support stay separate even when their identities
    # overlap; one surviving branch cannot revive another branch's note.
    lanes = jnp.arange(hsm_types.NUM_CARD_NOTES)
    focus_lanes = (lanes == int(hsm_types.CardNoteKind.PLAY)) | (
        (lanes >= int(hsm_types.CardNoteKind.FIVE_SAVE))
        & (lanes <= int(hsm_types.CardNoteKind.CRITICAL_SAVE))
    )
    reasons = jnp.where(focus_lanes, jnp.uint32(0), projection.reason_masks)
    ready = jnp.zeros_like(projection.play_ready_masks)
    kind = state.route_final_kind & jnp.int8(hsm_types.ROUTE_KIND_MASK)
    note_lanes = promise_records.route_reason_lanes(kind, state.route_final_kind)
    positive = state.route_final_kind & hsm_types.ROUTE_IDENTITY_ONLY_FLAG == 0
    note_lanes &= positive[..., None]

    def collect(row, carry):
        """Add one independently supported focus meaning to its current slot.

        Args:
            row: Retained Route index.
            carry: Accumulated note masks and ready Play masks.

        Returns:
            Notes and readiness including this Route's own supported identities.
        """
        # Resolve the Stable Card ID afresh after hand compaction or draws.
        notes, playable = carry
        matches = state.hand_card_ids[:, None] == (
            state.route_focus_card_id[:, row, None, None, None]
        )
        masks = jnp.where(matches, focus_masks[:, :, row, None, None], jnp.uint32(0))
        notes |= jnp.where(note_lanes[:, row, None, None, None], masks[..., None], 0)
        complete = state.route_cursor[:, row] >= state.route_prerequisite_count[:, row]
        is_play = (kind[:, row] == int(hsm_types.RouteKind.PLAY)) & positive[:, row]
        playable |= jnp.where((complete & is_play)[:, None, None, None], masks, 0)
        return notes, playable

    # Unsupported focuses add no identities, including across observer holes.
    reasons, ready = promise_records.apply_active_records(
        focus_masks != 0, collect, (reasons, ready)
    )
    return projection.replace(reason_masks=reasons, play_ready_masks=ready)


def _redundancy_support(
    grounded_masks: jax.Array,
    active: jax.Array,
    redundancy_masks: tuple[jax.Array, jax.Array] | None,
) -> tuple[jax.Array, jax.Array]:
    """Return duplicate-check support for active hand views.

    Use the supplied possible and useful identity masks, or make zero masks when
    no duplicate comparison was supplied. Clear both masks for inactive views
    before returning them to the card-note calculation.

    Args:
        grounded_masks: Grounded hand masks supplying output shape [B, V, P, H].
        active: Feasible convention-frame flags shaped [B, V, P].
        redundancy_masks: Optional (ordinary, useful) masks on hand coordinates.

    Returns:
        A tuple (ordinary, useful), with inactive frames zeroed. Missing
        comparison data supplies two all-zero masks and therefore adds no
        Duplicated identities.
    """

    # Use the supplied possible and useful identity masks, or make zero masks when no
    # duplicate comparison was supplied.
    possible, useful = (
        (jnp.zeros_like(grounded_masks), jnp.zeros_like(grounded_masks))
        if redundancy_masks is None
        else redundancy_masks
    )
    possible = jnp.where(active[..., None], possible, jnp.uint32(0))
    useful = jnp.where(active[..., None], useful, jnp.uint32(0))
    return possible, useful


def condition_card_notes(
    raw: hsm_types.PromiseProjection,
    *,
    grounded_masks: jax.Array,
    semantic_identity_masks: jax.Array,
    trash_identity_masks: jax.Array,
    active: jax.Array,
    routes: route_projection.RouteProjection,
    redundancy_masks: tuple[jax.Array, jax.Array] | None = None,
) -> hsm_types.CardNoteProjection:
    """Combine stored meanings with the card identities still possible.

    Keep each meaning only where its identity is supported, then add current
    Route meanings and the Grounded, Trash, and Duplicated diagnostics. Filter
    Good Touch by current usefulness without changing retained evidence. Clear
    convention meanings and readiness for inactive views. Return note masks, ready
    Play/Prompt/Finesse masks, and the duplicate-check support.

    Args:
        raw: Compiled promises with hand fields [B, V, P, H].
        grounded_masks: Literal Grounded masks on those hand coordinates.
        semantic_identity_masks: Trusted support on the same coordinates.
        trash_identity_masks: Public Trash masks broadcastable to [B, V, P].
        active: Feasible convention-frame flags shaped [B, V, P].
        routes: Retained connection meanings and readiness for the same hands.
        redundancy_masks: Optional (ordinary, useful) comparison support, each
            [B, V, P, H], from target-omitted constraints.

    Returns:
        A CardNoteProjection with notes [B, V, P, H, N] and Play/Prompt/Finesse
        ready identities [B, V, P, H, 3]. Grounded and public Trash remain
        visible when convention frames are inactive; convention reasons are
        suppressed.
    """

    # Keep each meaning only where its identity is supported, then add current Route
    # meanings and the independent diagnostic categories.
    possible, useful = _redundancy_support(grounded_masks, active, redundancy_masks)
    convention_enabled = active[..., None, None]
    reasons = jnp.where(
        convention_enabled,
        raw.reason_masks & semantic_identity_masks[..., None],
        jnp.uint32(0),
    )
    meanings = slice(
        int(hsm_types.CardNoteKind.PLAY),
        int(hsm_types.CardNoteKind.FINESSE) + 1,
    )
    reasons = reasons.at[..., meanings].set(
        reasons[..., meanings]
        | jnp.where(
            convention_enabled,
            routes.meanings & semantic_identity_masks[..., None],
            jnp.uint32(0),
        )
    )
    # A dead identity still restricts the card, but it no longer supplies a
    # positive meaning or a response instruction in the canonical projection.
    live = ~trash_identity_masks[..., None]
    reasons &= live[..., None]
    positive = reasons[..., int(hsm_types.CardNoteKind.GOOD_TOUCH)]
    trash, duplicated, good_touch = trash_semantics.identity_categories(
        grounded_masks, trash_identity_masks[..., None], possible, useful, positive
    )
    reasons = reasons.at[..., int(hsm_types.CardNoteKind.GROUNDED)].set(grounded_masks)
    reasons = reasons.at[..., int(hsm_types.CardNoteKind.TRASH)].set(trash)
    reasons = reasons.at[..., int(hsm_types.CardNoteKind.DUPLICATED)].set(duplicated)
    reasons = reasons.at[..., int(hsm_types.CardNoteKind.GOOD_TOUCH)].set(good_touch)
    # Only supported focus plays establish ordinary readiness; reuse is not proof.
    ready = routes.ready_masks.at[..., 0].set(raw.play_ready_masks)
    return hsm_types.CardNoteProjection(
        lanes=tuple(reasons[..., kind] for kind in range(hsm_types.NUM_CARD_NOTES)),
        ready_masks=jnp.where(
            convention_enabled, ready & (semantic_identity_masks & live)[..., None],
            jnp.uint32(0),
        ),
        redundancy_possible_masks=possible,
        redundancy_useful_masks=useful,
        supported_positive_masks=positive,
    )


def project_card_notes(
    state: hsm_types.HSMState,
    *,
    grounded_masks: jax.Array,
    semantic_identity_masks: jax.Array,
    trash_identity_masks: jax.Array,
    hand_card_ids: jax.Array,
    active: jax.Array,
    variant_limit: int,
) -> hsm_types.CardNoteProjection:
    """Calculate card notes from state and current identity support.

    Read the stored promises, calculate the current Route meanings, and pass
    both to condition_card_notes. This wrapper does not run a separate duplicate
    comparison; the hand_card_ids argument is kept for callers but is not used.

    Args:
        state: Current hands, retained meanings, memberships, and Route cursors.
        grounded_masks: Literal hand masks shaped [B, V, P, H].
        semantic_identity_masks: Trusted hand masks with the same shape.
        trash_identity_masks: Public Trash masks broadcastable to [B, V, P].
        hand_card_ids: Compatibility argument; state.hand_card_ids supplies the
            actual coordinates and this argument is ignored.
        active: Feasible convention-frame flags shaped [B, V, P].
        variant_limit: Number V of leading observer variants represented by
            inputs.

    Returns:
        The CardNoteProjection from compiled promises and current Route support.
        No target-omitted comparison is supplied, so this wrapper adds no
        convention-dependent Duplicated identities.
    """
    del hand_card_ids  # Unused; retained for the existing call signature.
    # Combine retained promises with the routes supported by today's identities.
    raw = compile_promises(state, variant_limit)
    routes = route_projection.project_routes(state, semantic_identity_masks)
    return condition_card_notes(
        raw,
        grounded_masks=grounded_masks,
        semantic_identity_masks=semantic_identity_masks,
        trash_identity_masks=trash_identity_masks,
        active=active,
        routes=routes,
    )
