# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Repair complete Clue Group choices through the existing promise compiler.

The Route bank stays shared. Each temporary choice changes only which retained
prescriptions contribute constraints to one matching query, never game history,
card locations, or persistent observer variants.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import card_notes
from obl.obl_train.conventions.h_group import copy_grounding
from obl.obl_train.conventions.h_group import group_choices
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import mask_reductions
from obl.obl_train.conventions.h_group import promise_frames
from obl.obl_train.conventions.h_group import route_state


class GroupedSupport(NamedTuple):
    """Keep assignment support and the prescriptions that actually explain it.

    Attributes:
        grounding: Union of complete compatible matching results.
        focus_masks: Supported Route identities [R] for a scalar repair, or
            [B, V, R] retaining only each focus owner's result.
        candidate_bits: Original candidate support [R, K] for a scalar repair,
            or [B, V, R, K] retaining each candidate owner's result.
        overflow: Incomplete traversal flags on the matching frame coordinates.
        useful_mask: Additional useful-copy support for an omitted target, or
            None for ordinary semantic queries. Union this separately from
            ordinary support; an identity useful in one choice remains useful.
    """

    grounding: copy_grounding.GroundedDomains
    focus_masks: jax.Array
    candidate_bits: jax.Array
    overflow: jax.Array
    useful_mask: jax.Array | None = None


class _QueryFrame(NamedTuple):
    """Keep only the frame geometry read by scalar matching.

    Attributes:
        valid: Occupied hidden positions on singleton frame axes.
        capacities: Physical-copy bounds for that same frame.
        outer_cards: Outer observer's Stable Card IDs in hand order.
        owner_cards: Modeled owner's Stable Card IDs in hand order.
    """

    valid: jax.Array
    capacities: jax.Array
    outer_cards: jax.Array
    owner_cards: jax.Array


def _frame_bank(state, game, variant):
    """Select a constraint view of one game's original observer membership.

    Args:
        state: Shared batched Route, fact, and hand bank.
        game: Selected game index.
        variant: Original observer membership bit index.

    Returns:
        One-game bank with that observer's constraints mapped to bit zero.
    """
    # Slicing the bank does not allocate or advance an observer interpretation.
    bank = jax.tree.map(lambda value: value[game][None], state)
    bit = jnp.left_shift(jnp.uint32(1), variant.astype(jnp.uint32))
    return bank.replace(
        variant_outer=bank.variant_outer[:, variant, None],
        variant_guard_masks=bank.variant_guard_masks[:, variant, None],
        route_variant_bits=((bank.route_variant_bits & bit) != 0).astype(
            jnp.uint32
        ),
        good_touch_variant_bits=(
            (bank.good_touch_variant_bits & bit) != 0
        ).astype(jnp.uint32),
    )


def prepare_query_bank(state, game, variant):
    """Select one original observer and reserve a complete incoming clue's rows.

    Args:
        state: Shared persistent bank on original game and observer coordinates.
        game: Original game index, before any action or query expansion.
        variant: Original observer membership bit index.

    Returns:
        Scalar bank with inactive extensions for one immediate meaning, every
        connection lane, and one useful-touch fact per hand slot. Persistent
        records and all prerequisite/candidate dimensions remain unchanged.
    """
    # Select first so no action or query axis can replicate the padded bank.
    bank = _frame_bank(state, game, variant)
    absent_fields = {
        "route_focus_card_id", "route_group_id", "route_candidate_card_ids",
        "route_prerequisite_owners", "good_touch_card_id",
    }
    additions = {}
    for name in bank.__dataclass_fields__:
        if name.startswith("route_"):
            count = 1 + hsm_types.MAX_CONNECTION_LANES
        elif name.startswith("good_touch_"):
            count = bank.hand_card_ids.shape[-1]
        else:
            continue
        values = getattr(bank, name)
        padding = ((0, 0), (0, count)) + ((0, 0),) * (values.ndim - 2)
        additions[name] = jnp.pad(
            values, padding, constant_values=-1 if name in absent_fields else 0
        )
    return bank.replace(**additions)


def repair_query_frame(
    bank, frame, literal, physical, unreachable, owner, *,
    omitted_card_id=None, forced_routes=None, project_duplicate_trash=False,
):
    """Repair one canonical scalar query through the shared matching boundary.

    Args:
        bank: Scalar bank from prepare_query_bank, with optional incoming rows.
        frame: Outer-first matching geometry with singleton leading axes.
        literal: Literal support and witness on the same frame coordinates.
        physical: Exact current hand masks [1, P, H].
        unreachable: Public unusable identity mask [1].
        owner: Absolute modeled-owner seat, normalized to int32.
        omitted_card_id: Optional target whose own restrictions are omitted.
            Negative values mean no target and never match absent card slots.
        forced_routes: Optional full-width mask separating incoming alternatives.
        project_duplicate_trash: Static request for additional useful support.

    Returns:
        Exact scalar-frame support and explicit complete-traversal overflow.
    """
    # Normalize metadata and discard unused witness fields before specializing.
    target = jnp.int32(-2) if omitted_card_id is None else jnp.asarray(
        omitted_card_id, dtype=jnp.int32
    )
    target = jnp.where(target >= 0, target, jnp.int32(-2))
    forced = jnp.zeros(bank.route_identity_mask.shape[1:], dtype=jnp.bool_)
    if forced_routes is not None:
        forced = jnp.asarray(forced_routes, dtype=jnp.bool_)
    witness = copy_grounding.GroundedDomains(
        literal.identity_masks, literal.feasible, literal.matching
    )
    geometry = _QueryFrame(
        frame.valid, frame.capacities, frame.outer_cards, frame.owner_cards
    )
    result = _repair_frame(
        bank, geometry, witness, physical, unreachable, jnp.asarray(owner, jnp.int32),
        target, forced, project_duplicate_trash=project_duplicate_trash,
    )
    # Keep one result contract even when a caller needs only its feasibility.
    return jax.lax.optimization_barrier(result)


def _route_support(state, frame_cards, support, physical, selected):
    """Project supported Route identities from one complete matching choice.

    Args:
        state: One-frame constraint bank with selected Route memberships.
        frame_cards: Stable Card IDs in matching order [C].
        support: Complete supported hidden domains [C].
        physical: Exact outside-frame hand identities [P, H].
        selected: Route membership [R] used for this complete choice.

    Returns:
        Focus support [R] and original candidate bitsets [R, K].
    """
    # A branch earns a meaning only from its own complete compatible support.
    stable, _ = group_choices._card_domains(
        state, frame_cards, support, physical
    )
    focus = jnp.clip(state.route_focus_card_id[0], 0, hsm_types.MAX_CARDS - 1)
    focus_masks = jnp.where(
        selected, stable[focus] & state.route_identity_mask[0], 0
    )
    cards = state.route_candidate_card_ids[0]
    safe = jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
    positions = jnp.arange(cards.shape[-1])
    retained = (positions >= state.route_candidate_indices[0, ..., None]) & (
        positions < state.route_candidate_counts[0, ..., None]
    )
    supported = (
        stable[safe] & state.route_prerequisite_identity_masks[0, ..., None]
    ) != 0
    active = route_state.remaining_prerequisites(state)[0] & selected[:, None]
    valid = retained & supported & (cards >= 0) & active[..., None]
    bits = jnp.left_shift(jnp.uint32(1), positions.astype(jnp.uint32))
    candidate_bits = mask_reductions.union(jnp.where(valid, bits, 0), axis=-1)
    return focus_masks, candidate_bits.astype(jnp.uint8)


def _repair_choice(
    state, grid, literal, physical, unreachable, owner, selected, local,
    omitted_card_id, project_duplicate_trash,
):
    """Compile a complete Route choice and repair its exact joint assignment.

    Args:
        state: One-frame original constraint bank.
        grid: AssignmentFrames with leading shape [1, 1, 1].
        literal: Literal matching witness on the same coordinates.
        physical: Exact current hand masks [1, P, H].
        unreachable: Public unusable identity mask [1].
        owner: Absolute modeled-owner seat.
        selected: Complete selected Route membership [R].
        local: Original candidate restrictions in frame order [C].
        omitted_card_id: Target whose own promises are omitted, or -2 for none.
        project_duplicate_trash: Whether to calculate additional useful support.

    Returns:
        Exact GroundedDomains and optional additional useful target support.
    """
    # Reuse the production compiler for useful copies and response obligations.
    chosen = state.replace(
        route_variant_bits=selected[None].astype(jnp.uint32)
    )
    omitted = jnp.atleast_1d(omitted_card_id)
    raw = card_notes.compile_promises(chosen, 1, omitted, defer_conditional=False)
    domains, promised, capacities, minimums, visible, _, _ = (
        promise_frames.conditioned_frames(
            chosen,
            grid,
            literal,
            raw,
            unreachable[:, None, None],
            physical,
            unreachable,
            omitted_card_ids=omitted,
            modeled_owners=jnp.atleast_1d(owner),
        )
    )
    domains &= local[None, None, None]
    repaired = copy_grounding.repair_grounding(
        domains,
        grid.valid,
        grid.capacities,
        literal.feasible & visible,
        literal.matching,
        max_repairs=domains.shape[-1],
        promised=promised,
        promise_capacities=capacities,
        promise_minimums=minimums,
        project_duplicate_trash=project_duplicate_trash,
    )
    useful = None if not project_duplicate_trash else _useful_target_support(
        chosen, grid, raw, repaired, unreachable, omitted_card_id
    )
    return repaired, useful


def _useful_target_support(state, grid, raw, repaired, unreachable, target):
    """Retain target promotion support within this complete explanation.

    Args:
        state: One-game constraint bank with the complete choice selected.
        grid: Original target-owner frame with singleton leading axes.
        raw: Compiled promises with the target's own restrictions omitted.
        repaired: Exact ordinary and duplicate-copy support for this choice.
        unreachable: Publicly unusable identity mask [1].
        target: Omitted Stable Card ID.

    Returns:
        Packed additional useful identities, before combining other choices.
    """
    # A required supplier identity elsewhere cannot be rescued by promoting
    # the target. Apply this choice's eligibility before unioning useful support.
    eligible = jnp.where(
        state.hand_card_ids[:, None] == target, raw.prompt_eligible_masks, 0
    )
    eligible = mask_reductions.union(eligible.reshape(-1)) & ~unreachable[0]
    cards = jnp.concatenate((grid.outer_cards, grid.owner_cards), axis=-1)
    target_slots = (cards == target) & grid.valid
    useful = repaired.identity_masks & ~repaired.duplicate_identity_masks
    return mask_reductions.union(
        jnp.where(target_slots, useful, 0), axis=-1
    )[0, 0, 0] & eligible


def _empty_support(literal, state, project_duplicate_trash):
    """Allocate empty accumulators for one complete frame traversal.

    Args:
        literal: One-frame matching witness with leading [1, 1, 1] axes.
        state: One-game Route bank supplying fixed record dimensions.
        project_duplicate_trash: Whether to retain additional useful support.

    Returns:
        A scalar-frame GroupedSupport with no claimed identities or meanings.
    """
    # No partial choice may contribute before its whole matching succeeds.
    cards = literal.identity_masks.shape[-1]
    return GroupedSupport(
        copy_grounding.GroundedDomains(
            jnp.zeros((cards,), dtype=jnp.uint32),
            jnp.asarray(False),
            jnp.full((cards,), -1, dtype=jnp.int8),
        ),
        jnp.zeros(state.route_identity_mask.shape[1:], dtype=jnp.uint32),
        jnp.zeros(state.route_candidate_counts.shape[1:], dtype=jnp.uint8),
        jnp.asarray(False),
        jnp.uint32(0) if project_duplicate_trash else None,
    )


def _union_choice(accumulated, repaired, focus, candidates, useful):
    """Accumulate only a complete feasible combination's support.

    Args:
        accumulated: Scalar-frame support from earlier complete combinations.
        repaired: Newly repaired witness with leading [1, 1, 1] axes.
        focus: This choice's Route focus identities [R].
        candidates: This choice's original candidate bitsets [R, K].
        useful: Optional additional useful support for this choice's target.

    Returns:
        Unioned GroupedSupport retaining one actual matching as a repair seed.
    """
    # The representative matching is a seed, never a substitute for the choices.
    feasible = repaired.feasible[0, 0, 0]
    grounding = accumulated.grounding
    return GroupedSupport(
        copy_grounding.GroundedDomains(
            grounding.identity_masks | repaired.identity_masks[0, 0, 0],
            grounding.feasible | feasible,
            jnp.where(
                feasible, repaired.matching[0, 0, 0], grounding.matching
            ),
        ),
        accumulated.focus_masks | jnp.where(feasible, focus, 0),
        accumulated.candidate_bits | jnp.where(feasible, candidates, 0),
        accumulated.overflow,
        None if useful is None else (
            accumulated.useful_mask | jnp.where(feasible, useful, 0)
        ),
    )


@functools.partial(jax.jit, static_argnames=("project_duplicate_trash",))
def _repair_frame(
    state, grid, literal, physical, unreachable, owner, omitted_card_id,
    forced_choices, *, project_duplicate_trash,
):
    """Stream complete conditional combinations through the existing matcher.

    Args:
        state: One-game bank with one original observer mapped to bit zero.
        grid: One-frame geometry with leading [1, 1, 1] axes.
        literal: Exact literal support and a matching on those coordinates.
        physical: Exact current hand masks [1, P, H].
        unreachable: Public unusable identity mask [1].
        owner: Absolute modeled-owner seat.
        omitted_card_id: Target for Convention Trash, or -2 to omit nothing.
        forced_choices: Prospective Route membership needing separate
            complete alternatives even without an established Play stage.
        project_duplicate_trash: Static additional-useful-support specialization.

    Returns:
        Scalar-frame GroupedSupport, cleared completely on traversal overflow.
    """
    # Use original literal support to avoid inheriting a rejected alternative's
    # restrictions before this frame has selected its own complete explanation.
    frame_cards = jnp.concatenate(
        (grid.outer_cards, grid.owner_cards), axis=-1
    )
    frame_cards = jnp.where(grid.valid, frame_cards, -1)[0, 0, 0]
    plan = group_choices.prepare_choices(
        state, frame_cards, literal.identity_masks[0, 0, 0], physical[0],
        omitted_card_id, forced_choices,
    )
    empty = _empty_support(literal, state, project_duplicate_trash)._replace(
        overflow=plan.overflow & literal.feasible[0, 0, 0]
    )

    def repair(index, accumulated):
        """Compile and accumulate the next complete group combination.

        Args:
            index: Complete combination number within the bounded traversal.
            accumulated: Support from previously repaired combinations.

        Returns:
            Accumulated exact hand and Route support.
        """
        # Each matching sees all groups together, including their useful copies.
        # Keep derived promise arrays inside this choice's bounded workspace.
        # The changing index prevents their source bank from being hoisted with
        # hundreds of derived buffers into the compiled loop's retained state.
        choice_state, choice_index = jax.lax.optimization_barrier((state, index))
        selected, local = group_choices.decode_choice(choice_state, plan, choice_index)
        repaired, useful = _repair_choice(
            choice_state, grid, literal, physical, unreachable, owner, selected, local,
            omitted_card_id, project_duplicate_trash,
        )
        focus, candidates = _route_support(
            choice_state,
            frame_cards,
            repaired.identity_masks[0, 0, 0],
            physical[0],
            selected,
        )
        return _union_choice(accumulated, repaired, focus, candidates, useful)

    enabled = literal.feasible[0, 0, 0] & ~plan.overflow
    return jax.lax.fori_loop(
        0, jnp.where(enabled, plan.count, 0), repair, empty
    )


def _ordinary_owner_support(bank, geometry, original, physical):
    """Project one inexpensive owner result before complete-group repair.

    Args:
        bank: Scalar scratch bank with inactive incoming records.
        geometry: Original outer-first owner frame.
        original: Ordinary semantic support for this frame.
        physical: Exact hand identities for the selected game.

    Returns:
        Scalar support with full scratch Route dimensions and no overflow.
    """
    # Baseline notes are used only when no retained group needs exact repair.
    cards = jnp.concatenate((geometry.outer_cards, geometry.owner_cards), axis=-1)
    cards = jnp.where(geometry.valid, cards, -1)[0, 0, 0]
    focus, candidates = _route_support(
        bank, cards, original.identity_masks, physical,
        bank.route_variant_bits[0] != 0,
    )
    return GroupedSupport(
        original, focus, candidates, jnp.asarray(False), jnp.uint32(0)
    )


def _repair_owner_query_mode(
    mode, carry, *, bank, frame, literal, physical, unreachable, owner,
    conditional, ordinary, hand_ids,
):
    """Check ordinary meanings or one omitted target through the same repair.

    Args:
        mode: Zero for ordinary support; later values select hand slot plus one.
        carry: Normal support, target comparisons, and accumulated overflow.
        bank: One original observer's scalar scratch records.
        frame: Original outer-first owner frame.
        literal: Original literal support and witness for every query.
        physical: Exact hand identities for this game.
        unreachable: Publicly unusable identity mask for this game.
        owner: Absolute modeled owner seat.
        conditional: Whether this occupied observer has retained alternatives.
        ordinary: Inexpensive normal support used without conditional repair.
        hand_ids: Stable Card IDs in this owner's hand.

    Returns:
        Updated normal support or one comparison, with combined query overflow.
    """
    normal, comparisons, overflow = carry
    is_normal = mode == 0
    slot = jnp.maximum(mode - 1, 0)
    target = jnp.where(is_normal, jnp.int32(-2), hand_ids[slot])
    enabled = conditional & (
        is_normal | (literal.feasible[0, 0, 0] & (target >= 0))
    )
    # Each mode starts from literal support, even when another mode failed.
    repaired = jax.lax.cond(
        enabled,
        lambda: repair_query_frame(
            bank, frame, literal, physical, unreachable, owner,
            omitted_card_id=target, project_duplicate_trash=True,
        ),
        lambda: ordinary,
    )
    normal = jax.tree.map(
        lambda old, new: jnp.where(is_normal, new, old), normal, repaired
    )
    # Omission comparisons never change normal notes or observer feasibility.
    cards = jnp.concatenate((frame.outer_cards, frame.owner_cards), axis=-1)
    target_slots = ((cards == target) & frame.valid)[0, 0, 0]
    possible = mask_reductions.union(
        jnp.where(target_slots, repaired.grounding.identity_masks, 0), axis=-1
    )
    compared = jnp.stack((possible, repaired.useful_mask))
    comparisons = comparisons.at[slot].set(jnp.where(
        enabled & ~is_normal, compared, comparisons[slot]
    ))
    return normal, comparisons, overflow | (enabled & repaired.overflow)


def _repair_owner_queries(
    state, grid, literal, physical, unreachable, baseline, comparisons, index
):
    """Repair one owner and its target comparisons without expanding the bank.

    Args:
        state: Shared current game and Route bank.
        grid: Owner assignment geometry [B, V, P, ...].
        literal: Matching witnesses before convention constraints.
        physical: Exact current hand identities [B, P, H].
        unreachable: Public unusable identity masks [B].
        baseline: Existing inexpensive repair for unconditional frames.
        comparisons: Ordinary and useful target baselines [B, V, P, H, 2].
        index: Flattened game/variant/owner coordinate.

    Returns:
        Original coordinates, scalar normal support, and target comparisons.
    """
    # Keep original variant coordinates until its membership is selected.
    shape = literal.feasible.shape
    game = index // (shape[1] * shape[2])
    variant = (index // shape[2]) % shape[1]
    owner = index % shape[2]
    bank = prepare_query_bank(state, game, variant)
    geometry = jax.tree.map(
        lambda value: value[game, variant, owner][None, None, None], grid
    )
    witness = jax.tree.map(
        lambda value: value[game, variant, owner][None, None, None], literal
    )
    original = jax.tree.map(
        lambda value: value[game, variant, owner], baseline
    )
    ordinary = _ordinary_owner_support(bank, geometry, original, physical[game])
    membership = bank.route_variant_bits[0] != 0
    conditional = jnp.any(
        group_choices.conditional_membership(bank, membership[None])
    ) & (bank.variant_outer[0, 0] >= 0)
    visit = functools.partial(
        _repair_owner_query_mode, bank=bank, frame=geometry, literal=witness,
        physical=physical[game][None], unreachable=unreachable[game][None],
        owner=owner, ordinary=ordinary, hand_ids=state.hand_card_ids[game, owner],
        conditional=conditional,
    )
    # An unconditional frame already has exact normal and target baselines.
    count = jnp.where(conditional, state.hand_card_ids.shape[-1] + 1, 0)
    repaired, compared, overflow = jax.lax.fori_loop(
        0, count, visit,
        (ordinary, comparisons[game, variant, owner], jnp.asarray(False)),
    )
    # Scratch extension rows never become persistent Route-note coordinates.
    width = state.route_identity_mask.shape[1]
    repaired = repaired._replace(
        focus_masks=repaired.focus_masks[:width],
        candidate_bits=repaired.candidate_bits[:width], overflow=overflow,
        useful_mask=None,
    )
    return (game, variant, owner), repaired, compared


def _route_owners(state):
    """Identify which modeled owner supplies each focus and candidate result.

    Args:
        state: Current Stable Card IDs and original Route candidates.

    Returns:
        Focus owners [B, R] and owner-specific candidate bits [B, P, R, K].
    """
    # Each physical card has one current owner, so other owner-frame results
    # cannot contribute to that card's self-relative note or readiness.
    owners, _ = route_state.card_owner_and_slot(state.hand_card_ids)
    batch = jnp.arange(owners.shape[0])
    focus = state.route_focus_card_id
    focus_owners = owners[batch[:, None], jnp.maximum(focus, 0)]
    focus_owners = jnp.where(focus >= 0, focus_owners, -1)
    cards = state.route_candidate_card_ids
    candidate_owners = owners[
        batch[:, None, None, None], jnp.maximum(cards, 0)
    ]
    players = jnp.arange(state.hand_card_ids.shape[1])[
        None, :, None, None, None
    ]
    matches = (candidate_owners[:, None] == players) & (cards[:, None] >= 0)
    bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(cards.shape[-1], dtype=jnp.uint32)
    )
    candidate_bits = mask_reductions.union(
        jnp.where(matches, bits, 0), axis=-1
    )
    return focus_owners, candidate_bits.astype(jnp.uint8)


def _retain_owner_support(accumulated, repaired, coordinates, route_owners):
    """Write one matching and only the notes belonging to its modeled owner.

    Args:
        accumulated: Batched matching support and compact Route note buffers.
        repaired: Exact scalar-frame support from one complete traversal.
        coordinates: Original game, observer-variant, and modeled-owner indices.
        route_owners: Focus owners and packed owner-specific candidate positions.

    Returns:
        Updated matching buffers and compact per-observer Route support.
    """
    # Discard unused owner projections immediately, before retaining any large
    # frame-by-Route result bank. No supported identity for its actual owner is lost.
    game, variant, owner = coordinates
    grounding = jax.tree.map(
        lambda old, new: old.at[game, variant, owner].set(new),
        accumulated.grounding,
        repaired.grounding,
    )
    focus = jnp.where(route_owners[0][game] == owner, repaired.focus_masks, 0)
    candidates = repaired.candidate_bits & route_owners[1][game, owner]
    return GroupedSupport(
        grounding,
        accumulated.focus_masks.at[game, variant].set(
            accumulated.focus_masks[game, variant] | focus
        ),
        accumulated.candidate_bits.at[game, variant].set(
            accumulated.candidate_bits[game, variant] | candidates
        ),
        accumulated.overflow.at[game, variant, owner].set(repaired.overflow),
    )


def repair_owner_queries(
    state, grid, literal, physical, unreachable, baseline, comparisons
):
    """Repair owner meanings and omitted targets through one scalar traversal.

    Args:
        state: Shared current game and Route bank.
        grid: Owner assignment geometry [B, V, P, ...].
        literal: Matching witnesses before convention constraints.
        physical: Exact current hand identities [B, P, H].
        unreachable: Public unusable identity masks [B].
        baseline: Existing inexpensive repair for unconditional frames.
        comparisons: Ordinary and useful target baselines [B, V, P, H, 2].

    Returns:
        GroupedSupport and target comparisons. Notes come only from normal
        owner queries; overflow includes both normal and omitted-target checks.
    """
    # Stream native frames while keeping one compact Route-support bank.
    shape = literal.feasible.shape
    route_owners = _route_owners(state)
    empty = GroupedSupport(
        baseline,
        jnp.zeros(
            shape[:2] + state.route_identity_mask.shape[1:], dtype=jnp.uint32
        ),
        jnp.zeros(
            shape[:2] + state.route_candidate_counts.shape[1:], dtype=jnp.uint8
        ),
        jnp.zeros(shape, dtype=jnp.bool_),
    )

    def repair(index, carry):
        """Retain one owner's exact notes and its separate target comparisons.

        Args:
            index: Flattened game/variant/owner coordinate.
            carry: Matching, compact notes, and comparisons from earlier frames.

        Returns:
            Buffers including this frame's matching and its own cards' notes.
        """
        # Each result is complete before its support joins the public projection.
        accumulated, compared = carry
        coordinates, repaired, owner_comparisons = _repair_owner_queries(
            state, grid, literal, physical, unreachable, baseline, compared, index
        )
        accumulated = _retain_owner_support(
            accumulated, repaired, coordinates, route_owners
        )
        return accumulated, compared.at[coordinates].set(owner_comparisons)

    return jax.lax.fori_loop(0, literal.feasible.size, repair, (empty, comparisons))
