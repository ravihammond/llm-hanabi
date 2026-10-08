# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Replace superseded focus prescriptions without losing their alternatives."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import route_constraints
from rl.conventions.h_group import route_state
from rl.conventions.h_group import route_store


def _replacement_memberships(state, group_id, focus, memberships):
    """Find observers whose incoming group establishes only Play meanings.

    Args:
        state: Current records including the accepted incoming clue group.
        group_id: Incoming group identifiers, one per game.
        focus: Stable focused card identifiers, one per game.
        memberships: Observer memberships eligible for replacement.

    Returns:
        Incoming Play memberships and the matching incoming route flags.
    """
    # A still-ambiguous incoming Save must not retire an earlier protection.
    incoming = (state.route_group_id == group_id[:, None]) & (
        state.route_focus_card_id == focus[:, None]
    )
    # A retained identity has no current role to offer as a replacement.
    incoming &= state.route_final_kind & hsm_types.ROUTE_IDENTITY_ONLY_FLAG == 0
    kinds = state.route_final_kind & hsm_types.ROUTE_KIND_MASK
    plays = incoming & (kinds == int(hsm_types.RouteKind.PLAY))
    saves = incoming & (kinds == int(hsm_types.RouteKind.SAVE))
    play_bits = jnp.bitwise_or.reduce(
        jnp.where(plays, state.route_variant_bits, 0), axis=1
    )
    save_bits = jnp.bitwise_or.reduce(
        jnp.where(saves, state.route_variant_bits, 0), axis=1
    )
    return memberships & play_bits & ~save_bits, plays


def _replace_saved_alternative(state, original, row, retired, incoming):
    """Replace one Save alternative with complete accepted Play alternatives.

    Args:
        state: Working state with obsolete Save memberships already removed.
        original: Immutable records before that removal.
        row: Original Save row being replaced.
        retired: Removed memberships for every original route.
        incoming: Flags identifying accepted replacement Play records.

    Returns:
        State containing the replacements within the original clue group.
    """
    # Keep the old identity restriction but copy each new connection intact.
    fields = route_store._route_fields(original)

    def insert(index, carry):
        """Insert one replacement while preserving its observer association.

        Args:
            index: Incoming record to intersect with the old Save.
            carry: State containing previously inserted replacements.

        Returns:
            State with this nonempty alternative inserted or merged.
        """
        # Reading the immutable bank prevents reclaimed rows changing evidence.
        record = {name: values[:, index] for name, values in fields.items()}
        bits = retired[:, row] & record["route_variant_bits"]
        identities = original.route_identity_mask[:, row] & record["route_identity_mask"]
        record.update(
            route_variant_bits=bits,
            route_identity_mask=identities,
            route_group_id=original.route_group_id[:, row],
        )
        valid = incoming[:, index] & (bits != 0) & (identities != 0)
        return route_store.insert_route(carry, valid=valid, record=record)

    return jax.lax.fori_loop(0, incoming.shape[1], insert, state)


def replace_focus_saves(state, group_id, focus, memberships):
    """Replace obsolete Saves after accepting a focused Play clue.

    Args:
        state: Records including all accepted alternatives of the incoming group.
        group_id: Incoming clue-group identifiers, one per game.
        focus: Stable focused card identifiers, one per game.
        memberships: Accepted observer memberships, zero for disabled games.

    Returns:
        State with superseded Save memberships replaced by current Plays. Any
        allocation failure remains visible to the selected update's rollback.
    """
    # Retire only the affected observer's old role, keeping other views intact.
    bits, incoming = _replacement_memberships(state, group_id, focus, memberships)
    kinds = state.route_final_kind & hsm_types.ROUTE_KIND_MASK
    # Role replacement must leave earlier identity-only restrictions independent
    # of the new clue's dependencies and future lifetime.
    obsolete = (
        (kinds == int(hsm_types.RouteKind.SAVE))
        & (state.route_final_kind & hsm_types.ROUTE_IDENTITY_ONLY_FLAG == 0)
        & (state.route_group_id != group_id[:, None])
        & (state.route_focus_card_id == focus[:, None])
    )
    retired = jnp.where(obsolete, state.route_variant_bits & bits[:, None], 0)

    def replace():
        """Reclaim obsolete rows before inserting their current alternatives.

        Returns:
            Updated state whose old groups still constrain the same identities.
        """
        # Preserve an immutable source while freed rows become reusable storage.
        remaining = state.route_variant_bits & ~retired
        working = route_store.clear_route_rows(
            state.replace(route_variant_bits=remaining), remaining == 0
        )

        def replace_row(row, carry):
            """Visit only original Save rows that lost observer memberships.

            Args:
                row: Original route index.
                carry: State after earlier Save replacements.

            Returns:
                State with this original alternative reconciled.
            """
            # Most stored routes are unaffected by a focused re-clue.
            return jax.lax.cond(
                jnp.any(retired[:, row] != 0),
                lambda: _replace_saved_alternative(carry, state, row, retired, incoming),
                lambda: carry,
            )

        return jax.lax.fori_loop(0, retired.shape[1], replace_row, working)

    return jax.lax.cond(jnp.any(retired != 0), replace, lambda: state)


def _response_candidates(state):
    """Find original untried cards whose response roles remain live.

    Args:
        state: Current connection prescriptions and candidate progress.

    Returns:
        Boolean candidate flags shaped like the stored candidate card IDs.
    """
    # Completed stages and tried positions cannot acquire a replacement role.
    cards = state.route_candidate_card_ids
    kinds = state.route_prerequisite_kinds
    responding = (kinds == int(hsm_types.RouteKind.PROMPT)) | (
        kinds == int(hsm_types.RouteKind.FINESSE)
    ) | (kinds == int(hsm_types.RouteKind.CONDITIONAL_FINESSE))
    pending = route_state.remaining_prerequisites(state) & responding
    retained = route_state.retained_candidates(
        cards, state.route_candidate_indices, state.route_candidate_counts
    )
    return pending[..., None] & retained & route_constraints.eligible(state)


def candidate_split_memberships(state):
    """Find observers whose response candidates may need separate stored roles.

    Args:
        state: Original shared route bank, before expanding action queries.

    Returns:
        Observer memberships indexed by game and stable card ID.
    """
    # A sole supplier changes role in place; multiple suppliers may need a split.
    candidates = _response_candidates(state)
    multiple = jnp.sum(candidates, axis=-1, keepdims=True) > 1
    memberships = jnp.where(
        candidates & multiple, state.route_variant_bits[..., None, None], 0
    )
    batch_size = state.hand_card_ids.shape[0]
    return mask_reductions.lookup(
        state.route_candidate_card_ids.reshape(batch_size, -1),
        memberships.reshape(batch_size, -1),
        jnp.arange(hsm_types.MAX_CARDS)[None],
    )


def _candidate_branch(record, stage, allowed):
    """Restrict current suppliers while retaining a frozen prefix's geometry.

    Args:
        record: Complete original Route record without its stored row axis.
        stage: Prerequisite whose current suppliers are restricted.
        allowed: Original positions allowed to supply this branch.

    Returns:
        Record retaining every historical prefix position and selected suppliers.
    """
    # Change supplier eligibility while keeping the accepted prefix available.
    result = dict(record)
    bits = jnp.uint32(1) << jnp.arange(allowed.shape[-1], dtype=jnp.uint32)
    selected = mask_reductions.union(jnp.where(allowed, bits, 0), -1)
    shift = jnp.asarray(stage, jnp.uint32) * 5
    result["route_candidate_eligibility"] = (
        record["route_candidate_eligibility"] & ~(jnp.uint32(31) << shift)
    ) | (selected << shift)
    cards = record["route_candidate_card_ids"]
    frozen = (record["route_constraint_unavailable"] & route_constraints.FROZEN) != 0
    result["route_candidate_card_ids"] = cards.at[:, stage].set(jnp.where(
        allowed | frozen[:, None], cards[:, stage], jnp.int8(-1)
    ))
    return result


def _split_response_candidates(state, record, stage, focused, eligible):
    """Preserve other response candidates and make the focused candidate Play.

    Args:
        state: Working records with the affected old memberships released.
        record: Complete original connection with the affected memberships.
        stage: Prerequisite whose candidate roles are being separated.
        focused: Original positions naming the refocused card.
        eligible: Original untried candidate positions.

    Returns:
        State retaining both alternatives within the original clue group.
    """
    # Historical prefix positions survive even when their current role changes.
    cards = record["route_candidate_card_ids"]
    original = cards[:, stage]
    other = _candidate_branch(record, stage, eligible & ~focused)
    state = route_store.insert_route(
        state, valid=jnp.any(eligible & ~focused, axis=-1), record=other
    )

    # The focused branch keeps every dependency; only this supplier's role changes.
    current = _candidate_branch(record, stage, eligible & focused)
    current["route_prerequisite_kinds"] = record["route_prerequisite_kinds"].at[
        :, stage
    ].set(int(hsm_types.RouteKind.PLAY))
    # A conditional window has no single owner until one candidate becomes Play.
    owners, _ = route_state.card_owner_and_slot(state.hand_card_ids)
    card = jnp.max(jnp.where(focused, original, 0), axis=-1)
    batch = jnp.arange(cards.shape[0])
    current["route_prerequisite_owners"] = record["route_prerequisite_owners"].at[
        :, stage
    ].set(owners[batch, card])
    return route_store.insert_route(
        state, valid=jnp.any(eligible & focused, axis=-1), record=current
    )


def _replace_response_role(state, original, row, stage, focus, memberships, candidates):
    """Separate a focused supplier's role from its other response candidates.

    Args:
        state: Working records after earlier replacements.
        original: Immutable accepted records supplying the old relationships.
        row: Original route to reconcile.
        stage: Prerequisite position being reconciled.
        focus: Stable card IDs receiving the focused Play clue.
        memberships: Observers accepting the replacement interpretation.
        candidates: Original untried response positions for this prerequisite.

    Returns:
        State retaining the connection with its refocused supplier as Play.
    """
    # Read the complete original relationship before reclaiming any memberships.
    record = {
        name: values[:, row] for name, values in route_store._route_fields(original).items()
    }
    cards = record["route_candidate_card_ids"][:, stage]
    focused = cards == focus[:, None]
    retired = record["route_variant_bits"] & memberships
    retired = jnp.where(jnp.any(candidates & focused, axis=-1), retired, jnp.uint32(0))

    # Release only these observers, then reuse their row for the current role.
    remaining = state.route_variant_bits.at[:, row].set(
        state.route_variant_bits[:, row] & ~retired
    )
    state = route_store.clear_route_rows(
        state.replace(route_variant_bits=remaining), remaining == 0
    )
    record["route_variant_bits"] = retired
    return _split_response_candidates(state, record, stage, focused, candidates)


def _replace_stage_responses(state, stage, focus, memberships, group_id):
    """Reconcile one prerequisite position using its original candidate order.

    Args:
        state: Working records after earlier prerequisite positions.
        stage: Prerequisite position to reconcile.
        focus: Stable refocused card IDs.
        memberships: Observers accepting focused Play meanings.
        group_id: Incoming clue groups, whose own dependencies remain unchanged.

    Returns:
        State with only affected response alternatives split or replaced.
    """
    # Skip unrelated rows before constructing or copying complete records.
    candidates = _response_candidates(state)[:, :, stage]
    matching = jnp.any(
        candidates & (
            state.route_candidate_card_ids[:, :, stage] == focus[:, None, None]
        ), axis=-1,
    )
    matching &= (state.route_variant_bits & memberships[:, None]) != 0
    matching &= state.route_group_id != group_id[:, None]

    def replace(row, current):
        """Replace an original affected row without revisiting inserted copies.

        Args:
            row: Original route index for this prerequisite position.
            current: Records after preceding replacements.

        Returns:
            Records with this candidate's role reconciled where needed.
        """
        # The immutable stage snapshot prevents recycled rows becoming evidence.
        return jax.lax.cond(
            jnp.any(matching[:, row]),
            lambda: _replace_response_role(
                current, state, row, stage, focus,
                jnp.where(matching[:, row], memberships, jnp.uint32(0)),
                candidates[:, row],
            ),
            lambda: current,
        )

    return jax.lax.fori_loop(0, matching.shape[1], replace, state)


def replace_focus_meanings(state, group_id, focus, memberships):
    """Reconcile old focus meanings and supplier roles with an accepted clue.

    Args:
        state: Records including the complete incoming clue group.
        group_id: Incoming clue-group identifiers.
        focus: Stable focused card IDs.
        memberships: Observers accepting this incoming group.

    Returns:
        State with superseded roles replaced and independent duties preserved.
    """
    # Interpret the new clue before changing any earlier response prescriptions.
    bits, _ = _replacement_memberships(state, group_id, focus, memberships)

    def replace(stage, current):
        """Keep each old connection while replacing its focused response roles.

        Args:
            stage: Prerequisite position to reconcile.
            current: Records after preceding replacements.

        Returns:
            Records with this old relationship reconciled for affected observers.
        """
        # Incoming dependencies are evidence, not permission to retire other duties.
        return _replace_stage_responses(current, stage, focus, bits, group_id)

    changed = jax.lax.cond(
        jnp.any(bits != 0),
        lambda: jax.lax.fori_loop(0, hsm_types.MAX_PREREQUISITES, replace, state),
        lambda: state,
    )
    # Copy incoming dependencies only after old roles have been reconciled;
    # those new copies cannot provide evidence to replace their own roles.
    return replace_focus_saves(changed, group_id, focus, memberships)
