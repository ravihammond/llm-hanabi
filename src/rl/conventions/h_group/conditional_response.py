# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Expose a conditional response's focus alternatives to the existing proof."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import batching
from rl.conventions.h_group import conditional_finesse
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import response_resolution
from rl.conventions.h_group import route_state
from rl.conventions.h_group import route_store


def _answered_rows(state, pre, transition, follows):
    """Find trusted plays matching original external conditional candidates.

    Args:
        state: Original live-retained Route bank.
        pre: Selected original actor, action, and Stable Card ID.
        transition: Actual accepted public reveal and successful-play flag.
        follows: Original classified Follow flags, without reclassification.

    Returns:
        Boolean Route flags and each current prerequisite's required identity.
    """
    # A focus supplying its lower identity never demonstrates the higher branch.
    cards, required, retained, pending = conditional_finesse.current_window(state)
    selected, matches, successful = route_state.response_event(
        required[..., None], cards, pre.action_kind, pre.card_id, transition
    )
    external = pre.card_id[:, None] != state.route_focus_card_id
    answered = pending & external & jnp.any(retained & selected & matches & successful, -1)
    answered &= (state.route_variant_bits != 0) & transition.accepted[:, None]
    answered &= follows[:, None] & ~state.capacity_overflow[:, None]
    # Only a genuinely higher focus alternative can explain this blind response.
    return answered & ((state.route_identity_mask & ~required) != 0), required


def _higher_record(record, stage, actor, card):
    """Name the revealed original supplier in an explicit higher-focus branch.

    Args:
        record: Complete original record without its stored row axis.
        stage: Current prerequisite positions by game.
        actor: Public acting seats.
        card: Revealed original Stable Card IDs.

    Returns:
        An explicit Finesse record with unchanged earlier identity conditions.
    """
    # Conditional windows carry no ordered Prompt prefix. The public reveal
    # selects one original supplier; previous stages retain their exact geometry.
    result = dict(record)
    batch = jnp.arange(card.shape[0])
    cards = record["route_candidate_card_ids"]
    selected = jnp.full((cards.shape[0], cards.shape[2]), -1, jnp.int8).at[:, 0].set(
        card.astype(jnp.int8)
    )
    result["route_candidate_card_ids"] = cards.at[batch, stage].set(selected)
    for name, value in (
        ("route_candidate_counts", 1), ("route_candidate_indices", 0),
        ("route_prerequisite_kinds", int(hsm_types.RouteKind.FINESSE)),
        ("route_prerequisite_owners", actor),
    ):
        result[name] = record[name].at[batch, stage].set(jnp.asarray(value, record[name].dtype))
    shift = stage.astype(jnp.uint32) * 5
    result["route_candidate_eligibility"] = (
        record["route_candidate_eligibility"] & ~(jnp.uint32(31) << shift)
    ) | (jnp.uint32(1) << shift)
    # A previously certified non-Prompt stage keeps its identity condition,
    # now expressed on the same revealed card at the canonical first position.
    result["route_constraint_starts"] = record["route_constraint_starts"] & ~(
        jnp.uint16(7) << (stage.astype(jnp.uint16) * 3)
    )
    return result


def _expand_row(current, original, row, memberships, required, pre):
    """Split one original compressed row without mixing its observer meanings.

    Args:
        current: Working bank after earlier complete row expansions.
        original: Immutable source of every original record.
        row: Original record being expanded.
        memberships: Original observers whose play needs response evidence.
        required: Current prerequisite identity masks for every Route.
        pre: Selected original actor and card.

    Returns:
        Bank with the higher response and original relation as same-group records.
    """
    record = {name: value[:, row] for name, value in route_store._route_fields(original).items()}
    enabled = memberships != 0
    higher = record["route_identity_mask"] & ~required[:, row]
    response = _higher_record(record, record["route_cursor"], pre.actor, pre.card_id)
    response["route_identity_mask"] = higher
    response["route_variant_bits"] = memberships
    changes = {}
    for name, values in route_store._route_fields(current).items():
        mask = enabled.reshape(enabled.shape + (1,) * (values.ndim - 2))
        changes[name] = values.at[:, row].set(jnp.where(mask, response[name], values[:, row]))
    current = candidate_storage.update(current, **changes)
    # Another group may explain this play while this group retains any original
    # supplier or focus. Keep its complete relation as a non-supporting branch;
    # the shared proof requires some group to select an explicit response.
    return route_store.insert_route(current, valid=enabled, record=record)


def expand_answered_alternatives(state, views, pre, transition, follows):
    """Make existing complete response proofs distinguish compressed fallbacks.

    Args:
        state: Original live-retained compact bank.
        views: Unchanged original observer and literal matching witnesses.
        pre: Selected public action fields.
        transition: Actual accepted reveal.
        follows: Original classification, used only as a trust gate.

    Returns:
        Equivalent response bank and views with remapped effective row indices.
        Insufficient Route capacity restores the original bank with overflow.
    """
    # Only observers lacking an independent reason need the additional response
    # branch; their original full relation remains available to other groups.
    answered, required = _answered_rows(state, pre, transition, follows)
    independent = response_resolution._independent_card_playable(
        state, views, pre.card_id, identity_masks.playable_mask(views.public_fireworks[:, 0])
    )
    membership = observer_state.variant_membership(state.route_variant_bits, independent.shape[1])
    bits = jnp.uint32(1) << jnp.arange(independent.shape[1], dtype=jnp.uint32)
    responding = mask_reductions.union(jnp.where(
        membership & ~independent[..., None], bits[None, :, None], jnp.uint32(0)
    ), axis=1)
    responding = jnp.where(answered, responding, jnp.uint32(0))
    answered = responding != 0

    def expand(row, current):
        """Expand one original row whose response lacks an independent reason.

        Args:
            row: Original conditional record index.
            current: Working bank after earlier exact expansions.

        Returns:
            Bank including this row's explicit original alternatives.
        """
        # Read each source from the immutable bank, regardless of earlier inserts.
        return jax.lax.cond(
            jnp.any(answered[:, row]),
            lambda: _expand_row(current, state, row, responding[:, row], required, pre),
            lambda: current,
        )

    changed = jax.lax.cond(
        jnp.any(answered),
        lambda: jax.lax.fori_loop(0, state.route_variant_bits.shape[-1], expand, state),
        lambda: state,
    )
    failed = changed.capacity_overflow & ~state.capacity_overflow
    changed = batching.select_lanes(failed, state, changed).replace(
        capacity_overflow=changed.capacity_overflow
    )
    indices = jnp.where(
        answered[:, None] & ~failed[:, None, None], jnp.int8(0), views.effective_route_indices
    )
    return changed, views.replace(effective_route_indices=indices)
