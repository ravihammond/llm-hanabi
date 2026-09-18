# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Validate incoming clue alternatives with all retained group relationships."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import copy_grounding
from obl.obl_train.conventions.h_group import group_choices
from obl.obl_train.conventions.h_group import grouped_grounding
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import observer_state
from obl.obl_train.conventions.h_group import semantic_queries


def _write_touches(bank, cards, masks):
    """Fill the reserved useful-touch rows of one scalar constraint bank.

    Args:
        bank: Scalar constraints with one reserved row per recipient hand slot.
        cards: Recipient Stable Card IDs [H].
        masks: Trusted useful-touch identity masks [H].

    Returns:
        Temporary bank including the incoming Good Touch facts.
    """
    # Fill only the reserved tail; retained facts keep their original positions.
    additions = {
        "good_touch_card_id": cards,
        "good_touch_identity_mask": masks,
        "good_touch_variant_bits": (masks != 0).astype(jnp.uint32),
    }
    return bank.replace(**{
        name: getattr(bank, name).at[:, -cards.shape[0]:].set(
            value[None].astype(getattr(bank, name).dtype)
        )
        for name, value in additions.items()
    })


def _write_meanings(bank, retained_routes, focus, unconditional, plan):
    """Fill reserved Routes with every incoming connection prescription.

    Args:
        bank: Scalar original bank with the incoming useful-touch facts.
        retained_routes: Original Route width before reserving incoming rows.
        focus: Canonical incoming Stable Card ID.
        unconditional: Packed immediate Play and Save union.
        plan: Incoming ConnectionPlan with its full stage/candidate dimensions.

    Returns:
        Temporary bank and membership requiring separate incoming alternatives.
    """
    # The first row has no prerequisite; every subsequent row keeps its own
    # complete prescription. None of these temporary rows becomes a variant.
    masks = jnp.concatenate((jnp.atleast_1d(unconditional), plan.identity_mask))
    valid = jnp.concatenate((jnp.atleast_1d(unconditional != 0), plan.valid))
    additions = {
        "route_variant_bits": valid.astype(jnp.uint32),
        "route_focus_card_id": jnp.full(masks.shape, focus, dtype=jnp.int8),
        "route_group_id": jnp.full(
            masks.shape, retained_routes, dtype=bank.route_group_id.dtype
        ),
        "route_identity_mask": masks,
        "route_final_kind": jnp.full(masks.shape, int(hsm_types.RouteKind.PLAY), jnp.int8),
        "route_cursor": jnp.zeros(masks.shape, dtype=jnp.int8),
    }
    fields = {
        "route_candidate_card_ids": (plan.candidate_card_ids, -1),
        "route_candidate_counts": (plan.candidate_counts, 0),
        "route_candidate_indices": (jnp.zeros_like(plan.candidate_counts), 0),
        "route_prerequisite_identity_masks": (plan.prerequisite_masks, 0),
        "route_prerequisite_kinds": (plan.prerequisite_kinds, 0),
        "route_prerequisite_owners": (plan.prerequisite_owners, -1),
        "route_prerequisite_count": (plan.prerequisite_count, 0),
    }
    for name, (value, fill) in fields.items():
        additions[name] = jnp.concatenate((jnp.full_like(value[:1], fill), value))
    bank = bank.replace(**{
        name: getattr(bank, name).at[:, retained_routes:].set(
            value[None].astype(getattr(bank, name).dtype)
        )
        for name, value in additions.items()
    })
    forced = jnp.arange(bank.route_identity_mask.shape[1]) >= retained_routes
    return bank, forced


def _repair_incoming(
    program, query, cards, touches, focus, unconditional, plan, touch_baseline,
    retained_conditional,
):
    """Require each new meaning to fit a complete retained explanation.

    Args:
        program: Shared original game, Route, and physical-card bank.
        query: Scalar prepared recipient MatchingQuery.
        cards: Recipient Stable Card IDs [H].
        touches: New trusted useful-touch masks [H].
        focus: Incoming canonical focus Stable Card ID.
        unconditional: Incoming immediate Play and Save union.
        plan: All incoming connection prescriptions.
        touch_baseline: Independent touch feasibility from ordinary matching.
        retained_conditional: Whether retained groups need complete-choice repair.

    Returns:
        Unconditional support, per-plan support, independent touch feasibility,
        and explicit complete-choice overflow.
    """
    # Build only one scalar bank. The action catalogue carries references to
    # original coordinates rather than replicating retained Route records.
    game, variant = query.coordinates
    retained_routes = program.state.route_identity_mask.shape[1]
    bank = grouped_grounding.prepare_query_bank(program.state, game, variant)
    bank = _write_touches(bank, cards, touches)
    frame = semantic_queries._query_frame(
        bank, query.owner, query.domains, query.valid, query.capacities
    )
    literal = copy_grounding.GroundedDomains(
        frame.domains, query.feasible[None, None, None],
        query.matching[None, None, None],
    )
    incoming, forced = _write_meanings(
        bank, retained_routes, focus, unconditional, plan
    )
    return _repair_incoming_queries(
        incoming, frame, literal, program.physical[game][None],
        program.unreachable[game][None], query.owner, retained_routes, forced,
        touch_baseline, retained_conditional,
    )


def _repair_incoming_queries(
    bank, frame, literal, physical, unreachable, owner, retained_routes, forced,
    touch_baseline, retained_conditional,
):
    """Check independent touches and incoming meanings through one repair loop.

    Args:
        bank: Scalar bank containing retained records and incoming touches/Routes.
        frame: Original outer-first matching geometry on singleton leading axes.
        literal: Original recipient witness, reused unchanged for both queries.
        physical: Exact physical masks outside the hidden matching frame.
        unreachable: Publicly unusable identity mask for this game.
        owner: Absolute recipient seat.
        retained_routes: Original Route width before the incoming extension.
        forced: Boolean Route mask selecting the incoming extension.
        touch_baseline: Ordinary independent-touch feasibility.
        retained_conditional: Whether touches require retained-group repair.

    Returns:
        Immediate/Save support, per-connection support, independent touch
        feasibility, and overflow from either logical query.
    """
    # Keep only the answers in the carry; both checks share one original bank.
    initial = (
        jnp.uint32(0),
        jnp.zeros((forced.size - retained_routes - 1,), dtype=jnp.uint32),
        touch_baseline,
        jnp.asarray(False),
    )

    def repair(index, accumulated):
        """Check touches before collecting each incoming meaning's support.

        Args:
            index: Zero for independent touches or one for incoming meanings.
            accumulated: Separate support masks, touch validity, and overflow.

        Returns:
            Updated answers without retaining banks or matching workspaces.
        """
        unconditional, connections, touch_feasible, overflow = accumulated
        checking_meanings = index == 1
        # Incoming facts apply to both checks; incoming Routes apply only later.
        selected = bank.replace(
            route_variant_bits=jnp.where(
                checking_meanings | ~forced[None], bank.route_variant_bits, 0
            )
        )
        result = grouped_grounding.repair_query_frame(
            selected, frame, literal, physical, unreachable, owner,
            forced_routes=forced & checking_meanings,
        )
        # Never use touch support as the witness or prerequisite for meanings.
        return (
            jnp.where(
                checking_meanings, result.focus_masks[retained_routes], unconditional
            ),
            jnp.where(
                checking_meanings, result.focus_masks[retained_routes + 1:], connections
            ),
            jnp.where(checking_meanings, touch_feasible, result.grounding.feasible),
            overflow | result.overflow,
        )

    # Ordinary touch feasibility is already exact without retained group repair.
    start = jnp.where(retained_conditional, jnp.int32(0), jnp.int32(1))
    return jax.lax.fori_loop(start, 2, repair, initial)


def accepted_meanings(pre, analysis, grounding, recipient, touches, unconditional, baseline):
    """Use joint group repair only where relationships require it.

    Args:
        pre: Flattened selected clue facts.
        analysis: Incoming clue meanings and complete connection prescriptions.
        grounding: Original shared constraints and recipient matching geometry.
        recipient: Prepared literal recipient witness.
        touches: Trusted incoming useful-touch masks [N, H].
        unconditional: Packed immediate Play and Save unions [N].
        baseline: Ordinary unconditional support and independent touch validity.

    Returns:
        Accepted unconditional masks, per-plan masks, touch validity, overflow.
    """
    # Ordinary clues retain the inexpensive matching calculation. Relationships
    # enter the same bounded complete-choice compiler used by retained notes.
    program = grounding.program
    memberships = observer_state.variant_membership(
        program.state.route_variant_bits, program.state.variant_outer.shape[1]
    )
    conditional = jnp.any(
        group_choices.conditional_membership(program.state, memberships), axis=-1
    )
    owners = jnp.clip(pre.target_player, 0, pre.view.hand_card_ids.shape[1] - 1)
    cards = pre.view.hand_card_ids[jnp.arange(owners.size), owners]
    queries = semantic_queries.MatchingQuery(
        grounding.query_coordinates, owners, recipient.identity_masks,
        grounding.recipient_valid, grounding.recipient_capacities,
        recipient.feasible & pre.active & (pre.action_kind >= 2)
        & (pre.target_player >= 0), recipient.matching,
    )

    def repair(row):
        """Validate one incoming group without expanding the shared bank.

        Args:
            row: Flattened action and observer row.

        Returns:
            Separate accepted meanings, touch feasibility, and overflow.
        """
        # Keep each connection's support separate even when a Save shares its
        # identity; that Save cannot lend its assignment to the connection.
        query = jax.tree.map(lambda value: value[row], queries)
        plan = jax.tree.map(lambda value: value[row], analysis.connection_plan)
        game, variant = query.coordinates
        enabled = query.feasible & (conditional[game, variant] | jnp.any(plan.valid))
        return jax.lax.cond(
            enabled,
            lambda: _repair_incoming(
                program, query, cards[row], touches[row], pre.focus_card_id[row],
                unconditional[row], plan, baseline[1][row], conditional[game, variant],
            ),
            lambda: (baseline[0][row], jnp.zeros_like(plan.identity_mask),
                     baseline[1][row], jnp.asarray(False)),
        )

    return jax.lax.map(repair, jnp.arange(pre.active.size))
