# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Validate incoming clue alternatives with all retained group relationships."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_queries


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
    program, query, cards, touches, filters, focus, unconditional, plan, touch_baseline,
    retained_conditional,
):
    """Require each new meaning to fit a complete retained explanation.

    Args:
        program: Shared original game, Route, and physical-card bank.
        query: Scalar prepared recipient MatchingQuery.
        cards: Recipient Stable Card IDs [H].
        touches: Group promises followed by independent touch masks [G+1, H].
        filters: Focus identities belonging to each proposed group [G].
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
        touch_baseline, retained_conditional, cards, touches, filters, focus,
    )


def _repair_incoming_queries(
    bank, frame, literal, physical, unreachable, owner, retained_routes, forced,
    touch_baseline, retained_conditional, cards, touches, filters, focus,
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
        cards: Recipient Stable Card IDs [H].
        touches: Group promises followed by independent touch masks [G+1, H].
        filters: Focus identity groups [G].
        focus: Incoming stable focus card ID.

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
    # Identical side consequences still use one union query. Only a meaningful
    # side difference requires the bounded sequence of separate explanations.
    distinct = jnp.any((filters != 0)[:, None] & (cards != focus)[None] & (
        touches[:-1] != touches[-1]
    ))
    filters = jnp.where(distinct, filters, jnp.where(
        jnp.arange(filters.size) == 0, hsm_types.FULL_IDENTITY_MASK, 0
    ))
    touches = jnp.where(distinct, touches, touches[-1])

    def repair(index, accumulated):
        """Check touches before collecting each incoming meaning's support.

        Args:
            index: Zero for independent touches, then one index per meaning group.
            accumulated: Separate support masks, touch validity, and overflow.

        Returns:
            Updated answers without retaining banks or matching workspaces.
        """
        unconditional, connections, touch_feasible, overflow = accumulated
        checking_meanings = index > 0
        group = jnp.maximum(index - 1, 0)
        selected = _select_incoming_group(
            bank, cards, touches, filters, group, forced, checking_meanings,
        )
        result = grouped_grounding.repair_query_frame(
            selected, frame, literal, physical, unreachable, owner,
            forced_routes=forced & checking_meanings,
            stop_after_first=~checking_meanings,
        )
        # Touches need only existence; meanings still collect complete support.
        # Never use touch support as the witness or prerequisite for meanings.
        incoming = result.focus_masks[retained_routes:]
        return (
            unconditional | jnp.where(checking_meanings, incoming[0], 0),
            connections | jnp.where(checking_meanings, incoming[1:], 0),
            jnp.where(checking_meanings,
                      touch_feasible | (distinct & jnp.any(incoming != 0)),
                      result.grounding.feasible),
            overflow | result.overflow,
        )

    # Ordinary touch feasibility is already exact without retained group repair.
    start = jnp.where(retained_conditional, jnp.int32(0), jnp.int32(1))
    # An empty incoming group adds no constraints beyond the completed touch proof.
    count = jnp.max(jnp.where(filters != 0, jnp.arange(filters.size) + 1, 0))
    end = 1 + jnp.where(jnp.any(forced & (bank.route_variant_bits[0] != 0)), count, 0)
    return jax.lax.fori_loop(start, end, repair, initial)


def _select_incoming_group(bank, cards, touches, filters, group, forced, meanings):
    """Pair one group's focus restrictions with that group's side promises.

    Args:
        bank: One scalar retained bank with reserved incoming routes.
        cards: Recipient stable card IDs.
        touches: Meaning-group touches followed by the independent touch vector.
        filters: Focus restrictions for those meaning groups.
        group: Selected meaning-group index.
        forced: Incoming-route flags on the full route axis.
        meanings: Whether to enable incoming meanings rather than touches alone.

    Returns:
        A temporary bank containing precisely this query's correlated facts.
    """
    # Retained routes never inherit the new focus filter. The independent query
    # has no incoming routes, while each meaning keeps its own exact touches.
    bank = _write_touches(bank, cards, jnp.where(meanings, touches[group], touches[-1]))
    masks = bank.route_identity_mask & jnp.where(
        forced[None], filters[group], hsm_types.FULL_IDENTITY_MASK
    )
    return bank.replace(
        route_identity_mask=masks,
        route_variant_bits=jnp.where(
            (meanings | ~forced[None]) & (masks != 0), bank.route_variant_bits, 0
        ),
    )


def accepted_meanings(
    pre, analysis, grounding, recipient, touches, filters, unconditional, baseline,
):
    """Use joint group repair only where relationships require it.

    Args:
        pre: Flattened selected clue facts.
        analysis: Incoming clue meanings and complete connection prescriptions.
        grounding: Original shared constraints and recipient matching geometry.
        recipient: Prepared literal recipient witness.
        touches: Group promises followed by independent touch masks [N, G+1, H].
        filters: Focus restrictions for each proposed group [N, G].
        unconditional: Packed immediate Play and Save unions [N].
        baseline: Ordinary unconditional support and independent touch validity.

    Returns:
        Accepted unconditional masks, per-plan masks, touch validity, overflow.
    """
    # Ordinary clues retain the inexpensive matching calculation. Relationships
    # enter the same bounded complete-choice compiler used by retained notes.
    program = grounding.program
    conditional = semantic_queries.conditional_query_mask(
        program, grounding.query_coordinates
    )
    owners = jnp.clip(pre.target_player, 0, pre.view.hand_card_ids.shape[1] - 1)
    cards = pre.view.hand_card_ids[jnp.arange(owners.size), owners]
    queries = semantic_queries.MatchingQuery(
        grounding.query_coordinates, owners, recipient.identity_masks,
        grounding.recipient_valid, grounding.recipient_capacities,
        recipient.feasible & pre.active & (pre.action_kind >= 2)
        & (pre.target_player >= 0), recipient.matching,
    )
    required = queries.feasible & (
        conditional | jnp.any(analysis.connection_plan.valid, axis=-1)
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
        return jax.lax.cond(
            required[row],
            lambda: _repair_incoming(
                program, query, cards[row], touches[row], filters[row], pre.focus_card_id[row],
                unconditional[row], plan, baseline[1][row], conditional[row],
            ),
            lambda: (baseline[0][row], jnp.zeros_like(plan.identity_mask),
                     baseline[1][row], jnp.asarray(False)),
        )

    # With no required query, every original row would return this same baseline.
    return jax.lax.cond(
        jnp.any(required),
        lambda: jax.lax.map(repair, jnp.arange(pre.active.size)),
        lambda: (baseline[0], jnp.zeros_like(analysis.connection_plan.identity_mask),
                 baseline[1], jnp.zeros_like(pre.active)),
    )
