# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Validate incoming clue alternatives with all retained group relationships."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rl.conventions.h_group import clue_routes
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import group_choices
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import route_replacement
from rl.conventions.h_group import route_store
from rl.conventions.h_group import semantic_queries


def _replacement_fits(pre, grounding, meanings, available, row):
    """Count a tight clue's current records using the committed insertion policy.

    Args:
        pre: Flattened candidate facts identifying the focus and active rows.
        grounding: Original shared route bank and candidate coordinates.
        meanings: Direct, connected, and Save alternatives for these candidates.
        available: Globally unused route slots for each candidate.
        row: Candidate and observer coordinate being checked.

    Returns:
        Whether this observer's net additional records fit the available space.
    """
    # Inspect one observer bank; never replicate storage across the catalogue.
    game, variant = grounding.query_coordinates[row]
    bank = grouped_grounding.select_query_bank(grounding.program.state, game, variant)
    original_count = jnp.sum(bank.route_variant_bits != 0)
    working = route_store.extend_routes(bank, hsm_types.MAX_CONNECTION_LANES + 4)
    incoming = jax.tree.map(lambda value: value[row][None], meanings)
    all_identities = jnp.full((1,), (1 << hsm_types.NUM_IDENTITIES) - 1, jnp.uint32)
    working = clue_routes.insert_group(
        working, pre.focus_card_id[row][None], incoming,
        jnp.ones((1,), jnp.bool_), jnp.ones((1,), jnp.uint32),
        all_identities, all_identities, route_store.available_group_id(bank),
    )
    additional = jnp.sum(working.route_variant_bits != 0) - original_count
    return ~working.capacity_overflow[0] & (additional <= available[row])


def replacement_capacity(pre, grounding, direct, plan, save, ordinary):
    """Check replacement storage when a clue may reclaim or split old records.

    Args:
        pre: Candidate facts identifying the focus and active rows.
        grounding: Original shared route bank and candidate coordinates.
        direct: Proposed immediate Play identities.
        plan: Proposed complete connection prescriptions.
        save: Proposed protective meanings.
        ordinary: Existing free-slot admission result for each candidate.

    Returns:
        Admission flags accounting for replacement and equivalent-group reuse.
    """
    # Query a small card lookup instead of expanding records across the catalogue.
    if grounding.program is None:
        return ordinary
    splits = route_replacement.candidate_split_memberships(grounding.program.state)
    game, variant = grounding.query_coordinates.T
    focus = jnp.clip(pre.focus_card_id, 0, hsm_types.MAX_CARDS - 1)
    observer_bit = jnp.left_shift(jnp.uint32(1), variant.astype(jnp.uint32))
    may_split = (splits[game, focus] & observer_bit) != 0
    needed = (~ordinary | may_split) & pre.active & (pre.action_kind >= 2)
    meanings = clue_routes.FocusMeanings(direct, plan, save)

    def inspect(row):
        """Inspect only a candidate that needs to reclaim existing records.

        Args:
            row: Flattened candidate and observer coordinate.

        Returns:
            This candidate's capacity result without mutating persistent state.
        """
        # Both paths return a Boolean; the temporary bank never escapes.
        return jax.lax.cond(
            needed[row],
            lambda: _replacement_fits(
                pre, grounding, meanings, pre.view.route_slots_available, row
            ),
            lambda: ordinary[row],
        )

    return jax.lax.cond(
        jnp.any(needed), lambda: jax.lax.map(inspect, jnp.arange(ordinary.size)),
        lambda: ordinary,
    )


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
    games, variants = queries.coordinates.T
    required = queries.feasible & (
        conditional[games, variants] | jnp.any(analysis.connection_plan.valid, axis=-1)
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
        return jax.lax.cond(
            required[row],
            lambda: _repair_incoming(
                program, query, cards[row], touches[row], pre.focus_card_id[row],
                unconditional[row], plan, baseline[1][row], conditional[game, variant],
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
