# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Validate incoming clue alternatives with all retained group relationships."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group.grouped_query_cache import QueryDemand
from rl.conventions.h_group import grounding_batches
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import query_frames
from rl.conventions.h_group import route_prescriptions
from rl.conventions.h_group import semantic_queries


def _write_touches(bank, cards, masks, strengths):
    """Fill the reserved positive touch rows of one scalar constraint bank.

    Args:
        bank: Scalar constraints with one reserved row per recipient hand slot.
        cards: Recipient Stable Card IDs [H].
        masks: Proposed positive touch identity masks [H].
        strengths: Useful-copy guarantees for those same positive facts [H].

    Returns:
        Temporary bank including the incoming Good Touch facts.
    """
    # Fill only the reserved tail; retained facts keep their original positions.
    additions = {
        "good_touch_card_id": cards,
        "good_touch_identity_mask": masks,
        "good_touch_variant_bits": (masks != 0).astype(jnp.uint32),
        "good_touch_evidence_kind": jnp.where(
            strengths, int(hsm_types.EvidenceKind.STRONG_POSITIVE),
            int(hsm_types.EvidenceKind.WEAK_POSITIVE),
        ),
    }
    return candidate_storage.update(bank, **{
        name: getattr(bank, name).at[:, -cards.shape[0]:].set(
            value[None].astype(getattr(bank, name).dtype)
        )
        for name, value in additions.items()
    })


def _write_meanings(bank, retained_routes, focus, unconditional, plan):
    """Fill reserved Routes with every incoming connection prescription.

    Args:
        bank: Scalar original bank with the incoming positive touch facts.
        retained_routes: Original Route width before reserving incoming rows.
        focus: Canonical incoming Stable Card ID.
        unconditional: Packed immediate Play and Save union.
        plan: Incoming ConnectionPlan with its full stage/candidate dimensions.

    Returns:
        Temporary bank and membership requiring separate incoming alternatives.
    """
    # The first row has no prerequisite; every subsequent row keeps its own
    # complete prescription. None of these temporary rows becomes a variant.
    fields = route_prescriptions.connection_fields(plan)
    metadata = dict(
        focus_card_id=focus, group_id=retained_routes,
        final_kind=int(hsm_types.RouteKind.PLAY),
    )
    connections = route_prescriptions.route_record(
        fields, variant_bits=plan.valid.astype(jnp.uint32), **metadata,
    )
    immediate = route_prescriptions.route_record(
        jax.tree.map(lambda value: value[:1], fields),
        variant_bits=(unconditional != 0).astype(jnp.uint32),
        identity_mask=jnp.atleast_1d(unconditional), connected=False, **metadata,
    )
    additions = jax.tree.map(
        lambda direct, connected: jnp.concatenate((direct, connected)),
        immediate, connections,
    )
    bank = candidate_storage.update(bank, **{
        name: getattr(bank, name).at[:, retained_routes:].set(
            value[None].astype(getattr(bank, name).dtype)
        )
        for name, value in additions.items()
    })
    forced = jnp.arange(bank.route_identity_mask.shape[1]) >= retained_routes
    return bank, forced


def _repair_incoming(
    program, query, cards, touches, filters, focus, unconditional, plan, touch_baseline,
    retained_conditional, strengths, *, self_hand_size, self_question,
):
    """Require each new meaning to fit a complete retained explanation.

    Args:
        program: Shared original game, Route, and physical-card bank.
        query: Scalar prepared recipient MatchingQuery.
        cards: Recipient Stable Card IDs [H].
        touches: Group positive masks followed by independent touches [G+1, H].
        filters: Focus identities belonging to each proposed group [G].
        focus: Incoming canonical focus Stable Card ID.
        unconditional: Incoming immediate Play and Save union.
        plan: All incoming connection prescriptions.
        touch_baseline: Independent touch feasibility from ordinary matching.
        retained_conditional: Whether retained groups need complete-choice repair.
        strengths: Useful-copy guarantees matching touches [G+1, H].
        self_hand_size: Static real-hand width shared by both query phases.
        self_question: Shared phase selecting compact SELF numerical geometry.

    Returns:
        Unconditional support, per-plan support, independent touch feasibility,
        and explicit complete-choice overflow.
    """
    # Build only one scalar bank. The action catalogue carries references to
    # original coordinates rather than replicating retained Route records.
    game, variant = query.coordinates
    retained_routes = program.state.route_identity_mask.shape[1]
    bank = grouped_grounding.prepare_query_bank(program.state, game, variant)
    prepared = query_frames.prepare_query(bank, query)
    incoming, forced = _write_meanings(
        bank, retained_routes, focus, unconditional, plan
    )
    return _repair_incoming_queries(
        incoming, prepared.frame, prepared.witness, program.physical[game][None],
        program.unreachable[game][None], query.owner, retained_routes, forced,
        touch_baseline, retained_conditional, cards, touches, filters, focus, strengths,
        self_hand_size=self_hand_size, self_question=self_question,
    )


def _repair_incoming_queries(
    bank, frame, literal, physical, unreachable, owner, retained_routes, forced,
    touch_baseline, retained_conditional, cards, touches, filters, focus, strengths,
    *, self_hand_size, self_question=None,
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
        touches: Group positive masks followed by independent touches [G+1, H].
        filters: Focus identity groups [G].
        focus: Incoming stable focus card ID.
        strengths: Useful-copy guarantees matching touches [G+1, H].
        self_hand_size: Static real-hand width, or None for a standalone foreign query.
        self_question: Shared hand phase, or None for a standalone static geometry.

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
        (touches[:-1] != touches[-1]) | (strengths[:-1] != strengths[-1])
    ))
    filters = jnp.where(distinct, filters, jnp.where(
        jnp.arange(filters.size) == 0, hsm_types.FULL_IDENTITY_MASK, 0
    ))
    touches = jnp.where(distinct, touches, touches[-1])
    strengths = jnp.where(distinct, strengths, strengths[-1])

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
            bank, cards, touches, filters, group, forced, checking_meanings, strengths,
        )
        result = grouped_grounding.repair_query_frame(
            selected, frame, literal, physical, unreachable, owner,
            demand=QueryDemand.MEANINGS,
            forced_routes=forced & checking_meanings,
            stop_after_first=~checking_meanings,
            self_hand_size=self_hand_size, self_question=self_question,
        )
        # Touches need only existence; meanings still collect complete support.
        # Never use touch support as the witness or prerequisite for meanings.
        incoming = result.focus_masks[retained_routes:]
        return (
            unconditional | jnp.where(checking_meanings, incoming[0], 0),
            connections | jnp.where(checking_meanings, incoming[1:], 0),
            jnp.where(checking_meanings,
                      touch_feasible | (distinct & jnp.any(incoming != 0)),
                      result.feasible),
            overflow | result.overflow,
        )

    # Ordinary touch feasibility is already exact without retained group repair.
    start = jnp.where(retained_conditional, jnp.int32(0), jnp.int32(1))
    # An empty incoming group adds no constraints beyond the completed touch proof.
    count = jnp.max(jnp.where(filters != 0, jnp.arange(filters.size) + 1, 0))
    end = 1 + jnp.where(jnp.any(forced & (bank.route_variant_bits[0] != 0)), count, 0)
    return jax.lax.fori_loop(start, end, repair, initial)


def _select_incoming_group(
    bank, cards, touches, filters, group, forced, meanings, strengths,
):
    """Pair one group's focus restrictions with that group's side promises.

    Args:
        bank: One scalar retained bank with reserved incoming routes.
        cards: Recipient stable card IDs.
        touches: Meaning-group touches followed by the independent touch vector.
        filters: Focus restrictions for those meaning groups.
        group: Selected meaning-group index.
        forced: Incoming-route flags on the full route axis.
        meanings: Whether to enable incoming meanings rather than touches alone.
        strengths: Useful-copy guarantees matching touches [G+1, H].

    Returns:
        A temporary bank containing precisely this query's correlated facts.
    """
    # Retained routes never inherit the new focus filter. The independent query
    # has no incoming routes, while each meaning keeps its own exact touches.
    bank = _write_touches(
        bank, cards, jnp.where(meanings, touches[group], touches[-1]),
        jnp.where(meanings, strengths[group], strengths[-1]),
    )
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
    strengths,
):
    """Use joint group repair only where relationships require it.

    Args:
        pre: Flattened selected clue facts.
        analysis: Incoming clue meanings and complete connection prescriptions.
        grounding: Original shared constraints and recipient matching geometry.
        recipient: Prepared literal recipient witness.
        touches: Group positive masks followed by independent touches [N, G+1, H].
        filters: Focus restrictions for each proposed group [N, G].
        unconditional: Packed immediate Play and Save unions [N].
        baseline: Ordinary unconditional support and independent touch validity.
        strengths: Useful-copy guarantees matching touches [N, G+1, H].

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
    queries = query_frames.saved_query(grounding, "recipient", owners)._replace(
        domains=recipient.identity_masks,
        feasible=recipient.feasible & pre.active & (pre.action_kind >= 2)
        & (pre.target_player >= 0), matching=recipient.matching,
    )
    required = queries.feasible & (
        conditional | jnp.any(analysis.connection_plan.valid, axis=-1)
    )

    def repair(row, *, self_hand_size, self_question):
        """Validate one incoming group without expanding the shared bank.

        Args:
            row: Flattened action and observer row.
            self_hand_size: Static real-hand width shared by both query phases.
            self_question: Hand phase shared by all mapped games.

        Returns:
            Separate accepted meanings, touch feasibility, and overflow.
        """
        # Keep each connection's support separate even when a Save shares its
        # identity; that Save cannot lend its assignment to the connection.
        query = jax.tree.map(lambda value: value[row], queries)
        plan = jax.tree.map(lambda value: value[row], analysis.connection_plan)
        return _repair_incoming(
            program, query, cards[row], touches[row], filters[row], pre.focus_card_id[row],
            unconditional[row], plan, baseline[1][row], conditional[row], strengths[row],
            self_hand_size=self_hand_size, self_question=self_question,
        )

    # Unchanged rows retain exact ordinary support, touch feasibility and overflow.
    unchanged = (
        baseline[0], jnp.zeros_like(analysis.connection_plan.identity_mask),
        baseline[1], jnp.zeros_like(pre.active),
    )
    return grounding_batches.map_query_families(
        repair, required, owners == pre.view.outer_observer, unchanged,
        hand_size=pre.view.hand_card_ids.shape[-1],
    )
