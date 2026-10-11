# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain original explanations until public evidence rules them out."""

import functools

import jax
import jax.numpy as jnp

from rl.conventions.h_group import belief_projection
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import grounding_batches
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import grouped_query_cache
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import query_frames


def _event_domains(state, transition):
    """Apply public evidence while retaining the original hand coordinates.

    Args:
        state: Original stable cards before removal or drawing.
        transition: Accepted public event and its before/after literal knowledge.

    Returns:
        Original hand domains conditioned on clues and the revealed identity.
    """
    # Match surviving cards by identity, so a replacement draw cannot inherit
    # the removed card's old promises or its newly public identity.
    cards = state.hand_card_ids
    present = (cards[..., None] >= 0) & (
        cards[..., None] == transition.next_hand_card_ids[:, :, None, :]
    )
    surviving = jnp.bitwise_or.reduce(jnp.where(
        present, transition.owner_identity_masks[:, :, None, :], jnp.uint32(0)
    ), axis=-1)
    revealed = jnp.left_shift(
        jnp.uint32(1), jnp.maximum(transition.revealed_identity, 0).astype(jnp.uint32)
    )
    removed = (cards >= 0) & (cards == transition.removed_card_id[:, None, None])
    conditioned = jnp.where(removed, revealed[:, None, None], surviving)
    original = transition.prior_owner_identity_masks
    return original & jnp.where(transition.accepted[:, None, None], conditioned, original)


def _possible_for_owner(
    state, literal, physical, domains, variant, owner, *, self_hand_size, self_question,
):
    """Check one original observer-owner explanation against the public event.

    Args:
        state: One game's original meanings before their roles expire.
        literal: Shared event-conditioned literal frames and complete witnesses.
        physical: Original visible physical cards.
        domains: Public literal domains on the original hand coordinates.
        variant: Original observer membership being considered for removal.
        owner: Modeled owner whose hand is hidden with the observer's.
        self_hand_size: Static real-hand width shared by the owner schedule.
        self_question: Shared phase selecting the compact SELF numerical problem.

    Returns:
        Whether a complete witness exists or incomplete admission prevents proof.
    """
    # A current SELF failure is not evidence against another player's model.
    outer = state.variant_outer[0, variant]
    query = query_frames.select_query(literal.frames, literal.grounded, (0, outer, owner))
    bank = grouped_grounding.select_query_bank(state, jnp.int32(0), variant)
    feasible, overflow = grouped_grounding.repair_query_frame(
        bank, query.frame, query.witness, physical, literal.unreachable, owner,
        demand=grouped_query_cache.QueryDemand.EXISTS,
        owner_domains=domains, self_hand_size=self_hand_size, self_question=self_question,
    )
    # An unfinished proof cannot erase old knowledge or create sticky overflow.
    return feasible | overflow


def _retained_explanations(state, work, transition, pending, keep):
    """Check only dormant rows, sharing unchanged public preparation.

    Args:
        state: One game's original observer bank.
        work: Original classification, physical cards and public board.
        transition: Public evidence to condition before retiring old roles.
        pending: Original variant rows lacking a current SELF witness.
        keep: Existing live or unused rows, before checking dormant rows.

    Returns:
        Retention flags, including every explanation possible in an owner frame.
    """
    # Use the old board: a revealed useful supplier must constrain the original
    # explanation before playing it makes that identity permanently useless.
    domains = _event_domains(state, transition)
    physical = work.views.grounding.program.physical
    fireworks = work.views.public_fireworks[:, 0]
    discards = work.views.public_discards[:, 0]
    literal = belief_projection.prepare_literal_boundary(
        state, domains, physical, copy_grounding.public_copy_capacities(fireworks, discards),
        fireworks, discards,
    )

    def possible(variant):
        """Stop after any owner preserves this original explanation.

        Args:
            variant: Original observer row selected from the pending bank.

        Returns:
            Whether at least one owner's complete question prevents deletion.
        """
        # Only the local owner questions are sequential; games remain mapped.
        outer = state.variant_outer[0, variant]
        check = functools.partial(
            _possible_for_owner, state, literal, physical, domains, variant,
            self_hand_size=state.hand_card_ids.shape[-1],
        )

        def visit(offset, retained):
            """Try the next owner only while disproof remains possible.

            Args:
                offset: Shared owner offset, beginning with the original observer.
                retained: Whether an earlier owner already prevented deletion.

            Returns:
                Retention including this owner, or the previously proved result.
            """
            # Finding a witness ends this existence question without discarding
            # the complete admission check performed inside that owner's solve.
            owner = (outer + offset) % state.hand_card_ids.shape[1]
            return grounding_batches.run_if_needed(
                ~retained, lambda: check(owner, self_question=offset == 0), retained,
            )

        # One fixed local schedule shares preparation without mixing owners'
        # facts. Its first phase still uses one hand and later phases use two.
        return jax.lax.fori_loop(0, state.hand_card_ids.shape[1], visit, jnp.asarray(False))

    return grounding_batches.map_active_rows(possible, pending[0], keep[0])[None]


def _current_witness_survives(state, work, transition):
    """Reuse current SELF support only if it permits the accepted public reveal.

    Args:
        state: Original observer rows before their hand positions move.
        work: Complete original classification with observer support masks.
        transition: Accepted action and its revealed card, if any.

    Returns:
        Rows already proved possible after conditioning the revealed identity.
    """
    # A live actor branch can still disagree with its now-public card. Conversely,
    # a dormant SELF row needs a raw owner-frame proof rather than deletion.
    width = state.hand_card_ids.shape[-1]
    slot = jnp.clip(transition.removed_slot.astype(jnp.int32), 0, width - 1)
    domains = work.views.grounding.observer_domains[..., :width]
    support = jnp.take_along_axis(domains, slot[:, None, None], axis=-1)[..., 0]
    bit = jnp.left_shift(
        jnp.uint32(1), jnp.maximum(transition.revealed_identity, 0).astype(jnp.uint32)
    )
    reveal = transition.accepted & (transition.removed_slot >= 0)
    reveal &= transition.revealed_identity >= 0
    actor = state.variant_outer[:, :work.shape[2]] == work.views.subject_player
    return work.views.variant_live & (~(reveal[:, None] & actor) | ((support & bit[:, None]) != 0))


def retain_possible_variants(state, work, transition):
    """Remove only explanations disproved in every relevant owner frame.

    Args:
        state: One game's original bank inside the outer parallel game map.
        work: Selected-action classification on the same original observer rows.
        transition: Real public event, before stable-card and role advancement.

    Returns:
        The original state with disproved variant memberships reclaimed.
    """
    # Most turns have no dormant rows. Keep their completed SELF proofs and do
    # no new matching; only ambiguous deletion decisions need the raw family.
    count = work.shape[2]
    stored = state.variant_outer[:, :count] >= 0
    keep = ~stored | _current_witness_survives(state, work, transition)
    keep |= work.views.capacity_overflow | state.capacity_overflow[:, None]
    pending = ~keep
    keep = grounding_batches.run_if_needed(
        jnp.any(pending),
        lambda: _retained_explanations(state, work, transition, pending, keep), keep,
    )
    return observer_state.retain_variants(state, keep, count)
