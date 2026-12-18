# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Use one original window for both kinds of supplier certificate."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import duplicates, hsm_types, prompt_waits, provenance
from . import record_geometry, supplier_fold, support_lanes, workers


class Originals(NamedTuple):
    """Keep the same current cards and permitted readers through both proofs.

    Attributes:
        positions: Current positions of original cards in response order.
        present: Unspent positions after literal presence and cursor checks.
        bits: Stable physical evidence for each position.
        visible: Stable IDs of originals visible to this reader.
    """

    positions: jax.Array
    present: jax.Array
    bits: jax.Array
    visible: jax.Array


def _originals(route, geometry, cards, visible):
    """Read prepared response membership once for all original stages."""
    # A lower fallback keeps the original evidence on a passed supplier.
    flags = geometry.flags
    positions = geometry.positions.astype(jnp.int32)
    order = jnp.arange(positions.shape[-1])
    present = ((flags[:, None] >> order) & 1) != 0
    retry = (flags & record_geometry.FOCUS_FALLBACK_FLAG) != 0
    cursor = jnp.where(retry, 0, route.cursor)
    present = record_geometry.response_membership(present, cursor)
    bits = provenance.card_bits(cards[positions])
    readers = jnp.where(visible[positions, None], bits, 0)
    return Originals(positions, present, bits, readers)


def _ordinary(route, geometry, original, domains, proof, dependency, reader, active_only):
    """Compute each stage's unique original supplier against the same support.

    Args:
        route: Original Play lane and retained response progress.
        geometry: Prepared public membership and answer flags.
        original: Shared positions, membership and stable reader evidence.
        domains: Frozen numerical reader before this certificate.
        proof: Dependencies of those frozen domains.
        dependency: Original focus dependency.
        reader: Original visible focus reader.
        active_only: Whether only a current useful obligation is wanted.

    Returns:
        The last valid ordinary stage certificate for each physical card.
    """
    # A recorded answer ends the identity question. Mere public retirement
    # can still leave an original supplier, even when its duty has ended.
    positions, present = original.positions, original.present
    masks = route.stage_identity_masks
    compatible = present & ((domains[positions] & masks[:, None]) != 0)
    unanswered = (geometry.flags & 32) == 0
    unique = (route.stage_roles != 0) & unanswered & (compatible.sum(-1) == 1)
    membership = route.candidate_enabled & hsm_types.CANDIDATE_MEMBERSHIP_MASK
    ambiguous = route.conditional & route.stage_retired
    unique &= ~ambiguous | duplicates.singleton(membership >> route.cursor)
    if active_only:
        unique &= ~route.retired & ~route.done & ~route.stage_retired

    # A unique candidate has exactly one position to add. Its own identity
    # is never used as evidence behind eliminating the other originals.
    selected = jnp.sum(jnp.where(compatible, positions, 0), -1)
    used = jnp.where((present & ~compatible)[..., None], proof[positions], 0)
    seen = jnp.where(present[..., None], original.visible, 0)
    known = (route.stage_roles == 1) | (route.stage_roles == 2)
    packets = supplier_fold.SourceProofs(
        masks, dependency | provenance.union(used, 1),
        reader | provenance.union(seen, 1), known)
    return jnp.where(unique, selected, -1), packets


def _attempts(positions, valid, words, mask, available, prompt, waits, outside):
    """Advance only the rank frontier and mark the positions actually visited.

    Args:
        positions: Current hand positions in the original response order.
        valid: Eligible originals after earlier successful suppliers.
        words: Frozen original domains for these candidates.
        mask: The required stage identity.
        available: Current hypothetical stack frontier.
        prompt: Whether this stage has a live Prompt.
        waits: Original outside predecessors for each candidate, if any.
        outside: Currently valid outside evidence.

    Returns:
        Certified slot, visited positions, incidental replies and next ranks.
    """
    # The last possible supplier determines whether finding a matching reply
    # can still advance this stage's hypothetical frontier.
    order = jnp.arange(positions.size)
    compatible = valid & ((words & mask) != 0)
    last = jnp.max(jnp.where(compatible, order, -1))
    pending = prompt
    selected = jnp.int32(-1)
    visited = jnp.uint32(0)
    incidental = jnp.uint32(0)

    def attempt(index, state):
        """Keep the earlier visited positions and the ranks they unlocked."""
        # Only a legal incidental response can pass the turn to another card.
        pending, selected, visited, incidental, available = state
        trying = pending & valid[index]
        wait = jnp.uint32(0) if waits is None else waits[index]
        safe, future, allowed = prompt_waits.attempt(
            words[index], mask, available, wait, outside)
        safe = jnp.where(allowed, safe, 0)
        found = (safe & mask) != 0
        certain = trying & found & duplicates.singleton(safe) & (safe == mask)
        selected = jnp.where(certain, positions[index], selected)

        # Attempt order matters for ranks. Proofs are unions, so they can be
        # read once after the position labels are known.
        visited |= trying.astype(jnp.uint32) << jnp.uint32(index)
        passed = trying & (safe != 0) & ~found
        incidental |= passed.astype(jnp.uint32) << jnp.uint32(index)
        advanced = support_lanes.advance_prefix_ranks(future, safe)
        available = jnp.where(trying & (~found | (last > index)), advanced, available)
        pending &= ~(trying & ((safe == 0) | found))

        return pending, selected, visited, incidental, available

    state = pending, selected, visited, incidental, available
    if workers.parallel_tiles():
        for index in range(positions.size):
            state = attempt(index, state)
    else:
        state = jax.lax.fori_loop(0, positions.size, attempt, state)
    _, selected, visited, incidental, available = state
    flags = jnp.uint32(1) << order.astype(jnp.uint32)
    return selected, (visited & flags) != 0, (incidental & flags) != 0, available


def _prompts(route, geometry, original, literal, proof, dependency, reader, playable):
    """Carry consumed positions, dependencies and provisional ranks between stages.

    Args:
        route: Frozen original Play lane and its permission flags.
        geometry: Original attempt waits and current eligible suppliers.
        original: Shared candidate positions and evidence.
        literal: Original raw domains intersected with ordinary grounding.
        proof: Dependencies of the original raw domains.
        dependency: Original hidden focus dependency.
        reader: Visible focus reader.
        playable: Next rank available on each public stack.

    Returns:
        Last valid Prompt certificate for each physical slot.
    """
    # Consuming a physical card removes every later occurrence. An earlier
    # non-Prompt stage can still contribute evidence to a later Prompt.
    positions = original.positions
    labels = jnp.uint32(1) << positions.astype(jnp.uint32)
    words, dependencies = literal[positions], proof[positions]
    consumed = jnp.uint32(0)
    active = (route.stage_roles != 0) & ~route.done & ~route.stage_retired

    def advance(carry, stage):
        """Retain a single certificate before passing the prefix forward."""
        # A repeated card loses eligibility as soon as a stage claims it.
        consumed, dependency, playable = carry
        valid = original.present[stage] & ((labels[stage] & consumed) == 0)
        mask = route.stage_identity_masks[stage]
        prompt = active[stage] & (route.stage_roles[stage] == 2)
        card, visited, incidental, playable = _attempts(
            positions[stage], valid, words[stage], mask, playable, prompt,
            *prompt_waits.stage(geometry, stage))

        # A packet is selected only at a certain final reply. Its evidence
        # includes the whole prefix through that reply, in its own reader.
        bits = original.bits[stage]
        premise = dependencies[stage] | bits
        required = dependency | provenance.union(jnp.where(visited[:, None], premise, 0), 0)
        seen = reader | provenance.union(
            jnp.where(visited[:, None], original.visible[stage], 0), 0)
        packet = supplier_fold.SourceProofs(mask, required, seen, card >= 0)

        # Later stages inherit all valid original IDs but only the earlier
        # incidental replies' dependencies. A selected answer is now spent.
        spent = jnp.uint32(1) << jnp.maximum(card, 0).astype(jnp.uint32)
        consumed |= jnp.where(card >= 0, spent, 0)
        window = jnp.where(valid[:, None], bits, 0)
        extra = jnp.where(incidental[:, None], dependencies[stage], 0)
        dependency |= jnp.where(active[stage], provenance.union(window | extra, 0), 0)
        advanced = (playable & ~mask) | ((mask & ~jnp.uint32(support_lanes.FIVES)) << 1)
        playable = jnp.where(active[stage], advanced, playable)

        return (consumed, dependency, playable), (card, packet)

    carry = consumed, dependency, playable
    if workers.parallel_tiles():
        result = []
        for stage in range(hsm_types.MAX_STAGES):
            carry, row = advance(carry, stage)
            result.append(row)
        return jax.tree.map(lambda *values: jnp.stack(values), *result)
    _, packets = jax.lax.scan(advance, carry, jnp.arange(hsm_types.MAX_STAGES))
    return packets


def collect(routes, geometry, cards, readers, proof, hidden, dependency, visible,
            literal, original_proof, playable, active_only):
    """Calculate both supplier channels using the same original positions.

    Args:
        routes: Original Play lanes before any evidence is applied.
        geometry: Corresponding window positions and original response flags.
        cards: Current physical stable IDs.
        readers: Identity domains for this observer and owner.
        proof: Current support dependencies.
        hidden: Concealed hands in the current reader scope.
        dependency: Evidence required to read the original hidden focus.
        visible: Public focus reader bits.
        literal: Raw domains intersected with ordinary grounding.
        original_proof: Original unary evidence.
        playable: Current public ranks.
        active_only: Whether only current useful obligations are needed.

    Returns:
        The selected ordinary or Prompt certificate for each lane and card.
    """
    # Alternatives stay separate until the caller checks every compatible one.
    def lane(route, window):
        """Read the original candidates once for both proof channels."""
        # Prompt claims can be cheaper than an ordinary proof of the same card.
        original = _originals(route, window, cards, ~hidden)
        direct = _ordinary(route, window, original, readers, proof,
                           dependency, visible, active_only)
        if active_only:
            return supplier_fold.winner(direct, None, cards.size)
        prompts = _prompts(route, window, original, literal, original_proof,
                           dependency, visible, playable)
        return supplier_fold.winner(direct, prompts, cards.size)

    return jax.vmap(lane)(routes, geometry)
