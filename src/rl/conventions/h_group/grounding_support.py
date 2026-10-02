# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Find all possible identities from one complete card assignment.

Use replacement chains to find every supported identity through
supported_identity_masks. Use the optional duplicate check to ask whether each
possibility can supply another useful copy.

Use N <= 32 card positions and 25 identity counts to read the array shapes.
Represent card positions with packed card bits and colors and ranks with
identity bits. Require useful-copy maximums of zero or one for duplicate checks.
Keep the input assignment and stored H-group state unchanged.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import mask_reductions


def useful_copy_charge(strong, identities, publicly_useful_bits):
    """Decide whether assigned identities reserve a useful copy.

    Args:
        strong: Strong evidence flags on broadcast-compatible coordinates.
        identities: Assigned identity indices on those coordinates.
        publicly_useful_bits: Packed publicly live identities for this frame.

    Returns:
        Boolean charges for strong assignments whose identities remain useful.
    """
    # A dead identity still occupies its physical copy, but no useful copy.
    identity_bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    return strong & ((publicly_useful_bits & identity_bits) != 0)


def replacement_allowed(
    identities: jax.Array,
    incoming_promised: jax.Array,
    displaced_promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    promise_loads: jax.Array,
    publicly_useful_bits: jax.Array,
) -> jax.Array:
    """Check whether replacing a card keeps useful-copy counts in range.

    Read the useful-copy count for each requested identity. Subtract the
    displaced card's useful flag and add the incoming card's flag, then compare
    the new count with that identity's minimum and maximum.

    Args:
        identities: Queried identity indices with arbitrary broadcast
            coordinates; indices are clipped to [0, 24] for safe gathering.
        incoming_promised: Incoming useful-copy flags broadcastable with
            identities.
        displaced_promised: Displaced useful-copy flags on compatible
            coordinates.
        promise_capacities: Useful-copy upper counts shaped [25].
        promise_minimums: Useful-copy lower counts shaped [25].
        promise_loads: Current assigned useful-copy counts shaped [25].
        publicly_useful_bits: Scalar packed publicly live identities.

    Returns:
        Boolean permission on the broadcast query shape after subtracting the
        displaced useful flag and adding the incoming useful flag. Physical
        capacity is not checked because a replacement preserves its physical
        copy count.
    """

    # Read the useful-copy count for each requested identity.
    safe = jnp.clip(
        identities.astype(jnp.int32), 0, hsm_types.NUM_IDENTITIES - 1
    )
    load = (
        promise_loads[safe]
        - useful_copy_charge(
            displaced_promised, safe, publicly_useful_bits
        ).astype(jnp.int8)
        + useful_copy_charge(
            incoming_promised, safe, publicly_useful_bits
        ).astype(jnp.int8)
    )
    return (promise_minimums[safe] <= load) & (load <= promise_capacities[safe])


def terminal_identities(
    domain: jax.Array,
    is_promised: jax.Array,
    capacities: jax.Array,
    loads: jax.Array,
    promise_capacities: jax.Array,
    promise_loads: jax.Array,
    publicly_useful_bits: jax.Array,
) -> jax.Array:
    """Find allowed identities with room for another card.

    Compare current physical loads with the available copies and check whether
    the incoming card fits the useful-copy maximum. Pack the identities that
    pass both checks and intersect them with the card's allowed mask.

    Args:
        domain: Packed allowed identities, scalar or broadcast over query rows.
        is_promised: Incoming useful-copy flags, scalar or shaped [..., 1] to
            broadcast across the identity axis.
        capacities: Physical-copy bounds shaped [25].
        loads: Current assigned physical-copy counts shaped [25].
        promise_capacities: Maximum useful copies shaped [25].
        promise_loads: Current assigned useful-copy counts shaped [25].
        publicly_useful_bits: Scalar packed publicly live identities.

    Returns:
        Packed identities on the broadcast query shape, intersected with domain,
        for which both physical and incoming useful-copy capacity remain.
    """

    # Compare current physical loads with the available copies and check whether the
    # incoming card fits the useful-copy maximum.
    charges = useful_copy_charge(
        is_promised, jnp.arange(hsm_types.NUM_IDENTITIES), publicly_useful_bits
    )
    available = (loads < capacities) & (
        promise_loads + charges.astype(jnp.int8) <= promise_capacities
    )
    available_mask = identity_masks.pack_membership(available)
    return domain & available_mask


def _terminating_card_bits(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    loads: jax.Array,
    promise_loads: jax.Array,
    card_bits: jax.Array,
    publicly_useful_bits: jax.Array,
) -> jax.Array:
    """Find present cards that can take an unused copy.

    Calculate which identities have room for an ordinary card and for a promised
    useful card. Choose the matching set for each card, compare it with the
    card's allowed identities, and pack the cards that have at least one choice.

    Args:
        domains: Packed allowed identity masks shaped [N].
        card_valid: Present-card flags shaped [N].
        capacities: Physical-copy bounds shaped [25].
        promised: Useful-copy flags shaped [N].
        promise_capacities: Maximum useful copies shaped [25].
        loads: Current assigned physical-copy counts shaped [25].
        promise_loads: Current assigned useful-copy counts shaped [25].
        card_bits: Uint32 single-card bits shaped [N].
        publicly_useful_bits: Scalar packed publicly live identities.

    Returns:
        A scalar uint32 card-membership mask for valid cards with an allowed
        identity that has capacity for their useful flag.
    """

    # Find identities with room for an ordinary card or a promised useful card.
    all_identities = hsm_types.FULL_IDENTITY_MASK
    unpromised_free = terminal_identities(
        all_identities,
        jnp.asarray(False),
        capacities,
        loads,
        promise_capacities,
        promise_loads,
        publicly_useful_bits,
    )
    promised_free = terminal_identities(
        all_identities,
        jnp.asarray(True),
        capacities,
        loads,
        promise_capacities,
        promise_loads,
        publicly_useful_bits,
    )
    can_terminate = jnp.where(promised, promised_free, unpromised_free)
    return mask_reductions.union(
        jnp.where(
            card_valid & ((domains & can_terminate) != 0),
            card_bits,
            jnp.uint32(0),
        )
    )


def alternating_card_edges(
    domains: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    matching: jax.Array,
    promise_loads: jax.Array,
    card_bits: jax.Array,
    publicly_useful_bits: jax.Array,
) -> jax.Array:
    """Find which assigned cards each incoming card can replace.

    Compare each incoming card's possible identities with every assigned card's
    current identity. Keep replacements that respect useful-copy minimums and
    maximums, then pack the replaceable card indices for each incoming card.

    Args:
        domains: Incoming card identity masks shaped [N].
        promised: Useful-copy flags for incoming and displaced cards, [N].
        promise_capacities: Maximum useful copies shaped [25].
        promise_minimums: Minimum useful copies shaped [25].
        matching: Displaced cards' assigned identities shaped [N], -1 if
            unmatched.
        promise_loads: Current assigned useful-copy counts shaped [25].
        card_bits: Uint32 single-card bits shaped [N].
        publicly_useful_bits: Scalar packed publicly live identities.

    Returns:
        Uint32 neighbor masks shaped [N], where bit j in row i permits card i to
        take card j's matched identity without violating useful-copy bounds.
        Callers must apply their own present-card masks to incoming or outgoing
        coordinates; unmatched destinations are already excluded.
    """
    safe_matching = jnp.clip(
        matching.astype(jnp.int32), 0, hsm_types.NUM_IDENTITIES - 1
    )
    matched_bits = jnp.left_shift(
        jnp.uint32(1), safe_matching.astype(jnp.uint32)
    )
    allowed = replacement_allowed(
        safe_matching[None, :],
        promised[:, None],
        promised[None, :],
        promise_capacities,
        promise_minimums,
        promise_loads,
        publicly_useful_bits,
    )
    # Row i is the incoming card; column j is the current identity owner.
    edges = (
        (matching[None, :] >= 0)
        & ((domains[:, None] & matched_bits[None, :]) != 0)
        & allowed
    )
    return mask_reductions.union(
        jnp.where(edges, card_bits[None, :], jnp.uint32(0)), axis=1
    )


def _alternating_reach(
    domains: jax.Array,
    card_valid: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    matching: jax.Array,
    promise_loads: jax.Array,
    card_bits: jax.Array,
    publicly_useful_bits: jax.Array,
) -> jax.Array:
    """Find every card reachable through allowed replacements.

    Start each present card's row with itself and its direct replacement
    choices. Repeatedly join reachable rows, doubling the represented path
    length until every possible replacement chain is included.

    Args:
        domains: Allowed identity masks shaped [N].
        card_valid: Present incoming-card flags shaped [N].
        promised: Useful-copy flags shaped [N].
        promise_capacities: Maximum useful copies shaped [25].
        promise_minimums: Minimum useful copies shaped [25].
        matching: Current assignments shaped [N], -1 if unmatched.
        promise_loads: Current assigned useful-copy counts shaped [25].
        card_bits: Uint32 single-card bits shaped [N].
        publicly_useful_bits: Scalar packed publicly live identities.

    Returns:
        Packed reachable-card masks shaped [N], including each valid source
        itself. Invalid incoming rows remain empty.
    """

    # Start each present card's row with itself and its direct replacement choices.
    card_count = domains.shape[0]
    edges = alternating_card_edges(
        domains,
        promised,
        promise_capacities,
        promise_minimums,
        matching,
        promise_loads,
        card_bits,
        publicly_useful_bits,
    )
    reach = jnp.where(card_valid, card_bits | edges, jnp.uint32(0))

    def close(_, current):
        """Join pairs of represented paths without changing their endpoints.

        Args:
            _: Unused index of the current path-doubling round.
            current: Current packed reachability rows shaped [N].

        Returns:
            Packed rows representing paths up to twice the previous length.
        """
        # Read every destination from the previous round before extending rows.
        reachable = (current[:, None] & card_bits[None]) != 0
        added = mask_reductions.union(
            jnp.where(reachable, current[None], jnp.uint32(0)), axis=1
        )
        return current | added

    # Every reachable endpoint has a simple path of at most N - 1 edges.
    rounds = (max(card_count - 1, 1) - 1).bit_length()
    return lax.fori_loop(0, rounds, close, reach)


def _displaceable_cards(
    card: jax.Array,
    card_valid: jax.Array,
    matching: jax.Array,
    reach: jax.Array,
    reaches_free: jax.Array,
    releasable: jax.Array,
    card_bits: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Find assigned cards that can move to make room for the query card.

    Check whether a card that can give up its assignment reaches the queried
    card. Then allow assigned destinations that lead back to the queried card,
    or lead to unused capacity when such a release is possible.

    Args:
        card: Scalar incoming-card index being projected.
        card_valid: Present-card flags shaped [N].
        matching: Current assigned identities shaped [N].
        reach: Reflexive reachable-card masks shaped [N].
        reaches_free: Scalar packed card mask for paths reaching unused
            capacity.
        releasable: Flags [N] for cards removable without violating lower
            bounds.
        card_bits: Uint32 single-card bits shaped [N].

    Returns:
        A tuple (has_release_source, displaceable): a scalar Boolean indicating
        that a releasable card reaches card, and [N] flags for matched
        destinations usable through a cycle or a release-to-free path.
    """

    # Check whether a card that can give up its assignment reaches the queried card.
    has_release_source = jnp.any(releasable & ((reach & card_bits[card]) != 0))
    displaceable = (
        card_valid
        & (matching >= 0)
        & (
            ((reach & card_bits[card]) != 0)
            | (has_release_source & ((reaches_free & card_bits) != 0))
        )
    )
    return has_release_source, displaceable


def _card_support(
    card: jax.Array,
    incoming_promised: jax.Array,
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    matching: jax.Array,
    loads: jax.Array,
    promise_loads: jax.Array,
    reach: jax.Array,
    reaches_free: jax.Array,
    releasable: jax.Array,
    card_bits: jax.Array,
    publicly_useful_bits: jax.Array,
) -> jax.Array:
    """Find identities the selected card can take under each useful flag.

    Find assigned cards that can be displaced and check the useful-copy limits
    for each requested incoming flag. Combine their identities with allowed
    unused copies when a release chain exists, then intersect with the selected
    card's own possibilities.

    Args:
        card: Scalar selected card index.
        incoming_promised: Copy types to query, shaped [queries].
        domains: Allowed identity masks shaped [N].
        card_valid: Present-card flags shaped [N].
        capacities: Maximum physical copies shaped [25].
        promised: Existing useful-copy flags shaped [N].
        promise_capacities: Maximum useful copies shaped [25].
        promise_minimums: Minimum useful copies shaped [25].
        matching: Existing assignments shaped [N], -1 if unmatched.
        loads: Assigned physical-copy counts shaped [25].
        promise_loads: Assigned useful-copy counts shaped [25].
        reach: Packed reachable-card rows shaped [N].
        reaches_free: Scalar packed card mask for paths to unused capacity.
        releasable: Cards removable without violating lower bounds, [N].
        card_bits: Uint32 single-card bits shaped [N].
        publicly_useful_bits: Scalar packed publicly live identities.

    Returns:
        Packed supported identities shaped [queries], obtained through eligible
        replacements or free capacity. The retained matched edge is added by the
        caller for ordinary support; this helper does not publish feasibility.
    """

    # Find replaceable cards and check useful-copy limits for each incoming flag.
    safe_matching = jnp.clip(
        matching.astype(jnp.int32), 0, hsm_types.NUM_IDENTITIES - 1
    )
    matched_bits = jnp.left_shift(
        jnp.uint32(1), safe_matching.astype(jnp.uint32)
    )
    has_release_source, displaceable = _displaceable_cards(
        card, card_valid, matching, reach, reaches_free, releasable, card_bits
    )
    allowed = replacement_allowed(
        safe_matching,
        incoming_promised[:, None],
        promised,
        promise_capacities,
        promise_minimums,
        promise_loads,
        publicly_useful_bits,
    )
    replaceable = mask_reductions.union(
        jnp.where(displaceable & allowed, matched_bits, jnp.uint32(0)), axis=-1
    )
    terminal = terminal_identities(
        domains[card],
        incoming_promised[:, None],
        capacities,
        loads,
        promise_capacities,
        promise_loads,
        publicly_useful_bits,
    )
    terminal = jnp.where(has_release_source, terminal, jnp.uint32(0))
    return domains[card] & (terminal | replaceable)


class _SupportWitness(NamedTuple):
    """Store a card assignment with its copy limits and counts.

    Store the allowed identities, present-card flags, and useful-card
    requirements together with one completed assignment. The support
    calculations read these same values when checking possible replacements.

    Attributes:
        domains: Allowed identity masks shaped [N].
        card_valid: Present-card flags shaped [N].
        capacities: Maximum physical copies shaped [25].
        promised: Useful-copy flags shaped [N].
        promise_capacities: Maximum useful copies shaped [25].
        promise_minimums: Minimum useful copies shaped [25].
        matching: Assigned identities shaped [N], -1 for unmatched positions.
        loads: Assigned physical-copy counts of matching shaped [25].
        promise_loads: Assigned useful-copy counts of matching shaped [25].
        feasible: Scalar flag stating that matching satisfies all constraints.
        publicly_useful_bits: Scalar packed publicly live identities.
    """

    domains: jax.Array
    card_valid: jax.Array
    capacities: jax.Array
    promised: jax.Array
    promise_capacities: jax.Array
    promise_minimums: jax.Array
    matching: jax.Array
    loads: jax.Array
    promise_loads: jax.Array
    feasible: jax.Array
    publicly_useful_bits: jax.Array


class _SupportGraph(NamedTuple):
    """Store replacement chains and free-copy choices for an assignment.

    Store which cards can reach each other through replacements and which chains
    can reach unused copies. It also keeps masks for cards that can give up an
    assignment and identities with no required useful-copy minimum.

    Attributes:
        reach: Packed reachable-card rows shaped [N], including valid sources.
        reaches_free: Scalar packed cards with a path to unused capacity.
        releasable: Boolean cards removable without violating minima, [N].
        card_bits: Uint32 single-card bits shaped [N].
        matched_bits: Single-identity masks shaped [N], using clipped
            placeholder identities for unmatched cards; callers apply validity
            separately.
        zero_minimum_mask: Scalar packed identities with no supplier lower
            bound.
    """

    reach: jax.Array
    reaches_free: jax.Array
    releasable: jax.Array
    card_bits: jax.Array
    matched_bits: jax.Array
    zero_minimum_mask: jax.Array


def _reaches_free_cards(
    witness: _SupportWitness, card_bits: jax.Array, reach: jax.Array
) -> jax.Array:
    """Find cards whose replacement chains can reach an unused copy.

    Find the present cards that can take a free identity directly. Mark every
    valid card whose saved replacement chains reach one of those cards, and pack
    those starting-card indices into one mask.

    Args:
        witness: Completed single-frame constraints, assignments, and loads.
        card_bits: Uint32 single-card bits shaped [N].
        reach: Packed reachable-card rows shaped [N].

    Returns:
        A scalar uint32 card mask for valid sources reaching a card with an
        unused copy.
    """

    # Find the present cards that can take a free identity directly.
    free_cards = _terminating_card_bits(
        witness.domains,
        witness.card_valid,
        witness.capacities,
        witness.promised,
        witness.promise_capacities,
        witness.loads,
        witness.promise_loads,
        card_bits,
        witness.publicly_useful_bits,
    )
    reaches_free = mask_reductions.union(
        jnp.where(
            witness.card_valid & ((reach & free_cards) != 0),
            card_bits,
            jnp.uint32(0),
        )
    )
    return reaches_free


def _support_graph(witness: _SupportWitness) -> _SupportGraph:
    """Build the replacement information shared by all card queries.

    Mark assigned cards that can give up their identity without breaking a
    useful minimum. Find their replacement chains and routes to unused copies,
    and pack the identities with no useful-copy minimum.

    Args:
        witness: Completed single-frame matching and its copy constraints.

    Returns:
        A _SupportGraph with shared reachability, free-path and release facts.
        Its masks describe the supplied card assignment; no new matching is
        computed.
    """
    card_count = witness.domains.shape[0]
    card_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(card_count, dtype=jnp.uint32)
    )
    safe = jnp.clip(
        witness.matching.astype(jnp.int32), 0, hsm_types.NUM_IDENTITIES - 1
    )
    matched_bits = jnp.left_shift(jnp.uint32(1), safe.astype(jnp.uint32))
    above_minimum = witness.promise_loads[safe] > witness.promise_minimums[safe]
    releasable = (
        witness.card_valid
        & (witness.matching >= 0)
        & (~useful_copy_charge(
            witness.promised, safe, witness.publicly_useful_bits
        ) | above_minimum)
    )
    reach = _alternating_reach(
        witness.domains,
        witness.card_valid,
        witness.promised,
        witness.promise_capacities,
        witness.promise_minimums,
        witness.matching,
        witness.promise_loads,
        card_bits,
        witness.publicly_useful_bits,
    )
    reaches_free = _reaches_free_cards(witness, card_bits, reach)
    # A hypothetical new promise cannot fulfill an existing Prompt obligation.
    zero_minimum_mask = identity_masks.pack_membership(
        witness.promise_minimums == 0
    )
    return _SupportGraph(
        reach,
        reaches_free,
        releasable,
        card_bits,
        matched_bits,
        zero_minimum_mask,
    )


def _project_card_support(
    witness: _SupportWitness,
    graph: _SupportGraph,
    project_duplicate_trash: bool,
    card: jax.Array,
) -> tuple[jax.Array, jax.Array | None]:
    """Find one card's possible identities and optional duplicate identities.

    Check replacement choices using the card's current useful flag and, when
    requested, an extra useful-copy flag. Add its already assigned identity to
    ordinary support, derive duplicate masks from the extra-copy result, and
    clear outputs for absent cards or impossible assignments.

    Args:
        witness: Completed single-frame matching and its copy constraints.
        graph: Replacement chains prepared from exactly the same card
            assignment.
        project_duplicate_trash: Whether to query an extra useful copy; requires
            zero-or-one maximum useful copies.
        card: Scalar valid card index being projected.

    Returns:
        A tuple (ordinary, duplicates) of scalar packed masks. Duplicates is
        None unless requested, and zero for already-promised cards. Sets with no
        valid assignment and absent cards publish zero masks; retained ordinary
        matched support is included even when that edge cannot supply an
        additional useful copy.
    """
    incoming = witness.promised[card][None]
    if project_duplicate_trash:
        incoming = jnp.concatenate((incoming, jnp.ones_like(incoming)), axis=0)
    candidates = _card_support(
        card,
        incoming,
        witness.domains,
        witness.card_valid,
        witness.capacities,
        witness.promised,
        witness.promise_capacities,
        witness.promise_minimums,
        witness.matching,
        witness.loads,
        witness.promise_loads,
        graph.reach,
        graph.reaches_free,
        graph.releasable,
        graph.card_bits,
        witness.publicly_useful_bits,
    )
    ordinary = candidates[0] | (
        witness.domains[card] & graph.matched_bits[card]
    )
    publish = witness.feasible & witness.card_valid[card]
    masks = jnp.where(publish, ordinary, jnp.uint32(0))
    duplicates = None
    if project_duplicate_trash:
        # An additional useful copy cannot retain its matched identity when
        # that identity's useful-copy capacity is already full.
        useful = candidates[1] & graph.zero_minimum_mask
        duplicate = ordinary & ~useful
        duplicates = jnp.where(
            publish & ~witness.promised[card], duplicate, jnp.uint32(0)
        )
    return masks, duplicates


def supported_identity_masks(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    publicly_useful_bits: jax.Array,
    matching: jax.Array,
    loads: jax.Array,
    promise_loads: jax.Array,
    feasible: jax.Array,
    *,
    project_duplicate_trash: bool = False,
) -> tuple[jax.Array, jax.Array | None]:
    """Return all supported card identities from a complete assignment.

    Project replacement chains without changing their witness. Optionally check
    which identities cannot supply another useful copy under the same bounds.

    Args:
        domains: Allowed identity masks shaped [N], with N <= 32.
        card_valid: Present-card flags shaped [N].
        capacities: Maximum physical copies shaped [25].
        promised: Useful-copy flags shaped [N].
        promise_capacities: Maximum useful copies shaped [25].
        promise_minimums: Minimum useful copies shaped [25].
        matching: Complete identity assignments shaped [N], -1 for absent cards.
        loads: Assigned physical-copy counts of matching shaped [25].
        promise_loads: Assigned useful-copy counts of matching shaped [25].
        feasible: Scalar flag stating whether matching meets every constraint.
        publicly_useful_bits: Scalar packed publicly live identities.
        project_duplicate_trash: Whether to derive duplicate masks; requires
            zero-or-one maximum useful copies.

    Returns:
        A tuple (ordinary, duplicates), with uint32 masks shaped [N]. Duplicates
        is None unless requested; otherwise it marks ordinary possibilities
        unable to supply an additional useful copy and is zero for
        already-promised cards. Absent cards and sets with no valid assignment
        publish zero support. Empty frames return empty masks without
        constructing a replacement graph.
    """
    card_count = domains.shape[0]
    if card_count == 0:
        return domains, domains if project_duplicate_trash else None
    # Every frame uses the same replacement proof and optional useful-copy check.
    witness = _SupportWitness(
        domains,
        card_valid,
        capacities,
        promised,
        promise_capacities,
        promise_minimums,
        matching,
        loads,
        promise_loads,
        feasible,
        publicly_useful_bits,
    )
    graph = _support_graph(witness)
    support = functools.partial(
        _project_card_support, witness, graph, project_duplicate_trash
    )
    return jax.vmap(support)(jnp.arange(card_count, dtype=jnp.int32))
