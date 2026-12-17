"""Find every supported card identity with one bounded matching calculation."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import provenance, workers


IDENTITIES = 25


class SupportResult(NamedTuple):
    """Keep supported identity words separate from physical feasibility."""

    masks: jax.Array
    feasible: jax.Array


class RequiredResult(NamedTuple):
    """Return required useful identities with their original supplier cohorts."""

    mask: jax.Array
    members: jax.Array
    dependencies: jax.Array
    feasible: jax.Array


def _card_steps(start, stop, step, initial):
    """Trace fixed card steps on GPU and reuse the loop body on CPU.

    Args:
        start: First step in the original card calculation.
        stop: Exclusive limit, bounded by the two concealed hands.
        step: JAX update receiving the step number and current state.
        initial: State before the first step.

    Returns:
        State after the same ordered steps on either device.
    """
    # Tracing each root as an integer also fixes its two inner loop lengths.
    # Five-player hands need just 28 expansions and 36 replacements in total.
    if workers.parallel_tiles():
        current = initial
        for index in range(start, stop):
            current = step(index, current)
        return current
    return jax.lax.fori_loop(start, stop, step, initial)


def _reachable_identities(domains, assignment, root):
    """Find the identities reachable from the next card through earlier cards.

    Args:
        domains: One word of available identities per card.
        assignment: One chosen identity bit per card, or zero for an empty slot.
        root: Index of the next card to fit.

    Returns:
        A word of reachable identities and the first distance to each card.
    """
    # The new card can use its own identities immediately. Only earlier cards
    # can already hold one of those identities, so at most root hops remain.
    count = domains.size
    distances = jnp.where(jnp.arange(count) == root, 0, count)

    def expand(distance, current):
        """Add the alternatives of cards reached at this distance.

        Args:
            distance: Number of transfers from the new card.
            current: Reachable identity word and first distances so far.

        Returns:
            Expanded identity word and updated card distances.
        """
        # Remember when each card was first reached. This lets us recover the
        # same predecessor order without keeping a table for all 25 identities.
        reached, first = current
        discovered = ((assignment & reached) != 0) & (first == count)
        reached |= provenance.union(jnp.where(discovered, domains, 0), 0)
        return reached, jnp.where(discovered, distance, first)

    return _card_steps(1, root + 1, expand, (domains[root], distances))


def _replace_path(assignment, domains, distances, endpoint, root):
    """Move cards along one discovered augmenting path.

    Args:
        assignment: Existing identity bits for all card slots.
        domains: One word of available identities per card.
        distances: First distance to each card from the new card.
        endpoint: Available identity bit ending the path, or zero.
        root: Index of the card being inserted.

    Returns:
        The updated assignment, unchanged when no endpoint exists.
    """
    # A transfer always brings us closer to the new card. Its previous bit is
    # zero, so once we reach it the remaining iterations leave the cards alone.
    slots = jnp.arange(domains.size)

    def replace(_, current):
        """Move the first predecessor into the available identity.

        Args:
            _: Unused step number.
            current: Current assignment and the identity just freed.

        Returns:
            Updated assignment and the next identity to fill.
        """
        # Among cards that reach the identity equally early, the lowest slot
        # wins. This preserves the original tie break and supplier evidence.
        chosen, identity = current
        eligible = (domains & identity) != 0
        card = jnp.argmin(jnp.where(eligible, distances, domains.size))
        previous = jnp.where(identity != 0, chosen[card], 0)
        changed = (identity != 0) & (slots == card)
        return jnp.where(changed, identity, chosen), previous

    chosen, _ = _card_steps(0, root + 1, replace, (assignment, endpoint))
    return chosen


def _available_bits(capacity, bits):
    """Pack the identities with at least one available copy.

    Args:
        capacity: Remaining physical copies per identity.
        bits: One bit for each of the 25 identities.

    Returns:
        A single word containing every available identity.
    """
    # A transfer consumes only one copy, even when several cards change hands.
    return provenance.union(jnp.where(capacity > 0, bits, 0), 0)


def _assignment(domains, valid, capacity, bits):
    """Fit the occupied card slots into the available physical copies.

    Args:
        domains: Packed identity permissions, with padding already excluded.
        valid: Whether each fixed card slot is occupied.
        capacity: Available physical copies of each identity.
        bits: One bit for each of the 25 identities.

    Returns:
        The assignment, remaining copies and feasibility of the whole frame.
    """
    # Every slot starts empty. Keep the remaining counts so we never have to
    # recount all of the previous assignments when the next card arrives.
    initial = (jnp.zeros_like(domains), capacity, jnp.all(capacity >= 0))

    def insert(root, current):
        """Use one alternating path to fit the next card.

        Args:
            root: Card slot being inserted.
            current: Assignment, remaining counts and feasibility so far.

        Returns:
            Assignment, counts and feasibility after this insertion.
        """
        # Keep the lowest reachable spare bit. The other transfers along this
        # path exchange copies, so only this endpoint consumes a new one.
        assignment, remaining, feasible = current
        reached, distances = _reachable_identities(domains, assignment, root)
        available = reached & _available_bits(remaining, bits)
        endpoint = available & (jnp.uint32(0) - available)
        chosen = _replace_path(assignment, domains, distances, endpoint, root)
        remaining -= (bits == endpoint).astype(remaining.dtype)
        return chosen, remaining, feasible & (~valid[root] | (endpoint != 0))

    return _card_steps(0, domains.size, insert, initial)


def _residual_reach(domains, assignment, bits):
    """Prepare shared identity transfers for every supported-edge question.

    Args:
        domains: Packed identity permissions for every card slot.
        assignment: One chosen identity bit per card, or zero for an empty slot.
        bits: One bit for each of the 25 identities.

    Returns:
        One word of reachable identities per starting identity.
    """
    # Only an assigned card can pass an identity on. Use one pivot per slot
    # and carry one word per card through the closure.
    def allow_pivot(card, reach):
        """Extend every transfer that can pass through this card.

        Args:
            card: Index of the next possible intermediate card.
            reach: Identity words reachable through earlier cards.

        Returns:
            Identity words including transfers through this card.
        """
        # Empty slots have no assigned bit, so they cannot connect two paths.
        connected = (reach & assignment[card]) != 0
        return reach | jnp.where(connected, reach[card], 0)

    reach = _card_steps(0, domains.size, allow_pivot, domains)

    # An identity can stay put or move through any of its occupied copies.
    owners = assignment[:, None] == bits[None, :]
    return bits | provenance.union(jnp.where(owners, reach[:, None], 0), 0)


def _connections(words, occupied, origin):
    """Assign each reachable identity to its earliest original predecessor.

    Args:
        words: Allowed identities for each hidden slot.
        occupied: Current single-bit assignment for each slot.
        origin: Identity choices for the next card.

    Returns:
        Reachable identities and the first card exposing each identity.
    """
    # Discoveries from a single layer become usable in the following layer.
    # The lowest slot publishing each new bit wins ties inside the layer.
    parents = [jnp.uint32(0) for _ in words]
    reachable = origin
    for _ in words:
        start = reachable
        for slot, domain in enumerate(words):
            new = jnp.where(occupied[slot] & start != 0, domain & ~reachable, 0)
            parents[slot] |= new
            reachable |= new
    return reachable, parents


def _exchange(occupied, first, endpoint, origin):
    """Move predecessor cards into the spare identity without a dynamic index.

    Args:
        occupied: Assignment before inserting the next card.
        first: Identities attributed to each earliest predecessor.
        endpoint: First reachable spare identity, or zero.
        origin: Identity choices for the new card.

    Returns:
        Updated old assignments and the identity assigned to the new card.
    """
    # The first source of any identity is unique. Keep walking backwards
    # until the new card receives the last free identity.
    chosen = list(occupied)
    free = endpoint
    found = jnp.uint32(0)
    for _ in range(len(occupied) + 1):
        found |= free & origin
        previous = jnp.uint32(0)
        for slot, matches in enumerate(first):
            change = (matches & free) != 0
            previous |= jnp.where(change, occupied[slot], 0)
            chosen[slot] = jnp.where(change, free, chosen[slot])
        free = previous
    return tuple(chosen), found


def _word_assignment(allowed, valid, capacity, bits):
    """Keep each hidden slot and each remaining copy threshold in one word.

    Args:
        allowed: Permitted identity bits in original card order.
        valid: Occupied card slots.
        capacity: Publicly available copies of each identity.
        bits: Identity bits in the same order as the capacities.

    Returns:
        Assignment, spare identity bits and feasibility of the entire frame.
    """
    # At most N copies of any identity can be assigned to N hidden cards.
    slots = range(allowed.size)
    words = tuple(allowed[i] for i in slots)
    supply = tuple(_available_bits(capacity - i, bits) for i in range(len(words) + 1))
    assigned = tuple(jnp.uint32(0) for _ in slots)
    feasible = jnp.all(capacity >= 0)

    def insert(root, state):
        """Transfer one spare and leave all unaffected capacities unchanged."""
        # The root is the only varying slot in the entire numerical program.
        taken, levels, possible = state
        origin = allowed[root]
        reachable, first = _connections(words, taken, origin)
        free = reachable & levels[0]
        endpoint = free & -free
        exchanged, replacement = _exchange(taken, first, endpoint, origin)
        chosen = tuple(jnp.where(root == i, replacement, exchanged[i]) for i in slots)
        after = levels[1:] + (jnp.uint32(0),)
        remaining = tuple((old & ~endpoint) | (new & endpoint)
                          for old, new in zip(levels, after))
        return chosen, remaining, possible & (~valid[root] | (endpoint != 0))

    assigned, supply, feasible = jax.lax.fori_loop(
        0, len(words), insert, (assigned, supply, feasible))
    return jnp.stack(assigned), supply[0], feasible


def _graph(domains, valid, capacity):
    """Prepare one matching and residual graph for either shared projection.

    Args:
        domains: Identity words for the original card slots.
        valid: Flags for occupied card slots.
        capacity: Available copies per identity.

    Returns:
        Identity bits, permitted domains, assignment, spare bits, reachability
        and feasibility for the original frame.
    """
    # Both physical support and collective useful evidence use the same graph.
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(IDENTITIES, dtype=jnp.uint32))
    allowed = jnp.where(valid, domains & _available_bits(capacity, bits), 0)
    # Independent GPU frames can keep each card and its predecessor word
    # in registers. The same residual graph serves both projections.
    if workers.parallel_tiles() and 0 < domains.size <= 10:
        assignment, spare, feasible = _word_assignment(allowed, valid, capacity, bits)
    else:
        assignment, remaining, feasible = _assignment(allowed, valid, capacity, bits)
        spare = _available_bits(remaining, bits)
    reach = _residual_reach(allowed, assignment, bits)
    return bits, allowed, assignment, spare, reach, feasible


def support(domains, valid, capacity):
    """Return all physical identity possibilities from one shared matching.

    Args:
        domains: Uint32 identity words for N fixed card slots, shaped [N].
        valid: Occupied-slot flags, shaped [N].
        capacity: Int32 available-copy counts, shaped [25].

    Returns:
        Supported uint32 words and an explicit scalar feasibility flag. Padding
        and infeasible frames return zero words without asserting knowledge.
    """
    # An edge is supported by an alternating cycle or a path to a spare copy.
    bits, allowed, assignment, spare, reach, feasible = _graph(domains, valid, capacity)
    supported = (reach[None, :] & (assignment[:, None] | spare)) != 0
    words = provenance.union(jnp.where(supported, bits[None, :], 0), axis=1)
    return SupportResult(jnp.where(feasible, allowed & words, 0), feasible)


def required(domains, valid, card_ids, dependencies):
    """Certify useful identities occupied by every assignment of strong sources.

    Args:
        domains: Qualified mandatory-live source words [N].
        valid: Participating source flags [N], padded to at most two hands.
        card_ids: Original stable source IDs [N].
        dependencies: Independent source evidence [N, 2].

    Returns:
        Required identity word, cohorts and evidence [25, 2], and feasibility.
    """
    # Useful copies have unit capacity; qualification remains the caller's rule.
    capacity = jnp.ones(IDENTITIES, jnp.int32)
    bits, _, assignment, spare, reach, feasible = _graph(domains, valid, capacity)

    # Every free identity reaches itself. A mandatory identity therefore has
    # no route to a spare bit, and its cohort contains all reachable owners.
    mandatory = ((reach & spare) == 0) & feasible
    cohort = ((reach[:, None] & assignment[None, :]) != 0) & mandatory[:, None]
    original = provenance.card_bits(card_ids)
    members = provenance.union(jnp.where(cohort[..., None], original[None], 0), 1)
    proof = provenance.union(
        jnp.where(cohort[..., None], (dependencies | original)[None], 0), 1)
    return RequiredResult(provenance.union(jnp.where(mandatory, bits, 0), 0),
                          members, proof, feasible)
