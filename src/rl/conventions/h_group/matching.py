"""Find every supported card identity with one bounded matching calculation."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import provenance

from . import provenance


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


def _search(domains, assignment, root):
    """Find all alternating paths from the next card awaiting an assignment.

    Args:
        domains: Boolean identity permissions for each fixed card slot.
        assignment: Current identity index, or minus one, for each card.
        root: Card slot whose augmenting paths are requested.

    Returns:
        Reached identities and the first predecessor card for each identity.
    """
    # Each expansion crosses one card; there are no alternative hand branches.
    count = domains.shape[0]
    identities = jnp.arange(IDENTITIES)
    initial = (
        jnp.arange(count) == root,
        jnp.zeros(IDENTITIES, dtype=jnp.bool_),
        jnp.full(IDENTITIES, -1, dtype=jnp.int32),
    )

    def expand(_, current):
        """Extend the shared reachability frontier by one bounded step."""
        # First predecessors make the eventual augmenting path deterministic.
        cards, reached, parents = current
        edges = cards[:, None] & domains
        discovered = edges.any(0) & ~reached
        parents = jnp.where(discovered, jnp.argmax(edges, axis=0), parents)
        reached |= discovered
        occupied = assignment[:, None] == identities[None, :]
        cards |= jnp.any(reached[None, :] & occupied, axis=1)
        return cards, reached, parents

    _, reached, parents = jax.lax.fori_loop(0, count + 1, expand, initial)
    return reached, parents


def _replace_path(assignment, parents, endpoint):
    """Move cards along one discovered augmenting path.

    Args:
        assignment: Existing identity assignment for every card slot.
        parents: Predecessor cards returned by the shared path search.
        endpoint: Available identity ending the path, or minus one.

    Returns:
        The updated assignment, unchanged when no endpoint exists.
    """
    # A path visits at most every card; remaining iterations perform no writes.
    def replace(_, current):
        """Move one predecessor into the currently available identity."""
        # Clamp inactive indices before gathering; their values are discarded.
        chosen, identity = current
        active = identity >= 0
        card = jnp.maximum(parents[jnp.maximum(identity, 0)], 0)
        previous = chosen[card]
        chosen = chosen.at[card].set(jnp.where(active, identity, previous))
        return chosen, jnp.where(active, previous, -1)

    chosen, _ = jax.lax.fori_loop(
        0, assignment.shape[0] + 1, replace, (assignment, endpoint)
    )
    return chosen


def _assignment(domains, valid, capacity):
    """Fit the occupied card slots into the available physical copies.

    Args:
        domains: Boolean identity permissions, with padding already excluded.
        valid: Whether each fixed card slot is occupied.
        capacity: Available physical copies of each identity.

    Returns:
        One assignment and whether every occupied card could be fitted.
    """
    # One insertion per slot replaces any need to enumerate complete hands.
    count = domains.shape[0]
    identities = jnp.arange(IDENTITIES)
    initial = (jnp.full(count, -1, dtype=jnp.int32), jnp.all(capacity >= 0))

    def insert(root, current):
        """Use one alternating path to fit the next original card slot."""
        # Padding pays the same bounded body but cannot change the assignment.
        assignment, feasible = current
        reached, parents = _search(domains, assignment, root)
        used = (assignment[:, None] == identities[None, :]).sum(0)
        available = reached & (used < capacity)
        endpoint = jnp.where(available.any(), jnp.argmax(available), -1)
        chosen = _replace_path(assignment, parents, endpoint)
        chosen = jnp.where(valid[root], chosen, assignment)
        return chosen, feasible & (~valid[root] | available.any())

    return jax.lax.fori_loop(0, count, insert, initial)


def _residual_reach(domains, assignment):
    """Prepare shared identity transfers for every supported-edge question.

    Args:
        domains: Boolean identity permissions for every fixed card slot.
        assignment: One completed physical assignment of those slots.

    Returns:
        Boolean identity-to-identity reachability through alternating transfers.
    """
    # Moving a card from its assigned identity creates one residual transfer.
    selected = assignment[:, None] == jnp.arange(IDENTITIES)[None, :]
    reach = jnp.any(selected[:, :, None] & domains[:, None, :], axis=0)
    reach |= jnp.eye(IDENTITIES, dtype=jnp.bool_)

    def allow_pivot(pivot, current):
        """Allow one identity to connect every already reachable pair."""
        # The 25 pivots are identities, never combinations of card assignments.
        return current | (current[:, pivot, None] & current[pivot, None, :])

    return jax.lax.fori_loop(0, IDENTITIES, allow_pivot, reach)


def _graph(domains, valid, capacity):
    """Prepare one matching and residual graph for either shared projection."""
    # Both physical support and collective useful evidence use the same graph.
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(IDENTITIES, dtype=jnp.uint32))
    allowed = (domains[:, None] & bits[None, :]) != 0
    allowed &= valid[:, None] & (capacity[None, :] > 0)
    assignment, feasible = _assignment(allowed, valid, capacity)
    reach = _residual_reach(allowed, assignment)
    return bits, allowed, assignment, feasible, reach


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
    # Unpack only this small frame, then answer every card from the same graph.
    bits, allowed, assignment, feasible, reach = _graph(domains, valid, capacity)
    occupied = assignment[:, None] == jnp.arange(IDENTITIES)[None, :]
    spare = occupied.sum(0) < capacity

    # An edge is supported by an alternating cycle or a path to a spare copy.
    reaches_spare = jnp.any(reach & spare[None, :], axis=1)
    cycles = reach[:, jnp.maximum(assignment, 0)].T
    supported = allowed & (cycles | reaches_spare[None, :]) & feasible
    words = provenance.union(jnp.where(supported, bits[None, :], 0), axis=1)
    return SupportResult(words, feasible)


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
    bits, _, assignment, feasible, reach = _graph(domains, valid, capacity)
    selected = (assignment[:, None] == jnp.arange(IDENTITIES)) & valid[:, None]
    occupied = selected.any(0)
    mandatory = occupied & ~jnp.any(reach & ~occupied[None, :], -1) & feasible
    cohort = reach[:, jnp.maximum(assignment, 0)] & valid[None, :] & mandatory[:, None]
    original = provenance.card_bits(card_ids)
    members = provenance.union(jnp.where(cohort[..., None], original[None], 0), 1)
    proof = provenance.union(
        jnp.where(cohort[..., None], (dependencies | original)[None], 0), 1)
    return RequiredResult(provenance.union(jnp.where(mandatory, bits, 0), 0),
                          members, proof, feasible)
