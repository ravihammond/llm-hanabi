"""Find every supported card identity with one bounded matching calculation."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import duplicates, provenance, workers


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


def _reduction(width):
    """Combine identity or proof bits using the active device reduction."""
    # CPU JAX already supplies a general reduction. Inside the GPU program
    # the same unsigned OR operates directly on the warp's register rows.
    if width > IDENTITIES:
        from . import matching_kernel
        return matching_kernel.union
    return provenance.union


def _card(values, slot):
    """Read one scalar from the current assignment or domain vector."""
    # A Pallas register array has no dynamic indexing operation. Exactly one
    # row contributes to this sum, including when the selected word is zero.
    if workers.parallel_tiles():
        selected = jnp.arange(values.size) == slot
        return jnp.sum(jnp.where(selected, values, 0), dtype=values.dtype)
    return values[slot]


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


def _reachable_identities(domains, assignment, root, combine):
    """Find the identities reachable from the next card through earlier cards.

    Args:
        domains: One word of available identities per card.
        assignment: One chosen identity bit per card, or zero for an empty slot.
        combine: Native bitwise union for this register or array layout.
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
        reached |= combine(jnp.where(discovered, domains, 0), 0)
        return reached, jnp.where(discovered, distance, first)

    def pending(state):
        """Finish when the remaining transfers would discover no new card."""
        # Each new layer requires another previously assigned card.
        step, growing = state[:2]
        return (step <= root) & growing

    def advance(state):
        """Preserve the original distance and stop on the first fixed point."""
        # An unchanged reachable word has revealed every possible transfer.
        step, _, reached, first = state
        following, marked = expand(step, (reached, first))
        return step + 1, following != reached, following, marked

    start = (jnp.int32(1), root > 0, _card(domains, root), distances)
    return jax.lax.while_loop(pending, advance, start)[2:]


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
    packed = workers.parallel_tiles() and domains.size <= 8
    if packed:
        # Each transfer goes to a strictly closer card, so a selected card
        # still holds its original bit. Count the bits below it to encode its
        # index, using 32 for a card without a previous assignment.
        before = jax.lax.population_count((assignment - jnp.uint32(1)).astype(jnp.int32))
        priority = (distances << 9) | (slots << 6) | before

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
        if packed:
            # Distance and then slot settle the original tie. The same
            # minimum also carries the previous card without a second vote.
            winner = jnp.min(jnp.where(eligible, priority, 0xFFFF))
            card = (winner >> 6) & 7
            bit = jnp.uint32(1) << (winner & 31).astype(jnp.uint32)
            previous = jnp.where((winner & 32) == 0, bit, 0)
        else:
            card = jnp.argmin(jnp.where(eligible, distances, domains.size))
            previous = jnp.where(identity != 0, _card(chosen, card), 0)
        changed = (identity != 0) & (slots == card)
        return jnp.where(changed, identity, chosen), previous

    def pending(state):
        """Keep transferring while a predecessor still has an old identity."""
        # The inserted card held no identity, so reaching it ends this walk.
        return (state[0] <= root) & (state[2] != 0)

    def advance(state):
        """Perform one original replacement and keep the bounded step count."""
        # The new free identity belongs to the predecessor we just selected.
        return state[0] + 1, *replace(state[0], state[1:])

    start = jnp.int32(0), assignment, endpoint
    return jax.lax.while_loop(pending, advance, start)[1]


def _available_bits(capacity, bits):
    """Pack the identities with at least one available copy.

    Args:
        capacity: Remaining physical copies per identity.
        bits: One bit for each of the 25 identities.

    Returns:
        A single word containing every available identity.
    """
    # A transfer consumes only one copy, even when several cards change hands.
    return _reduction(bits.size)(jnp.where(capacity > 0, bits, 0), 0)


def _assignment(domains, valid, capacity, bits, cards=None):
    """Fit the occupied card slots into the available physical copies.

    Args:
        domains: Packed identity permissions, with padding already excluded.
        valid: Whether each fixed card slot is occupied.
        capacity: Available physical copies of each identity.
        bits: One bit for each of the 25 identities.
        cards: Number of original card slots before any register padding.

    Returns:
        The assignment, remaining copies and feasibility of the whole frame.
    """
    # Every slot starts empty. Keep the remaining counts so we never have to
    # recount all of the previous assignments when the next card arrives.
    cards = domains.size if cards is None else cards
    initial = (jnp.zeros_like(domains), capacity, jnp.min(capacity) >= 0)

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
        reached, distances = _reachable_identities(domains, assignment, root, _reduction(bits.size))
        available = reached & _available_bits(remaining, bits)
        endpoint = available & (jnp.uint32(0) - available)
        chosen = _replace_path(assignment, domains, distances, endpoint, root)
        remaining -= (bits == endpoint).astype(remaining.dtype)
        empty = _card(valid.astype(jnp.int32), root) == 0
        return chosen, remaining, feasible & (empty | (endpoint != 0))

    return jax.lax.fori_loop(0, cards, insert, initial)


def _residual_reach(domains, assignment, bits, cards, *, per_card=False):
    """Prepare shared identity transfers for every supported-edge question.

    Args:
        domains: Packed identity permissions for every card slot.
        assignment: One chosen identity bit per card, or zero for an empty slot.
        bits: One bit for each of the 25 identities.
        cards: Number of original card slots before any register padding.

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
        connected = (reach & _card(assignment, card)) != 0
        return reach | jnp.where(connected, _card(reach, card), 0)

    reach = _card_steps(0, cards, allow_pivot, domains)

    if per_card:
        return reach

    # An identity can stay put or move through any of its occupied copies.
    owners = assignment[:, None] == bits[None, :]
    return bits | _reduction(bits.size)(jnp.where(owners, reach[:, None], 0), 0)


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


def _spare_copies(allowed, valid, capacity, bits):
    """Check whether every unfixed card still has a spare copy.

    Args:
        allowed: Physical domains after removing unavailable identities.
        valid: Occupied cards in the concealed hands.
        capacity: Copies available to these hands.
        bits: One membership bit per identity.

    Returns:
        A sufficient certificate, the forced assignments and residual copies.
    """
    # A forced slot consumes its copy before any other slot has a choice.
    fixed = duplicates.singleton(allowed)
    chosen = jnp.where(fixed, allowed, 0)
    consumed = jnp.sum(chosen[:, None] == bits[None, :], axis=0)
    left = capacity - consumed
    flexible = valid & ~fixed
    possible = (allowed[:, None] & bits[None, :]) != 0
    supply = jnp.sum(jnp.where(possible, left, 0), axis=1)

    # In any subset take a card with the greatest supply. Its demand below
    # counts at least all cards in that subset. Strictly more supply leaves
    # every subset feasible after losing any one copy. This lets us force
    # each flexible edge independently without enumerating subsets.
    if allowed.size <= 8:
        # Eight four-bit counters fit in one word. Multiplication by eight
        # ones in base 16 forms every inclusive prefix at once. No counter
        # can carry, and a ninth copy already exceeds all possible demands.
        shift = (4 * jnp.clip(supply - 1, 0, 7)).astype(jnp.uint32)
        entries = jnp.where(flexible & (supply <= 8), jnp.uint32(1) << shift, 0)
        prefix = jnp.sum(entries, dtype=jnp.uint32) * jnp.uint32(0x11111111)
        demand = ((prefix >> shift) & jnp.uint32(15)).astype(jnp.int32)
    else:
        demand = jnp.sum(flexible[None, :] & (supply[None, :] <= supply[:, None]), 1)
    tight = flexible & (supply <= demand)
    free = (jnp.min(left) >= 0) & (jnp.max(tight.astype(jnp.int32)) == 0)
    return free, chosen, _available_bits(left, bits)


def _graph(domains, valid, capacity, cards, *, per_card=False):
    """Prepare one matching and residual graph for either shared projection.

    Args:
        domains: Identity words for the original card slots.
        valid: Flags for occupied card slots.
        capacity: Available copies per identity.
        cards: Number of original card slots before any register padding.

    Returns:
        Identity bits, permitted domains, assigned identities, spare copies,
        reachability and feasibility. With certified spare copies only the
        forced assignments are needed and every other copy is independently
        avoidable.
    """
    # Both physical support and collective useful evidence use the same graph.
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(capacity.size, dtype=jnp.uint32))
    allowed = jnp.where(valid, domains & _available_bits(capacity, bits), 0)

    def resolve(_):
        """Use the full bounded graph when a tight hand needs it."""
        # Unpadded GPU callers work with the original register words.
        if workers.parallel_tiles() and bits.size == IDENTITIES and 0 < cards <= 10:
            assigned, spare, feasible = _word_assignment(allowed, valid, capacity, bits)
        else:
            assigned, left, feasible = _assignment(allowed, valid, capacity, bits, cards)
            spare = _available_bits(left, bits)
        reach = _residual_reach(allowed, assigned, bits, cards, per_card=per_card)
        return assigned, spare, reach, feasible

    if bits.size == 32:
        # On the padded GPU path only forced cards can own a mandatory
        # identity when every other slot has an independent spare.
        free, fixed, unused = _spare_copies(allowed, valid, capacity, bits)
        initial = fixed if per_card else bits
        answer = jax.lax.cond(free, lambda _: (fixed, unused, initial, free), resolve, None)
    else:
        answer = resolve(None)
    return bits, allowed, *answer


def support(domains, valid, capacity, *, inline=False):
    """Return all physical identity possibilities from one shared matching.

    Args:
        domains: Uint32 identity words for N fixed card slots, shaped [N].
        valid: Occupied-slot flags, shaped [N].
        capacity: Available copies for 25 identities, padded inside a warp.
        inline: Whether a caller already owns the GPU program for this frame.

    Returns:
        Supported uint32 words and an explicit scalar feasibility flag. Padding
        and infeasible frames return zero words without asserting knowledge.
    """
    # Only the original slots can consume a physical copy.
    cards = domains.size

    def supported_edges(words, occupied, copies):
        """Mark edges supported by an alternating cycle or a path to a spare."""
        # The same assignment supplies every card's supported identities.
        bits, allowed, assigned, spare, reach, feasible = _graph(
            words, occupied, copies, cards, per_card=True)
        # Every spare and the card's own copy are already available. Only
        # the other occupied slots can offer a further route to either.
        direct = assigned | spare
        useful = (reach[None, :] & direct[:, None]) != 0
        masks = direct | _reduction(bits.size)(jnp.where(useful, assigned[None, :], 0), axis=1)
        return SupportResult(jnp.where(feasible, allowed & masks, 0), feasible)

    if not inline and workers.parallel_tiles() and cards in (4, 8):
        from . import matching_kernel
        output = SupportResult(jax.ShapeDtypeStruct((cards,), jnp.uint32),
                               jax.ShapeDtypeStruct((), jnp.bool_))
        return matching_kernel.launch(supported_edges, output, domains, valid, capacity)
    return supported_edges(domains, valid, capacity)


def _frame_proof(bits, mandatory, cohort, original, evidence, feasible, combine):
    """Limit a final copy certificate to the two hands that will consume it.

    Args:
        bits: Padded identity bits in physical order.
        mandatory: Identities required by all legal assignments.
        cohort: Original positions supporting each mandatory identity.
        original: Stable card IDs as membership pairs, owner first.
        evidence: Original-card premises behind each supporting position.
        feasible: Whether every participating position can be satisfied.
        combine: Bitwise union in the current GPU program.

    Returns:
        Required mask, owner-only requirements and one byte per identity
        listing the concealed positions read by its certificate.
    """
    # The final copy test only compares the proof against these eight stable
    # cards. Intersect first so a certificate takes one byte per identity.
    readers = (evidence | original)[:, None, :] & original[None, :, :]
    involved = jnp.max((readers != 0).astype(jnp.int32), axis=2) != 0
    local = duplicates._slots(involved, combine)
    proof = combine(jnp.where(cohort, local[None, :], 0), 1)

    # Ownership uses the actual suppliers, even when a supplier also reads
    # an outer card. A diagonal's repeated observer positions are inactive.
    owned = combine(jnp.where((jnp.arange(8) < 4)[:, None], original, 0), 0)
    outer = jnp.max(((original & ~owned[None]) != 0).astype(jnp.int32), axis=1) != 0
    shared = jnp.max((cohort & outer[None, :]).astype(jnp.int32), axis=1) != 0
    mandatory_bits = jnp.where(mandatory, bits, 0)
    only_owned = combine(jnp.where(shared, 0, mandatory_bits), 0)
    return RequiredResult(combine(mandatory_bits, 0), only_owned, proof.astype(jnp.uint8), feasible)


def required(domains, valid, card_ids, dependencies, *, frame=False, inline=False):
    """Certify useful identities occupied by every assignment of strong sources.

    Args:
        domains: Qualified mandatory-live source words [N].
        valid: Participating source flags [N], padded to at most two hands.
        card_ids: Original stable source IDs [N].
        dependencies: Independent source evidence [N, 2].
        frame: Limit final GPU certificates to the two concealed hands.
        inline: Whether a caller already owns a GPU program for this frame.

    Returns:
        Required identities, membership, evidence and feasibility. Final GPU
        projections receive the owned mask and concealed-frame evidence.
    """
    # Useful copies have unit capacity. Extra GPU register lanes have none.
    cards = domains.size
    width = 32 if workers.parallel_tiles() and cards in (4, 8) else IDENTITIES

    def solve(words, occupied, ids, evidence):
        """Read every mandatory identity and its original-card cohort."""
        # Every free identity reaches itself. A mandatory identity therefore
        # has no route to a spare bit and keeps all reachable owners.
        present = jnp.arange(width) < IDENTITIES
        capacity = present.astype(jnp.int32)
        bits, _, assignment, spare, reach, feasible = _graph(words, occupied, capacity, cards)
        mandatory = ((reach & spare) == 0) & feasible & present
        cohort = ((reach[:, None] & assignment[None, :]) != 0) & mandatory[:, None]
        original = provenance.card_bits(ids)
        combine = _reduction(width)
        if frame:
            return _frame_proof(bits, mandatory, cohort, original, evidence, feasible, combine)
        members = combine(jnp.where(cohort[..., None], original[None], 0), 1)
        proof = combine(jnp.where(cohort[..., None], (evidence | original)[None], 0), 1)
        return RequiredResult(combine(jnp.where(mandatory, bits, 0), 0),
                              members, proof, feasible)

    def required_sources(words, occupied, ids, evidence):
        """Skip unit-copy matching when this owner has no mandatory-live card."""
        # The empty set is feasible and contributes no independent evidence.
        if not frame:
            return solve(words, occupied, ids, evidence)
        zero = jnp.sum(words, dtype=jnp.uint32) & jnp.uint32(0)
        proof = jnp.broadcast_to(zero.astype(jnp.uint8), (width,))
        empty = RequiredResult(zero, zero, proof, zero == 0)
        # A cohort in which every slot has more options than the total
        # number of slots can avoid any identity independently.
        count = jnp.sum(occupied.astype(jnp.int32))
        width_per_slot = jax.lax.population_count(
            (words & jnp.uint32((1 << IDENTITIES) - 1)).astype(jnp.int32))
        active = jnp.max((occupied & (width_per_slot <= count)).astype(jnp.int32)) != 0
        return jax.lax.cond(active, lambda: solve(words, occupied, ids, evidence), lambda: empty)

    if width > IDENTITIES and not inline:
        from . import matching_kernel
        packet = jax.ShapeDtypeStruct((IDENTITIES, 2), jnp.uint32)
        word = jax.ShapeDtypeStruct((), jnp.uint32)
        proof = jax.ShapeDtypeStruct((IDENTITIES,), jnp.uint8) if frame else packet
        output = RequiredResult(word, word if frame else packet,
                                proof, jax.ShapeDtypeStruct((), jnp.bool_))
        return matching_kernel.launch(required_sources, output, domains, valid,
                                      card_ids, dependencies)
    return required_sources(domains, valid, card_ids, dependencies)
