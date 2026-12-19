# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Reduce independent useful sources without solving a target's omission."""

import jax
import jax.numpy as jnp

from . import provenance


def singleton(words):
    """Recognize nonempty identity words containing exactly one possibility."""
    # Removing the lowest set bit empties precisely a singleton word.
    return (words != 0) & ((words & (words - jnp.uint32(1))) == 0)


def _sources(support, raw, ground, positive, strong, hidden, owned, dead):
    """Qualify original sources using the appropriate owner knowledge.

    Args:
        support: Complete semantic possibilities for every current card.
        raw: Original retained unary possibilities before contextual deduction.
        ground: Ordinary pair knowledge or a permitted visible singleton.
        positive: Accepted useful identity words.
        strong: Mandatory useful-copy flags.
        hidden: Cards concealed in this observer/owner pair.
        owned: Cards belonging to the modeled owner.
        dead: Publicly played or unreachable identity word.

    Returns:
        One independently supplied identity word per original card.
    """
    # Visibility alone never turns an unprotected card into a known supplier.
    domain = jnp.where(owned, support, raw & ground)
    live = domain & ~dead
    # Pair counts may constrain a foreign hidden card without qualifying it as
    # a donor. Its original singleton or separately imported SELF proof does.
    known = singleton(domain) & (owned | singleton(raw))
    certain = known | (strong & singleton(live))
    hidden_sources = jnp.where(certain, live, jnp.uint32(0))
    visible_known = ((positive & ground) != 0) | (singleton(raw) & (raw == ground))
    visible_sources = jnp.where(visible_known, ground, jnp.uint32(0))
    return jnp.where(hidden, hidden_sources, visible_sources)


def _reserved_group(masks, dependencies, scope):
    """Qualify a clue's original reservations in one concealed-reader frame.

    Args:
        masks: Identities excluded from each newly touched side card [hand].
        dependencies: Original focus and supplier membership [hand, 2].
        scope: Current frame with original unary evidence and masked grounding.

    Returns:
        Eligible reservation words and their independently retained dependencies.
    """
    # A removed original card cannot donate a current copy. Every remaining
    # member must be concealed; visible suppliers use the ordinary source path.
    members = provenance.intersects(dependencies[:, None], scope.bits[None])
    members &= scope.cards[None] >= 0
    eligible = jnp.any(members, -1) & ~jnp.any(members & ~scope.hidden[None], -1)
    original = scope.raw & scope.ground
    possible = provenance.union(jnp.where(members, original[None], 0), -1)
    evidence = provenance.union(jnp.where(
        members[..., None], scope.original_dependencies[None], 0), -2)
    words = jnp.where(eligible, masks & possible & ~scope.dead, 0)
    return words, dependencies | evidence


def _merge_reserved_group(previous, masks, dependencies, active, scope):
    """Merge one group's side reservations without changing proof priority.

    Args:
        previous: Earlier side identity word and per-identity reader pairs.
        masks: Original side reservation words for this clue's touched cards.
        dependencies: Original side focus and supplier readers [hand, 2].
        active: Whether this accepted group retains any original alternative.
        scope: Immutable concealed-reader premises for current original cards.

    Returns:
        Side coverage with the earliest least-dependent proof for each identity.
    """
    # Qualify the original members before comparing proofs. Within one clue,
    # the first equally short side proof keeps its existing original readers.
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    words, proof = _reserved_group(masks, dependencies, scope)
    valid = ((words[:, None] & bits) != 0) & active
    costs = jax.lax.population_count(proof).sum(-1)
    selected = jnp.argmin(jnp.where(valid, costs[:, None], 51), axis=0)
    candidate = proof[selected]
    covered, previous_proof = previous
    prior_cost = jax.lax.population_count(previous_proof).sum(-1)
    better = ((covered & bits) == 0) | (costs[selected] < prior_cost)
    replace = jnp.any(valid, axis=0) & better
    covered |= provenance.union(jnp.where(replace, bits, 0), 0)
    return covered, jnp.where(replace[:, None], candidate, previous_proof)


def reserved_coverage(bank, game, observer, scope):
    """Read completed-stack reservations without relying on their side card.

    Args:
        bank: Retained original clue records, shared across worker scopes.
        game: Original game index for this worker.
        observer: Actual observer seat whose accepted records are being read.
        scope: Immutable reader-frame premises for current original cards.

    Returns:
        Covered identity word and least-dependent proof per identity [25, 2].
    """
    # Reservations stay separate from mandatory useful-card matching: they
    # establish duplication without manufacturing a new owner guarantee.
    initial = (jnp.uint32(0), jnp.zeros((25, 2), jnp.uint32))

    def collect(group, current):
        """Retain the earliest least-dependent proof for each reserved copy."""
        # Each side's evidence was frozen before excluding its reserved identity.
        index = (game, observer, group)
        alive = jnp.any(bank.play_routes.alive[index]) | jnp.any(bank.save_routes.alive[index])
        return _merge_reserved_group(
            current, bank.side_reserved_masks[index],
            bank.side_reserved_dependencies[index], alive & bank.accepted[index], scope)

    return jax.lax.fori_loop(0, jnp.minimum(bank.count[game], 64), collect, initial)


def _slots(eligible, merge=provenance.union):
    """Encode membership of this numerical hand in one ordinary integer.

    Args:
        eligible: Membership flags with current card positions on the last axis.
        merge: Bitwise union for ordinary JAX or one GPU program.

    Returns:
        A word of positions for each leading target or identity.
    """
    # Stable card ID comparisons have already decided membership. Each
    # remaining current position needs just one bit, even after a late draw.
    bits = jnp.uint32(1) << jnp.arange(eligible.shape[-1], dtype=jnp.uint32)
    return merge(jnp.where(eligible, bits, 0), eligible.ndim - 1)


def _coverage(fields, target, frame, positions, lanes, merge, crowded=None):
    """Apply a target's evidence and copy bounds in the same concealed frame.

    Args:
        fields: Original hand, independent suppliers and collective claims.
        target: One target position or an array of requested target positions.
        frame: Concealed hand slots and their occupancy flags.
        positions: Full hand positions, possibly padded to the warp width.
        lanes: Identity indices, possibly padded to the warp width.
        merge: Bitwise union for the caller's array or kernel context.
        crowded: Optional warp operation that checks only tight equal domains.

    Returns:
        Independently witnessed duplicate identities for the requested cards.
    """
    # The two evidence words stay in stable card order. Current positions
    # only identify which slots may consume a physical copy.
    (support, ground, hidden, dead, proof, cards, capacity, sources, evidence,
     cohort, reserved) = fields
    slots, valid = frame
    first, second = cards[target, 0], cards[target, 1]

    def independent(readers, indices):
        """Keep suppliers or occupants whose evidence excludes the target."""
        # The target cannot provide a second copy of itself.
        low = first[..., None] & (cards[indices, 0] | readers[indices, 0])
        high = second[..., None] & (cards[indices, 1] | readers[indices, 1])
        return (low | high) == 0

    # Visible witnesses are already absent from the remaining deck capacity.
    if evidence is None:
        witness, eligible, donors = sources
    else:
        held = jnp.minimum(positions, support.shape[0] - 1)
        visible = independent(evidence, held) & ~hidden[held] & (positions < support.shape[0])
        witness = merge(jnp.where(visible, sources[held], 0), visible.ndim - 1)
        eligible = _slots(independent(evidence, slots) & valid, merge)
        donors = sources[slots]
    identity = jnp.minimum(lanes, 24)
    bits = jnp.where(lanes < 25, jnp.uint32(1) << lanes.astype(jnp.uint32), 0)
    applicable = eligible[..., None] & _slots((donors & bits[:, None]) != 0, merge)

    def claim(packet):
        """Count a guarantee and set aside only its contributing members."""
        # A rejected guarantee cannot excuse another card's physical need.
        mask, dependencies = packet
        if len(dependencies.shape) == 1:
            # An owner-first certificate already names each contributing
            # concealed position. Only the target itself can veto its use.
            members = dependencies[identity].astype(jnp.uint32)
            excluded = _slots(slots == target[..., None], merge)
            admitted = ((excluded[..., None] & members) == 0) & ((mask[()] & bits) != 0)
            return admitted, jnp.where(admitted, members, 0)
        low, high = dependencies[identity, 0], dependencies[identity, 1]
        overlap = (first[..., None] & low) | (second[..., None] & high)
        admitted = (overlap == 0) & ((mask[()] & bits) != 0)
        members = (low[:, None] & cards[slots, 0]) | (high[:, None] & cards[slots, 1])
        return admitted, jnp.where(admitted, _slots(members != 0, merge), 0)

    shared, group = claim(cohort)
    promised, side = claim(reserved)
    count = jax.lax.population_count(applicable.astype(jnp.int32))
    demand = jnp.maximum(count, (shared | promised).astype(jnp.int32))

    # Require room for the target itself only when it is concealed.
    physical = _slots(independent(proof, slots) & valid, merge)
    cost = hidden[target].astype(jnp.int32)
    room = _room(support[slots], capacity[identity], physical[..., None],
                 applicable | group | side, demand, cost[..., None], bits, merge, crowded)
    available = (((witness[..., None] & bits) != 0) | (demand > 0)) & room
    coverage = merge(jnp.where(available, bits, 0), available.ndim - 1)
    return coverage & ground[target] & ~dead[()]


def _room(words, capacity, physical, held, demand, target_cost, identities,
          merge=provenance.union, crowded=None):
    """Check the same copy limits using independent physical positions.

    Args:
        words: Supported identity domains in the concealed frame.
        capacity: Remaining copies per identity after visible cards.
        physical: Independently occupied positions available to each target.
        held: Positions already used as a supplier or reservation per identity.
        demand: Independent source count for each target and identity.
        target_cost: One physical copy if the target was concealed.
        identities: Bit corresponding to each possible identity.
        merge: Bitwise union in the caller's execution context.
        crowded: Optional packed-hand check for only the domains that can fail.

    Returns:
        Which target and identity pairs have room for all required copies.
    """
    # Check physical occupancy first. When adding supplier promises, exclude
    # positions they already claimed so one card never consumes two copies.
    exact = _slots(words == identities[:, None], merge)
    occupied = jax.lax.population_count((physical & exact).astype(jnp.int32))
    room = occupied + target_cost <= capacity
    allowed = physical & ~held
    fixed = jax.lax.population_count((allowed & exact).astype(jnp.int32))
    committed = demand + fixed + target_cost
    room &= committed <= capacity

    # Equal non-singleton domains can require a further copy together.
    # For identity i in domain S, the other choices hold total(S) - cap(i).
    # Cancelling cap(i) on each side leaves the following direct room test.
    members = _slots(words[:, None] == words[None], merge)
    contains = ((words[:, None] & identities) != 0) & ~singleton(words)[:, None]
    total = jnp.sum(jnp.where(contains, capacity, 0), axis=-1)
    if crowded is not None:
        return crowded(room, allowed, committed, members, total, words, identities)
    shared = allowed[..., None, :] & members[:, None]
    count = jax.lax.population_count(shared.astype(jnp.int32))
    conflicts = contains & (count + committed[..., None, :] > total[:, None])
    return room & (jnp.max(conflicts.astype(jnp.int32), axis=-2) == 0)


def project(support, raw, ground, positive, strong, dependencies, card_bits,
            hidden, owned, capacity, dead, source_masks, source_dependencies,
            required_mask, cohort_dependencies, reserved_mask, reserved_dependencies,
            *, target_indices=None, touch_marked=None, frame=None, packed=False,
            publication=(), order=None):
    """Project requested duplicate identities from shared source evidence.

    Args:
        support: Semantic card words [cards] for one observer/owner scope.
        raw: Original retained unary card words [cards].
        ground: Ordinary pair or visible card words [cards].
        positive: Independently accepted useful words [cards].
        strong: Mandatory useful flags [cards].
        dependencies: Contextual evidence [cards, 2] in stable-card coordinates.
        card_bits: Original membership words [cards, 2].
        hidden: Concealed-card flags [cards].
        owned: Modeled-owner flags [cards].
        capacity: Remaining hidden physical copies [25].
        dead: Publicly dead identity word.
        source_masks: Independently retained supplier certificate words [cards].
        source_dependencies: Original certificate evidence [cards, 2].
        required_mask: Mandatory useful identity word from one shared cohort.
        cohort_dependencies: Original identity evidence or final hidden-slot bytes.
        reserved_mask: Independent completed-stack or same-clue useful guarantees.
        reserved_dependencies: Original reservation evidence [25, 2].
        target_indices: Requested card positions, or None for every card.
        touch_marked: Accepted receiver-belief marks, without identity promises.
        frame: Optional concealed positions and validity from the physical hands.
        packed: Whether this call has the compact GPU training layout.
        publication: Additional evidence for publishing a ready owner hand.
        order: Optional owners whose ready hands have a current consumer.

    Returns:
        Duplicate identity words in the requested target order.
    """
    # Keep hidden and visible supplier proofs inside the final hand calculation.
    if publication:
        from . import copy_kernel
        fields = (support, ground, hidden, dead, dependencies, card_bits, capacity,
                  source_masks, source_dependencies, (required_mask, cohort_dependencies),
                  (reserved_mask, reserved_dependencies))
        return copy_kernel.project(fields, frame, target_indices, publication, raw, order)
    # One target/source reduction excludes both self-donation and circular facts.
    sources = _sources(support, raw, ground, positive, strong, hidden, owned, dead)
    # A visible clued copy still exists when its owner mistakenly believes it
    # useful. This local duplicate witness never becomes a hidden certificate.
    if touch_marked is not None:
        sources = jnp.where(~hidden & touch_marked, ground, sources)
    evidence = jnp.where(hidden[:, None], dependencies, card_bits)
    better = (jax.lax.population_count(source_dependencies).sum(-1)
              < jax.lax.population_count(evidence).sum(-1))
    replace = singleton(source_masks) & ((sources == 0) | better)
    sources = jnp.where(replace, source_masks, sources)
    evidence = jnp.where(replace[:, None], source_dependencies, evidence)

    # Both paths calculate the same claims. A packed worker reads one target
    # at a time in parallel with all other cards and all other games.
    cohort = jnp.asarray(required_mask, jnp.uint32), cohort_dependencies
    reserved = jnp.asarray(reserved_mask, jnp.uint32), reserved_dependencies
    fields = (support, ground, hidden, jnp.asarray(dead, jnp.uint32), dependencies,
              card_bits, capacity, sources, evidence, cohort, reserved)
    positions = jnp.arange(support.size)
    targets = positions if target_indices is None else target_indices
    if frame is None:
        frame = positions, hidden
    if packed and support.size == 20 and frame[0].size == 8 and targets.size == 4:
        from . import copy_kernel
        return copy_kernel.project(fields, frame, targets)
    return _coverage(fields, targets, frame, positions, jnp.arange(25), provenance.union)
