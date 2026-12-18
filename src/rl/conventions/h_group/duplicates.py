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


def _additional_physical_copies(words, capacity, eligible, identity_bits):
    """Count disjoint physical needs without assigning any uncertain card.

    Args:
        words: Current supported identity words for the original cards.
        capacity: Remaining hidden physical copies for each identity.
        eligible: Independent nonsupplier flags [target, card, identity].
        identity_bits: One bit for each of the 25 identities.

    Returns:
        A lower bound on additional physical copies [target, identity].
    """
    # Exact occupants consume their copies. Other cards with the same domain
    # can also require a copy together: two R3/R5 cards cannot both use one R5.
    exact = singleton(words)
    contains = (words[:, None] & identity_bits) != 0
    fixed = jnp.sum(eligible & exact[None, :, None] & contains[None], axis=1)

    # At most 20 current hand positions share a frame. Pack those positions
    # separately from stable IDs so a late draw still fits in one word.
    slots = jnp.uint32(1) << jnp.arange(words.size, dtype=jnp.uint32)
    same = (words[:, None] == words[None]) & ~exact[None]
    members = provenance.union(jnp.where(same, slots, 0), -1)
    allowed = provenance.union(jnp.where(eligible, slots[None, :, None], 0), 1)

    # Intersect each domain with the independent positions for this target
    # and identity. Equal domains repeat the same lower bound, so take a max.
    count = jax.lax.population_count(allowed[:, None] & members[None, :, None])
    total = jnp.sum(jnp.where(contains, capacity, 0), axis=-1)
    other = total[:, None] - capacity
    needed = jnp.maximum(count.astype(jnp.int32) - other, 0)
    return fixed + jnp.max(jnp.where(contains, needed, 0), axis=1)


def project(support, raw, ground, positive, strong, dependencies, card_bits,
            hidden, owned, capacity, dead, source_masks, source_dependencies,
            required_mask, cohort_dependencies, reserved_mask, reserved_dependencies,
            *, target_indices=None, touch_marked=None, frame=None):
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
        cohort_dependencies: Original collective identity evidence [25, 2].
        reserved_mask: Independent completed-stack or same-clue useful guarantees.
        reserved_dependencies: Original reservation evidence [25, 2].
        target_indices: Requested card positions, or None for every card.
        touch_marked: Accepted receiver-belief marks, without identity promises.
        frame: Owner and observer positions and their valid concealed slots.

    Returns:
        Duplicate identity words in the requested target order.
    """
    # One target/source reduction excludes both self-donation and circular facts.
    sources = _sources(support, raw, ground, positive, strong, hidden, owned, dead)
    # A visible clued copy still exists when its owner mistakenly believes it
    # useful. This local duplicate witness never becomes a hidden certificate.
    if touch_marked is not None:
        sources = jnp.where(~hidden & touch_marked, ground, sources)
    evidence = jnp.where(hidden[:, None], dependencies, card_bits)
    better = jax.lax.population_count(source_dependencies).sum(-1) < jax.lax.population_count(evidence).sum(-1)
    replace = singleton(source_masks) & ((sources == 0) | better)
    sources = jnp.where(replace, source_masks, sources)
    evidence = jnp.where(replace[:, None], source_dependencies, evidence)
    if frame is not None and frame[0].size == 8:
        from . import copy_words
        return copy_words.project(
            support, ground, dependencies, card_bits, hidden, capacity, dead, sources,
            evidence, required_mask, cohort_dependencies, reserved_mask,
            reserved_dependencies, frame)
    targets = card_bits if target_indices is None else card_bits[target_indices]
    independent = ~provenance.intersects(targets[:, None], evidence[None, :])
    independent &= ~provenance.intersects(targets[:, None], card_bits[None, :])
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(25, dtype=jnp.uint32))
    applicable = independent[:, :, None] & ((sources[None, :, None] & bits) != 0)
    hidden_count = jnp.sum(applicable & hidden[None, :, None], axis=1)
    visible = jnp.any(applicable & ~hidden[None, :, None], axis=1)
    collective = ~provenance.intersects(targets[:, None], cohort_dependencies[None])
    collective &= (required_mask & bits) != 0
    reserved = ~provenance.intersects(targets[:, None], reserved_dependencies[None])
    reserved &= (reserved_mask & bits) != 0
    hidden_count = jnp.maximum(hidden_count, (collective | reserved).astype(jnp.int32))

    # Physical occupants consume copies even if they have no useful permission.
    occupants = hidden & singleton(support)
    independent_physical = ~provenance.intersects(
        targets[:, None], dependencies[None, :] | card_bits[None, :])
    demand = independent_physical[:, :, None] & occupants[None, :, None]
    demand &= (support[None, :, None] & bits) != 0
    occupied_count = jnp.sum(demand, axis=1)
    # A supplier and its original certificate members cannot be charged twice.
    members = provenance.intersects(card_bits[:, None], cohort_dependencies[None])
    held = applicable | (collective[:, None] & members[None])
    members = provenance.intersects(card_bits[:, None], reserved_dependencies[None])
    held |= reserved[:, None] & members[None]
    eligible = independent_physical[:, :, None] & hidden[None, :, None] & ~held
    extra = _additional_physical_copies(support, capacity, eligible, bits)
    needed = jnp.maximum(jnp.maximum(hidden_count, occupied_count), hidden_count + extra)
    # Visible targets have already been subtracted from hidden capacity. Hidden
    # targets need one additional physical copy beside every independent need.
    target_hidden = hidden if target_indices is None else hidden[target_indices]
    room = needed + target_hidden[:, None].astype(jnp.int32) <= capacity
    available = (visible | (hidden_count > 0)) & room
    coverage = provenance.union(jnp.where(available, bits, 0), axis=-1)
    target_ground = ground if target_indices is None else ground[target_indices]
    return coverage & target_ground & ~dead
