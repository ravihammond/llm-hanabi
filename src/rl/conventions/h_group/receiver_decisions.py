"""Read receiver beliefs for decisions without exporting factual evidence."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import duplicates, provenance


class DecisionFacts(NamedTuple):
    """Describe perceived card permissions, never independent suppliers."""

    support_masks: jax.Array
    good_touch_masks: jax.Array
    duplicated_masks: jax.Array
    role_masks: jax.Array
    ready_masks: jax.Array
    condition_flags: jax.Array
    incomplete: jax.Array
    priority_incomplete: jax.Array


def possible_priority(facts):
    """Read unresolved response priority without constructing card decisions.

    Args:
        facts: Original ReadyFacts with optional receiver interpretations.

    Returns:
        Incomplete priority flags on the existing observer/owner axes.
    """
    # Missing geometry cannot certify the absence of a response obligation.
    if facts.receiver is None:
        return jnp.zeros(facts.support_masks.shape[:-1], jnp.bool_)
    return jnp.any((facts.receiver.uncertainty & jnp.uint8(2)) != 0, axis=-1)


def _other_reservations(words):
    """Collect other focus reservations with two linear hand scans.

    Args:
        words: Unanimous useful focus identities with hand slots last.

    Returns:
        Reserved identities at each slot, excluding that slot's own promise.
    """
    # A focus does not duplicate itself. Prefix and suffix unions avoid a
    # card-by-card comparison table and keep the work linear in hand size.
    axis = words.ndim - 1
    before = jax.lax.associative_scan(jnp.bitwise_or, words, axis=axis)
    after = jax.lax.associative_scan(jnp.bitwise_or, words, axis=axis, reverse=True)
    empty = jnp.zeros_like(words[..., :1])
    return (jnp.concatenate((empty, before[..., :-1]), axis=-1)
            | jnp.concatenate((after[..., 1:], empty), axis=-1))


def _count_limits(facts, incomplete, remaining):
    """Check singleton assertions once against public remaining copies.

    Args:
        facts: Factual owner words and the separate receiver overlay.
        incomplete: Existing uncertainty on those owner cards.
        remaining: Public remaining counts [B, 25], or None for native callers.

    Returns:
        Conflicting rejected focuses and identities with no room for this card.
    """
    # Each physical slot contributes at most once. An uncertain interpretation
    # supplies no count premise; its independently prepared factual word stays.
    domain = facts.receiver.focus_domains
    if remaining is None:
        return jnp.zeros_like(incomplete), jnp.zeros_like(domain)
    asserted = jnp.where((domain != 0) & ~incomplete, domain, facts.support_masks)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    occupied = duplicates.singleton(asserted)[..., None] & ((asserted[..., None] & bits) != 0)
    count = jnp.sum(occupied, axis=-2, dtype=jnp.int32)
    capacity = remaining.reshape((remaining.shape[0],) + (1,) * (count.ndim - 2) + (25,))
    excess = provenance.union(jnp.where(count > capacity, bits, 0), -1)
    conflict = ~incomplete & duplicates.singleton(domain) & ((domain & excess[..., None]) != 0)
    # A known occupant already owns its copy. Every other candidate would need
    # one additional copy, rather than becoming a duplicate of the last one.
    demand = count[..., None, :] + (~occupied).astype(jnp.int32)
    unavailable = provenance.union(jnp.where(demand > capacity[..., None, :], bits, 0), -1)
    return conflict, unavailable


def _consistent_overlay(facts, remaining):
    """Withdraw inconsistent rejected promises while preserving their history.

    Args:
        facts: Original factual and receiver packets for this boundary.
        remaining: Optional public remaining-copy counts.

    Returns:
        A temporary filtered overlay, decision uncertainty, and capacity limits.
    """
    # Existing unresolved interactions remain conservative. The count check
    # adds uncertainty only to its conflicting focuses and their side readers.
    overlay = facts.receiver
    incomplete = (overlay.uncertainty & jnp.uint8(1)) != 0
    incomplete |= (overlay.side_beliefs != 0) & jnp.any(incomplete, axis=-1)[..., None]
    conflict, unavailable = _count_limits(facts, incomplete, remaining)
    withdrawn = provenance.union(jnp.where(conflict, overlay.focus_domains, 0), -1)
    dependent = (overlay.side_beliefs & withdrawn[..., None]) != 0
    incomplete |= conflict | dependent
    return overlay.replace(
        focus_domains=jnp.where(conflict, 0, overlay.focus_domains),
        focus_roles=jnp.where(conflict[..., None], 0, overlay.focus_roles)), incomplete, unavailable


def _roles(facts, overlay, domain, incomplete, named, playable):
    """Add only surviving receiver focus roles and unanimous immediate plays.

    Args:
        facts: Independently prepared factual role and readiness words.
        overlay: Consistent temporary receiver meanings.
        domain: Surviving rejected focus words.
        incomplete: Whether these decisions remain unresolved.
        named: Union of the active receiver focus meanings.
        playable: Broadcast public playable identities.

    Returns:
        Combined decision roles and readiness without changing factual facts.
    """
    # A Save, delayed identity, or unknown reading prevents a new direct reply.
    roles = facts.role_masks.at[..., 0].set(
        facts.role_masks[..., 0] | overlay.focus_roles[..., 0])
    roles = roles.at[..., 3:6].set(roles[..., 3:6] | overlay.focus_roles[..., 1:4])
    immediate = (domain != 0) & ~incomplete & ((domain & ~playable) == 0)
    immediate &= provenance.union(overlay.focus_roles[..., 1:4], -1) == 0
    ready = facts.ready_masks.at[..., 0].set(
        facts.ready_masks[..., 0] | jnp.where(immediate, domain & named, 0))
    return roles, ready


def current(facts, dead, playable, remaining=None):
    """Combine current receiver interpretations with independently prepared facts.

    Args:
        facts: ReadyFacts whose factual fields retain their original meaning.
        dead: Public permanently unusable identity words [B].
        playable: Public immediately playable identity words [B].
        remaining: Optional public remaining-copy counts [B, 25].

    Returns:
        DecisionFacts for the same observer, owner and card axes as facts.
    """
    # Native callers without a receiver packet retain their existing behavior.
    empty = jnp.zeros_like(facts.support_masks, dtype=jnp.bool_)
    result = DecisionFacts(
        facts.support_masks, facts.good_touch_masks, facts.duplicated_masks,
        facts.role_masks, facts.ready_masks, facts.condition_flags,
        empty, jnp.any(empty, axis=-1))
    if facts.receiver is None:
        return result

    # Receiver words are an interpretation of hidden cards, not a restriction
    # on the factual matching result. Only the decision view is narrowed here.
    overlay, incomplete, unavailable = _consistent_overlay(facts, remaining)
    shape = (dead.shape[0],) + (1,) * (facts.support_masks.ndim - 1)
    dead, playable = dead.reshape(shape), playable.reshape(shape)
    domain = overlay.focus_domains
    focused = domain != 0
    support = jnp.where(focused, domain, facts.support_masks)
    named = provenance.union(overlay.focus_roles, -1)
    singleton = focused & ((domain & (domain - jnp.uint32(1))) == 0)
    reserving = singleton & ~incomplete & ((domain & ~named) == 0)
    reserved = _other_reservations(jnp.where(reserving, domain & ~dead, 0))
    # A last-copy reservation removes an impossible extra identity from this
    # decision domain. The independent side ledger remains available to fixes.
    extra = reserved & overlay.side_beliefs
    narrowed = support & ~(extra & unavailable)
    inconsistent = (support != 0) & (narrowed == 0)
    incomplete |= inconsistent
    support = jnp.where(inconsistent, support, narrowed)
    duplicated = facts.duplicated_masks | (extra & ~unavailable)
    positive = jnp.where(focused, named, facts.good_touch_masks)
    positive |= overlay.side_beliefs
    good = support & positive & ~(dead | duplicated)
    good = jnp.where(incomplete, 0, good)

    roles, ready = _roles(facts, overlay, domain, incomplete, named, playable)
    priority = possible_priority(facts)
    return DecisionFacts(support, good, duplicated, roles, ready,
                         facts.condition_flags, incomplete, priority)
