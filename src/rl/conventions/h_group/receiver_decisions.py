"""Read receiver beliefs for decisions without exporting factual evidence."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import duplicates, provenance


class DecisionFacts(NamedTuple):
    """Describe receiver permissions and expendability, never physical suppliers."""

    support_masks: jax.Array
    good_touch_masks: jax.Array
    duplicated_masks: jax.Array
    role_masks: jax.Array
    ready_masks: jax.Array
    condition_flags: jax.Array
    incomplete: jax.Array
    priority_incomplete: jax.Array
    known_trash: jax.Array
    focus_play_permission: jax.Array


def possible_priority(facts):
    """Keep unsupported receiver readings outside response-order completeness.

    Args:
        facts: Original ReadyFacts with optional receiver interpretations.

    Returns:
        False incompleteness flags on the existing observer/owner axes.
    """
    # Only established response roles enter the ready response order. Rejected
    # interpretations do not make that order incomplete.
    return jnp.zeros(facts.support_masks.shape[:-1], jnp.bool_)


def _other_reservations(words):
    """Collect other cards' useful reservations with two linear hand scans.

    Args:
        words: Independently inferred useful identities with hand slots last.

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


def _count_limits(facts, withdrawn, remaining):
    """Check singleton assertions once against public remaining copies.

    Args:
        facts: Factual owner words and the separate receiver overlay.
        withdrawn: Focus assumptions already withdrawn on those owner cards.
        remaining: Public remaining counts [B, 25], or None for native callers.

    Returns:
        Conflicting rejected focuses and identities with no room for this card.
    """
    # Each physical slot contributes at most once. A withdrawn interpretation
    # supplies no count premise; its independently prepared factual word stays.
    domain = facts.receiver.focus_domains
    if remaining is None:
        return jnp.zeros_like(withdrawn), jnp.zeros_like(domain)
    asserted = jnp.where((domain != 0) & ~withdrawn, domain, facts.support_masks)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    occupied = duplicates.singleton(asserted)[..., None] & ((asserted[..., None] & bits) != 0)
    count = jnp.sum(occupied, axis=-2, dtype=jnp.int32)
    capacity = remaining.reshape((remaining.shape[0],) + (1,) * (count.ndim - 2) + (25,))
    excess = provenance.union(jnp.where(count > capacity, bits, 0), -1)
    conflict = ~withdrawn & duplicates.singleton(domain) & ((domain & excess[..., None]) != 0)
    # A known occupant already owns its copy. Every other candidate would need
    # one additional copy, rather than becoming a duplicate of the last one.
    demand = count[..., None, :] + (~occupied).astype(jnp.int32)
    unavailable = provenance.union(jnp.where(demand > capacity[..., None, :], bits, 0), -1)
    return conflict, unavailable


def _withdraw(overlay, withdrawn):
    """Release a rejected focus and its permissions without erasing side history.

    Args:
        overlay: Current receiver focus and independent side interpretations.
        withdrawn: Focus assumptions contradicted by the current calculation.

    Returns:
        Locally filtered meanings whose withdrawn focuses use factual support.
    """
    # The original records remain available at the next boundary. Only these
    # current focus assertions disappear; unrelated factual duties stay intact.
    withdrawn |= overlay.withdrawn
    domain = jnp.where(withdrawn, 0, overlay.focus_domains)
    return overlay.replace(
        focus_domains=domain,
        focus_roles=jnp.where(withdrawn[..., None], 0, overlay.focus_roles),
        focus_plays=overlay.focus_plays.restrict(domain),
        withdrawn=withdrawn)


def _filter_accounted_focus(overlay, accounted):
    """Remove receiver readings already supplied by independent Good Touch.

    Args:
        overlay: Current receiver interpretations, outside factual inference.
        accounted: Useful identities already inferred on other owner cards.

    Returns:
        Surviving meanings, with empty interpretations withdrawn normally.
    """
    # An older useful copy can reject a new reading without identifying either
    # physical card. Keep the original records available for later corrections.
    domain = overlay.focus_domains & ~accounted
    exhausted = (overlay.focus_domains != 0) & (domain == 0)
    filtered = overlay.replace(
        focus_domains=domain, focus_roles=overlay.focus_roles & domain[..., None],
        focus_plays=overlay.focus_plays.restrict(domain))
    return _withdraw(filtered, exhausted)


def _reserved_support(facts, dead, remaining, accounted):
    """Apply coherent receiver reservations with a local factual fallback.

    Args:
        facts: Independent card facts and current receiver interpretations.
        dead: Broadcast permanently unusable identity words.
        remaining: Optional public remaining-copy counts.
        accounted: Independently inferred useful identities on other cards.

    Returns:
        Filtered receiver meanings, decision support, and perceived duplicates.
    """
    # Existing Good Touch beliefs precede rejected interpretations. Those
    # interpretations cannot certify their own source or spend its useful copy.
    overlay = _filter_accounted_focus(facts.receiver, accounted)
    facts = facts.replace(receiver=overlay)
    conflict, unavailable = _count_limits(facts, facts.receiver.withdrawn, remaining)
    overlay = _withdraw(facts.receiver, conflict)
    domain = overlay.focus_domains
    named = provenance.union(overlay.focus_roles, -1)
    reserving = duplicates.singleton(domain) & ((domain & ~named) == 0)
    reserved = _other_reservations(jnp.where(reserving, domain & ~dead, 0))
    support = jnp.where(domain != 0, domain, facts.support_masks)
    extra = reserved & overlay.side_beliefs

    # A reservation cannot erase every possibility of an independent side.
    # Withdraw its contributing focuses and release their exclusions together,
    # using one identity reduction rather than retrying physical inference.
    narrowed = support & ~(extra & unavailable)
    inconsistent = (support != 0) & (narrowed == 0)
    disputed = provenance.union(jnp.where(inconsistent, extra & unavailable, 0), -1)
    conflicting = reserving & ((domain & disputed[..., None]) != 0)
    overlay = _withdraw(overlay, conflicting | inconsistent)
    extra &= ~disputed[..., None]
    extra = jnp.where(overlay.withdrawn, 0, extra)
    support = jnp.where(overlay.focus_domains != 0,
                        overlay.focus_domains, facts.support_masks)
    support &= ~(extra & unavailable)
    return overlay, support, extra & ~unavailable


def _known_trash(support, dead, duplicated, accounted, clued):
    """Recognize expendable beliefs without claiming another physical copy.

    Args:
        support: Nonempty receiver possibilities, including literal fallback.
        dead: Publicly unusable identity words.
        duplicated: Independently supported physical duplication words.
        accounted: Useful identities already inferred on other owner cards.
        clued: Positive literal history, broadcast to the owner-card axes.

    Returns:
        Cards whose every possibility is dead or already accounted for.
    """
    # Literal uncertainty can survive an empty conventional interpretation.
    # A covered sole Five is expendable by belief, never physically Duplicated.
    # Untouched cards have no useful-card assumption to withdraw this way.
    accounted = jnp.where(clued, accounted, 0)
    return (support != 0) & ((support & ~(dead | duplicated | accounted)) == 0)


def _roles(facts, overlay, domain, named, playable):
    """Apply current receiver Saves while retaining independent response duties.

    Args:
        facts: Independently prepared factual role and readiness words.
        overlay: Consistent temporary receiver meanings.
        domain: Surviving rejected focus words.
        named: Union of the active receiver focus meanings.
        playable: Broadcast public playable identities.

    Returns:
        Combined decision roles and readiness without changing factual facts.
    """
    # A Save or delayed identity prevents a new direct reply. Ordinary identity
    # uncertainty stays in the complete domain instead of becoming a failure.
    roles = facts.role_masks.at[..., 0].set(
        facts.role_masks[..., 0] | overlay.focus_roles[..., 0])
    # A surviving replacement supplies the focus's current Save meanings. If
    # it was withdrawn, the original factual Saves remain available instead.
    roles = roles.at[..., 3:6].set(jnp.where(
        (domain != 0)[..., None], overlay.focus_roles[..., 1:4], roles[..., 3:6]))
    immediate = (domain != 0) & ((domain & ~playable) == 0)
    immediate &= provenance.union(overlay.focus_roles[..., 1:4], -1) == 0
    ready = facts.ready_masks.at[..., 0].set(
        facts.ready_masks[..., 0] | jnp.where(immediate, domain & named, 0))
    return roles, ready


def _focus_play_permission(factual, receiver, support, playable):
    """Apply the all-remaining-ready test to one coherent current meaning.

    Args:
        factual: Separately retained accepted focus facts.
        receiver: Filtered receiver overlay, or None without receiver beliefs.
        support: Current supported owner-card identities.
        playable: Publicly playable identity words on the same axes.

    Returns:
        Per-card permission to play beside supported optional waiting readings.
    """
    # A surviving receiver focus supplies its whole meaning. Mixing an older
    # ready reading with a newer Prompt would invent a clue nobody received.
    selected = factual
    if receiver is not None:
        selected = jax.tree.map(
            lambda accepted, rejected: jnp.where(
                receiver.focus_domains != 0, rejected, accepted),
            factual, receiver.focus_plays)
    selected = selected.restrict(support)

    # At least one ordinary reading must be ready, and every other blocking
    # reading must agree. Optional waits alone supply no response permission.
    return ((selected.ready_masks & playable) != 0) & (
        selected.waiting_masks != 0) & (selected.blocked_masks == 0)


def current(facts, dead, playable, remaining=None, *, clued=False):
    """Combine current receiver interpretations with independently prepared facts.

    Args:
        facts: ReadyFacts whose factual fields retain their original meaning.
        dead: Public permanently unusable identity words [B].
        playable: Public immediately playable identity words [B].
        remaining: Optional public remaining-copy counts [B, 25].
        clued: Positive literal history for belief-only discard reasoning.

    Returns:
        DecisionFacts for the same observer, owner and card axes as facts.
    """
    # Use the same singleton Good Touch belief that justifies an ordinary play.
    # Receiver overlays never feed this source, and a card cannot cover itself.
    shape = (dead.shape[0],) + (1,) * (facts.support_masks.ndim - 1)
    dead, playable = dead.reshape(shape), playable.reshape(shape)
    sources = jnp.where(duplicates.singleton(facts.good_touch_masks), facts.good_touch_masks, 0)
    accounted = _other_reservations(sources)
    # Competing useful beliefs do not identify which card owns the copy. Keep
    # each existing belief unless independent physical duplication disproves it.
    accounted &= ~facts.good_touch_masks
    empty = jnp.zeros_like(facts.support_masks, dtype=jnp.bool_)
    result = DecisionFacts(
        facts.support_masks, facts.good_touch_masks, facts.duplicated_masks,
        facts.role_masks, facts.ready_masks, facts.condition_flags,
        empty, jnp.any(empty, axis=-1),
        _known_trash(facts.support_masks, dead, facts.duplicated_masks, accounted, clued),
        _focus_play_permission(facts.focus_plays, None, facts.support_masks, playable))
    if facts.receiver is None:
        return result

    # Receiver words are an interpretation of hidden cards, not a restriction
    # on the factual matching result. Only the decision view is narrowed here.
    overlay, support, perceived = _reserved_support(facts, dead, remaining, accounted)
    domain = overlay.focus_domains
    focused = domain != 0
    named = provenance.union(overlay.focus_roles, -1)
    duplicated = facts.duplicated_masks | perceived
    positive = jnp.where(focused, named, facts.good_touch_masks)
    positive |= overlay.side_beliefs & ~accounted
    good = support & positive & ~(dead | duplicated)

    roles, ready = _roles(facts, overlay, domain, named, playable)
    # Shared reservations refine the current note, after independent sources
    # and duplicate proofs are complete. A named duty keeps its own identity.
    good &= ~overlay.side_exclusions | provenance.union(roles, -1)
    priority = possible_priority(facts)
    # This permission leaves the retained identities and ordinary knowledge intact.
    permission = _focus_play_permission(facts.focus_plays, overlay, support, playable)
    return DecisionFacts(support, good, duplicated, roles, ready,
                         facts.condition_flags, empty, priority,
                         _known_trash(support, dead, duplicated, accounted, clued), permission)
