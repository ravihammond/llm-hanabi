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


def _counts(asserted, domain, named, remaining, merge):
    """Resolve both physical copy pressure and other cards' reservations.

    Args:
        asserted: Current supported words, including receiver replacements.
        domain: Focus words after removing prior useful promises.
        named: Identities with an active focus role.
        remaining: Broadcastable public copy counts, or None without limits.
        merge: Identity union in the caller's execution context.

    Returns:
        Conflicts, unavailable copies and live reservation words per card.
    """
    # A singleton assertion consumes exactly one copy. All positions see
    # the same inventory, except that an occupant keeps its own last copy.
    singleton = duplicates.singleton(domain)
    if remaining is None:
        reserving = singleton & ((domain & named) != 0)
        reserved = _other_reservations(jnp.where(reserving, domain, 0))
        return jnp.zeros_like(singleton), jnp.zeros_like(domain), reserved, reserving

    width = remaining.shape[-1]
    bits = jnp.uint32(1) << jnp.arange(width, dtype=jnp.uint32)
    occupied = asserted[..., None] == bits
    count = jnp.sum(occupied.astype(jnp.int32), axis=occupied.ndim - 2)
    excess = merge(jnp.where(count > remaining, bits, 0), count.ndim - 1)
    full = merge(jnp.where(count == remaining, bits, 0), count.ndim - 1)
    fixed = jnp.where(duplicates.singleton(asserted), asserted, 0)
    unavailable = excess[..., None] | (full[..., None] & ~fixed)
    conflict = singleton & ((domain & excess[..., None]) != 0)

    # A lone reservation covers every other slot. Two or more independent
    # holders cover one another as well. No hand prefix scans are necessary.
    reserving = singleton & ~conflict & ((domain & named) != 0)
    held = occupied & reserving[..., None]
    count = jnp.sum(held.astype(jnp.int32), axis=held.ndim - 2)
    once = merge(jnp.where(count > 0, bits, 0), count.ndim - 1)
    repeated = merge(jnp.where(count > 1, bits, 0), count.ndim - 1)
    own = jnp.where(reserving, domain, 0)
    reserved = (once[..., None] & ~own) | repeated[..., None]
    return conflict, unavailable, reserved, reserving


def _resolve(factual, overlay, named, dead, remaining, accounted, merge):
    """Settle current reservations before reading any response channels.

    Args:
        factual: Independently supported possibilities.
        overlay: Temporary receiver readings and side history.
        named: Union of the four receiver role channels.
        dead: Public unusable identities.
        remaining: Broadcastable public copy counts, or None without limits.
        accounted: Useful singleton beliefs on other cards.
        merge: Identity union in the caller's execution context.

    Returns:
        Surviving focus words, decision support and perceived duplicates.
    """
    # Existing Good Touch beliefs take precedence. A depleted focus must
    # fall back to its independent domain before claiming any physical copy.
    domain = overlay.focus_domains & ~accounted
    withdrawn = overlay.withdrawn | ((overlay.focus_domains != 0) & (domain == 0))
    domain = jnp.where(withdrawn, 0, domain)
    asserted = jnp.where(domain != 0, domain, factual)
    conflict, unavailable, reserved, reserving = _counts(
        asserted, domain, named, remaining, merge)
    domain = jnp.where(conflict, 0, domain)
    extra = reserved & ~dead & overlay.side_beliefs
    support = jnp.where(domain != 0, domain, factual)

    # A side exclusion that would empty support invalidates its contributors.
    # Retract all such promises together, leaving unrelated duties untouched.
    removed = extra & unavailable
    inconsistent = (support != 0) & ((support & ~removed) == 0)
    disputed = merge(jnp.where(inconsistent, removed, 0), removed.ndim - 1)[..., None]
    withdrawn |= conflict | inconsistent | (reserving & ((domain & disputed) != 0))
    domain = jnp.where(withdrawn, 0, domain)
    extra = jnp.where(withdrawn, 0, extra & ~disputed)
    support = jnp.where(domain != 0, domain, factual) & ~(extra & unavailable)
    return domain, support, extra & ~unavailable


def _reserved_support(facts, dead, remaining, accounted):
    """Publish consistent receiver roles only after every withdrawal.

    Args:
        facts: Independent card facts and current receiver interpretations.
        dead: Broadcast permanently unusable identity words.
        remaining: Optional public remaining-copy counts.
        accounted: Independently inferred useful identities on other cards.

    Returns:
        Filtered receiver meanings, decision support and perceived duplicates.
    """
    # Every withdrawal shrinks the focus domain, so the final restriction
    # also removes all rejected earlier readings and their permissions.
    overlay = facts.receiver
    named = provenance.union(overlay.focus_roles, -1)
    if remaining is not None:
        tail = (1,) * (facts.support_masks.ndim - 2)
        remaining = remaining.reshape((remaining.shape[0], *tail, 25))
    domain, support, perceived = _resolve(
        facts.support_masks, overlay, named, dead, remaining, accounted, provenance.union)
    filtered = overlay.replace(
        focus_domains=domain, focus_roles=overlay.focus_roles & domain[..., None],
        focus_plays=overlay.focus_plays.restrict(domain))
    return filtered, support, perceived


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
    play = facts.role_masks[..., :1] | overlay.focus_roles[..., :1]
    # A surviving replacement supplies the focus's current Save meanings. If
    # it was withdrawn, the original factual Saves remain available instead.
    saves = jnp.where((domain != 0)[..., None], overlay.focus_roles[..., 1:4],
                      facts.role_masks[..., 3:6])
    roles = jnp.concatenate((play, facts.role_masks[..., 1:3], saves), -1)
    immediate = (domain != 0) & ((domain & ~playable) == 0)
    immediate &= provenance.union(overlay.focus_roles[..., 1:4], -1) == 0
    reply = facts.ready_masks[..., 0] | jnp.where(immediate, domain & named, 0)
    ready = jnp.concatenate((reply[..., None], facts.ready_masks[..., 1:]), -1)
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
    accounted = provenance.union(sources, -1)[..., None]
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
