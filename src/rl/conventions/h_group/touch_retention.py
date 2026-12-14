# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain receiver interpretations separately from factual touch guarantees."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import duplicates as duplicate_rules
from . import hsm_types, provenance, support_lanes


class TouchEvidence(NamedTuple):
    """Carry factual restrictions beside the receiver's accepted touch beliefs."""

    masks: jax.Array
    strength: jax.Array
    dependencies: jax.Array
    reserved_masks: jax.Array
    reserved_dependencies: jax.Array
    beliefs: jax.Array


def _target(values, clue):
    """Select recipient hands without changing the observer coordinates.

    Args:
        values: Card values indexed by game, observer, owner, and hand slot.
        clue: Public selected-clue geometry.

    Returns:
        Each observer's original recipient hand values.
    """
    # Only the owner axis is selected; foreign observers keep their own words.
    games = jnp.arange(values.shape[0])[:, None]
    observers = jnp.arange(values.shape[1])[None, :]
    return values[games, observers, clue.target[:, None]]


def _alternatives(routes, saves):
    """Read each original local alternative's focus and useful reservations.

    Args:
        routes: The clue's at most five admitted Play alternatives.
        saves: The clue's at most five admitted Save alternatives.

    Returns:
        Active flags, reserved identity words, and focus identity words.
    """
    # These ten independent lanes are never multiplied across clue groups.
    identity = jnp.maximum(routes.identities, 0).astype(jnp.uint32)
    words = jnp.uint32(1) << identity
    # Subtract the color's first bit from the bit just above the focus to
    # include exactly that color's ranks through the focus.
    prefix = (words << jnp.uint32(1)) - (jnp.uint32(1) << (5 * (identity // 5)))
    reserved = jnp.where(jnp.any(routes.stage_roles != 0, -1), prefix, words)
    saved = saves.identity_masks
    return (jnp.concatenate((routes.alive, saves.alive), -1),
            jnp.concatenate((reserved, saved), -1),
            jnp.concatenate((words, saved), -1))


def common_reservation(routes, saves, possible=None):
    """Intersect qualified reservations across the surviving original meanings.

    Args:
        routes: Original admitted Play alternatives and their candidates.
        saves: Original admitted Save alternatives.
        possible: Optional current compatibility in Play-then-Save lane order.

    Returns:
        Identities accounted for by every compatible original interpretation.
    """
    active, reserved, _ = _alternatives(routes, saves)
    if possible is not None:
        active &= possible
    # A possible receiver reading can veto unanimity, but its hypothetical
    # connectors cannot reserve copies against another card's interpretation.
    eligible = jnp.concatenate((routes.evidence_allowed,
                                jnp.ones_like(saves.alive)), -1)
    reserved = jnp.where(eligible, reserved, jnp.uint32(0))
    full = jnp.uint32(hsm_types.FULL_IDENTITY_MASK)
    options = jnp.where(active, reserved, full)
    common = jax.lax.reduce(options, full, jax.lax.bitwise_and,
                            (options.ndim - 1,))
    # Each real reservation covers at most one color. Only an empty set leaves
    # the all-identities sentinel intact, and that set reserves nothing.
    return jnp.where(common == full, 0, common)


def _reservation(routes, saves, focus_ids):
    """Collect only shared reservations and their original supplier evidence.

    Args:
        routes: Original admitted Play alternatives and their candidates.
        saves: Original admitted Save alternatives.
        focus_ids: Original focused card IDs for each observer.

    Returns:
        Common reserved identities and original-card dependency words.
    """
    # Completion certificates keep their original dependencies. Current side
    # notes can share the identity reduction without constructing these proofs.
    common = common_reservation(routes, saves)
    candidates = routes.candidate_ids
    member = (routes.alive & routes.evidence_allowed)[..., None, None]
    member &= routes.stage_roles[..., None] != 0
    bits = provenance.card_bits(jnp.where(member, candidates, -1))
    dependencies = provenance.union(bits, axis=(-4, -3, -2))
    dependencies |= provenance.card_bits(focus_ids)
    return common, dependencies


def _strengths(context, masks, is_focus, trusted):
    """Keep an old waiting supplier beside independently justified side touches.

    Args:
        context: Original observer-masked sources and protected cards.
        masks: Compatible newly learned touch identities.
        is_focus: Original focus positions in the recipient hands.
        trusted: Frozen clean-touch trust of the actual giver.

    Returns:
        Zero, weak positive, or mandatory useful-copy evidence per touch.
    """
    # An already settled predecessor can leave an older owned successor waiting;
    # that independent possibility prevents a fresh side from becoming mandatory.
    games = jnp.arange(masks.shape[0])[:, None]
    columns = jnp.arange(masks.shape[1])[None, :]
    index = (games, columns, context.observer_ids)
    original = jnp.where(context.gotten[index], context.sources[index], 0)
    possible = provenance.union(original, axis=-1) & ~context.dead[:, None]
    certain = provenance.union(jnp.where(duplicate_rules.singleton(original), original, 0), -1)
    certain &= ~context.dead[:, None]
    waiting = (certain & ~jnp.uint32(support_lanes.FIVES)) << jnp.uint32(1)
    possible &= waiting
    sources = _target(context.sources, context.clue) & masks
    overlapping_side = ~is_focus & ((sources & possible[..., None]) != 0)
    strong = trusted[:, None, None] & ~overlapping_side
    return jnp.where(masks != 0, jnp.where(strong, 2, 1), 0).astype(jnp.uint8)


def _expendable_sides(context, routes, saves, completed, duplicates, reserved):
    """Find local alternatives that permit a side to be expendable.

    Args:
        context: Original permitted readers and conditioned recipient support.
        routes: Admitted original Play alternatives.
        saves: Admitted original Save alternatives.
        completed: Recognized completion identity words.
        duplicates: Original recipient duplicate identity words.
        reserved: Useful identities supplied by each local alternative.

    Returns:
        Expendability counterexamples with shape [games, observers, lanes, hand].
    """
    # Read the recipient's possibilities and the permitted physical witness
    # separately: an uncertain identity is not itself a known duplicate.
    clue = context.clue
    domains = _target(context.conditioned.support_masks, clue)
    domains &= clue.identity_mask[:, None, None]
    source = _target(context.sources, clue) & clue.identity_mask[:, None, None]
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    multiple = provenance.union(jnp.where(context.remaining > 1, bits, 0), -1)
    redundant = duplicates[..., None, :] | (reserved[..., None] & multiple[:, None, None, None])
    # A visible duplicate invalidates a useful promise even when the observer
    # cannot reconstruct the recipient's reason for accepting that side.
    known = duplicate_rules.singleton(source)[..., None, :]
    expendable = known & ((source[..., None, :] & redundant) != 0)
    expendable |= _target(context.known_trash, clue)[..., None, :]
    completion = (routes.identity_masks & completed[..., None]) != 0
    exception = jnp.concatenate((completion, saves.alive), -1)
    # A second off-Chop copy would invalidate its own Two Save alternative;
    # Five and Critical Saves have only one physical focus copy. A Save can
    # excuse old Trash, but cannot manufacture duplication of its own focus.
    finishing = jnp.concatenate((completion, jnp.zeros_like(saves.alive)), -1)
    allowed = duplicates[..., None, :] | context.dead[:, None, None, None]
    allowed |= jnp.where(finishing[..., None], redundant, 0)
    # An observer who sees a useful side must not borrow a hidden recipient's
    # different Trash possibility as a counterexample to that observed card.
    possible = domains & source
    expendable |= exception[..., None] & ((possible[..., None, :] & allowed) != 0)
    return expendable


def _conditional_sides(context, domains, routes, saves, completed, duplicates):
    """Validate side usefulness without narrowing the recipient's focus meanings.

    Args:
        context: Original permitted readers and observer-specific focus slots.
        domains: Candidate useful side interpretations before admission.
        routes: Admitted original Play alternatives.
        saves: Admitted original Save alternatives.
        completed: Recognized completion identity words.
        duplicates: Original recipient duplicate identity words.

    Returns:
        Side flags withholding a factual restriction and useful-copy promise.
    """
    # Visible focus information validates side evidence without changing the
    # separately retained focus alternatives of the modeled recipient.
    active, reserved, identities = _alternatives(routes, saves)
    source = _target(context.sources, context.clue)
    focus = jnp.maximum(context.focus_slots, 0)[..., None]
    focus_source = jnp.take_along_axis(source, focus, -1)[..., 0]
    applicable = active & ((identities & focus_source[..., None]) != 0)
    useful = domains[..., None, :] & ~reserved[..., None]
    compatible = (useful & source[..., None, :]) != 0
    expendable = _expendable_sides(context, routes, saves, completed, duplicates, reserved)
    conditional = jnp.any(applicable[..., None] & (expendable | ~compatible), -2)
    # No matching lane cannot certify a side. With no admitted focus at all,
    # the existing independent clean-touch path remains available instead.
    conditional |= (jnp.any(active, -1) & ~jnp.any(applicable, -1))[..., None]
    return conditional


def _belief_masks(context, touch, focus_masks, trusted, interpreted, is_focus, accepted):
    """Keep independent receiver positivity separate from named focus meanings.

    Args:
        context: Original reader scopes and conditioned receiver possibilities.
        touch: Existing fresh-touch and independently clean-touch evidence.
        focus_masks: Admitted local Play and Save focus identities.
        trusted: Whether the giver independently promises a clean touch.
        interpreted: Receiver admission independent of factual acceptance.
        is_focus: Original focus positions in the recipient's hand.
        accepted: Existing factual admission, distinct from receiver admission.

    Returns:
        Receiver belief words without physical restrictions or useful promises.
    """
    # The owner hears the clue without seeing their own side cards. Keep that
    # interpretation before another reader classifies a copy as expendable.
    domains = _target(context.conditioned.support_masks, context.clue)
    # A rejected promise must not inherit exclusions proved only by trusted
    # convention assumptions. Its independent sides start from literal counts.
    if context.conditioned.grounded_masks is not None:
        grounded = _target(context.conditioned.grounded_masks, context.clue)
        domains = jnp.where(accepted[..., None], domains, grounded)
    domains &= context.clue.identity_mask[:, None, None]
    independent = (focus_masks == 0) & touch.clean & trusted[:, None]
    admitted = interpreted & ((focus_masks != 0) | independent | ~accepted)
    focus = jnp.where(independent[..., None], domains & touch.useful, 0)
    beliefs = jnp.where(is_focus, focus, domains)

    # Independent sides survive a correction. A named focus instead gets its
    # positivity from the interpretation that still applies at the boundary.
    return jnp.where(touch.new & admitted[..., None], beliefs, 0)


def _domains(context, touch, focus_masks, trusted, accepted, routes, saves, completed):
    """Prepare original touch identities and existing completion reservations.

    Args:
        context: Original and conditioned observer-safe clue facts.
        touch: Shared fresh-touch and useful-side evidence.
        focus_masks: Accepted local focus identity union.
        trusted: Frozen giver clean-touch trust.
        accepted: Observer-specific frozen admission flags.
        routes: Original admitted Play alternatives.
        saves: Original admitted Save alternatives.
        completed: Recognized completion identity words.

    Returns:
        Candidate domains, focus flags, reserved masks, and reservation evidence.
    """
    # Keep the original completion reservation and its proof independently of
    # whether the remaining side interpretation becomes factual evidence.
    is_focus = jnp.arange(touch.new.shape[-1]) == context.focus_slots[..., None]
    domains = _target(context.conditioned.support_masks, context.clue)
    # Recognizing a named response and recognizing a clean useful touch are
    # separate proofs. Without a local route, retain only independently clean
    # useful identities compatible with the observer's permitted source.
    independent = (focus_masks == 0) & touch.clean & trusted[:, None]
    useful = domains & touch.useful
    compatible = (useful & _target(context.sources, context.clue)) != 0
    focus = jnp.where(independent[..., None] & compatible, useful, focus_masks[..., None])
    domains &= jnp.where(is_focus, focus, jnp.uint32(hsm_types.FULL_IDENTITY_MASK))
    domains = jnp.where(trusted[:, None, None], domains & touch.useful,
                        jnp.where((domains & context.dead[:, None, None]) != 0, 0, domains))
    focus_ids = jnp.take_along_axis(context.clue.recipient_card_ids[:, None],
        jnp.maximum(context.focus_slots, 0)[..., None], -1)[..., 0]
    reserved, proof = _reservation(routes, saves, focus_ids)
    reserving = touch.new & accepted[..., None] & ~is_focus
    reserving &= trusted[:, None, None] & (completed != 0)[..., None]
    reserved_masks = jnp.where(reserving, domains & reserved[..., None], 0)
    domains &= ~jnp.where(reserving, reserved[..., None], 0)
    proof = jnp.where((reserved_masks != 0)[..., None], proof[..., None, :], 0)
    return domains, is_focus, reserved_masks, proof


def retain(context, touch, focus_masks, trusted, accepted, routes, saves, completed,
           duplicates, *, interpreted=None):
    """Retain receiver beliefs alongside independently justified touch evidence.

    Args:
        context: Original and conditioned observer-safe clue facts.
        touch: Shared fresh-touch and useful-side evidence.
        focus_masks: Accepted local focus identities.
        trusted: Frozen actual giver clean-touch trust.
        accepted: Frozen observer admission flags.
        routes: Original admitted Play alternatives.
        saves: Original admitted Save alternatives.
        completed: Recognized completion identity words.
        duplicates: Original recipient duplicate identity words.
        interpreted: Optional receiver admission, inheriting accepted for
            native callers that supply only the original factual contract.

    Returns:
        Factual touch restrictions and independently retained receiver beliefs.
    """
    # Existing independent touch checks run before local alternatives decide
    # whether a fresh side can make an unconditional useful-copy promise.
    domains, is_focus, reserved, proof = _domains(
        context, touch, focus_masks, trusted, accepted, routes, saves, completed)
    original = _target(context.sources, context.clue) & context.clue.identity_mask[:, None, None]
    possibly_dead = (original & context.dead[:, None, None]) != 0
    waived = ~is_focus & (completed != 0)[..., None] & (context.clue.kind == 0)[:, None, None]
    waived &= possibly_dead
    compatible = is_focus | ((domains & original) != 0)
    eligible = touch.new & accepted[..., None] & ~waived
    conditional = _conditional_sides(
        context, domains, routes, saves, completed, duplicates)
    conditional &= ~is_focus
    masks = jnp.where(eligible & compatible & ~conditional, domains, 0).astype(jnp.uint32)
    strength = _strengths(context, masks, is_focus, trusted)

    # An exceptional side still receives the owner's interpretation even when
    # it cannot safely impose a physical restriction or promise a useful copy.
    admitted = accepted if interpreted is None else interpreted
    beliefs = _belief_masks(context, touch, focus_masks, trusted, admitted, is_focus, accepted)
    ids = jnp.maximum(context.clue.recipient_card_ids, 0)
    bits = jnp.left_shift(jnp.uint32(1), (ids % 32).astype(jnp.uint32))
    dependencies = jnp.stack((jnp.where(ids < 32, bits, 0),
                              jnp.where(ids >= 32, bits, 0)), -1)
    dependencies = jnp.where((masks != 0)[..., None], dependencies[:, None], 0)
    return TouchEvidence(masks, strength, dependencies, reserved, proof, beliefs)
