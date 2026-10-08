# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check discard targets against the actor's Known Trash and Chop.

Use discard_facts to check occupied targets, independent duplicate permissions,
and ordinary public-Trash-before-Chop ordering. The rule hierarchy combines
these facts with required Finesse responses and other independent vetoes.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import card_knowledge
from rl.conventions.h_group import card_notes
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_relationships
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import trash_semantics


class DiscardFacts(NamedTuple):
    """Store the facts used to classify a discard.

    Keep the Known Trash, Chop, and discard-order results for each queried
    action. Also keep the original Known Trash flags for all hands so other
    checks can use the same knowledge.

    Attributes:
        known_trash: Whether the selected discard is established Known Trash.
        chop: Whether the selected discard targets positional Chop.
        trash_before_chop: Whether the target is independently expendable,
            the first public Trash, or Chop when no public Trash exists.
        known_trash_by_card: Established Known Trash flags by owner and hand
            slot.
    """

    known_trash: jax.Array
    chop: jax.Array
    trash_before_chop: jax.Array
    known_trash_by_card: jax.Array


class DiscardRuleFacts(NamedTuple):
    """Keep shared discard reasons and their independent rule vetoes.

    Attributes:
        follow_evidence: Whether Known Trash or Chop supplies a discard reason.
        priority_violation: Whether the target violates the common discard order.
        needs_alternative: Whether Early Game requires alternative-action facts.
        early_game_violation: Whether a qualifying alternative blocks Chop.
    """

    follow_evidence: jax.Array
    priority_violation: jax.Array
    needs_alternative: jax.Array
    early_game_violation: jax.Array


def discard_rule_facts(discard, early_game, actions_available):
    """Compose discard rules from established knowledge in the supplied context.

    Args:
        discard: Target and lowest-slot facts after establishing actor knowledge.
        early_game: Public opening flags broadcastable to the target facts.
        actions_available: Whether one qualifying play or clue is established
            across actor interpretations, broadcastable to the target facts.

    Returns:
        DiscardRuleFacts on the broadcast action/context axes. Callers retain
        authority and active-row gates, required Finesse in the response rule,
        and the shared hierarchy's violation and overflow handling.
    """
    # Both expendable categories supply reasons, but only public Trash orders
    # the ordinary discard branch. Required Finesse remains a separate veto.
    follows = discard.known_trash | discard.chop
    priority_violation = ~discard.trash_before_chop

    # A known-discardable Chop uses the ordinary reason and bypasses the opening
    # restriction. Only the remaining Chop branch needs alternative evidence.
    needs_alternative = discard.chop & ~discard.known_trash & early_game
    return DiscardRuleFacts(
        follows, priority_violation, needs_alternative,
        needs_alternative & actions_available,
    )


def discard_facts(
    views: hsm_types.SafeProjection,
    action_ids: jax.Array,
    legal_mask: jax.Array,
    known_by_card: jax.Array,
    public_trash_by_card: jax.Array,
) -> DiscardFacts:
    """Check which discard targets are Known Trash or Chop.

    Read the actor's hand and Known Trash flags. Keep only legal discards of
    occupied slots, then check each target against Known Trash and the Chop
    slot. Order permanently public Trash before Chop. Independently allow every
    fully expendable card with a supported duplicate possibility.

    Args:
        views: Native boundary projections indexed by game and variant.
        action_ids: Canonical action IDs indexed by game and query.
        legal_mask: Authority legality for those action IDs.
        known_by_card: Established actor trash facts by game, player, and slot.
        public_trash_by_card: Actor facts requiring exclusively public Trash.

    Returns:
        DiscardFacts with Boolean [games, queries] target and priority checks,
        plus the original [games, players, hand_size] known_by_card array.
        Invalid or unoccupied discard targets have false checks.
    """

    # Read the actor's hand and Known Trash flags.
    batch = jnp.arange(action_ids.shape[0])
    actor = views.subject_player[:, 0].astype(jnp.int32)
    known_hand = known_by_card[batch, actor]
    public_hand = public_trash_by_card[batch, actor]
    hand_size = known_hand.shape[-1]
    slots = jnp.clip(action_ids, 0, hand_size - 1)
    hands = views.hand_card_ids[:, 0][batch, actor]
    valid = legal_mask & (action_ids >= 0) & (action_ids < hand_size)
    valid &= jnp.take_along_axis(hands, slots, axis=1) >= 0
    known = valid & jnp.take_along_axis(known_hand, slots, axis=1)
    public = valid & jnp.take_along_axis(public_hand, slots, axis=1)
    chop = valid & (action_ids == views.chop_slots[:, 0][batch, actor, None])
    has_trash = jnp.any(public_hand, axis=1, keepdims=True)

    # Choose from the whole hand, even when the query omits the preferred slot.
    # Optional duplicates never enter the public-Trash ordering competition.
    first_trash_slot = jnp.argmax(public_hand, axis=1, keepdims=True)
    preferred_trash = public & (action_ids == first_trash_slot)
    order_pass = (known & ~public) | preferred_trash | (chop & ~has_trash)
    return DiscardFacts(
        known, chop, order_pass, known_by_card
    )


def _shared_direct_bank(state, actor):
    """Identify a shared direct-record fragment and select its common ledger.

    Args:
        state: Original pre-action records and observer memberships.
        actor: Acting seats [B], used only to name the temporary ledger view.

    Returns:
        Single-view record bank and Boolean admissibility flags [B].
    """
    # Full shared memberships make the direct restrictions and positive-source
    # flags identical without consulting any observer's hidden physical cards.
    bits = jnp.uint32(1) << jnp.arange(state.variant_outer.shape[1], dtype=jnp.uint32)
    live = mask_reductions.union(jnp.where(state.variant_outer >= 0, bits, 0), -1)
    touches = state.good_touch_variant_bits & live[:, None]
    routes = state.route_variant_bits & live[:, None]
    shared = jnp.all((touches == 0) | (touches == live[:, None]), axis=-1)
    shared &= jnp.all((routes == 0) | (routes == live[:, None]), axis=-1)
    shared &= ~jnp.any((routes != 0) & (state.route_prerequisite_count != 0), axis=-1)
    return state.replace(
        variant_outer=actor[:, None].astype(state.variant_outer.dtype),
        variant_guard_masks=state.variant_guard_masks[:, :1],
        good_touch_variant_bits=(touches != 0).astype(jnp.uint32),
        route_variant_bits=(routes != 0).astype(jnp.uint32),
    ), shared & (live != 0)


def _public_actor_guards(state, actor, literal):
    """Check that actor interpretations add no private hand restriction.

    Args:
        state: Original observer guards and current hand registry.
        actor: Acting seats [B].
        literal: Raw public owner knowledge before removal [B, P, H].

    Returns:
        Boolean flags [B] certifying the direct fragment's actor premise.
    """
    # Copy-grounded actor support could depend on another observer's hidden
    # cards. Only the ungrounded public clue masks certify this premise.
    batch = jnp.arange(actor.shape[0])
    actor_rows = state.variant_outer == actor[:, None]
    present = state.hand_card_ids[batch, actor] >= 0
    unrestricted = (literal[batch, actor, None] & ~state.variant_guard_masks) == 0
    unrestricted = jnp.all(~present[:, None] | unrestricted, axis=-1)
    return jnp.any(actor_rows, axis=-1) & jnp.all(~actor_rows | unrestricted, axis=-1)


def _trusted_discard(state, work, transition):
    """Read the original trusted discard and its public identity premise.

    Args:
        state: Original records before any lifecycle or reveal updates.
        work: Original selected-action classification and observer-safe views.
        transition: Accepted public event including prior literal owner masks.

    Returns:
        Actor seats, target masks, public dead masks, and eligible flags [B].
    """
    # The actual reveal only checks consistency; it never supplies the actor's
    # earlier knowledge or an identity for another observer's hidden card.
    views = work.views
    actor = views.subject_player[:, 0].astype(jnp.int32)
    batch = jnp.arange(actor.shape[0])
    slot = jnp.clip(transition.removed_slot, 0, state.hand_card_ids.shape[-1] - 1)
    identities = transition.prior_owner_identity_masks[batch, actor, slot]
    unavailable = trash_semantics.unreachable_identity_mask(
        views.public_fireworks[:, 0], views.public_discards[:, 0]
    )
    kind = work.variants.pre.action_kind.reshape(work.shape)[:, 0, 0]
    enabled = transition.accepted & (kind == int(hsm_types.ActionKind.DISCARD))
    enabled &= work.result.follows[:, 0] & ~work.result.violations[:, 0]
    enabled &= ~state.capacity_overflow & ~work.result.capacity_overflow[:, 0]
    enabled &= ~jnp.any(views.capacity_overflow, axis=-1)
    enabled &= (transition.removed_slot >= 0) & (transition.removed_card_id >= 0)
    enabled &= state.hand_card_ids[batch, actor, slot] == transition.removed_card_id
    revealed = jnp.uint32(1) << jnp.maximum(transition.revealed_identity, 0).astype(jnp.uint32)
    enabled &= (transition.revealed_identity >= 0) & ((revealed & identities) != 0)
    enabled &= jnp.any(views.variant_active & (views.outer_observer == actor[:, None]), -1)
    return actor, identities, unavailable, enabled


def _possible_independent_suppliers(bank, literal, actor, identities, removed):
    """Keep every candidate that can independently justify the live discard.

    Args:
        bank: Common direct-record ledger with one observer coordinate.
        literal: Original public owner knowledge [B, P, H].
        actor: Acting seats [B], whose own cards also admit count-based proofs.
        identities: Publicly known live identity masks [B].
        removed: Original discarded Stable Card IDs [B].

    Returns:
        Possible independent source positions [B, P, H].
    """
    # Omit the target before collecting positive meanings and independently
    # identified cards. A candidate need not still have a useful convention role.
    raw = card_notes.compile_promises(bank, 1, removed)
    domains = literal & raw.local_masks[:, 0]
    positive = jnp.where(
        raw.promised[:, 0], hsm_types.FULL_IDENTITY_MASK,
        raw.reason_masks[:, 0, ..., int(hsm_types.CardNoteKind.GOOD_TOUCH)],
    )
    candidates = positive | card_knowledge.singleton_identities(domains)

    # SELF copy counts can identify another actor-owned card even when its public
    # domain is broad. Keep those possibilities without borrowing a private view.
    actor_hand = jnp.arange(domains.shape[1])[None, :, None] == actor[:, None, None]
    candidates |= jnp.where(actor_hand, hsm_types.FULL_IDENTITY_MASK, jnp.uint32(0))
    sources = (candidates & domains & identities[:, None, None]) != 0
    return sources & (bank.hand_card_ids >= 0) & (bank.hand_card_ids != removed[:, None, None])


def _retain_live_coverage(state, bank, work, transition, actor, identities, enabled):
    """Retain every possible supplier of a trusted live non-Chop singleton.

    Args:
        state: Original state receiving the relation.
        bank: Shared direct-record ledger.
        work: Original safe views and selected classification.
        transition: Original discard event.
        actor: Acting seats [B].
        identities: Public target identity masks [B].
        enabled: Certified singleton non-Chop flags [B].

    Returns:
        State with complete unresolved supplier disjunctions.
    """
    # Preserve the original condition before any visible supplier satisfies it.
    # A later actor query can hide that supplier; new positives cannot join an
    # earlier event's cohort. Both cases need the original Stable Card sources.
    sources = _possible_independent_suppliers(
        bank, transition.prior_owner_identity_masks, actor,
        identities, transition.removed_card_id,
    )
    seats = jnp.arange(state.hand_card_ids.shape[1])
    observers = jnp.any(
        work.views.variant_active[..., None]
        & (work.views.outer_observer[..., None] == seats), axis=1,
    )
    observers &= seats[None] != actor[:, None]
    return identity_relationships.insert_coverage(
        state, transition.removed_card_id, actor, identities, sources,
        enabled[:, None] & observers, shared=True,
    )


def _receiver_actor_certificates(state, views, actor, domains):
    """Certify actor existence from every receiving observer's SELF baseline.

    Args:
        state: Original Stable Card registry.
        views: Original observer-safe identities and complete groundings.
        actor: Acting seats [B].
        domains: Shared literal and direct-ledger domains [B, P, H].

    Returns:
        Receiving seats [B, P] whose every live interpretation is certified.
    """
    # SELF feasibility fixes the visible actor hand and charges every strong
    # useful-copy promise while the receiver varies. A modeled-actor joint
    # frame would not certify this same physical witness.
    batch = jnp.arange(actor.shape[0])
    cards = state.hand_card_ids[batch, actor]
    known = jnp.take_along_axis(
        views.observer_identity_masks, jnp.maximum(cards[:, None], 0), axis=-1
    )
    singleton = (known != 0) & ((known & (known - jnp.uint32(1))) == 0)
    allowed = singleton & ((known & domains[batch, actor, None]) != 0)
    certified = jnp.all((cards[:, None] < 0) | allowed, axis=-1)
    certified &= views.grounding.observer_feasible
    seats = jnp.arange(state.hand_card_ids.shape[1])
    rows = views.variant_live[..., None] & (views.outer_observer[..., None] == seats)
    receivers = jnp.any(rows, axis=1) & jnp.all(~rows | certified[..., None], axis=1)
    return receivers & (seats[None] != actor[:, None])


def _copy_limit_premises(state, bank, transition, actor, unavailable, domains):
    """Find the required singleton witnesses covering every earlier live domain.

    Args:
        state: Original stable hand registry.
        bank: Shared direct ledger with one observer coordinate.
        transition: Public event retaining prior literal knowledge.
        actor: Acting seats [B].
        unavailable: Publicly dead identity masks [B].
        domains: Public literal knowledge intersected with shared direct masks.

    Returns:
        Live identity bits [B, 4], earlier IDs [B, H], and fragment flags [B].
    """
    # Keep the other actor cards fixed by shared direct knowledge. Each earlier
    # card needs its own live witness; those witnesses can reuse one spare copy.
    # A singleton earlier live domain requires that witness. Broader domains
    # may use it too, but their intersection alone would not establish necessity.
    batch = jnp.arange(actor.shape[0])
    cards = state.hand_card_ids[batch, actor]
    domains = domains[batch, actor]
    earlier = (cards >= 0) & (jnp.arange(cards.shape[-1]) < transition.removed_slot[:, None])
    live_domains = domains & ~unavailable[:, None]
    anchors = earlier & (jax.lax.population_count(live_domains) == 1)
    live = mask_reductions.union(jnp.where(anchors, live_domains, 0), -1)
    singleton = (domains != 0) & ((domains & (domains - jnp.uint32(1))) == 0)
    eligible = jnp.any(anchors, axis=-1)
    eligible &= (live != 0) & (jax.lax.population_count(live) <= 4)
    eligible &= jnp.all(~earlier | ((live_domains & live[:, None]) != 0), axis=-1)
    eligible &= jnp.all((cards < 0) | earlier | singleton, axis=-1)
    eligible &= ~jnp.any(bank.route_variant_bits != 0, axis=-1)
    # At most four occupied cards precede the target. Extract their distinct
    # required identities in ascending order, leaving zero padding at the end.
    identities = []
    for _ in range(4):
        identity = live & (~live + jnp.uint32(1))
        identities.append(identity)
        live &= ~identity
    return jnp.stack(identities, axis=-1), jnp.where(earlier, cards, -1), eligible


def _receiver_copy_limits(state, views, identities, earlier_cards, unavailable):
    """Reserve a live alternative using only each receiver's visible cards.

    Args:
        state: Original stable hand registry.
        views: Original observer-safe boundary projections.
        identities: Required live singleton identity bits [B, 4], zero padded.
        earlier_cards: Original earlier actor IDs [B, H], padded with -1.
        unavailable: Publicly played or blocked identity bits [B].

    Returns:
        Signed upper limits [B, P, 4] and receivers certified for every factor.
    """
    # Hide the receiving hand before counting. Eligible earlier cards are visibly
    # Trash, so each separate live witness needs one additional physical copy.
    batch, players, hand_size = state.hand_card_ids.shape
    cards = state.hand_card_ids.reshape(batch, -1)
    known = jnp.take_along_axis(views.observer_identity_masks, jnp.maximum(cards[:, None], 0), -1)
    owners = jnp.repeat(jnp.arange(players), hand_size)
    counted = cards[:, None] >= 0
    counted &= owners[None, None] != views.outer_observer[..., None]
    matching = counted[..., None] & ((known[..., None] & identities[:, None, None]) != 0)
    used = jnp.sum(matching, axis=-2)
    capacities = copy_grounding.public_copy_capacities(views.public_fireworks, views.public_discards)
    remaining = jnp.sum(jnp.where(
        (hsm_types.IDENTITY_BITS[:, None] & identities[:, None, None]) != 0,
        capacities[..., None], 0,
    ), axis=-2)
    limits = remaining - used - 1

    # SELF certifies singleton visible identities admitted by ordinary domains.
    # Broader domains can contain other live identities, so check public Trash
    # before parking each earlier card. Ignore padding across the complete bank.
    earlier_known = jnp.take_along_axis(
        views.observer_identity_masks, jnp.maximum(earlier_cards[:, None], 0), -1
    )
    all_trash = jnp.all(
        (earlier_cards[:, None] < 0) | ((earlier_known & ~unavailable[:, None, None]) == 0), axis=-1
    )
    rows = views.variant_live[..., None] & (
        views.outer_observer[..., None] == jnp.arange(players)
    )
    maxima = jnp.min(jnp.where(rows[..., None], limits[:, :, None], hand_size), axis=1)
    needed = jnp.all(~rows | all_trash[..., None], axis=1)
    return maxima, needed & jnp.any(rows, axis=1)


def _retain_copy_limits(
    state, bank, domains, work, transition, actor, unavailable, enabled, receivers,
):
    """Retain physical bounds required by earlier cards' live possibilities.

    Args:
        state: State receiving the original discard's relationship.
        bank: Shared direct ledger with no private actor restriction.
        domains: Public literal masks intersected with those direct restrictions.
        work: Original selected classification and safe projections.
        transition: Trusted publicly dead discard event.
        actor: Acting seats [B].
        unavailable: Publicly dead identity masks [B].
        enabled: Original trusted dead-target flags [B].
        receivers: Shared SELF actor-existence certificates [B, P].

    Returns:
        State retaining the complete conjunction of unary factors per receiver.
    """
    # SELF establishes nonempty actor knowledge. Each earlier card has a separate
    # live witness when one physical copy remains, even if it is duplicated.
    # Those separate possibilities need not make every earlier card live together.
    identities, earlier_cards, eligible = _copy_limit_premises(
        state, bank, transition, actor, unavailable, domains
    )
    # Earlier cards and the target are visibly Trash. Count the other fixed
    # visible cards without treating a positive supplier as a forbidden choice.
    limits, needed = _receiver_copy_limits(
        state, work.views, identities, earlier_cards, unavailable
    )
    return identity_relationships.insert_count_limits(
        state, transition.removed_card_id, actor, identities,
        state.hand_card_ids >= 0, limits,
        enabled[:, None] & eligible[:, None] & receivers & needed,
    )


def _retain_public_trash_order(state, bank, work, transition, actor, unavailable, enabled):
    """Preserve physical live alternatives required by ordinary Trash ordering.

    Args:
        state: Original state receiving physical copy bounds.
        bank: Shared direct-record ledger with no Routes.
        work: Original selected-action views.
        transition: Original publicly dead discard event.
        actor: Acting seats [B].
        unavailable: Publicly dead identity masks [B].
        enabled: Trusted dead-target fragment flags [B].

    Returns:
        State with independently justified physical count limits.
    """
    # An earlier duplicate never blocks this discard. Only the earlier card's
    # permanent Trash status matters, so positive suppliers imply no exclusions.
    raw = card_notes.compile_promises(bank, 1)
    domains = transition.prior_owner_identity_masks & raw.local_masks[:, 0]
    receivers = _receiver_actor_certificates(state, work.views, actor, domains)
    return _retain_copy_limits(
        state, bank, domains, work, transition, actor, unavailable, enabled, receivers
    )


def retain_discard_evidence(state, work, transition):
    """Retain necessary supplier relationships from the shared direct fragment.

    Args:
        state: Original pre-action state, before lifecycle or role changes.
        work: Original selected-action classification and safe observer views.
        transition: Public event with pre-action literal knowledge preserved.

    Returns:
        Original state with proved supplier coverage or physical count limits. This
        necessary inference does not implement complete actor-action elimination.
    """
    # A publicly known live non-Chop discard needs another established copy.
    # Shared direct records and public actor guards make a supplier-free
    # receiver assignment an actor absence counterexample, without hand trials.
    actor, identities, unavailable, enabled = _trusted_discard(state, work, transition)
    bank, direct = _shared_direct_bank(state, actor)
    enabled &= direct & _public_actor_guards(
        state, actor, transition.prior_owner_identity_masks
    )
    enabled &= ~identity_relationships.has_observer_relations(state, actor)

    batch = jnp.arange(actor.shape[0])
    singleton = (identities != 0) & ((identities & (identities - jnp.uint32(1))) == 0)
    live = enabled & singleton & ((identities & unavailable) == 0)
    live &= transition.removed_slot != work.views.chop_slots[:, 0][batch, actor]
    dead = enabled & (identities != 0) & ((identities & ~unavailable) == 0)
    actor_present = state.hand_card_ids[batch, actor] >= 0
    earlier = jnp.arange(actor_present.shape[-1]) < transition.removed_slot[:, None]
    dead &= jnp.any(actor_present & earlier, axis=-1)
    dead &= ~jnp.any(bank.route_variant_bits != 0, axis=-1)
    result = jax.lax.cond(
        jnp.any(live),
        lambda: _retain_live_coverage(state, bank, work, transition, actor, identities, live),
        lambda: state,
    )
    return jax.lax.cond(
        jnp.any(dead),
        lambda: _retain_public_trash_order(result, bank, work, transition, actor, unavailable, dead),
        lambda: result,
    )
