# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Build bounded original supplier chains without multiplying interpretations."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import connection_qualification, identity_witness, provenance, records, workers


class Inputs(NamedTuple):
    """Keep one observer's original permissions beside conditioned identities."""

    cards: jax.Array
    owners: jax.Array
    observer: jax.Array
    giver: jax.Array
    target: jax.Array
    kind: jax.Array
    focus: jax.Array
    domain: jax.Array
    support: jax.Array
    conditioned: jax.Array
    sources: jax.Array
    conditioned_sources: jax.Array
    visible: jax.Array
    gotten: jax.Array
    good: jax.Array
    roles: jax.Array
    ready: jax.Array
    conditions: jax.Array
    useful_copy_guaranteed: jax.Array
    restriction: jax.Array
    touched: jax.Array
    known_side: jax.Array
    duplicate: jax.Array
    required: jax.Array
    playable: jax.Array
    dead: jax.Array
    heights: jax.Array
    counts: jax.Array


class Supplier(NamedTuple):
    """Separate original response geometry from the giver's own certificate."""

    role: jax.Array
    candidates: jax.Array
    conditional: jax.Array
    owner_count: jax.Array
    independent: jax.Array
    giver_valid: jax.Array
    possible_owners: jax.Array
    inferred: jax.Array
    structural_possible: jax.Array | bool = False


class Lane(NamedTuple):
    """Keep one route and temporary hidden assumptions outside retained records.

    Attributes:
        assumed: Hidden Prompt stages provisionally requiring a new useful-copy
            promise. Prefix consumption clears flags backed by old guarantees;
            the Prompt identity and response role themselves remain unchanged.
        evidence_allowed: Whether this interpretation may establish connecting
            assumptions, independently of its receiver compatibility.
        independent: Per-stage existing Play guarantees available without this
            clue; temporary admission facts, never additional retained records.
        structural_possible: Whether the original windows admit this reading
            before source-dependent qualification, without adding blind stages.
    """

    identity: jax.Array
    valid: jax.Array
    giver_valid: jax.Array
    masks: jax.Array
    roles: jax.Array
    candidates: jax.Array
    conditional: jax.Array
    assumed: jax.Array | bool = False
    evidence_allowed: jax.Array | bool = True
    independent: jax.Array | bool = False
    structural_possible: jax.Array | bool = False


class Result(NamedTuple):
    """Return admitted routes separately from giver recognition and unsafe bits."""

    routes: object
    play_masks: jax.Array
    recognized_masks: jax.Array
    unsafe_masks: jax.Array
    completed_masks: jax.Array
    unresolved_masks: jax.Array | None = None


def _contained(domain, allowed):
    """Prove a nonempty identity domain lies wholly inside an allowed word.

    Args:
        domain: Packed identity possibilities.
        allowed: Broadcastable allowed identities.

    Returns:
        Boolean nonempty subset proofs.
    """
    # Empty numerical evidence cannot establish a permission.
    return (domain != 0) & ((domain & ~allowed) == 0)


def _singleton(domain):
    """Recognize one identity without selecting from an ambiguous domain.

    Args:
        domain: Packed identity possibilities.

    Returns:
        Whether precisely one identity remains.
    """
    # Clearing the lowest set bit empties only a singleton.
    return (domain != 0) & ((domain & (domain - jnp.uint32(1))) == 0)


def _candidates(cards, eligible):
    """Pack eligible original IDs in their supplied order with explicit padding.

    Args:
        cards: Original candidate IDs in rule-defined order.
        eligible: Boolean membership in that original response window.

    Returns:
        Five original IDs, with absent positions represented by minus one.
    """
    # Standard hand and clockwise response windows each contain at most five.
    positions = jnp.nonzero(eligible, size=5, fill_value=cards.size)[0]
    return jnp.where(positions < cards.size, cards[jnp.minimum(positions, cards.size - 1)], -1)


def _witness(facts, restriction):
    """Read visible identity or an independent hidden identity guarantee.

    Args:
        facts: Original observer-safe input frame.
        restriction: Real candidate literal restrictions per original card.

    Returns:
        Independently guaranteed giver-source identity words per card.
    """
    # Literal restrictions may isolate a hidden guarantee without creating a role.
    domain = facts.sources & restriction
    visible = (facts.owners != facts.giver) & (facts.owners != facts.observer)
    return identity_witness.witnessed(
        domain, visible, facts.dead, facts.useful_copy_guaranteed)


def _established(facts):
    """Read old play permission without promoting candidate identity narrowing.

    Args:
        facts: Original support, Good Touch and named response permissions.

    Returns:
        Established supplier identity words per original card.
    """
    # A currently ordinary playable card supplies its original supported words.
    ordinary = _contained(facts.support, facts.playable) | _contained(facts.good, facts.playable)
    ordinary |= (facts.ready[:, 0] != 0) & _contained(facts.support & ~facts.dead, facts.playable)
    retained = facts.roles[:, 0] | facts.roles[:, 2]
    return jnp.where(ordinary, facts.support,
                     jnp.where(_contained(facts.support, retained), retained, 0))


def _retained_supplier(facts, required, established, eligible):
    """Reuse a hidden owner's named alternative as a conditioned supplier.

    Args:
        facts: Original and conditioned observer-safe card words.
        required: One prerequisite identity bit.
        established: Original established supplier identity words.
        eligible: Original protected non-focus candidate flags.

    Returns:
        A compatible named supplier with separate giver validity and provenance.
    """
    # Both hidden hands retain their original named alternatives even when
    # another supported identity remains a Save. This creates no giver proof.
    retained = facts.roles[:, 0] | facts.roles[:, 2]
    domain = jnp.where((facts.owners == facts.giver) | (facts.owners == facts.target),
                       facts.conditioned, facts.conditioned_sources)
    guarantee = jnp.where(facts.owners == facts.giver, _witness(facts, jnp.uint32((1 << 25) - 1)),
                          jnp.uint32((1 << 25) - 1))
    compatible = eligible & ((domain & guarantee & required) != 0)
    own = facts.owners == facts.observer

    # A partial named reading cannot skip another independently useful original
    # in the observer's Prompt window. Keep that entire original response order;
    # a receiver belief alone does not establish this competing useful promise.
    useful = compatible & own & facts.useful_copy_guaranteed
    preserve_prompt = jnp.any(useful & ((retained & required) == 0))
    preserve_prompt &= facts.observer != facts.giver
    hidden_owner = (facts.owners == facts.target) | (own & ~preserve_prompt)
    permission = established | jnp.where(hidden_owner, retained, 0)
    choices = compatible & ((permission & required) != 0)
    players = facts.required.size
    owner_choices = jnp.any(choices.reshape((players, -1)), axis=-1)
    unique = jnp.sum(owner_choices) == 1
    owner = jnp.argmax(owner_choices)
    candidates = _candidates(facts.cards[::-1], (choices & (facts.owners == owner))[::-1])

    # A partial observer reading remains a hypothesis: an existing visible
    # blind source can still take precedence. Recipient and independently
    # established suppliers retain their original provenance.
    inferred = unique & (owner == facts.observer) & (owner != facts.target)
    inferred &= facts.observer != facts.giver
    inferred &= ~jnp.any(choices & ((established & required) != 0))
    return Supplier(jnp.where(unique, 1, 0), candidates, jnp.bool_(False),
                     jnp.int32(0), jnp.bool_(False), jnp.bool_(False),
                     jnp.zeros(players, jnp.bool_), inferred)


def _preferred_owners(proven, collective, eligible, old_play, guaranteed):
    """Prefer certified existing Plays before asking another owner to respond.

    Args:
        proven: Owners with an original identity guarantee.
        collective: Owners whose guarantee spans several original candidates.
        eligible: Original protected candidates for the required identity.
        old_play: Eligible candidates with compatible existing Play permission.
        guaranteed: Old Plays with individually witnessed connecting identities.

    Returns:
        Preferred owners, retaining ambiguity within the selected priority.
    """
    # Another clued copy must not displace an already established connection.
    # Collective evidence establishes a Play only when every candidate has it.
    shape = (proven.size, -1)
    retained = jnp.any(guaranteed.reshape(shape), axis=-1)
    all_old = jnp.all((~eligible | old_play).reshape(shape), axis=-1)
    retained = jnp.where(collective, all_old, retained) & proven
    return jnp.where(jnp.any(retained), retained, proven)


def _shared_play_supplier(facts, guaranteed, preferred, count, possible):
    """Keep independently established copies as alternative original suppliers.

    Args:
        facts: Original observer-safe identities and response permissions.
        guaranteed: Established Plays with individually witnessed identities.
        preferred: Owners with the highest available supplier priority.
        count: Total proven clued owners, including lower-priority sources.
        possible: Every owner whose protected cards could supply the identity.

    Returns:
        Whether a bounded shared Play applies, and its original supplier record.
    """
    # These are alternative copies of one prerequisite, not ordered new duties.
    # Keep every witnessed original so either copy may leave or complete it.
    copies = guaranteed & preferred[facts.owners]
    owners = jnp.any(copies.reshape((possible.size, -1)), axis=-1)
    candidates = _candidates(facts.cards[::-1], copies[::-1])
    # Standard identities have at most three copies. Explicitly guard the
    # existing hand-sized workspace rather than truncate an oversized premise.
    bounded = jnp.sum(copies) <= facts.cards.size // possible.size
    shared = (jnp.sum(owners) > 1) & bounded
    independent = jnp.any(copies & ~facts.conditions)
    supplier = Supplier(jnp.int32(1), candidates, jnp.bool_(False), count,
                        independent, jnp.bool_(True), possible, jnp.bool_(False))
    return shared, supplier


def _clued_supplier(facts, identity, focus_identity):
    """Retain established copies, a unique new duty or a compatible reading.

    Args:
        facts: One original observer and candidate clue context.
        identity: Prerequisite identity index.
        focus_identity: Focus interpretation currently being considered.

    Returns:
        Protected original candidates, with permission and proof kept separate.
    """
    # Every candidate comes from original protection, never this clue's new touch.
    required = jnp.left_shift(jnp.uint32(1), identity.astype(jnp.uint32))
    eligible = facts.gotten & (jnp.arange(facts.cards.size) != facts.focus)
    eligible &= (facts.support & facts.restriction & required) != 0
    players = facts.required.size
    attempts = eligible.reshape((players, -1))
    possible = jnp.any(attempts, axis=-1)
    witnessed = eligible & ((_witness(facts, facts.restriction) & required) != 0)
    proven = jnp.any(witnessed.reshape((players, -1)), axis=-1)
    collective = ((facts.required & required) != 0) & (jnp.arange(players) == facts.giver)
    proven |= collective & possible
    count = jnp.sum(proven)
    established = _established(facts)
    old_play = eligible & ((established & required) != 0)
    guaranteed = old_play & witnessed
    preferred = _preferred_owners(proven, collective, eligible, old_play, guaranteed)
    owner = jnp.argmax(preferred)
    selected = facts.owners == owner
    retained = jnp.any(guaranteed & selected)
    retained = jnp.where(collective[owner], jnp.all(~(eligible & selected) | old_play), retained)
    chosen = jnp.where(retained, old_play, eligible) & selected
    candidates = _candidates(facts.cards[::-1], chosen[::-1])
    guarantee_basis = guaranteed & selected
    guarantee_basis = jnp.where(collective[owner], eligible & selected & retained,
                                guarantee_basis)
    independent = retained & ~jnp.any(guarantee_basis & facts.conditions)
    direct = Supplier(jnp.where(retained, 1, 2), candidates, jnp.bool_(False),
                       count, independent, jnp.bool_(True), possible, jnp.bool_(False))

    # Other observers retain compatible hidden explanations of a trusted event.
    own = facts.owners == facts.observer
    infer = (facts.observer != facts.giver) & jnp.any(eligible & own)
    inferred_play = jnp.any(old_play & own)
    hidden = _candidates(facts.cards[::-1], (jnp.where(inferred_play, old_play, eligible) & own)[::-1])
    inferred = Supplier(jnp.where(inferred_play, 1, 2), hidden, jnp.bool_(False),
                         count, jnp.bool_(False), jnp.bool_(True), possible, jnp.bool_(True))
    fallback = _retained_supplier(facts, required, established, eligible)
    fallback = fallback._replace(owner_count=count, possible_owners=possible)
    # Preserve an already established Play's original recognition certificate.
    # Otherwise an old compatible hidden-owner Play precedes a new Prompt.
    use_inferred = infer & (count == 0) & (inferred_play | (fallback.role == 0))
    alternative = jax.tree.map(lambda a, b: jnp.where(use_inferred, a, b), inferred, fallback)
    resolved = jax.tree.map(lambda a, b: jnp.where(jnp.sum(preferred) == 1, a, b), direct, alternative)
    shared, copies = _shared_play_supplier(facts, guaranteed, preferred, count, possible)
    selected = jax.tree.map(lambda a, b: jnp.where(shared, a, b), copies, resolved)
    return selected._replace(structural_possible=jnp.any(possible) | (selected.role != 0))


def _blind_supplier(facts, identity, supplier, allow_fallback):
    """Preserve the original clockwise blind response window and focus fallback.

    Args:
        facts: Original observer card facts and conditioned focus domain.
        identity: Prerequisite identity index.
        supplier: Protected supplier search, including competing possible owners.
        allow_fallback: Whether this is a single-prerequisite focus route.

    Returns:
        A Finesse supplier, or a zero-role record when the window cannot supply.
    """
    # Only intervening players offer blind cards; each contributes its newest
    # original unprotected card, and an existing Finesse excludes that owner.
    players = facts.required.size
    hand = facts.cards.size // players
    required = jnp.left_shift(jnp.uint32(1), identity.astype(jnp.uint32))
    seats = jnp.arange(players)
    distance = (seats - facts.giver) % players
    between = (distance > 0) & (distance < (facts.target - facts.giver) % players)
    eligible = ~facts.gotten.reshape((players, hand)) & (facts.cards.reshape((players, hand)) >= 0)
    slot = jnp.max(jnp.where(eligible, jnp.arange(hand), -1), axis=-1)
    index = seats * hand + jnp.maximum(slot, 0)
    window = between & (slot >= 0) & ~supplier.possible_owners
    window &= ~jnp.any(facts.roles[:, 2].reshape((players, hand)) != 0, axis=-1)
    qualified = window & ((facts.sources[index] & required) != 0)
    fallback = allow_fallback & (facts.kind == 0) & ((facts.conditioned[facts.focus] & required) != 0)
    permitted = (supplier.owner_count == 0) & jnp.any(qualified)
    permitted &= fallback | (facts.sources[facts.focus] != required)
    conditional = (jnp.sum(qualified) > 1) | fallback
    order = jnp.argsort(distance)
    cards = jnp.concatenate((facts.cards[index[order]], facts.cards[facts.focus][None]))
    use = jnp.concatenate((jnp.where(conditional, window, qualified)[order], fallback[None]))
    candidates = _candidates(cards, use)
    # A hidden responder may read the same original window differently from
    # the giver. Keep that uncertainty without selecting a response candidate.
    possible = (supplier.owner_count == 0) & jnp.any(window)
    return Supplier(jnp.where(permitted, 3, 0), candidates, conditional,
                     supplier.owner_count, jnp.bool_(False), permitted,
                     supplier.possible_owners, jnp.bool_(False), possible)


def _lane(facts, identity):
    """Keep ordinary Prompt chains while admitting one new blind prerequisite.

    Args:
        facts: Original and conditioned facts for one observer.
        identity: One focus identity, or 25 for an unused lane.

    Returns:
        Complete bounded route retaining original candidate alternatives.
    """
    # Rank stages have fixed capacity four; inactive stages never imply a duty.
    safe = jnp.minimum(identity, 24)
    color, rank = safe // 5, safe % 5
    ranks = facts.heights[color] + jnp.arange(4)
    active = ranks < rank
    identities = color * 5 + jnp.minimum(ranks, 4)
    suppliers = jax.vmap(_clued_supplier, in_axes=(None, 0, None))(facts, identities, safe)
    # Prompts may follow Prompts through all four ranks. A fresh Finesse needs
    # every other prerequisite independently established, including any reused
    # old Finesse. This also excludes new mixed and multiple-Finesse chains.
    unresolved = active & ~suppliers.independent
    single_unresolved = jnp.sum(unresolved) == 1

    def complete(index, supplier):
        """Choose one supplier without displacing an eligible ordinary Prompt.

        Args:
            index: Original prerequisite position in the four-stage sequence.
            supplier: Existing clued supplier and its independent provenance.

        Returns:
            The original supplier or its permitted fresh blind alternative.
        """
        # A hidden ordinary Prompt retains priority even without an identity
        # witness. Only a partial hidden Play may yield to a visible blind copy;
        # the clued search still owns eligibility and the giver's proof checks.
        blind = _blind_supplier(facts, identities[index], supplier, jnp.sum(active) == 1)
        present = blind.candidates[:, None] == facts.cards[None, :]
        visible = jnp.any(present & (facts.visible[None, :] == (jnp.uint32(1) << identities[index])))
        partial_play = supplier.inferred & (supplier.role == 1)
        replace = partial_play & single_unresolved & (blind.role != 0) & visible
        use_blind = replace | ((supplier.role == 0) & single_unresolved)
        selected = jax.tree.map(lambda old, new: jnp.where(use_blind, new, old), supplier, blind)
        # Unknown sources cannot relax the existing one-new-blind-stage rule.
        possible = supplier.structural_possible | (single_unresolved & blind.structural_possible)
        return selected._replace(structural_possible=possible | (selected.role != 0))

    suppliers = jax.vmap(complete)(jnp.arange(4), suppliers)
    valid = (identity < 25) & (rank >= facts.heights[color]) & jnp.all(~active | (suppliers.role != 0))
    giver_valid = jnp.all(~active | suppliers.giver_valid)
    masks = jnp.where(active, jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32)), 0)
    # Mark hidden Prompts provisionally. Ordered consumption later distinguishes
    # old useful originals from newly promised useful copies. A visible blind
    # replacement above has its own proof and clears this flag.
    assumed = active & suppliers.inferred & (suppliers.role == 2)
    possible = (identity < 25) & (rank >= facts.heights[color])
    possible &= jnp.all(~active | suppliers.structural_possible)
    return Lane(safe.astype(jnp.int8), valid, giver_valid, masks,
                 jnp.where(active, suppliers.role, 0).astype(jnp.uint8),
                 jnp.where(active[:, None], suppliers.candidates, -1),
                 active & suppliers.conditional, assumed,
                 independent=active & suppliers.independent,
                 structural_possible=possible)


def _lower_fallback(facts, lanes):
    """Link an immediate lower focus to its original higher conditional window.

    Args:
        facts: Original focus card ID and candidate identity domain.
        lanes: Five complete independently generated focus routes.

    Returns:
        Routes with shared lower-focus responses retained as the same geometry.
    """
    # Each lower identity has at most one prerequisite rank in any higher lane.
    focus = facts.cards[facts.focus]
    # Neutral native lanes may omit inferred stages. Normalize that scalar
    # default before mapping the same fixed lane operation over their arrays.
    assumed = jnp.asarray(lanes.assumed, jnp.bool_)
    assumed = assumed.reshape(assumed.shape + (1,) * (lanes.roles.ndim - assumed.ndim))
    lanes = lanes._replace(assumed=jnp.broadcast_to(assumed, lanes.roles.shape),
        structural_possible=jnp.broadcast_to(lanes.structural_possible, lanes.valid.shape))

    def attach(lane):
        """Copy the common fallback window only when every alternative agrees."""
        # Equal original windows establish a relation; no lane is selected as truth.
        bit = jnp.uint32(1) << lane.identity.astype(jnp.uint32)
        matching = lanes.valid[:, None] & (lanes.roles == 3) & (lanes.masks == bit)
        matching &= jnp.any(lanes.candidates == focus, axis=-1)
        flattened = matching.reshape(-1)
        first = jnp.argmax(flattened)
        candidates = lanes.candidates.reshape((-1, 5))[first]
        agree = jnp.all(~matching | jnp.all(lanes.candidates == candidates, axis=-1))
        use = lane.valid & ~jnp.any(lane.roles != 0) & jnp.any(matching) & agree
        masks = jnp.zeros(4, jnp.uint32).at[0].set(bit)
        roles = jnp.zeros(4, jnp.uint8).at[0].set(3)
        windows = jnp.full((4, 5), -1, jnp.int32).at[0].set(candidates)
        conditional = jnp.zeros(4, jnp.bool_).at[0].set(True)
        replacement = Lane(lane.identity, lane.valid, jnp.bool_(True), masks,
                           roles, windows, conditional, jnp.zeros(4, jnp.bool_),
                           structural_possible=lane.structural_possible)
        return jax.tree.map(lambda old, new: jnp.where(use, new, old), lane, replacement)

    return jax.vmap(attach)(lanes)


def _completed(facts, lane):
    """Recognize a complete stack whose side cards promise no additional rank.

    Args:
        facts: Original useful witnesses and conditioned side possibilities.
        lane: One complete focus route.

    Returns:
        Whether this route satisfies the complete-stack side exemption.
    """
    # Existing independently accounted ranks need no new promise from a side card.
    color, rank = lane.identity // 5, lane.identity % 5
    reserved = ((jnp.uint32(1) << (rank + 1)) - 1) << (5 * color)
    witness = _witness(facts, jnp.uint32((1 << 25) - 1))
    known = facts.gotten & ~facts.conditions & _singleton(witness)
    accounted = provenance.union(jnp.where(known, witness, 0), 0)
    remaining = jnp.uint32((1 << 25) - 1) & ~facts.dead & ~accounted
    exhausted_color = (remaining & (jnp.uint32(31) << (5 * color)) & ~reserved) == 0
    side = facts.touched & (jnp.arange(facts.cards.size) != facts.focus)
    additional = facts.conditioned & ~facts.dead & ~facts.duplicate & ~reserved
    return (lane.valid & lane.giver_valid & jnp.any(lane.roles != 0)
            & exhausted_color & jnp.any(side) & jnp.all(~side | (additional == 0)))


def _stage_safe(facts, lane, completed):
    """Reject new blind promises already consumed by original useful evidence.

    Args:
        facts: Original giver sources, copy promises and public touches.
        lane: Complete candidate route with original stage windows.
        completed: Whether this lane carries the complete-stack exemption.

    Returns:
        Whether every new blind-stage promise is independently available.
    """
    # A self-supplying lower focus shares its original window without promising
    # a second useful copy of the same identity.
    member = lane.candidates[..., None] == facts.cards[None, None, :]
    eligible = (jnp.arange(facts.cards.size) != facts.focus) & ~facts.gotten
    suppliers = jnp.any(member & eligible[None, None, :]
                        & ((facts.sources[None, None, :] & lane.masks[:, None, None]) != 0), axis=(1, 2))
    new = (lane.roles == 3) & suppliers
    focus_bit = jnp.uint32(1) << lane.identity.astype(jnp.uint32)
    self_supply = (lane.masks == focus_bit) & jnp.any(lane.candidates == facts.cards[facts.focus], axis=-1)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    existing = jnp.any(((lane.masks[:, None] & bits) != 0) & (facts.counts[None, :] > 0), axis=-1)
    repeated = jnp.sum(new[None, :] & (lane.masks[:, None] == lane.masks[None, :]), axis=-1) > 1
    side = facts.touched & eligible & ~facts.known_side
    # The incoming literal clue already rules out other ranks on touched sides.
    # Keep the original reader's possibilities within that public restriction.
    side_sources = facts.sources & facts.restriction
    side_uses = jnp.any(side[None, :] & ((side_sources[None, :] & lane.masks[:, None]) != 0), axis=-1)
    return jnp.all(~new | self_supply | ~(existing | repeated | (side_uses & ~completed)))


def _next_playable(unavailable):
    """Find each color's first identity not already supplied or permanently dead.

    Args:
        unavailable: Public Trash plus the earlier completed prefix ranks.

    Returns:
        Identity word allowed for an earlier harmless Prompt attempt.
    """
    # Color starts remain boundaries even when the preceding color is unfinished.
    live = jnp.uint32((1 << 25) - 1) & ~unavailable
    first_ranks = jnp.uint32(sum(1 << (5 * color) for color in range(5)))
    return live & (~(live << 1) | first_ranks)


def _prompt_prefix(facts, candidates, required, consumed, unavailable):
    """Check every original Prompt attempt before the first matching supplier.

    Args:
        facts: Candidate-conditioned supplier reader words.
        candidates: Five original attempts in newest-first owner order.
        required: Current prerequisite identity word.
        consumed: Original cards used by earlier stages.
        unavailable: Public Trash and the completed prefix.

    Returns:
        Consumed originals, completed prefix ranks and original-attempt safety.
    """
    # A later correct connector cannot excuse an earlier foreseeable misplay.
    def attempt(carry, card):
        """Consume a harmless attempt or stop at the required original card."""
        used, matched, completed, safe = carry
        here = facts.cards == card
        index = jnp.argmax(here)
        active = (card >= 0) & jnp.any(here) & ~used[index] & ~matched
        actual = facts.conditioned_sources[index]
        correct = (actual & required) != 0
        harmless = (actual & _next_playable(completed) & ~required) != 0
        safe &= ~active | correct | harmless
        used |= here & active
        # A certainly safe earlier play advances its colour for later attempts
        # and stages. An ambiguous identity does not invent completed ranks.
        advances = active & ~correct & harmless & _singleton(actual)
        completed |= jnp.where(advances, actual, jnp.uint32(0))
        return (used, matched | (active & correct), completed, safe), None

    initial = consumed, jnp.bool_(False), unavailable, jnp.bool_(True)
    (consumed, matched, completed, safe), _ = jax.lax.scan(attempt, initial, candidates)
    return consumed, completed, matched & safe


def _prefix_safe(facts, lane):
    """Preserve ordered attempts while consuming each original supplier once.

    Args:
        facts: Original giver and conditioned recipient scopes.
        lane: Complete candidate route with at most four rank stages.

    Returns:
        Route safety and per-stage flags for new hidden useful-copy promises.
    """
    # The giver keeps original self-knowledge while the recipient reads the clue.
    restored = jnp.where(facts.owners == facts.giver, facts.support,
                         jnp.where(facts.owners == facts.target,
                                   facts.conditioned, facts.conditioned_sources))

    def stage(carry, values):
        """Check one rank before making it available to the next stage.

        Args:
            carry: Already consumed originals, unavailable ranks and safety.
            values: Required identity, role, ordered candidates and provisional
                hidden useful-copy assumption for this stage.

        Returns:
            Updated consumption and safety, plus this stage's new-promise flag.
        """
        # Earlier stages keep their original cards; this rank can consume only
        # an available candidate that is safe in its own response order.
        consumed, unavailable, safe = carry
        required, role, candidates, assumed = values
        prompt_used, prompt_ranks, prompt_safe = _prompt_prefix(
            facts, candidates, required, consumed, unavailable)
        # Reusing an already useful original may infer its identity and Prompt
        # role without promising another useful copy. Earlier stages have spent
        # their originals; every newly attempted card needs its own guarantee.
        used = prompt_used & ~consumed
        already_promised = prompt_safe & jnp.any(used)
        already_promised &= jnp.all(~used | facts.useful_copy_guaranteed)
        member = candidates[:, None] == facts.cards[None, :]
        eligible = member & ~consumed[None, :] & ((restored[None, :] & required) != 0)
        choices = jnp.any(eligible, axis=-1) & (candidates >= 0)
        found = jnp.any(choices)
        index = jnp.argmax(choices)
        other_used = consumed | (member[index] & found)
        is_prompt = role == 2
        consumed = jnp.where(is_prompt, prompt_used, other_used)
        unavailable = jnp.where(is_prompt, prompt_ranks, unavailable)
        stage_safe = jnp.where(is_prompt, prompt_safe, (role != 1) | found)
        safe &= (role == 0) | stage_safe
        return (consumed, unavailable | required, safe), assumed & ~already_promised

    initial = jnp.zeros(facts.cards.shape, jnp.bool_), facts.dead, jnp.bool_(True)
    assumed = jnp.broadcast_to(lane.assumed, lane.roles.shape)
    values = (lane.masks, lane.roles, lane.candidates, assumed)
    (_, _, safe), assumed = jax.lax.scan(stage, initial, values)
    return safe, assumed


# Full-observer admission and actor-only questions share this scalar program.
# Reuse its trace without changing the caller's bounded parallel worker queue.
@jax.jit
def _build_observer(saved_masks, *values):
    """Build five local focus alternatives and preserve rejected safety evidence.

    Args:
        saved_masks: Existing admitted Save identities for this observer.
        *values: Array fields of one observer's immutable Inputs record.

    Returns:
        Admitted lanes and compact recognition, safety, completion and unknown words.
    """
    # A color or rank clue permits at most five identities by game structure.
    facts = Inputs(*values)
    identities = jnp.arange(25, dtype=jnp.int32)
    allowed = (facts.domain & (jnp.uint32(1) << identities)) != 0
    selected = jnp.sort(jnp.where(allowed, identities, 25))[:5]
    lanes = jax.vmap(_lane, in_axes=(None, 0))(facts, selected)
    lanes = _lower_fallback(facts, lanes)
    completed = jax.vmap(_completed, in_axes=(None, 0))(facts, lanes)
    stage_safe = jax.vmap(_stage_safe, in_axes=(None, 0, 0))(facts, lanes, completed)
    prefix_safe, assumed = jax.vmap(_prefix_safe, in_axes=(None, 0))(facts, lanes)
    safe = stage_safe & prefix_safe
    bits = jnp.uint32(1) << lanes.identity.astype(jnp.uint32)
    unsafe = provenance.union(jnp.where(lanes.valid & ~safe, bits, 0), 0)
    lanes = lanes._replace(valid=lanes.valid & safe, assumed=assumed)
    lanes = connection_qualification.qualify(facts, lanes, saved_masks)
    evidence = lanes.valid & lanes.evidence_allowed
    recognized = provenance.union(jnp.where(evidence & lanes.giver_valid, bits, 0), 0)
    completed_mask = provenance.union(jnp.where(evidence & completed, bits, 0), 0)
    # Missing geometry is not proof that another player has no interpretation.
    # Preserve only readings the original bounded construction could support.
    unresolved = provenance.union(jnp.where(lanes.structural_possible & ~lanes.valid, bits, 0), 0)
    return lanes, recognized, unsafe, completed_mask, unresolved


def build(inputs, saved_masks=None):
    """Run bounded observer jobs and construct immutable original route records.

    Args:
        inputs: Inputs fields beginning with game and observer axes.
        saved_masks: Admitted Save words, or no Save alternatives when omitted.

    Returns:
        Original PlayRoutes and compact masks for the shared clue classifier.
    """
    # Tile observers as homogeneous jobs; different games never share a frame.
    shape = inputs.domain.shape
    if saved_masks is None:
        saved_masks = jnp.zeros(shape, jnp.uint32)
    queued = [value.reshape((-1,) + value.shape[2:]) for value in inputs]
    result = workers.map_jobs(_build_observer, saved_masks.reshape(-1), *queued)

    def restore(value):
        """Restore the original game and observer coordinates after the tile."""
        # Only fixed local route arrays leave the worker workspace.
        return value.reshape(shape + value.shape[1:])

    lanes, recognized, unsafe, completed, unresolved = jax.tree.map(restore, result)
    routes = records.make_play_routes(lanes.identity, lanes.valid, lanes.masks,
        lanes.roles, lanes.candidates, lanes.conditional,
        evidence_allowed=lanes.evidence_allowed)
    masks = provenance.union(jnp.where(lanes.valid,
                                      jnp.uint32(1) << lanes.identity.astype(jnp.uint32), 0), -1)
    return Result(routes, masks, recognized, unsafe, completed, unresolved)
