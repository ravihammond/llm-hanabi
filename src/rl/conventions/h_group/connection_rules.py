# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Build bounded original supplier chains without multiplying interpretations."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import connection_qualification, connection_timing, hsm_types, identity_witness
from . import prompt_waits, provenance, record_geometry, records, workers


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
    wait_sources: jax.Array | None = None
    wait_proof: jax.Array | None = None


class Supplier(NamedTuple):
    """Separate original response geometry from the giver's own certificate.

    Clued suppliers compete on current-card membership. Once the rule has
    chosen a window, its candidates become the original IDs in response order.
    """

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
        independent: Per-stage ordinary Play guarantees needing no new response;
            temporary admission facts, never additional retained records.
        structural_possible: Whether the original windows admit this reading
            before source-dependent qualification, without adding blind stages.
        refined: Whether a recipient deduction supplies a newly ordinary
            prerequisite that the original permissions could not supply.
        finesse_prerequisites: Temporary certificates for unchanged original
            windows, usable only within a newly admitted finesse connection.
        proposal_stage: Stage replaced using a new certificate, or minus one.
        ordinary_supplier: Original supplier at that stage, kept until admission.
        ordinary_valid: Whether the untouched ordinary route was complete.
        ordinary_possible: Whether its original windows were structurally possible.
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
    refined: jax.Array | bool = False
    finesse_prerequisites: jax.Array | bool = False
    proposal_stage: jax.Array | int = -1
    ordinary_supplier: Supplier | None = None
    ordinary_valid: jax.Array | bool = False
    ordinary_possible: jax.Array | bool = False
    wait_masks: jax.Array | None = None


class Result(NamedTuple):
    """Return admitted routes separately from giver recognition and unsafe bits."""

    routes: object
    play_masks: jax.Array
    recognized_masks: jax.Array
    unsafe_masks: jax.Array
    completed_masks: jax.Array
    unresolved_masks: jax.Array | None = None
    established_masks: jax.Array | None = None
    prompt_waits: hsm_types.PromptWaits | None = None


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


def _first_five(mask, padding):
    """Read up to five set positions in their original order.

    Args:
        mask: Eligible positions in a response window or focus identity word.
        padding: Position to return once every remaining bit is clear.

    Returns:
        Five ascending positions, with padding after the last eligible one.
    """
    # Each selection clears the earliest remaining position. A zero word
    # contributes only padding, even when a later stage reads the whole row.
    positions = []
    for _ in range(5):
        first = mask & -mask
        index = 31 - jax.lax.clz(first).astype(jnp.int32)
        positions.append(jnp.where(first != 0, index, padding))
        mask ^= first
    return jnp.stack(positions)


def _candidates(cards, eligible):
    """Pack eligible original IDs in their supplied order with explicit padding.

    Args:
        cards: Original candidate IDs in rule-defined order.
        eligible: Boolean membership in that original response window.

    Returns:
        Five original IDs, with absent positions represented by minus one.
    """
    # Standard tables have at most twenty current positions. Their original
    # response order fits in one word, including any gaps between candidates.
    if workers.parallel_tiles() and cards.size <= 32:
        bits = jnp.uint32(1) << jnp.arange(cards.size, dtype=jnp.uint32)
        positions = _first_five(
            provenance.union(jnp.where(eligible, bits, 0), 0), cards.size)
    else:
        positions = jnp.nonzero(eligible, size=5, fill_value=cards.size)[0]
    return jnp.where(positions < cards.size, cards[jnp.minimum(positions, cards.size - 1)], -1)


def _witness(facts, restriction):
    """Read visible identity or an independent hidden identity guarantee.

    Args:
        facts: Original observer-safe input frame.
        restriction: Identity restrictions permitted for this supplier check.

    Returns:
        Independently guaranteed giver-source identity words per card.
    """
    # The permitted restriction may isolate a hidden guarantee without creating a role.
    domain = facts.sources & restriction
    visible = (facts.owners != facts.giver) & (facts.owners != facts.observer)
    return identity_witness.witnessed(
        domain, visible, facts.dead, facts.useful_copy_guaranteed)


def _independent_witness(facts):
    """Keep the giver's own proof independent of the receiver's deduction.

    Args:
        facts: Original sources with the incoming clue's local restrictions.

    Returns:
        Identity witnesses for existing Plays and new Finesse prerequisites.
    """
    # The clue changes literal knowledge only in the recipient's hand.
    # Explaining a giver Prompt cannot establish a separate blind response.
    literal = jnp.where(facts.owners == facts.giver,
                        jnp.uint32(hsm_types.FULL_IDENTITY_MASK), facts.restriction)
    return _witness(facts, literal)


def _stage_frontier(facts, identity):
    """Advance only the connection's colour to the next recorded prerequisite.

    Args:
        facts: Current public playable identities.
        identity: Required identity at this rank of the same-colour chain.

    Returns:
        Playable identities after the recorded preceding ranks complete.
    """
    # Other colours retain their actual stacks. The chain supplies no grounds
    # for imagining unrelated future plays or removing earlier Good Touch ranks.
    color = jnp.uint32(31) << ((identity // 5).astype(jnp.uint32) * jnp.uint32(5))
    return (facts.playable & ~color) | (jnp.uint32(1) << identity.astype(jnp.uint32))


def ordinary_masks(domain, good, ready, playable, dead):
    """Read ordinary permission from complete original card knowledge.

    Args:
        domain: Complete supported identities of each card.
        good: Applicable Good Touch identities.
        ready: Existing ready Play response identity words.
        playable: Publicly playable identities at the requested frontier.
        dead: Actual public Trash identities.

    Returns:
        Supported words for cards with ordinary play permission.
    """
    # An identity example cannot replace the owner's complete applicable set.
    ordinary = _contained(domain, playable) | _contained(good & domain, playable)
    ordinary |= (ready != 0) & _contained(domain & ~dead, playable)
    return jnp.where(ordinary, domain, jnp.uint32(0))


def _ordinary_permission(facts, domain, playable):
    """Read ordinary permission from a complete owner domain at one rank.

    Args:
        facts: Original Good Touch, readiness and public Trash facts.
        domain: Complete original or actual-clue-conditioned owner knowledge.
        playable: Same-colour stage frontier with other colours unchanged.

    Returns:
        Owner identity words supported by ordinary play permission.
    """
    # Reuse the same ordinary rule for old knowledge and the existing Save
    # refinement, without turning a hypothetical connector into new knowledge.
    return ordinary_masks(domain, facts.good, facts.ready[:, 0], playable, facts.dead)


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


def _post_clue_permission(facts, playable):
    """Read independent owner permission at one ordinary prerequisite stage.

    Args:
        facts: Original knowledge and support conditioned by the actual clue.
        playable: Playable identities after earlier same-colour ranks complete.

    Returns:
        Identity words whose complete owner domain can play at this stage.
    """
    # The giver keeps original self-knowledge. Only the incoming clue's actual
    # deductions may narrow another owner's domain; the focus is not assumed.
    domain = jnp.where(facts.owners == facts.giver, facts.support, facts.conditioned)
    return _ordinary_permission(facts, domain, playable)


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
    guarantee = jnp.where(facts.owners == facts.giver, _independent_witness(facts),
                          jnp.uint32(hsm_types.FULL_IDENTITY_MASK))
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
    candidates = choices & (facts.owners == owner)

    # A partial observer reading remains a hypothesis: an existing visible
    # blind source can still take precedence. Recipient and independently
    # established suppliers retain their original provenance.
    inferred = unique & (owner == facts.observer) & (owner != facts.target)
    inferred &= facts.observer != facts.giver
    inferred &= ~jnp.any(choices & ((established & required) != 0))
    return Supplier(jnp.where(unique, 1, 0), candidates, jnp.bool_(False),
                     jnp.int32(0), jnp.bool_(False), jnp.bool_(False),
                     jnp.zeros(players, jnp.bool_), inferred)


def _finesse_prerequisite(facts, identity, supplier, member, playable, retained):
    """Certify a selected original window without changing ordinary meanings.

    Args:
        facts: Original protection, owner knowledge and identity witnesses.
        identity: Required same-colour prerequisite identity.
        supplier: Supplier already chosen by ordinary connection rules.
        member: Existing candidate-to-card membership calculation.
        playable: Frontier justified by established predecessors or actual stacks.
        retained: Complete prior permissions, shared unchanged by every rank.

    Returns:
        Whether this unchanged window can anchor a proposed new finesse.
    """
    # Every recorded candidate needs an old permission. A partial old meaning
    # or a newly required Prompt cannot turn the whole window into a dependency.
    required = jnp.uint32(1) << identity.astype(jnp.uint32)
    ordinary = _ordinary_permission(facts, facts.support, playable)
    permission = ordinary | retained
    selected = jnp.any(member, axis=0)
    established = facts.gotten & ((permission & required) != 0)
    complete = jnp.any(selected) & jnp.all(~selected | established)

    # A selected conditional card cannot certify a new blind response.
    witnessed = (_independent_witness(facts) & required) != 0
    basis = selected & witnessed
    independent = jnp.any(basis) & ~jnp.any(basis & facts.conditions)
    return (supplier.role != 0) & complete & independent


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
    # Standard identities have at most three copies. Explicitly guard the
    # existing hand-sized workspace rather than truncate an oversized premise.
    bounded = jnp.sum(copies) <= facts.cards.size // possible.size
    shared = (jnp.sum(owners) > 1) & bounded
    independent = jnp.any(copies & ~facts.conditions)
    supplier = Supplier(jnp.int32(1), copies, jnp.bool_(False), count,
                        independent, jnp.bool_(True), possible, jnp.bool_(False))
    return shared, supplier


def _clued_supplier(facts, identity, established, committed=False):
    """Retain established copies, a unique new duty or a compatible reading.

    Args:
        facts: One original observer and candidate clue context.
        identity: Prerequisite identity index.
        established: Independently available supplier permission words.
        committed: Originals necessarily used by earlier prerequisites.

    Returns:
        Protected original candidates, with permission and proof kept separate.
    """
    # Every candidate comes from original protection, never this clue's new touch.
    required = jnp.left_shift(jnp.uint32(1), identity.astype(jnp.uint32))
    eligible = facts.gotten & (jnp.arange(facts.cards.size) != facts.focus)
    eligible &= (facts.support & facts.restriction & required) != 0
    # Prefer remaining originals before comparing Plays with Prompts. When
    # none remain, the original conflict must still reach the safety check.
    available = eligible & jnp.logical_not(committed)
    replacement = available & ((facts.sources & required) != 0)
    eligible = jnp.where(jnp.any(replacement), available, eligible)
    players = facts.required.size
    attempts = eligible.reshape((players, -1))
    possible = jnp.any(attempts, axis=-1)
    # The receiver can explain a Prompt using the last copy. Reusing an
    # existing Play still needs the original independent identity witness.
    compatible = eligible & ((_witness(facts, facts.restriction) & required) != 0)
    proven = jnp.any(compatible.reshape((players, -1)), axis=-1)
    collective = ((facts.required & required) != 0) & (jnp.arange(players) == facts.giver)
    proven |= collective & possible
    count = jnp.sum(proven)
    old_play = eligible & ((established & required) != 0)
    # A witnessed, currently playable Finesse already supplies this response.
    # Broader owner possibilities do not turn that existing duty into a Prompt.
    current_finesse = connection_qualification.current_finesse_masks(facts)
    witnessed = eligible & ((_independent_witness(facts) & required) != 0)
    old_play |= witnessed & ((current_finesse & required) != 0)
    guaranteed = old_play & witnessed
    preferred = _preferred_owners(proven, collective, eligible, old_play, guaranteed)
    owner = jnp.argmax(preferred)
    selected = facts.owners == owner
    retained = jnp.any(guaranteed & selected)
    retained = jnp.where(collective[owner], jnp.all(~(eligible & selected) | old_play), retained)
    chosen = jnp.where(retained, old_play, eligible) & selected
    guarantee_basis = guaranteed & selected
    guarantee_basis = jnp.where(collective[owner], eligible & selected & retained,
                                guarantee_basis)
    independent = retained & ~jnp.any(guarantee_basis & facts.conditions)
    direct = Supplier(jnp.where(retained, 1, 2), chosen, jnp.bool_(False),
                       count, independent, jnp.bool_(True), possible, jnp.bool_(False))

    # Other observers retain compatible hidden explanations of a trusted event.
    own = facts.owners == facts.observer
    infer = (facts.observer != facts.giver) & jnp.any(eligible & own)
    inferred_play = jnp.any(old_play & own)
    hidden = jnp.where(inferred_play, old_play, eligible) & own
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
    # All four candidate sets have the same newest-first order. Only the
    # selected window needs to turn its membership into five original IDs.
    cards = _candidates(facts.cards[::-1], selected.candidates[::-1])
    possible_route = jnp.any(possible) | (selected.role != 0)
    return selected._replace(candidates=cards, structural_possible=possible_route)


def _blind_supplier(facts, identity, supplier, allow_fallback, cutoff):
    """Pack one forward blind response window and its existing focus fallback.

    Args:
        facts: Original observer card facts and conditioned focus domain.
        identity: Prerequisite identity index.
        supplier: Protected supplier search, including competing possible owners.
        allow_fallback: Whether every other rank is independently established.
        cutoff: Smallest receiver distance among recorded prerequisite owners.

    Returns:
        Original blind supplier within the strict forward response window.
    """
    # The same prerequisite cutoff applies regardless of the focus's knowledge.
    # Each eligible owner offers only their original finesse position.
    players = facts.required.size
    required = jnp.left_shift(jnp.uint32(1), identity.astype(jnp.uint32))
    immediate = (facts.playable & required) != 0
    timing = connection_timing.blind_window(facts, supplier, cutoff)
    index, window = timing.positions, timing.eligible
    matching = (facts.sources[index] & required) != 0
    fallback = allow_fallback & (facts.kind == 0) & ((facts.conditioned[facts.focus] & required) != 0)
    known_lower = facts.sources[facts.focus] == required
    qualified = window & matching
    permitted = (supplier.owner_count == 0) & jnp.any(qualified)
    permitted &= (fallback & immediate) | ~known_lower
    conditional = (jnp.sum(qualified) > 1) | fallback

    # Filtering this cyclic order keeps responses clockwise toward the receiver.
    # Preserve the lower focus as the final conditional fallback when allowed.
    order = (facts.target + 1 + jnp.arange(players)) % players
    cards = jnp.concatenate((facts.cards[index[order]], facts.cards[facts.focus][None]))
    use = jnp.concatenate((jnp.where(conditional, window, qualified)[order], fallback[None]))
    possible = (supplier.owner_count == 0) & jnp.any(window) & (immediate | ~known_lower)
    return Supplier(jnp.where(permitted, 3, 0), _candidates(cards, use), conditional,
        supplier.owner_count, jnp.bool_(False), permitted,
        supplier.possible_owners, jnp.bool_(False), possible)


def _clued_stages(facts, identities, active, saved):
    """Build original supplier stages and retain permitted Save refinements.

    Args:
        facts: Independent owner facts for one incoming clue.
        identities: Four bounded prerequisite identities in rank order.
        active: Stages required by this focus interpretation.
        saved: Whether this exact focus identity has an eligible named Save.

    Returns:
        Original windows, Save refinement, timing cutoffs and finesse certificates.
    """
    # Existing permissions remain the default. A saved focus can additionally
    # use a recipient deduction, followed by ordinary outside dependencies.
    original = _established(facts)
    # Old named permissions do not change as this colour advances. Calculate
    # their complete support once, then reuse it at each existing stage.
    retained = provenance.union(facts.roles[:, :3], axis=-1)
    retained = jnp.where(_contained(facts.support, retained), retained, 0)
    recipient = facts.owners == facts.target
    players = facts.required.size
    distances = connection_timing.turns_to_receiver(facts.owners, facts.target, players)
    # A visible blind response can still displace an inferred Play. Include
    # the receiver's fallback, but the giver can never answer their own clue.
    visible = provenance.union(jnp.where(facts.owners != facts.giver, facts.visible, 0), -1)

    def stage(carry, values):
        """Extend an ordinary prefix without borrowing a new response duty.

        Args:
            carry: Prefix validity, refinement, certificates and committed cards.
            values: Current prerequisite identity and whether it is needed.

        Returns:
            Updated prefix, original window, timing cutoff and temporary certificate.
        """
        # A missing or prompted predecessor cannot justify a later ordinary
        # extension. Previously established permissions still remain available.
        ordinary_prefix, refined, established_prefix, committed = carry
        identity, needed = values
        required = jnp.uint32(1) << identity.astype(jnp.uint32)
        playable = _stage_frontier(facts, identity)
        permission = _post_clue_permission(facts, playable)
        use = saved & ordinary_prefix & (recipient | refined)
        established = original | jnp.where(use, permission, jnp.uint32(0))
        supplier = _clued_supplier(facts, identity, established, committed)

        # Only a chosen recipient supplier can establish the extension. An
        # unrelated possible card cannot lend permission to another window.
        member = (supplier.candidates[:, None] == facts.cards) & (supplier.candidates[:, None] >= 0)
        # The owner nearest to the receiver leaves the shortest response window.
        # This minimum keeps every recorded owner in the timing requirement.
        cutoff = jnp.min(jnp.where(member, distances[None, :], players + 1))
        cutoff = jnp.where(cutoff <= players, cutoff, 0)
        # A new response cannot justify the next card's permission. Once the
        # prefix breaks, only actual stacks and earlier named duties can help.
        certified = _finesse_prerequisite(facts, identity, supplier, member,
            jnp.where(established_prefix, playable, facts.playable), retained)
        # A one-card window commits that original unless the later blind
        # decision can still replace it. Keep every ambiguous window intact.
        replaceable = supplier.inferred & (supplier.role == 1) & ~certified & ((visible & required) != 0)
        unique = (supplier.candidates[1] < 0) & ~supplier.conditional
        committed |= member[0] & needed & (supplier.role != 0) & unique & ~replaceable
        established_prefix &= ~needed | supplier.independent | certified
        newly_ordinary = use & recipient & ((permission & ~original & required) != 0)
        already_ordinary = jnp.any(member & ((original & required) != 0))
        refinement = jnp.any(member & newly_ordinary) & ~already_ordinary
        refined |= needed & (supplier.role == 1) & refinement
        ordinary_prefix &= ~needed | (supplier.role == 1)
        return (ordinary_prefix, refined, established_prefix, committed), (supplier, cutoff, certified)

    initial = (jnp.bool_(True), jnp.bool_(False), jnp.bool_(True), jnp.zeros_like(facts.gotten))
    (_, refined, _, _), (suppliers, cutoffs, certified) = jax.lax.scan(
        stage, initial, (identities, active), unroll=workers.parallel_tiles())
    return suppliers, refined, cutoffs, certified


def _ordinary_route_status(suppliers, active, saved, possible):
    """Keep original route eligibility beside a provisional blind replacement.

    Args:
        suppliers: Already selected ordinary suppliers before any replacement.
        active: Recorded prerequisite stages required by this focus.
        saved: Whether this focus identity has an eligible named Save.
        possible: Whether the focus rank remains above the public stack.

    Returns:
        Original complete-route and structural-possibility flags.
    """
    # A failed proposal restores these original ordinary possibilities.
    permitted = possible & (~saved | jnp.all(~active | (suppliers.role == 1)))
    valid = permitted & jnp.all(~active | (suppliers.role != 0))
    return valid, permitted & jnp.all(~active | suppliers.structural_possible)


def _lane(facts, identity, saved_masks):
    """Keep ordinary Prompt chains while admitting one new blind prerequisite.

    Args:
        facts: Original and conditioned facts for one observer.
        identity: One focus identity, or 25 for an unused lane.
        saved_masks: Eligible named Saves in this information scope.

    Returns:
        Bounded route retaining the original suppliers until admission succeeds.
    """
    # Rank stages have fixed capacity four; inactive stages never imply a duty.
    safe = jnp.minimum(identity, 24)
    color, rank = safe // 5, safe % 5
    ranks = facts.heights[color] + jnp.arange(4)
    active = ranks < rank
    identities = color * 5 + jnp.minimum(ranks, 4)
    saved = (saved_masks & (jnp.uint32(1) << safe.astype(jnp.uint32))) != 0
    suppliers, refined, cutoffs, certified = _clued_stages(facts, identities, active, saved)
    # Prompts may follow Prompts through all four ranks. A fresh Finesse needs
    # every other prerequisite independently established, including any reused
    # old Finesse. This also excludes new mixed and multiple-Finesse chains.
    unresolved = active & ~(suppliers.independent | certified)
    single_unresolved = jnp.sum(unresolved) == 1
    original = suppliers
    original_single = jnp.sum(active & ~suppliers.independent) == 1

    def complete(index, supplier):
        """Choose one supplier without displacing an eligible ordinary Prompt.

        Args:
            index: Original prerequisite position in the four-stage sequence.
            supplier: Existing clued supplier and its independent provenance.

        Returns:
            The selected supplier and whether a blind replacement was attempted.
        """
        # A hidden ordinary Prompt retains priority even without an identity
        # witness. Only a partial hidden Play may yield to a visible blind copy;
        # the clued search still owns eligibility and the giver's proof checks.
        giver_cutoff = connection_timing.turns_to_receiver(facts.giver, facts.target, facts.required.size)
        cutoff = jnp.where(index == 0, giver_cutoff, cutoffs[jnp.maximum(index - 1, 0)])
        fallback = (jnp.sum(active) == 1) | ((index > 0) & single_unresolved)
        blind = _blind_supplier(facts, identities[index], supplier, fallback, cutoff)
        present = blind.candidates[:, None] == facts.cards[None, :]
        visible = jnp.any(present & (facts.visible[None, :] == (jnp.uint32(1) << identities[index])))
        partial_play = supplier.inferred & (supplier.role == 1)
        replace = partial_play & single_unresolved & (blind.role != 0) & visible
        use_blind = unresolved[index] & (replace | ((supplier.role == 0) & single_unresolved))
        selected = jax.tree.map(lambda old, new: jnp.where(use_blind, new, old), supplier, blind)
        # Unknown sources cannot relax the existing one-new-blind-stage rule.
        possible = supplier.structural_possible | (single_unresolved & blind.structural_possible)
        return (selected._replace(structural_possible=possible | (selected.role != 0)),
                use_blind)

    suppliers, attempted = jax.vmap(complete)(jnp.arange(4), suppliers)
    valid = (identity < 25) & (rank >= facts.heights[color]) & jnp.all(~active | (suppliers.role != 0))
    giver_valid = jnp.all(~active | suppliers.giver_valid)
    masks = jnp.where(active, jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32)), 0)
    # Mark hidden Prompts provisionally. Ordered consumption later distinguishes
    # old useful originals from newly promised useful copies. A visible blind
    # replacement above has its own proof and clears this flag.
    assumed = active & suppliers.inferred & (suppliers.role == 2)
    possible = (identity < 25) & (rank >= facts.heights[color])
    ordinary_valid, ordinary_possible = _ordinary_route_status(
        original, active, saved, possible)
    possible &= jnp.all(~active | suppliers.structural_possible)
    proposed = active & attempted & ~original_single
    proposal_stage = jnp.where(jnp.any(proposed), jnp.argmax(proposed), -1)
    original_supplier = jax.tree.map(lambda value: value[jnp.maximum(proposal_stage, 0)], original)
    lane = Lane(safe.astype(jnp.int8), valid, giver_valid, masks,
                 jnp.where(active, suppliers.role, 0).astype(jnp.uint8),
                 jnp.where(active[:, None], suppliers.candidates, -1),
                 active & suppliers.conditional, assumed,
                 independent=active & suppliers.independent,
                 structural_possible=possible, refined=refined,
                 finesse_prerequisites=active & certified,
                 proposal_stage=proposal_stage, ordinary_supplier=original_supplier,
                 ordinary_valid=ordinary_valid, ordinary_possible=ordinary_possible)
    return lane


def _restore_finesse_proposal(lanes, rejected):
    """Leave ordinary suppliers untouched when a certificate proposal fails.

    Args:
        lanes: Original prefixes with at most one tentative blind replacement.
        rejected: Per-lane failures found by the existing admission checks.

    Returns:
        Routes with the original replaced supplier restored where necessary.
    """
    # Only the replaced stage needs saving: certificates have not changed the
    # other stages yet. Reuse its original geometry without selecting it again.
    restore = rejected & (lanes.proposal_stage >= 0)
    stage = restore[..., None] & (jnp.arange(4) == lanes.proposal_stage[..., None])
    original = lanes.ordinary_supplier
    return lanes._replace(
        valid=jnp.where(restore, lanes.ordinary_valid, lanes.valid),
        giver_valid=lanes.giver_valid & (~restore | original.giver_valid),
        roles=jnp.where(stage, original.role[..., None].astype(lanes.roles.dtype), lanes.roles),
        candidates=jnp.where(stage[..., None], original.candidates[..., None, :], lanes.candidates),
        conditional=jnp.where(stage, original.conditional[..., None], lanes.conditional),
        assumed=jnp.where(stage, (original.inferred & (original.role == 2))[..., None], lanes.assumed),
        independent=jnp.where(stage, original.independent[..., None], lanes.independent),
        structural_possible=jnp.where(restore, lanes.ordinary_possible, lanes.structural_possible),
        proposal_stage=jnp.where(restore, -1, lanes.proposal_stage))


def _normalize_finesse_prerequisites(lanes):
    """Apply temporary certificates only to connections with a new finesse.

    Args:
        lanes: Routes retaining their original selected candidates and evidence.

    Returns:
        Routes whose certified dependencies need no new Prompt response.
    """
    # Ordinary routes keep their original roles. Only a new finesse and its
    # matching lower reading consume the temporary prerequisite certificates.
    connected = lanes.valid & jnp.any(lanes.roles == 3, axis=-1)
    use = connected[..., None] & lanes.finesse_prerequisites
    return lanes._replace(roles=jnp.where(use, jnp.uint8(1), lanes.roles),
                          assumed=lanes.assumed & ~use,
                          independent=lanes.independent | use)


def _lower_fallback(facts, lanes):
    """Match original prefixes and prepare delayed links without admitting them.

    Args:
        facts: Original focus card ID and candidate identity domain.
        lanes: Five complete independently generated focus routes.

    Returns:
        Immediate fallback routes and matching sources for delayed attachments.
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
        """Copy the common fallback window only when every alternative agrees.

        Args:
            lane: Original lower reading with its established prerequisite prefix.

        Returns:
            Immediate fallback geometry and original matching delayed sources.
        """
        # The lower reading keeps every established predecessor. Its next slot
        # must match the higher reading's blind rank and original response order.
        bit = jnp.uint32(1) << lane.identity.astype(jnp.uint32)
        length = jnp.sum(lane.roles != 0)
        slot = jnp.minimum(length, 3)
        windows = lanes.candidates[:, slot]
        matching = lanes.valid & (lanes.roles[:, slot] == 3) & (lanes.masks[:, slot] == bit)
        matching &= jnp.any(windows == focus, axis=-1)
        candidates = windows[jnp.argmax(matching)]
        same = (lanes.masks == lane.masks) & (lanes.roles == lane.roles)
        same &= (lanes.conditional == lane.conditional) & (lanes.assumed == lane.assumed)
        same &= (lanes.independent == lane.independent)
        same &= jnp.all(lanes.candidates == lane.candidates, axis=-1)
        prefix = jnp.all((jnp.arange(4) >= length) | same, axis=-1)
        agree = jnp.all(~matching | (prefix & jnp.all(windows == candidates, axis=-1)))
        ordinary = jnp.all((lane.roles == 0) | ((lane.roles == 1) & lane.independent)
                           | lane.finesse_prerequisites)
        use = lane.valid & ordinary & (length < 4) & jnp.any(matching) & agree
        # Keep the immediate fallback unchanged. Delayed lower readings retain
        # their ordinary qualification until a matched higher reading survives.
        append = use & (length == 0) & (jnp.arange(4) == slot)
        linked = lane._replace(
            masks=jnp.where(append, bit, lane.masks),
            roles=jnp.where(append, jnp.uint8(3), lane.roles),
            candidates=jnp.where(append[:, None], candidates, lane.candidates),
            conditional=lane.conditional | append)
        return linked, matching & use & (length > 0)

    lanes, delayed = jax.vmap(attach)(lanes)
    return lanes, delayed


def _attach_delayed_fallback(lanes, matching):
    """Attach only delayed windows backed by a surviving higher interpretation.

    Args:
        lanes: Routes after the existing safety and qualification calculations.
        matching: Original shared-prefix matches from lower to higher readings.

    Returns:
        Routes with admitted delayed windows and unchanged qualification flags.
    """
    # Original lower meanings went through ordinary qualification unchanged.
    # Reuse a surviving higher's already checked geometry; do not infer again.
    def attach(lane, sources):
        """Copy a certified shared prefix and its terminal lower response.

        Args:
            lane: The qualified original lower reading.
            sources: Higher readings with matching original prefix and window.

        Returns:
            The lower reading with surviving response geometry, or unchanged.
        """
        # Every original match agreed on the same window. Departing sources
        # cannot lend an attachment after safety or qualification rejects them.
        surviving = sources & lanes.valid & jnp.any(lanes.roles == 3, axis=-1)
        source = jnp.argmax(surviving)
        use = lane.valid & jnp.any(surviving)
        through_response = jnp.arange(4) <= jnp.sum(lane.roles != 0)
        copy = use & through_response
        return lane._replace(
            masks=jnp.where(copy, lanes.masks[source], lane.masks),
            roles=jnp.where(copy, lanes.roles[source], lane.roles),
            candidates=jnp.where(copy[:, None], lanes.candidates[source], lane.candidates),
            conditional=jnp.where(copy, lanes.conditional[source], lane.conditional),
            assumed=jnp.where(copy, lanes.assumed[source], lane.assumed),
            independent=jnp.where(copy, lanes.independent[source], lane.independent),
            wait_masks=jnp.where(copy[:, None], lanes.wait_masks[source], lane.wait_masks))

    return jax.vmap(attach)(lanes, matching)


def _completion_condition(facts, identity):
    """Recognize a complete stack whose side cards promise no additional rank.

    Args:
        facts: Original useful witnesses and conditioned side possibilities.
        identity: Focus identity of one route.

    Returns:
        Whether these side cards add no promise beyond this completed colour.
    """
    # Existing independently accounted ranks need no new promise from a side card.
    color, rank = identity // 5, identity % 5
    reserved = ((jnp.uint32(1) << (rank + 1)) - 1) << (5 * color)
    witness = _witness(facts, jnp.uint32((1 << 25) - 1))
    known = facts.gotten & ~facts.conditions & _singleton(witness)
    accounted = provenance.union(jnp.where(known, witness, 0), 0)
    remaining = jnp.uint32((1 << 25) - 1) & ~facts.dead & ~accounted
    exhausted_color = (remaining & (jnp.uint32(31) << (5 * color)) & ~reserved) == 0
    side = facts.touched & (jnp.arange(facts.cards.size) != facts.focus)
    additional = facts.conditioned & ~facts.dead & ~facts.duplicate & ~reserved
    return exhausted_color & jnp.any(side) & jnp.all(~side | (additional == 0))


def _completed(lanes, condition):
    """Apply the existing complete-stack exemption only to recognized routes.

    Args:
        lanes: Current route geometry and original recognition certificates.
        condition: Previously calculated complete-stack side-card condition.

    Returns:
        Routes eligible to reuse the complete-stack side exemption.
    """
    # A rejected proposal may restore an ordinary route. Its eligibility changes,
    # but the same public side-card condition needs no second calculation.
    return condition & lanes.valid & lanes.giver_valid & jnp.any(lanes.roles != 0, axis=-1)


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
    # Direct callers can supply counts. Prepared clues already name all
    # original useful promises in one membership word.
    if facts.counts.shape[-1] == 1:
        counted = facts.counts[0]
    else:
        bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
        counted = provenance.union(jnp.where(facts.counts > 0, bits, jnp.uint32(0)), 0)
    existing = (lane.masks & counted) != 0
    repeated = jnp.sum(new[None, :] & (lane.masks[:, None] == lane.masks[None, :]), axis=-1) > 1
    side = facts.touched & eligible & ~facts.known_side
    # A newly touched side spends the prerequisite only when independent
    # evidence identifies it; a hidden possibility alone makes no such promise.
    side_sources = _witness(facts, facts.restriction)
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


def _prefix_inputs(facts, lane):
    """Prepare the existing original readers before ordered prefix consumption.

    Args:
        facts: Current card IDs, original permissions and conditioned identities.
        lane: One proposed connection with the original candidate windows.

    Returns:
        One bit per held candidate, its Prompt and ordinary eligibility inputs,
        and the current positions already carrying useful-copy guarantees.
    """
    # Each physical original has a unique current slot. Repeated attempts at
    # the same original share its bit and an absent card consumes no position.
    lookup = record_geometry.current_positions(facts.cards)
    located = lookup[jnp.maximum(lane.candidates, 0)]
    present = (lane.candidates >= 0) & (located > 0)
    indices = jnp.maximum(located - 1, 0)
    bits = jnp.uint32(1) << jnp.arange(facts.cards.size, dtype=jnp.uint32)
    slots = jnp.where(present, bits[indices], 0)

    # A giver keeps its original knowledge during an ordinary response. The
    # Prompt rule reads the conditioned source at exactly the same position.
    restored = jnp.where(facts.owners == facts.giver, facts.support,
                         jnp.where(facts.owners == facts.target,
                                   facts.conditioned, facts.conditioned_sources))
    ordinary = (restored[indices] & lane.masks[:, None]) != 0
    promised = provenance.union(jnp.where(facts.useful_copy_guaranteed, bits, 0), 0)
    return (slots, facts.conditioned_sources[indices], ordinary), promised


def _prompt_prefix(candidates, required, consumed, unavailable, outside):
    """Check the ordered replies and retain the first ordinary alternative.

    Args:
        candidates: Current positions, Prompt words and ordinary eligibility.
        required: Identity bit for the current prerequisite.
        consumed: Current positions used by earlier stages.
        unavailable: Public Trash and completed ranks of the earlier prefix.
        outside: Independently established outside source ranks.

    Returns:
        Original Prompt consumption, completed ranks, safety, per-attempt
        waits and the first eligible ordinary response, if any.
    """
    # The first ordinary response depends only on earlier stages. A Prompt
    # must also respect its own previous attempts, including repeated cards.
    def attempt(carry, candidate):
        """Check one original card against both existing response rules.

        Args:
            carry: Used cards, match, completed ranks, safety and ordinary reply.
            candidate: Current slot bit, Prompt identity word and ordinary fit.

        Returns:
            Updated responses and any outside wait needed for this attempt.
        """
        # Keep these two outcomes separate until the role is known.
        used, matched, completed, safe, first = carry
        slot, actual, ordinary = candidate
        choose = (first == 0) & ordinary & ((consumed & slot) == 0)
        first = jnp.where(choose, slot, first)
        active = (slot != 0) & ((used & slot) == 0) & ~matched
        permitted, _, waiting = prompt_waits.admit(
            actual, required, _next_playable(completed), outside)
        correct = (actual & required) != 0
        harmless = (permitted & ~required) != 0
        safe &= ~active | correct | harmless
        used |= jnp.where(active, slot, 0)

        # Only a certain incidental play advances its colour for later attempts.
        advances = active & ~correct & harmless & _singleton(actual)
        future = actual | prompt_waits.completed_prefix(waiting)
        completed |= jnp.where(advances, future, jnp.uint32(0))
        matched |= active & correct
        return (used, matched, completed, safe, first), jnp.where(active, waiting, 0)

    initial = consumed, jnp.bool_(False), unavailable, jnp.bool_(True), jnp.uint32(0)
    final, waiting = jax.lax.scan(
        attempt, initial, candidates, unroll=workers.parallel_tiles())
    used, matched, completed, safe, first = final
    return used, completed, matched & safe, waiting, first


def _prefix_safe(facts, lane, outside):
    """Preserve ordered attempts while consuming each original supplier once.

    Args:
        facts: Original giver and conditioned recipient scopes.
        lane: Complete candidate route with at most four rank stages.
        outside: Shared word of independently established outside source ranks.

    Returns:
        Route safety, new useful-copy flags and original outside wait words.
    """
    # The current hand stays fixed through every stage of this admission.
    candidates, promised = _prefix_inputs(facts, lane)

    def stage(carry, values):
        """Check one rank before making it available to the next stage.

        Args:
            carry: Consumed originals, unavailable ranks and safety so far.
            values: Required rank, role, response window and proposed promise.

        Returns:
            Updated carry, new promise flag and outside waits for this rank.
        """
        # Each stage sees exactly the cards left by the preceding stages.
        consumed, unavailable, safe = carry
        required, role, window, assumed = values
        prompt_used, prompt_ranks, prompt_safe, waiting, first = _prompt_prefix(
            window, required, consumed, unavailable, outside)

        # Every original attempted in this Prompt needs an old guarantee to
        # let the stage reuse its existing useful-copy promise.
        used = prompt_used & ~consumed
        already_promised = prompt_safe & (used != 0) & ((used & ~promised) == 0)
        is_prompt = role == 2
        consumed = jnp.where(is_prompt, prompt_used, consumed | first)
        unavailable = jnp.where(is_prompt, prompt_ranks, unavailable)
        stage_safe = jnp.where(is_prompt, prompt_safe, (role != 1) | (first != 0))
        safe &= (role == 0) | stage_safe
        return (consumed, unavailable | required, safe), (
            assumed & ~already_promised, jnp.where(is_prompt, waiting, 0))

    # Try certificates inside this same traversal. The stored ordinary roles
    # remain intact until the complete proposed connection passes.
    initial = jnp.uint32(0), facts.dead, jnp.bool_(True)
    assumed = jnp.broadcast_to(lane.assumed, lane.roles.shape)
    certified = (lane.proposal_stage >= 0) & lane.finesse_prerequisites
    roles = jnp.where(certified, jnp.uint8(1), lane.roles)
    values = (lane.masks, roles, candidates, assumed)
    (_, _, safe), (assumed, waiting) = jax.lax.scan(
        stage, initial, values, unroll=workers.parallel_tiles())
    return safe, assumed, waiting


def _admit_safe_routes(facts, lanes, bits):
    """Commit certificate proposals through the existing safety traversal.

    Args:
        facts: Original observer-safe clue facts.
        lanes: Ordinary windows with temporary proposed blind replacements.
        bits: Packed focus identities for these same routes.

    Returns:
        Admitted routes, unsafe evidence and complete-stack eligibility.
    """
    # Reject an unavailable blind promise before consuming any prefix. The
    # original ordinary route then receives precisely its original safety check.
    condition = jax.vmap(_completion_condition, in_axes=(None, 0))(facts, lanes.identity)
    completed = _completed(lanes, condition)
    stage_safe = jax.vmap(_stage_safe, in_axes=(None, 0, 0))(facts, lanes, completed)
    rejected = (lanes.proposal_stage >= 0) & (~stage_safe | ~lanes.valid)
    lanes = _restore_finesse_proposal(lanes, rejected)
    stage_safe |= rejected
    outside = provenance.union(facts.wait_sources, 0)
    prefix_safe, assumed, waiting = jax.vmap(_prefix_safe, in_axes=(None, 0, None))(
        facts, lanes, outside)

    # Certified Direct stages consume a subset of the original Prompt attempts;
    # the replacement blind card consumes no clued original. A failed proposed
    # prefix therefore cannot have displaced a safe complete ordinary prefix.
    lanes = _restore_finesse_proposal(lanes, ~prefix_safe)
    safe = stage_safe & prefix_safe
    unsafe = provenance.union(jnp.where(lanes.valid & ~safe, bits, 0), 0)
    completed = _completed(lanes, condition)
    lanes = lanes._replace(valid=lanes.valid & safe, assumed=assumed, wait_masks=waiting)
    lanes = _normalize_finesse_prerequisites(lanes)
    # Admission has finished with these certificates and the original backup.
    # Keep them out of subsequent qualification branches and worker outputs.
    empty = jnp.zeros_like(lanes.valid)
    lanes = lanes._replace(finesse_prerequisites=empty,
        proposal_stage=jnp.full_like(lanes.proposal_stage, -1),
        ordinary_supplier=None, ordinary_valid=empty, ordinary_possible=empty)
    return lanes, unsafe, completed


def _established_focus_masks(facts, lanes, bits):
    """Identify ordinary connections that exclude a recipient's Save reading.

    Args:
        facts: Original permissions and actual-clue-conditioned owner knowledge.
        lanes: Surviving connections after safety and qualification.
        bits: Packed focus identities for those same connections.

    Returns:
        Newly resolved focus identities with independently matched prerequisites.
    """
    # Seeing another player's card can certify a possible connection without
    # telling that player its colour. Their own sources need an owner witness.
    known = identity_witness.witnessed(
        facts.conditioned, jnp.bool_(False), facts.dead, facts.useful_copy_guaranteed)
    matching = (facts.owners != facts.target) | ((known & lanes.masks[..., None]) != 0)
    # The same original must supply both certificates; two alternative copies
    # cannot lend each other independence and a matching identity.
    matching &= ~facts.conditions
    member = (lanes.candidates[..., None] == facts.cards) & (lanes.candidates[..., None] >= 0)
    matched = jnp.any(member & matching[..., None, :], axis=(-1, -2))

    # Keep the existing actor certificate too. Only a newly resolved recipient
    # dependency displaces its Save; old ordinary overlaps remain unchanged.
    ordinary = (lanes.roles == 1) & lanes.independent & matched
    established = jnp.all((lanes.masks == 0) | ordinary, axis=-1)
    established &= lanes.valid & lanes.evidence_allowed & lanes.refined
    return provenance.union(jnp.where(established, bits, 0), 0)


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
    if workers.parallel_tiles():
        allowed = facts.domain & jnp.uint32(hsm_types.FULL_IDENTITY_MASK)
        selected = _first_five(allowed, 25)
    else:
        identities = jnp.arange(25, dtype=jnp.int32)
        allowed = (facts.domain & (jnp.uint32(1) << identities)) != 0
        selected = jnp.sort(jnp.where(allowed, identities, 25))[:5]
    lanes = jax.vmap(_lane, in_axes=(None, 0, None))(facts, selected, saved_masks)
    bits = jnp.uint32(1) << lanes.identity.astype(jnp.uint32)

    # A saved focus needs no new response. Keep existing Play dependencies,
    # but never retain a missing prerequisite as an unresolved instruction.
    existing = jnp.all((lanes.masks == 0) | (lanes.roles == 1), axis=-1)
    permitted = ((saved_masks & bits) == 0) | existing
    lanes = lanes._replace(valid=lanes.valid & permitted,
                          structural_possible=lanes.structural_possible & permitted)

    lanes, delayed = _lower_fallback(facts, lanes)
    lanes, unsafe, completed = _admit_safe_routes(facts, lanes, bits)
    return _qualify(facts, lanes, saved_masks, bits, unsafe, completed, delayed)


def _qualify(facts, lanes, saved_masks, bits, unsafe, completed, delayed):
    """Finish admitted routes with the existing cross-reading qualification.

    Args:
        facts: Current clue and observer evidence.
        lanes: Original admitted route geometry and permission fields.
        saved_masks: Independent Save meanings.
        bits: Original focus identity bits in ascending order.
        unsafe: Original failed proposal evidence.
        completed: Routes satisfying the complete-stack exemption.
        delayed: Shared lower-focus readings awaiting qualification.

    Returns:
        Final lanes, recognized, unsafe, completed, unresolved and established masks.
    """
    # No delayed fallback may enter until its original source survives.
    lanes = connection_qualification.qualify(facts, lanes, saved_masks)
    lanes = _attach_delayed_fallback(lanes, delayed)
    evidence = lanes.valid & lanes.evidence_allowed
    recognized = provenance.union(jnp.where(evidence & lanes.giver_valid, bits, 0), 0)
    completed_mask = provenance.union(jnp.where(evidence & completed, bits, 0), 0)
    # Missing geometry is not proof that another player has no interpretation.
    # Preserve only readings the original bounded construction could support.
    unresolved = provenance.union(jnp.where(lanes.structural_possible & ~lanes.valid, bits, 0), 0)
    established = _established_focus_masks(facts, lanes, bits)
    return lanes, recognized, unsafe, completed_mask, unresolved, established


def build(inputs, saved_masks=None, *, active=None):
    """Run bounded observer jobs and construct immutable original route records.

    Args:
        inputs: Inputs fields beginning with game and observer axes.
        saved_masks: Admitted Save words, or no Save alternatives when omitted.
        active: Optional game mask for training rows with a physical clue.

    Returns:
        Original PlayRoutes and compact masks for the shared clue classifier.
    """
    # Tile observers as homogeneous jobs; different games never share a frame.
    shape = inputs.domain.shape
    # Native callers without outside evidence keep the original strict prefix.
    inputs = inputs._replace(
        wait_sources=(jnp.zeros_like(inputs.cards, jnp.uint32)
                      if inputs.wait_sources is None else inputs.wait_sources),
        wait_proof=(jnp.zeros(inputs.cards.shape + (2,), jnp.uint32)
                    if inputs.wait_proof is None else inputs.wait_proof))
    if saved_masks is None:
        saved_masks = jnp.zeros(shape, jnp.uint32)
    queued = [value.reshape((-1,) + value.shape[2:]) for value in inputs]
    # The compiled lanes use five named readers and four cards per hand.
    # A prospective clue can also ask for just its giver's interpretation.
    if (workers.parallel_tiles() and (shape[0] == 1 or shape[0] > 128) and shape[1] in (1, 5)
            and inputs.cards.shape[-1] == 20 and inputs.required.shape[-1] == 5):
        from . import meaning_kernel

        result = meaning_kernel.build(Inputs(*queued), saved_masks.reshape(-1), active)
    else:
        result = workers.map_jobs(_build_observer, saved_masks.reshape(-1), *queued)

    def restore(value):
        """Restore the original game and observer coordinates after the tile."""
        # Only fixed local route arrays leave the worker workspace.
        return value.reshape(shape + value.shape[1:])

    lanes, recognized, unsafe, completed, unresolved, established = jax.tree.map(restore, result)
    routes = records.make_play_routes(lanes.identity, lanes.valid, lanes.masks,
        lanes.roles, lanes.candidates, lanes.conditional,
        evidence_allowed=lanes.evidence_allowed, wait_masks=lanes.wait_masks)
    masks = provenance.union(jnp.where(lanes.valid,
                                      jnp.uint32(1) << lanes.identity.astype(jnp.uint32), 0), -1)
    waiting = _retained_waits(inputs, lanes)
    return Result(routes, masks, recognized, unsafe, completed, unresolved, established, waiting)


def _retained_waits(inputs, lanes):
    """Keep only outside originals used by surviving Prompt interpretations.

    Args:
        inputs: Original eligible supplier identities and evidence.
        lanes: Admitted original routes with per-attempt wait words.

    Returns:
        One shared source ledger and the original attempts that require it.
    """
    # Irrelevant cards carry no promise, while every relevant original copy
    # remains available without choosing among alternative suppliers.
    required = jnp.where(lanes.valid[..., None, None], lanes.wait_masks, 0)
    used = provenance.union(required, (-3, -2, -1))
    relevant = (inputs.wait_sources & prompt_waits.completed_prefix(used)[..., None]) != 0
    return hsm_types.PromptWaits(
        jnp.where(relevant, inputs.cards, -1).astype(jnp.int8),
        jnp.where(relevant, inputs.wait_sources, 0),
        jnp.where(relevant[..., None], inputs.wait_proof, 0),
        required)
