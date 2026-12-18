# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Build bounded original supplier chains without multiplying interpretations."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import connection_ballots, connection_qualification, connection_timing
from . import hsm_types, identity_witness
from . import prompt_waits, provenance, record_geometry, records, workers
from .connection_ballots import Supplier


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


def _votes(facts, identity, original, table):
    """Read the twenty original positions once per prerequisite identity.

    Args:
        facts: Immutable support and source facts for one observer.
        identity: Prerequisite identity at this stage.
        original: Permissions established before the new clue.
        table: Positions, owners and conditions that outlive every stage.

    Returns:
        Card membership words for all the tests that can affect the prefix.
    """
    # The frontier can only move between two known states. Record both
    # certificates now so that no later decision needs to reread a hand.
    required = jnp.uint32(1) << identity.astype(jnp.uint32)
    frontier = _stage_frontier(facts, identity)
    complete = provenance.union(facts.roles[:, :3], axis=-1)
    complete = jnp.where(_contained(facts.support, complete), complete, 0)
    ordinary = _ordinary_permission(facts, facts.support, facts.playable)
    future = _ordinary_permission(facts, facts.support, frontier)
    protected = facts.gotten & (jnp.arange(facts.cards.size) != facts.focus)
    eligible = jnp.where(protected, facts.support & facts.restriction, 0)

    # A hidden supplier must still be compatible with the original source.
    # Only the giver needs to witness that compatibility independently.
    independent = _independent_witness(facts)
    giver = facts.owners == facts.giver
    compatible = jnp.where(giver | (facts.owners == facts.target),
                           facts.conditioned, facts.conditioned_sources)
    compatible &= jnp.where(giver, independent, ~jnp.uint32(0))
    tests = (
        eligible, facts.sources, _witness(facts, facts.restriction), independent,
        connection_qualification.current_finesse_masks(facts), original,
        _post_clue_permission(facts, frontier), facts.roles[:, 0] | facts.roles[:, 2],
        compatible, jnp.where(facts.gotten, ordinary | complete, 0),
        jnp.where(facts.gotten, future | complete, 0))
    votes = connection_ballots.pack(*((mask & required) != 0 for mask in tests))
    collective = jnp.where((facts.required[facts.giver] & required) != 0,
                           table.seats[facts.giver], jnp.uint32(0))
    visible = provenance.union(jnp.where(giver, 0, facts.visible), -1)
    return connection_ballots.Votes(*votes, collective, (visible & required) != 0)


def _clued_supplier(facts, identity, established, committed=False):
    """Resolve a single original window through the same packed hand votes."""
    # Standalone component checks supply the established permission directly.
    table = connection_ballots.prepare(facts)
    votes = _votes(facts, identity, established, table)
    withheld, = connection_ballots.pack(jnp.broadcast_to(committed, facts.cards.shape))
    hand = facts.cards.size // facts.required.size
    supplier = connection_ballots.choose(table, votes, votes.original, withheld, hand)
    return connection_ballots.expand(table, facts.cards, supplier)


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
    """Record all four original windows before advancing their shared prefix."""
    # Every test here depends only on the original cards and one rank.
    # The ordered step receives one word per answer without any card axes.
    table = connection_ballots.prepare(facts)
    votes = jax.vmap(_votes, (None, 0, None, None))(
        facts, identities, _established(facts), table)
    return connection_ballots.stages(facts, table, votes, active, saved)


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
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    # Pack earlier useful-copy promises once instead of expanding every stage
    # against every identity. Any overlap still spends an existing promise.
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
    # Native callers without outside evidence keep the original strict prefix.
    inputs = inputs._replace(
        wait_sources=(jnp.zeros_like(inputs.cards, jnp.uint32)
                      if inputs.wait_sources is None else inputs.wait_sources),
        wait_proof=(jnp.zeros(inputs.cards.shape + (2,), jnp.uint32)
                    if inputs.wait_proof is None else inputs.wait_proof))
    if saved_masks is None:
        saved_masks = jnp.zeros(shape, jnp.uint32)
    queued = [value.reshape((-1,) + value.shape[2:]) for value in inputs]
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
