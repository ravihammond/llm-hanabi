"""Vote on ordinary and blind suppliers in one GPU program per identity."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from . import pallas_backend
from . import admission_kernel, connection_rules, duplicates, hsm_types, identity_witness
from .matching_kernel import union


class _Table(NamedTuple):
    """Keep a clue's original actors and public facts beside its card votes."""

    observer: jax.Array
    giver: jax.Array
    target: jax.Array
    focus: jax.Array
    kind: jax.Array
    playable: jax.Array
    dead: jax.Array
    collective: jax.Array


class _Cards(NamedTuple):
    """Describe the original twenty positions in a padded register vector."""

    ids: jax.Array
    owners: jax.Array
    slots: jax.Array
    support: jax.Array
    conditioned: jax.Array
    sources: jax.Array
    actual: jax.Array
    visible: jax.Array
    gotten: jax.Array
    good: jax.Array
    ready: jax.Array
    conditional: jax.Array
    strong: jax.Array
    restriction: jax.Array
    original: jax.Array
    retained: jax.Array
    complete: jax.Array
    witness: jax.Array
    independent: jax.Array
    finesse: jax.Array
    waiting: jax.Array


class _Vote(NamedTuple):
    """Keep each candidate's membership separate from the giver's proof."""

    role: jax.Array
    members: jax.Array
    independent: jax.Array
    valid: jax.Array
    inferred: jax.Array
    possible: jax.Array
    count: jax.Array


class _Prefix(NamedTuple):
    """Carry the original four-rank evidence and its committed positions."""

    ordinary: jax.Array
    refined: jax.Array
    established: jax.Array
    committed: jax.Array
    flags: jax.Array
    candidates: jax.Array
    cutoffs: jax.Array


def _bit(index):
    """Encode one position in a single membership word."""
    # Candidate positions are below twenty and original identities below 25.
    return jnp.uint32(1) << index.astype(jnp.uint32)


def _count(word):
    """Count set bits without expanding their original candidate positions."""
    # The pinned Triton population-count operation uses a signed operand.
    return jax.lax.population_count(word.astype(jnp.int32))


def _any(flags):
    """Read a single Boolean vote from all actual hand positions."""
    # Padding never qualifies for a real seat.
    return union(flags.astype(jnp.uint32), 0) != 0


def _owners(cards, membership):
    """Represent eligible seats by one bit per original hand."""
    # Multiple originals in the same hand give only one owner vote.
    return union(jnp.where(membership, _bit(cards.owners), 0), 0)


def _table(facts, row):
    """Read the public and observer channels of this original clue."""
    # The giver's collective evidence can only cover its own protected hand.
    giver = facts.giver[row].astype(jnp.int32)
    return _Table(facts.observer[row].astype(jnp.int32), giver,
                  facts.target[row].astype(jnp.int32), facts.focus[row].astype(jnp.int32),
                  facts.kind[row], facts.playable[row], facts.dead[row],
                  facts.required[row, giver])


def _cards(facts, row, table):
    """Resolve all independent card permissions once for this interpretation.

    Args:
        facts: Physical and conditioned observer inputs.
        row: Current flattened observer.
        table: Current public playable ranks, Trash and actor seats.

    Returns:
        Immutable position facts shared by the four stage decisions.
    """
    # Padded positions reuse safe addresses but have neither a card nor votes.
    slots = jnp.arange(32)
    position = jnp.minimum(slots, 19)
    valid = slots < 20
    ids = jnp.where(valid & (facts.cards[row, position] >= 0), position, -1)
    owners = position // 4
    support = facts.support[row, position]
    sources = facts.sources[row, position]
    limit = facts.restriction[row, position]
    strong = facts.useful_copy_guaranteed[row, position]
    conditions = facts.conditions[row, position]
    good = facts.good[row, position]
    ready = facts.ready[row, position, 0]
    named = facts.roles[row, position, 2]
    retained = facts.roles[row, position, 0] | named
    entire = retained | facts.roles[row, position, 1]
    complete = jnp.where(connection_rules._contained(support, entire), entire, 0)

    # Original permissions are evaluated before the hypothetical connection.
    contains = connection_rules._contained
    ordinary = contains(support, table.playable) | contains(good, table.playable)
    ordinary |= (ready != 0) & contains(support & ~table.dead, table.playable)
    original = jnp.where(ordinary, support, jnp.where(contains(support, retained), retained, 0))
    visible = (owners != table.observer) & (owners != table.giver)
    witness = identity_witness.witnessed(sources & limit, visible, table.dead, strong)
    own = identity_witness.witnessed(sources, visible, table.dead, strong)
    independent = jnp.where(owners == table.giver, own, witness)
    finesse = jnp.where(conditions, 0, named & table.playable)
    return _Cards(ids, owners, slots, support, facts.conditioned[row, position],
                  sources, facts.conditioned_sources[row, position],
                  jnp.where(valid, facts.visible[row, position], 0),
                  valid & facts.gotten[row, position], good, ready, conditions, strong,
                  limit, original, retained, complete, witness, independent, finesse,
                  named != 0)


def _fallback(table, cards, required, permission, eligible):
    """Read retained hidden meanings without granting an independent proof.

    Args:
        table: This observer, giver and receiver.
        cards: Frozen position facts.
        required: Requested prerequisite identity.
        permission: Ordinary permission at this frontier.
        eligible: Original protected candidates after any earlier commitment.

    Returns:
        Retained candidate positions, unique owner status and inferred flag.
    """
    # A hidden Prompt survives when no established alternative can replace it.
    own = cards.owners == table.observer
    giver = cards.owners == table.giver
    target = cards.owners == table.target
    domain = jnp.where(giver | target, cards.conditioned, cards.actual)
    possible = eligible & ((domain & required) != 0)
    possible &= ~giver | ((cards.independent & required) != 0)
    useful = possible & own & cards.strong & ((cards.retained & required) == 0)
    preserve = _any(useful) & (table.observer != table.giver)
    hidden = target | (own & ~preserve)
    established = (permission & required) != 0
    choices = possible & (established | (hidden & ((cards.retained & required) != 0)))
    owners = _owners(cards, choices)
    first = owners & (jnp.uint32(0) - owners)
    members = choices & ((_bit(cards.owners) & first) != 0)
    unique = duplicates.singleton(owners)
    inferred = unique & (first == _bit(table.observer)) & (table.observer != table.target)
    inferred &= (table.observer != table.giver) & ~_any(choices & established)
    return members, unique, inferred


def _choose(table, cards, required, permission, committed):
    """Choose shared old Plays, a unique supplier or a compatible hypothesis.

    Args:
        table: Unchanged seats and giver evidence.
        cards: Current position and source facts.
        required: Identity at this rank.
        permission: Current established permissions.
        committed: Positions already spent on an earlier unique response.

    Returns:
        Original clued supplier including all potentially competing owners.
    """
    # An earlier commitment is displaced only by an actual remaining source.
    eligible = cards.gotten & (cards.slots != table.focus)
    eligible &= (cards.support & cards.restriction & required) != 0
    replacement = _any(eligible & ~committed & ((cards.sources & required) != 0))
    eligible &= ~replacement | ~committed
    possible = _owners(cards, eligible)
    collective = jnp.where((table.collective & required) != 0, _bit(table.giver), 0)
    proven = _owners(cards, eligible & ((cards.witness & required) != 0))
    proven |= collective & possible
    witness = eligible & ((cards.independent & required) != 0)
    old = eligible & ((permission & required) != 0)
    old |= witness & ((cards.finesse & required) != 0)
    guaranteed = old & witness
    ordinary = (~collective & _owners(cards, guaranteed))
    ordinary |= collective & ~_owners(cards, eligible & ~old)
    ordinary &= proven
    preferred = jnp.where(ordinary != 0, ordinary, proven)
    selected = (_bit(cards.owners) & preferred) != 0
    copies = guaranteed & selected
    shared = (_count(_owners(cards, copies)) > 1) & (jnp.sum(copies.astype(jnp.int32)) <= 4)
    direct = duplicates.singleton(preferred)
    basis = selected & jnp.where((preferred & collective) != 0, eligible, guaranteed)
    independent = (ordinary != 0) & ~_any(basis & cards.conditional)
    independent = jnp.where(shared, _any(copies & ~cards.conditional), direct & independent)

    # A compatible hidden reading has lower priority than any proven owner.
    own = cards.owners == table.observer
    fallback, unique, inferred = _fallback(table, cards, required, permission, eligible)
    play = _any(old & own)
    infer = (table.observer != table.giver) & _any(eligible & own) & (proven == 0)
    infer &= play | ~unique
    alternative = jnp.where(infer, own & jnp.where(play, old, eligible), fallback)
    chosen = selected & jnp.where(ordinary != 0, old, eligible)
    members = jnp.where(shared, copies, jnp.where(direct, chosen, alternative))
    role = jnp.where(infer, 2 - play.astype(jnp.int32), unique.astype(jnp.int32))
    role = jnp.where(direct, 2 - (ordinary != 0).astype(jnp.int32), role)
    return _Vote(jnp.where(shared, 1, role), members, independent,
                 shared | direct | infer, ~shared & ~direct & (infer | inferred),
                 possible, _count(proven))


def _responses(table, cards, members, offsets, required):
    """Keep all immutable response facts beside the chosen positions.

    Args:
        table: This observer's original seats and already completed ranks.
        cards: Remaining positions and their known and conditioned facts.
        members: Selected ordinary or blind response positions.
        offsets: Zero-based ordinal of each response within its stage.
        required: Identity requested by that stage.

    Returns:
        Four ordered positions, each with an ordinary eligibility bit, plus
        three votes about the original promises and Save permission.
    """
    # An ordinary window is one hand or up to four shared copies. A blind
    # window offers at most three other hands and the original focus.
    target = cards.owners == table.target
    other = jnp.where(target, cards.conditioned, cards.actual)
    restored = jnp.where(cards.owners == table.giver, cards.support, other)
    available = (restored & required) != 0
    label = (cards.ids + 1).astype(jnp.uint32)
    label |= available.astype(jnp.uint32) << jnp.uint32(5)
    packed = label << (offsets * 6).astype(jnp.uint32)

    # Every accepted prefix retains the exact same masks and ordered slots.
    # An earlier response can spend a slot but cannot change these three facts.
    own = cards.gotten & target & (cards.slots != table.focus)
    named = (cards.finesse & required) != 0
    known = identity_witness.witnessed(
        cards.conditioned, jnp.bool_(False), table.dead, cards.strong)
    eligible = ~cards.conditional & (~target | ((known & required) != 0))
    packed |= (~own).astype(jnp.uint32) << jnp.uint32(24)
    packed |= (~named).astype(jnp.uint32) << jnp.uint32(25)
    packed |= eligible.astype(jnp.uint32) << jnp.uint32(26)
    present = members & (cards.ids >= 0)
    return union(jnp.where(present, packed, 0), members.ndim - 1)


def _window(table, cards, members, required):
    """Pack current physical slots newest first until the final admission.

    Args:
        table: Current observer and original clue.
        cards: Padded twenty-card observer hand.
        members: Selected original candidates, bounded by one hand.
        required: One original prerequisite identity.

    Returns:
        One unsigned word whose zero fields denote unused attempts.
    """
    # The count of higher positions gives the exact newest-first ordinal.
    here = _bit(cards.slots)
    selected = union(jnp.where(members, here, 0), 0)
    earlier = selected & ~(here | (here - jnp.uint32(1)))
    return _responses(table, cards, members, _count(earlier), required)


def _flags(vote, certified):
    """Keep original supplier fields together until all four stages agree."""
    # The two high flags for blind proposals and conditional windows are
    # initially clear. Both decisions depend on the full ordinary prefix.
    bits = vote.role.astype(jnp.uint32)
    bits |= vote.independent.astype(jnp.uint32) << jnp.uint32(2)
    bits |= vote.valid.astype(jnp.uint32) << jnp.uint32(3)
    bits |= vote.inferred.astype(jnp.uint32) << jnp.uint32(4)
    possible = (vote.possible != 0) | (vote.role != 0)
    bits |= possible.astype(jnp.uint32) << jnp.uint32(5)
    bits |= certified.astype(jnp.uint32) << jnp.uint32(7)
    bits |= vote.count.astype(jnp.uint32) << jnp.uint32(8)
    return bits | (vote.possible << jnp.uint32(11))


def _advance(table, cards, saved, prefix, stage, identity, active):
    """Advance one rank while preserving the current permission frontier.

    Args:
        table: Public ranks and actors.
        cards: Original observer facts.
        saved: Whether the focus has a named Save.
        prefix: Earlier supplier choices for this original reading.
        stage: Rank-order position in the four original stages.
        identity: Required same-colour prerequisite.
        active: Whether the focus needs this stage.

    Returns:
        Updated prefix, votes and turn distances.
    """
    # Only a saved focus can use a newly ordinary receiver permission.
    required = _bit(identity)
    color = jnp.uint32(31) << (5 * (identity // 5)).astype(jnp.uint32)
    frontier = (table.playable & ~color) | required
    recipient = cards.owners == table.target
    domain = jnp.where(cards.owners == table.giver, cards.support, cards.conditioned)
    current = connection_rules.ordinary_masks(domain, cards.good, cards.ready, frontier, table.dead)
    use = saved & prefix.ordinary & (recipient | prefix.refined)
    permission = cards.original | jnp.where(use, current, 0)
    vote = _choose(table, cards, required, permission, prefix.committed)

    # Test every original supplier, including candidates with deferred duties.
    member = vote.members & (cards.ids >= 0)
    previous = jnp.where(prefix.established, frontier, table.playable)
    known = connection_rules.ordinary_masks(
        cards.support, cards.good, cards.ready, previous, table.dead)
    known = cards.gotten & (((known | cards.complete) & required) != 0)
    basis = member & ((cards.independent & required) != 0)
    certified = (vote.role != 0) & ~_any(member & ~known)
    certified &= _any(basis) & ~_any(basis & cards.conditional)
    visible = _any((cards.owners != table.giver) & ((cards.visible & required) != 0))
    replace = vote.inferred & (vote.role == 1) & ~certified & visible
    single = jnp.sum(vote.members.astype(jnp.int32)) == 1
    committed = prefix.committed | (member & active & (vote.role != 0) & single & ~replace)

    # Only the chosen recipient slot can make a later rank newly ordinary.
    fresh = use & recipient & ((current & ~cards.original & required) != 0)
    acquired = _any(member & fresh) & ~_any(member & ((cards.original & required) != 0))
    refined = prefix.refined | (active & (vote.role == 1) & acquired)
    ordinary = prefix.ordinary & (~active | (vote.role == 1))
    established = prefix.established & (~active | vote.independent | certified)
    distance = (table.target - cards.owners + 4) % 5 + 1
    nearest = jnp.min(jnp.where(member, distance, 6))
    cutoff = jnp.where(nearest <= 5, nearest, 0)
    here = jnp.arange(4) == stage
    flags = jnp.where(here, _flags(vote, certified), prefix.flags)
    windows = jnp.where(here, _window(table, cards, vote.members, required), prefix.candidates)
    timing = jnp.where(jnp.arange(4) == stage + 1, cutoff, prefix.cutoffs)
    return _Prefix(ordinary, refined, established, committed, flags, windows, timing)


def _available(cards, table, prefix):
    """Offer each free owner's newest original card at the proper time.

    Args:
        cards: Original current card positions and waiting Finesses.
        table: Giver and recipient seats.
        prefix: Established candidates and cutoff distances.

    Returns:
        One possible blind candidate per hand and prerequisite.
    """
    # A waiting protected Finesse occupies the entire owner's next turn.
    blocked = _owners(cards, cards.gotten & cards.waiting)
    eligible = ~cards.gotten & (cards.ids >= 0)
    bits = _bit(cards.slots)
    free = union(jnp.where(eligible, bits, 0), 0)
    hand = jnp.uint32(15) << (cards.owners * 4).astype(jnp.uint32)
    newer = free & hand & ~(bits | (bits - jnp.uint32(1)))
    offered = eligible & (newer == 0)
    offered &= (cards.owners != table.giver) & (cards.owners != table.target)
    competitors = (prefix.flags >> jnp.uint32(11)) & 31
    excluded = ((competitors[:, None] | blocked) & _bit(cards.owners)) != 0
    distance = (table.target - cards.owners + 4) % 5 + 1
    return offered[None, :] & ~excluded & (distance < prefix.cutoffs[:, None])


def _clockwise(table, cards, chosen, fallback, focus, required):
    """Preserve clockwise response order with a lower focus fallback last.

    Args:
        table: Original target.
        cards: Current stable card IDs and owner seats.
        chosen: Eligible blind windows for all four prerequisites.
        fallback: Which stages also admit the lower focus itself.
        focus: Position of this group's focus.
        required: Four original prerequisite identities.

    Returns:
        Four packed windows of current physical positions.
    """
    # Each eligible owner contributed exactly one slot. Count preceding
    # clockwise seats to find that slot's original candidate ordinal.
    order = _bit((cards.owners - table.target + 4) % 5)
    members = union(jnp.where(chosen, order, 0), 1)
    offsets = _count(members[:, None] & (order - jnp.uint32(1)))
    last = fallback[:, None] & (cards.slots == focus)
    offsets = jnp.where(last, _count(members)[:, None], offsets)
    return _responses(table, cards, chosen | last, offsets, required[:, None])


def _blind(facts, row, table, cards, prefix, required, active):
    """Complete a single unresolved stage without displacing a hidden Prompt.

    Args:
        facts: Original and conditioned domains.
        row: Observer index.
        table: Actual giver, target and original focus position.
        cards: Current protected and visible card identities.
        prefix: Clued suppliers with their original certificates.
        required: Four requested rank masks.
        active: Necessary stages for the original focus.

    Returns:
        Chosen supplier flags and response windows.
    """
    # A new Finesse may rely only on independently justified other stages.
    unresolved = active & ((prefix.flags & 132) == 0)
    single = jnp.sum(unresolved.astype(jnp.int32)) == 1
    available = _available(cards, table, prefix)
    matching = available & ((cards.sources & required[:, None]) != 0)
    count = jnp.sum(matching.astype(jnp.int32), axis=1)
    immediate = (required & table.playable) != 0
    known = facts.sources[row, table.focus] == required
    can_fallback = (jnp.sum(active.astype(jnp.int32)) == 1) | ((jnp.arange(4) > 0) & single)
    fallback = can_fallback & (table.kind == 0)
    fallback &= (facts.conditioned[row, table.focus] & required) != 0
    free = (prefix.flags & (7 << 8)) == 0
    permitted = free & (count > 0) & ((fallback & immediate) | ~known)
    conditional = (count > 1) | fallback
    chosen = jnp.where(conditional[:, None], available, matching)
    focus = jnp.where(facts.cards[row, table.focus] >= 0, table.focus, -1)
    windows = _clockwise(table, cards, chosen, fallback, focus, required)

    # A visible blind card can replace an inferred Play, never an old Prompt.
    matching = chosen & (cards.visible == required[:, None])
    visible = union(matching.astype(jnp.uint32), 1) != 0
    visible |= fallback & (facts.visible[row, table.focus] == required)
    role = prefix.flags & 3
    replace = ((prefix.flags & 16) != 0) & (role == 1) & permitted & visible
    use = unresolved & single & (replace | (role == 0))
    possible = free & (union(available.astype(jnp.uint32), 1) != 0) & (immediate | ~known)
    # Keep old certificates and competing seats when the ordinary window yields.
    blind = (prefix.flags & jnp.uint32(0xFF80)) | jnp.uint32(1 << 16)
    blind |= conditional.astype(jnp.uint32) << jnp.uint32(6)
    blind |= permitted.astype(jnp.uint32) * jnp.uint32(11)
    selected = jnp.where(use, blind, prefix.flags)
    structural = ((prefix.flags & 32) != 0) | (single & possible) | ((selected & 3) != 0)
    selected |= structural.astype(jnp.uint32) << jnp.uint32(5)
    return selected, jnp.where(use, windows, prefix.candidates)


def _kernel(facts, saved, active, flags, attempts, windows):
    """Walk each distinct nonempty prerequisite chain just once.

    Args:
        facts: Shared original physical frame.
        saved: Independently available Save masks.
        active: Game-level presence of a clue, or None for direct callers.
        flags: Original and proposed votes with the focus identity.
        attempts: Original ordinary response positions.
        windows: Chosen response positions.
    """
    # Each physical identity votes for its ordinal among the eligible bits.
    # All trailing empty records share the first identity-24 interpretation.
    row, lane = pl.program_id(0), pl.program_id(1)
    domain = facts.domain[row] & jnp.uint32(hsm_types.FULL_IDENTITY_MASK)
    identities = jnp.arange(32)
    bits = _bit(identities)
    earlier = _count(domain & (bits - jnp.uint32(1)))
    selected = ((domain & bits) != 0) & (earlier == lane)
    identity = jnp.min(jnp.where(selected, identities, 24))
    enabled = lane <= _count(domain & jnp.uint32(0xFFFFFF))
    enabled &= identity % 5 > facts.heights[row, identity // 5]
    if active is not None:
        columns = facts.domain.shape[0] // active.shape[0]
        enabled &= (active[row // columns] if active.ndim == 1
                    else active[row // columns, row % columns])
        if columns == 1:
            enabled &= lane < _count(domain)

    def unused():
        """Preserve an identity even when it needs no responses."""
        # The separate presence vote still distinguishes padding from a Five.
        return (jnp.zeros((4,), jnp.uint32),) * 3

    result = jax.lax.cond(enabled, lambda: _vote(facts, identity, saved, row), unused)
    key = row, lane, jnp.arange(4)
    flags[key] = result[0] | (identity.astype(jnp.uint32) << jnp.uint32(18))
    attempts[key] = result[1]
    windows[key] = result[2]


def _vote(facts, identity, saved, row):
    """Read all prerequisites for one observer and focus identity.

    Args:
        facts: Immutable connection inputs for all observers.
        identity: This original focus identity.
        saved: Existing named Save identities.
        row: Pair of game and observer coordinates.

    Returns:
        Original and proposed votes, ordinary windows and proposed windows.
    """
    # All identity programs read the same immutable observer frame directly.
    table = _table(facts, row)
    cards = _cards(facts, row, table)
    color = identity // 5
    height = facts.heights[row, color].astype(jnp.int32)
    rank = identity % 5
    save = (saved[row] & _bit(identity)) != 0
    cutoff = (table.target - table.giver + 4) % 5 + 1
    empty = jnp.zeros((4,), jnp.uint32)
    start = _Prefix(jnp.bool_(True), jnp.bool_(False), jnp.bool_(True),
                    jnp.zeros((32,), jnp.bool_), empty, empty, jnp.full((4,), cutoff))

    def advance(stage, prefix):
        """Keep the consequences of this rank for the next original rank."""
        # The role on a later rank can depend on a newly ordinary predecessor.
        mask_index = color * 5 + jnp.minimum(height + stage, 4)
        return _advance(table, cards, save, prefix, stage, mask_index, height + stage < rank)

    prefix = jax.lax.fori_loop(0, jnp.maximum(rank - height, 0), advance, start)
    stages = jnp.arange(4)
    required = _bit(color * 5 + jnp.minimum(height + stages, 4))
    # A blind proposal is possible only for one missing prerequisite.
    active = height + stages < rank
    needs = active & ((prefix.flags & 132) == 0)
    possible = ((prefix.flags & 3) != 0).astype(jnp.uint32) << jnp.uint32(5)
    flags, choices = jax.lax.cond(
        jnp.sum(needs.astype(jnp.int32)) == 1,
        lambda: _blind(facts, row, table, cards, prefix, required, active),
        lambda: (prefix.flags | possible, prefix.candidates))
    # Later stages only inspect the original permission byte and the
    # proposed role, giver and fallback flags, including rejection status.
    combined = (prefix.flags & 255) | ((flags & 127) << jnp.uint32(8))
    combined |= flags & jnp.uint32(1 << 16)
    combined |= prefix.refined.astype(jnp.uint32) << jnp.uint32(17)
    return combined, prefix.candidates, choices


def build(facts, saved, active=None):
    """Interpret the original five focus alternatives in one batched launch.

    Args:
        facts: Game and observer lanes flattened into independent rows.
        saved: Existing Save masks in the same order.
        active: Optional game mask for actual and hypothetical questions.

    Returns:
        Original lane records and classifications after ordinary admission.
    """
    # All original slots remain present in the output, including padding.
    grid = (facts.domain.shape[0], 5)
    stage = jax.ShapeDtypeStruct(grid + (4,), jnp.uint32)
    run = pallas_backend.call(
        _kernel, out_shape=(stage,) * 3, grid=grid, name="hsm_clue_suppliers",
        compiler_params={"triton": {"num_warps": 1, "num_stages": 1}})
    votes = run(facts, saved, active)
    return admission_kernel.admit(facts, saved, votes, active)
