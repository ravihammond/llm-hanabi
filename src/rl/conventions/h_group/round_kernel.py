# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Prepare the whole boundary in one SELF pass and one foreign-owner pass."""

from types import SimpleNamespace
from typing import NamedTuple

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu
import jax.numpy as jnp

from . import pallas_backend
from . import clue_sources, duplicates, join_kernel, prompt_waits
from . import scope_wave, semantic_kernel, supplier_kernel as suppliers
from .matching_kernel import copy_limits, union


class _Current(NamedTuple):
    """Keep each owner's current result and whether it still needs a pass."""

    words: jax.Array
    low: jax.Array
    high: jax.Array
    certificates: suppliers._Packet
    simplified: jax.Array
    active: jax.Array


class _History(NamedTuple):
    """Publish complete SELF snapshots or just the final foreign result."""

    words: jax.Array
    proof: jax.Array
    sources: clue_sources.SourceProofs | None
    simplified: jax.Array | None
    active: jax.Array | None
    grants: object | None = None
    matched: semantic_kernel._Answer | None = None


class _Counts(NamedTuple):
    """Ordinary identity and evidence only, without empty permission fields."""

    masks: jax.Array
    dependencies: jax.Array


class _Original(NamedTuple):
    """Borrow unchanged observer hands directly from the original snapshots."""

    words: jax.Array
    proof: jax.Array
    sources: clue_sources.SourceProofs
    counts: _Counts
    physical: jax.Array


class _Imports(NamedTuple):
    """Give each foreign reader the exact donor stages and static exclusions."""

    stages: _History
    owned: jax.Array | None
    donor: jax.Array | None
    permissions: object
    counts: _Counts | None
    original: _Original | None
    frozen: tuple | None = None


class _Program(NamedTuple):
    """Share one ordered history between the four rounds of this owner."""

    reader: scope_wave.Reader
    capacity: tuple | None
    slots: jax.Array
    agenda: suppliers._Agenda
    accepted: jax.Array
    saves: object
    physical: jax.Array
    withdrawn: jax.Array | None
    imports: _Imports | None
    active: jax.Array | None
    limits: tuple | None = None
    prior: jax.Array | None = None


class _Order:
    """Expose two in-register membership words to the shared chronological walk."""

    def __init__(self, low, high):
        """Keep each half of the current owner's chronological schedule."""
        # No group order is retained between different owners or stages.
        self.halves = low, high

    def __getitem__(self, key):
        """Read one half of the schedule or its exact combined length."""
        # The caller already selected this warp's owner before building it.
        if isinstance(key, tuple):
            return self.halves[key[1]]
        return sum(jax.lax.population_count(x.astype(jnp.int32)) for x in self.halves)


class _Constant:
    """Expose one owner's immutable closure premises to the shared lane rule."""

    def __init__(self, value):
        """Keep one field or a short tuple of static hand positions."""
        # The current owner is already fixed for all of these references.
        self.value = value

    def __getitem__(self, index):
        """Read the field with the same slot convention as the owner table."""
        # The row coordinate is implicit in this program.
        return self.value[index[1]] if isinstance(index, tuple) else self.value


class _Row:
    """Read one owner's original table row without a separate GPU gather."""

    def __init__(self, field, address):
        """Bind the same physical address to each field of this owner."""
        # Independent programs never read a neighboring worker's temporary row.
        self.field = field
        self.address = address

    def __getitem__(self, key):
        """Replace only the reader coordinate and keep card and proof indices."""
        # Scalar public fields end at the reader coordinate.
        if isinstance(key, tuple):
            return self.field[(self.address, *key[1:])]
        return self.field[self.address]


class _Domain:
    """Read each initial word directly from its two shared physical premises."""

    def __init__(self, scope):
        """Retain one bound owner with its observer and game coordinates."""
        # The public working frames already contain both source words.
        self.scope = scope

    def __getitem__(self, key):
        """Apply a unary promise exactly when its physical position is read."""
        # Each observer's promises may only narrow the physical hand.
        return self.scope.raw[key] & self.scope.ground[key]


class _Owner:
    """Recognize one physical seat without a repeated twenty-slot Boolean row."""

    def __init__(self, owner):
        """Save the modeled owner's seat for every stage."""
        # A seat remains fixed throughout a deduction.
        self.seat = owner

    def __getitem__(self, key):
        """Read ownership even if the corresponding physical card is absent."""
        # Occupancy is checked separately by the concealed hand mask.
        return key[1] // 4 == self.seat


def _located(reader, row):
    """Resolve each field at the width of its original game or observer."""
    # Actor-only queues already arrive in physical execution order.
    if reader.indices is None:
        return reader
    address = reader.indices[row]
    rows = reader.scope.ground.shape[0]

    def bind(field):
        """Map this owner address to the shared prefix of a field."""
        # The axis ratio is static for every physical input.
        return _Row(field, address // (rows // field.shape[0]))

    scope = jax.tree.map(bind, reader.scope)
    if scope.owned is None:
        scope = scope._replace(owned=_Owner(address % 5))
    return reader._replace(support=_Domain(scope), scope=scope,
                           proof=scope.original_dependencies, indices=None)


class _Slots:
    """Read the inverse concealed-slot map without constructing another table."""

    def __init__(self, scope):
        """Retain occupied and ownership masks of the actual physical rows."""
        # Occupied hidden positions alone can be adjusted by a clue.
        self.scope = scope

    def __getitem__(self, index):
        """Map an occupied slot into its owner's or observer's four positions."""
        # The modeled owner occupies the first half even when the seats match.
        row, position = index
        outer = ~self.scope.owned[row, position]
        slot = (position & 3) | (outer.astype(jnp.int32) << 2)
        return jnp.where(self.scope.hidden[row, position], slot, 8)


def _coordinates():
    """Map one warp to the twenty physical cards of a five-player deal."""
    # Padding has a valid read address and cannot contribute or publish.
    slots = jnp.arange(32)
    return jnp.minimum(slots, 19), slots < 20


def _counts(donors):
    """Count all twenty-five identities with five independent warp sums.

    Args:
        donors: One identity word per physical slot, zero for padding.

    Returns:
        One integer count per identity followed by zero padding.
    """
    # A fixed rank occupies every fifth bit. The next four bits are free to
    # hold its count because even an inconsistent hand has at most twenty
    # original cards. No sum can carry into a neighbouring colour.
    identity = jnp.arange(32)
    ranks = identity % 5
    packed = jnp.zeros_like(donors)
    for rank in range(5):
        units = (donors >> jnp.uint32(rank)) & jnp.uint32(prompt_waits.ONES)
        packed |= jnp.where(ranks == rank, jnp.sum(units), 0)

    # Each identity lane reads its own digit of the appropriate rank total.
    shift = (identity - ranks).astype(jnp.uint32)
    return ((packed >> shift) & jnp.uint32(31)).astype(jnp.int32)


def _capacities(scope, row):
    """Encode the remaining physical copies in the owner's two hands."""
    # Both ordinary counting and chronological deductions use the same limits.
    ids = jnp.arange(32)
    bits = jnp.uint32(1) << ids.astype(jnp.uint32)
    copies = scope.capacity[row, jnp.minimum(ids, 24)]
    return tuple(union(jnp.where((ids < 25) & level, bits, 0), 0)
                 for level in (copies <= 0, copies == 1, copies == 2, copies == 3))


def _closure(reader, row, levels):
    """Prepare the two concealed hands directly from their physical seats.

    Args:
        reader: Initial support and immutable owner premises.
        row: Current independent numerical owner.
        levels: Precomputed capacity words for this original row.

    Returns:
        The same visible-copy, hidden-position and capacity fields as a lane.
    """
    # Concealed positions are the four owner slots and, for a foreign hand,
    # the observer's four slots. Padding is never an adjustable card.
    scope = reader.scope
    cards, valid = _coordinates()
    owner = (scope.owned.seat * 4 if isinstance(scope.owned, _Owner)
             else jnp.min(jnp.where(valid & scope.owned[row, cards], cards, 20)))
    observer = reader.observer[row] * 4
    indices, occupied, strong = [], [], []
    for i in range(8):
        position = (owner if i < 4 else observer) + (i % 4)
        held = scope.hidden[row, position]
        if i >= 4:
            held &= owner != observer
        occupied.append(held)
        indices.append(jnp.where(held, position, 20))
        strong.append(held & scope.strong[row, position])

    # Hidden alternatives keep these same external donors and copy limits.
    # A visible card has only its public identity and cannot narrow further.
    words = reader.support[row, cards]
    visible = valid & ~scope.hidden[row, cards] & (scope.cards[row, cards] >= 0)
    promised = visible & scope.strong[row, cards] & duplicates.singleton(words)
    donors = jnp.where(promised, words & ~scope.dead[row], 0)
    once, twice = copy_limits(donors)
    return SimpleNamespace(
        indices=_Constant(indices), valid=_Constant(occupied), hidden=_Constant(occupied),
        strong=_Constant(strong), capacity_words=_Constant(levels),
        external_once=_Constant(once), external_twice=_Constant(twice),
        dead=scope.dead)


def _frame(reader):
    """Give both supplier passes the same physical owner and visibility."""
    # Only support and proof can change. All other fields are the original
    # evidence, whether this is the first eligibility test or the final one.
    scope = reader.scope
    return suppliers._Frame(reader.support, reader.proof, scope.raw, scope.ground,
                            scope.original_dependencies, scope.bits, scope.hidden,
                            scope.owned, scope.strong, scope.dead, scope.playable)


def _limits(groups, key, accepted, bounds):
    """Bound every original focus and writer before the first owner sweep.

    Args:
        groups: Original cached interpretation words.
        key: Clues of this observer in their original chronological order.
        accepted: Original clues admitted into this owner's chronology.
        bounds: Initial owner domains, or the identity of a departed focus.

    Returns:
        Whether any group can match, an uncertain group flag and the union
        of all initially ambiguous focus domains.
    """
    # A narrowing can remove a possible identity but cannot introduce one.
    # A fixed focus needs an actual supplier writer to affect a settled hand.
    masks = groups.readings
    possible = accepted & ((bounds & masks.possible[key]) != 0)
    fixed = duplicates.singleton(bounds)
    writes = (bounds & masks.writers[key]) != 0
    complex_focus = (bounds & ~masks.simple[key]) != 0
    uncertain = possible & complex_focus & (~fixed | writes)

    # A simple witness for each remaining choice is enough unless forcing
    # one choice could make another card certain during local closure.
    choices = union(jnp.where(possible & ~fixed, bounds, 0), 0)
    return (jnp.max(possible.astype(jnp.int32)) != 0,
            jnp.max(uncertain.astype(jnp.int32)) != 0, choices)


def _prepare(program, row):
    """Keep ordered supplier positions and closure premises in this owner.

    Args:
        program: Unchanged physical and original clue references.
        row: Owner receiving the prepared two-hand workspace.

    Returns:
        Original program with its private immutable closure and proof schedule.
    """
    # Potential suppliers retain their original group number. Each barrier
    # will still reject any candidate whose current readers veto its use.
    agenda = program.agenda
    slots = jnp.arange(64)
    width = program.accepted.shape[-1]
    key = agenda.games[row], agenda.observers[row], jnp.minimum(slots, width - 1)
    eligible = (slots < width) & program.accepted[key]
    # Only the modeled owner's concealed hand can later lose a veto. The
    # observer's raw facts, a visible hand and a departed focus stay fixed.
    # Every active duty is also a potential historical supplier.
    group = agenda.geometry
    frame = _frame(program.reader)
    position = group.focus_position[key].astype(jnp.int32)
    safe = jnp.maximum(position, 0)
    bounds = jnp.where(position >= 0, frame.words[row, safe], group.focus_public[key])
    limits = _limits(group, key, eligible, bounds)
    domain = jnp.where(position >= 0, suppliers._reader(frame, row, safe),
                       group.focus_public[key])
    choices = domain & group.readings.possible[key]
    sources = group.readings.sources[key]
    mutable = (position >= 0) & frame.hidden[row, safe] & frame.owned[row, safe]
    eligible &= ((choices & sources) != 0) & (mutable | ((choices & ~sources) == 0))
    bits = jnp.uint32(1) << (slots & 31).astype(jnp.uint32)
    original = (union(jnp.where(eligible & (slots < 32), bits, 0), 0),
                union(jnp.where(eligible & (slots >= 32), bits, 0), 0))
    prepared = agenda._replace(groups=original, counts=jnp.sum(eligible.astype(jnp.int32)))
    return program._replace(capacity=_capacities(program.reader.scope, row), limits=limits,
                            slots=_Slots(program.reader.scope), agenda=prepared)


def _public_words(capacity, visible, local):
    """Restore visible identities to the public deck.

    Args:
        capacity: Remaining count per hidden identity.
        visible: Visible physical identity masks.
        local: Packed identities still available after visibility.

    Returns:
        Publicly available identities, including exact inconsistent counts.
    """
    # Nonnegative capacities only need to know whether any visible card
    # restores an identity. Invalid capacity tables require the exact count.
    def recount():
        """Handle overdrawn inputs with the original capacity arithmetic."""
        # Every visible card offsets exactly one copy in the public total.
        slots = jnp.arange(32)
        bits = jnp.uint32(1) << slots.astype(jnp.uint32)
        positive = (capacity + _counts(visible)) > 0
        return union(jnp.where((slots < 25) & positive, bits, 0), 0)

    return jax.lax.cond(jnp.min(capacity) < 0, recount, lambda: local | union(visible, 0))


def _permissions(reader, row, grants, prior):
    """Certify each changing observer and owner pair during its SELF pass.

    Args:
        reader: Immutable physical premises for all changing hands.
        row: Current SELF reader.
        grants: Compact permissions used by deduction and final matching.
        prior: Pre-clue physical premises of unchanged observers, if present.
    """
    from . import knowledge

    # A regular observer reads four owners. A question also asks those same
    # four observers about the recipient, without changing their own SELF.
    target = reader.observer[row]
    offset = jnp.arange(grants.donors.shape[1])
    partner = (target + 1 + offset % 4) % 5
    owner = jnp.where(offset < 4, partner, target)
    observer = jnp.where(offset < 4, target, partner)
    own = reader.indices[row]
    # Clue readers now retain their ordinary physical coordinates. The
    # reverse questions only swap the owner and observer of the same pair.
    column = row if prior is None else row * 5 + observer
    other = column * 5 + owner
    seats = jnp.where(jnp.arange(8)[None, :] < 4, owner[:, None], observer[:, None])
    slots = 4 * seats + jnp.arange(8)[None, :] % 4
    scope = reader.scope
    key = other[:, None], slots
    game = reader.game[row]
    observer_key = (row, slots) if prior is None else (column[:, None], slots)
    ground = scope.ground[own, slots]
    if prior is not None:
        # The four reverse questions keep their unmodified physical views.
        frozen = prior[row, observer[:, None], observer[:, None], slots]
        ground = jnp.where(offset[:, None] < 4, ground, frozen)
    bits = scope.bits[game, slots[:, :, None], jnp.arange(2)[None, None, :]]
    frame = SimpleNamespace(
        raw=scope.raw[observer_key], ground=scope.ground[key], bits=bits,
        strong=scope.strong[observer_key], owned=seats == owner[:, None],
        hidden=scope.hidden[key], dead=scope.dead[game], playable=scope.playable[game])
    claim = knowledge.prepare_self_import(frame, ground, union)

    _store_permissions(row, grants, claim)


def _store_permissions(row, grants, claim):
    """Write observer positions without aliasing the four owner lanes."""
    # Masked stores in the interpreter write back the previous value. Leave
    # those lanes beyond the four real destinations to keep every key unique.
    offset = jnp.arange(grants.donors.shape[1])
    lanes = jnp.arange(8)[None, :]
    keys = row, offset[:, None], lanes ^ 4
    outer = lanes >= 4
    pl.store(grants.identities, keys, claim.identities, mask=outer)
    pl.store(grants.outer, keys, claim.outer, mask=outer)
    grants.donors[row, offset[:, None], jnp.arange(2)[None, :]] = claim.donors


def _count_sources(reader, row, output):
    """Publish ordinary SELF evidence for the four cards that can donate.

    Args:
        reader: Card positions, unary facts and remaining physical copies.
        row: SELF row shared by the four foreign owners.
        output: Ordinary identities and both original reader words.
    """
    # All foreign observers inherit only the SELF owner's own cards.
    scope = reader.scope
    slots = jnp.arange(4)
    hand = reader.observer[row] * 4 + slots
    raw = scope.raw[row, hand]
    original = raw & scope.ground[row, hand]
    cards, valid = _coordinates()
    visible = valid & ~scope.hidden[row, cards] & (scope.cards[row, cards] >= 0)
    named = jnp.where(visible, scope.ground[row, cards], 0)
    indices = jnp.arange(32)
    bits = jnp.uint32(1) << indices.astype(jnp.uint32)
    capacity = scope.capacity[row, jnp.minimum(indices, 24)]
    local = union(jnp.where((indices < 25) & (capacity > 0), bits, 0), 0)
    public = _public_words(capacity, named, local)
    useful = scope.strong[row, hand] & ((scope.positive[row, hand] & original) != 0)
    depends = ~duplicates.singleton(raw & public) & ~useful

    # Exhaustion reads only the cards that spent each unavailable identity.
    # Other matching evidence names the full set of visible originals.
    direct = duplicates.singleton(raw & local)
    relevant = ((raw & ~local)[:, None] & named[None, :]) != 0
    output.masks[row, slots] = jnp.where(duplicates.singleton(original), original, 0)
    for half in range(2):
        identities = jnp.where(visible, scope.bits[row, cards, half], 0)
        proof = scope.original_dependencies[row, hand, half] | scope.bits[row, hand, half]
        spent = union(jnp.where(relevant, identities[None, :], 0), 1)
        extra = jnp.where(direct, spent, union(identities, 0))
        output.dependencies[row, slots, half] = proof | jnp.where(depends, extra, 0)


def _narrow(previous, next_words, donors, evidence):
    """Attach exactly the proof of each donor whose identity was removed.

    Args:
        previous: Words and dependencies before this sweep.
        next_words: Simultaneous result of all permitted exclusions.
        donors: Identity spent by each card, or zero.
        evidence: Both halves of the dependencies behind every donor.

    Returns:
        Narrowed words and their complete accumulated evidence.
    """
    # A physical count uses ordinary evidence. A useful promise also names
    # its stable card, even if the same identity appeared at another position.
    words, low, high = previous
    changed = words ^ next_words

    def attach(_):
        """Read only the evidence of the identities lost in this step."""
        # A duplicate can have more than one donor. Keep their whole union.
        contributes = (changed[:, None] & donors[None, :]) != 0
        first = union(jnp.where(contributes, evidence[0][None, :], 0), 1)
        second = union(jnp.where(contributes, evidence[1][None, :], 0), 1)
        return next_words, low | first, high | second

    return jax.lax.cond(union(changed, 0) != 0, attach, lambda _: previous, None)


def _sweep(scope, row, incoming, limits):
    """Run the usual physical count followed by the useful-copy exclusion.

    Args:
        scope: Original capacity, ownership, strong and dependency fields.
        row: Numerical owner in this program.
        incoming: Exact support and dependencies after this stage's import.
        limits: Prepared identities at each remaining physical capacity.

    Returns:
        Current support and proof before the chronological join.
    """
    # Count every hidden singleton at the same time. Running out of copies
    # cannot remove the last remaining physical alternative from a card.
    cards, valid = _coordinates()
    hidden = valid & scope.hidden[row, cards]
    words, low, high = incoming
    donors = jnp.where(hidden & duplicates.singleton(words), words, 0)
    once, twice, third = copy_limits(donors, three=True)
    zero, one, two, three = limits
    spent = zero | (one & once) | (two & twice) | (three & third)
    candidate = words & ~spent
    target = jnp.where(hidden & (candidate != 0), candidate, words)
    counted = _narrow(incoming, target, donors, (low, high))

    # A second useful promise can contradict the first. Keep the empty
    # domain until the same recovery barrier as an ordinary owner sweep.
    words, low, high = counted
    strong = valid & scope.strong[row, cards]
    donors = jnp.where(strong & duplicates.singleton(words), words & ~scope.dead[row], 0)
    once, twice = copy_limits(donors)
    excluded = (once & ~donors) | twice
    target = jnp.where(strong, words & ~excluded, words)
    evidence = low | scope.bits[row, cards, 0], high | scope.bits[row, cards, 1]
    return _narrow(counted, target, donors, evidence)


def _schedule(program, row, scope, table, current, inert):
    """Find the chronological suffix that can affect this exact owner.

    Args:
        program: Shared original groups and physical owner positions.
        row: Current numerical owner.
        scope: Original immutable card premises.
        table: Published domains after both ordinary sweeps.
        current: Same domains in the warp's registers.
        inert: Whether another ordinary sweep would leave these domains intact.

    Returns:
        Chronological membership after removing just the inert prefix.
    """
    # A fixed focus with no adjustable supplier cannot restrict a settled
    # hand. A later nontrivial clue may change that, so keep the whole suffix.
    agenda = program.agenda
    group = agenda.geometry
    slots = jnp.arange(64)
    width = program.accepted.shape[-1]
    key = agenda.games[row], agenda.observers[row], jnp.minimum(slots, width - 1)
    position = group.focus_position[key].astype(jnp.int32)
    domain = table[row, jnp.maximum(position, 0)]
    focus = jnp.where(position >= 0, domain, group.focus_public[key])
    fixed = duplicates.singleton(focus)
    masks = group.readings
    match = (focus & jnp.where(fixed, masks.direct[key], masks.possible[key])) != 0
    cards, valid = _coordinates()
    invalid = valid & (scope.cards[row, cards] >= 0) & (current == 0)
    mutable = valid & ((current & (current - jnp.uint32(1))) != 0)
    readers = tuple(union(jnp.where(mutable, scope.bits[row, cards, i], 0), 0)
                    for i in range(2))
    related = ((group.supplier_bits[(*key, 0)] & readers[0])
               | (group.supplier_bits[(*key, 1)] & readers[1])) != 0
    useful = ~fixed | (related & ((focus & masks.writers[key]) != 0))
    # A simple witness for every focus identity preserves this entire hand
    # unless pinning one could force a second card. Only a different two-way
    # choice can turn into a new certainty under a single additional donor.
    pair = valid & (jax.lax.population_count(current.astype(jnp.int32)) == 2)
    pairs = jnp.where(pair, current, 0)
    singles, repeated = copy_limits(pairs)
    two = jax.lax.population_count(focus.astype(jnp.int32)) == 2
    shared = jnp.where(two, repeated, singles)
    simple = ((focus & ~masks.simple[key]) == 0) & (fixed | ((focus & shared) == 0))
    keep = (slots < width) & program.accepted[key] & match
    keep &= (jnp.max(invalid.astype(jnp.int32)) == 0) & ((readers[0] | readers[1]) != 0)
    first = jnp.min(jnp.where(keep & useful & ~simple, slots, 64))
    keep &= ~inert | (slots >= first)
    bits = jnp.uint32(1) << (slots & 31).astype(jnp.uint32)
    return _Order(union(jnp.where(keep & (slots < 32), bits, 0), 0),
                  union(jnp.where(keep & (slots >= 32), bits, 0), 0))


def _join(program, row, words, proof, counted, inert, joins):
    """Publish the counts and perform the original ordered meet in place.

    Args:
        program: Shared immutable geometry and original reader fields.
        row: Unique numerical owner processed by this warp.
        words: Private table for reading a current domain by original position.
        proof: Corresponding dependency pairs.
        counted: Support and evidence after both ordinary sweeps.
        inert: Whether another ordinary sweep would leave the hand unchanged.
        joins: Whether any original focus could still narrow these domains.

    Returns:
        The current owner references after all chronological joins.
    """
    # The join reads its own output row. No other program uses these words
    # until the whole kernel returns, even for a dependent foreign hand.
    reader = program.reader._replace(support=words, proof=proof)
    scope = reader.scope
    suppliers._write(words, proof, row, counted)
    pallas_backend.barrier()

    @pl.when(joins)
    def schedule():
        """Apply chronology only where a candidate can change this owner."""
        # Supplier evidence can be relevant even with no remaining focus.
        order = _schedule(program, row, scope, words, counted[0], inert)

        @pl.when(order[row] != 0)
        def visit():
            """Materialize the hidden hand once a surviving clue needs it."""
            # The initial external donors stay fixed across all four rounds.
            closure = _closure(program.reader, row, program.capacity)
            operands = closure, program.slots, order, order
            agenda = program.agenda
            # The frame is already bound to the local support. Only the
            # record ordinal lookup uses the unpermuted original game.
            visit_reader = reader._replace(game=agenda.games)
            join_kernel._kernel(visit_reader, agenda.geometry, agenda.focus, program.saves,
                                operands, words, proof, row=row)

    pallas_backend.barrier()
    return _frame(reader)


def _prove(frame, agenda, row):
    """Finish historical and active supplier proofs on this owner alone.

    Args:
        frame: Original premises and the post-join domain and evidence tables.
        agenda: All potential original groups, including unqualified vetoes.
        row: Numerical owner evaluated by this warp.

    Returns:
        Current support, dependencies and this round's original sources.
    """
    # Ordinary sources all consult the same post-join evidence. Apply them
    # only after the last group has had a chance to provide a smaller proof.
    cards, valid = _coordinates()
    sources = suppliers._collect(frame, agenda, row, None)
    words = frame.words[row, cards]
    restricted = words & sources.mask
    changed = (restricted != 0) & (words != restricted)
    updated = jnp.where(changed, restricted, words)
    low = frame.proof[row, cards, 0] | jnp.where(changed, sources.low, 0)
    high = frame.proof[row, cards, 1] | jnp.where(changed, sources.high, 0)
    result = updated, low, high
    # A duty cannot remove a card's last live identity. Even the strongest
    # possible certificates need a genuinely uncertain recipient and either
    # an exact donor or a mixed strong promise sharing one of those choices.
    live = updated & ~frame.dead[row]
    strong = valid & frame.strong[row, cards]
    ambiguous = strong & ~duplicates.singleton(live)
    targets = union(jnp.where(ambiguous, live, 0), 0)
    mixed = strong & duplicates.singleton(live) & ((updated & frame.dead[row]) != 0)
    possible = valid & (mixed | duplicates.singleton(updated))
    offered = union(jnp.where(possible, live, 0), 0)

    def refine(_):
        """Read the updated ordinary evidence before checking any duties."""
        # Write the new support only if another reader can use it.
        pallas_backend.barrier()
        suppliers._write(frame.words, frame.proof, row, result)
        pallas_backend.barrier()
        donors = suppliers._donors(frame, row, updated, cards, valid)
        duties = suppliers._collect(frame, agenda, row, donors)
        return suppliers._exclude(frame, row, duties, result, cards, valid)

    final = jax.lax.cond((targets & offered) != 0, refine, lambda _: result, None)
    pallas_backend.barrier()
    return final, sources


def _stage_key(table, number, row, cards):
    """Locate all importable slots in the current SELF representation.

    Args:
        table: Frozen, current or complete SELF word rows.
        number: Requested round.
        row: Numerical owner within this round.
        cards: Requested physical positions.

    Returns:
        Stage, owner and card coordinates in the underlying table.
    """
    # Only the final SELF result is itself published to all later consumers.
    # The other three snapshots each supply just the four cards of that hand.
    if table.shape[-1] == 32:
        return 0, row, number * 4 + jnp.where(number == 3, cards, cards % 4)
    return number, row, cards % table.shape[-1]


def _packet(source, prefix, present):
    """Read one complete source packet, hiding unqualified identities.

    Args:
        source: Certificates of the original SELF or ordinary count.
        prefix: Stage, if present, and original SELF reader coordinates.
        present: Positions allowed to offer a certificate this round.

    Returns:
        Original packet with the same eligibility as import_self_sources.
    """
    # A rejected packet has no competing identity. The original dependency
    # and reader words remain separate for any accepted packet.
    cards, _ = _coordinates()
    key = _stage_key(source.masks, *prefix, cards)
    return suppliers._Packet(
        jnp.where(present, source.masks[key], 0),
        source.dependencies[(*key, 0)], source.dependencies[(*key, 1)],
        source.readers[(*key, 0)], source.readers[(*key, 1)],
        source.established[key].astype(jnp.uint32))


def _read_donor(source, counts, number, donor, owned, withdrawn):
    """Gather exactly the fields needed from one immutable SELF snapshot.

    Args:
        source: Fresh SELF results or original unchanged inputs.
        counts: Ordinary certificates from those same original premises.
        number: Current round of the foreign reader.
        donor: Flattened position of the supplying observer.
        owned: Positions in that observer's own hidden hand.
        withdrawn: Whether this stage withdrew its ordinary claims.

    Returns:
        Source words, dependency halves and both possible supplier claims.
    """
    # Keep count and original evidence distinct even when their masks agree.
    cards, _ = _coordinates()
    # A frozen hand retains only the owner-local slots. Fresh deductions
    # still carry every physical position until they publish their result.
    key = _stage_key(source.words, number, donor, cards)
    established = (source.sources.established[key] != 0) & owned
    packet = _packet(source.sources, (number, donor), established)
    local = cards % counts.masks.shape[-1]
    excluded = withdrawn | ~owned if counts.masks.shape[-1] == 4 else withdrawn
    ordinary = suppliers._empty((32,))._replace(
        mask=jnp.where(excluded, 0, counts.masks[donor, local]),
        low=counts.dependencies[donor, local, 0], high=counts.dependencies[donor, local, 1])
    return source.words[key], source.proof[(*key, 0)], source.proof[(*key, 1)], packet, ordinary


def _outer(inputs, row, cards):
    """Restore the observer's four positions using the original seat."""
    # An ordinary observer owns all four positions. A changed reader hides
    # only the occupied ones and uses its original donor seat as its address.
    if inputs.owned is not None:
        return inputs.owned[row // 4, cards]
    return inputs.permissions.outer[row, cards % 4] & (cards // 4 == inputs.donor[row] % 5)


def _donor(inputs, row, number):
    """Borrow an affected reader's SELF directly, without rebuilding all donors.

    Args:
        inputs: Newly computed and original SELF data in their own layouts.
        row: Physical observer's clockwise foreign owner job.
        number: Current zero-based foreign stage.

    Returns:
        Relevant donor inputs and the original withdrawal and liveness flags.
    """
    # The first four owners follow the changing SELF in both layouts.
    # In a clue question, four further observers each model its recipient.
    cards, _ = _coordinates()
    if inputs.counts is None:
        # An actor-only question reads its four saved stages and publishes
        # no new cross-owner certificate. Its original observer remains fixed.
        stages = inputs.stages
        source = row if inputs.donor is None else inputs.donor[row]
        key = number, source, cards % stages.words.shape[-1]
        empty = suppliers._empty((32,))
        current = (stages.words[key], stages.proof[(*key, 0)], stages.proof[(*key, 1)],
                   empty, empty)
        return current, jnp.bool_(False), jnp.bool_(True)

    donor = row // _fanout(inputs)
    owned = _outer(inputs, row, cards)
    withdrawn = inputs.stages.simplified[number, donor] != 0

    def fresh():
        """Read a changed hand and its actual liveness flags."""
        # A later SELF may still narrow a foreign hand or supply new evidence.
        pending = inputs.stages.active[number, donor] != 0
        current = _read_donor(inputs.stages, inputs.counts, number, donor, owned, withdrawn)
        return current, pending

    def frozen():
        """Borrow one saved hand through its first repeated support."""
        # SELF has no incoming donor. Once a full step repeats its words,
        # all later stages copy that step, including its latest certificates.
        original = inputs.original
        seat = inputs.donor[row]
        current = _read_donor(original, original.counts, number, seat, owned, jnp.bool_(False))
        previous = original.words[jnp.maximum(number - 1, 0), seat,
                                  cards % original.words.shape[-1]]
        changed = jnp.max((previous != current[0]).astype(jnp.int32)) != 0
        pending = (number == 0) | changed | ~original.physical[seat // 5]
        return current, pending

    if inputs.original is None:
        current, pending = fresh()
    else:
        saved = (row & 7) >= 4
        current, pending = jax.lax.cond(saved, frozen, fresh)
        withdrawn &= ~saved
    return current, withdrawn, pending


def _import(inputs, row, number, current):
    """Meet the correct SELF stage and choose its qualified suppliers.

    Args:
        inputs: Four immutable donor stages and each reader's exceptions.
        row: Numerical owner processed by this warp.
        number: Zero-based round of this foreign reader.
        current: Previous support, evidence and supplier claims.

    Returns:
        Imported owner and whether another donor stage may change it.
    """
    # Four clockwise readers share one donor, but their exceptions name
    # different useful copies concealed by the modeled owner.
    cards, _ = _coordinates()
    if inputs is None:
        return current, jnp.bool_(False)
    source, withdrawn, pending = _donor(inputs, row, number)
    allowed, low, high, imported, ordinary = source
    rule = inputs.permissions
    depends = (low & rule.donors[row, 0]) | (high & rule.donors[row, 1])
    if rule.outer.shape[-1] == 4:
        # The compact row belongs only to this observer's own four cards.
        eligible = rule.outer[row, cards % 4] & _outer(inputs, row, cards)
        identities = rule.identities[row, cards % 4]
    else:
        eligible, identities = rule.outer[row, cards], rule.identities[row, cards]
    allowed |= jnp.where(depends != 0, identities, 0)
    words = jnp.where(eligible, current.words & allowed, current.words)
    changed = current.words != words

    # Choose the established supplier first, then the original count source.
    # A withdrawn donor also withdraws every dependent foreign calculation.
    chosen = suppliers._choose(current.certificates, imported, False)
    chosen = suppliers._choose(chosen, ordinary, False)
    updated = _Current(words, current.low | jnp.where(changed, low, 0),
                       current.high | jnp.where(changed, high, 0), chosen,
                       current.simplified | withdrawn, current.active)
    return updated, pending


def _needs_history(program, row, words, fresh):
    """Identify hands that could still need chronological or supplier work.

    Args:
        program: Prepared original permissions and initial focus limits.
        row: Numerical owner in this warp.
        words: Current support after ordinary counting.
        fresh: Whether a new physical singleton could trigger another count.

    Returns:
        Independent requirements for chronology and supplier work.
    """
    # A two-choice word can turn into a certainty from one simple focus pin.
    # Keep even the focus's own pair here as a conservative extra reader.
    scope = program.reader.scope
    cards, valid = _coordinates()
    possible, uncertain, choices = program.limits
    pair = valid & (jax.lax.population_count(words.astype(jnp.int32)) == 2)
    linked = (choices & union(jnp.where(pair, words, 0), 0)) != 0
    joins = uncertain | linked | (possible & fresh)

    # Even without a single original supplier, a strong card with one live
    # choice may spend that choice on another ambiguous strong card.
    strong = valid & scope.strong[row, cards]
    live = words & ~scope.dead[row]
    unique = duplicates.singleton(live)
    mixed = strong & unique & (words != live)
    offered = union(jnp.where(mixed, live, 0), 0)
    wanted = union(jnp.where(strong & ~unique, live, 0), 0)
    return joins, (program.agenda.counts != 0) | ((offered & wanted) != 0)


def _advance(program, scratch, row, current, pending):
    """Apply one bounded stage with its original recovery and liveness gates.

    Args:
        program: Original owners, history and all permitted imports.
        scratch: Private mutable support and dependency tables.
        row: Numerical owner for this warp.
        current: Hand after importing this stage's SELF.
        pending: Whether a later donor could change the inputs.

    Returns:
        Recovered evidence and whether another round is required.
    """
    # All chronology and every proof must finish before the shared recovery
    # barrier. A physically impossible game cannot hide behind simplification.
    cards, valid = _coordinates()
    scope = program.reader.scope
    counted = _sweep(scope, row, current[:3], program.capacity)
    # Fresh empty words can release a donor on a physically failed row.
    terminal = duplicates.singleton(counted[0]) | (counted[0] == 0)
    gained = valid & (current.words != counted[0]) & terminal
    fresh = jnp.max(gained.astype(jnp.int32)) != 0

    joins, proofs = _needs_history(program, row, counted[0], fresh)

    def history():
        """Expose scratch only when a group or a mixed donor may use it."""
        # Counts, evidence and permissions remain in the same chronological order.
        frame = _join(program, row, *scratch, counted, ~fresh, joins | current.simplified)
        result, sources = _prove(frame, program.agenda, row)
        return result, suppliers._choose(current.certificates, sources, False)

    result, chosen = jax.lax.cond(
        joins | proofs, history, lambda: (counted, current.certificates))
    words, low, high = result
    occupied = valid & (program.reader.scope.cards[row, cards] >= 0)
    failed = jnp.max((occupied & (words == 0)).astype(jnp.int32)) != 0
    # A hypothetical actor question indexes the aliased bank by original
    # game and its candidate-specific feasibility by the compact row.
    actor = program.imports is not None and program.imports.counts is None
    physical = program.physical[row if actor else program.reader.game[row]]
    simplified = (current.simplified | failed) & physical
    words = jnp.where(simplified, scope.ground[row, cards], words)
    low = jnp.where(simplified, 0, low)
    high = jnp.where(simplified, 0, high)
    chosen = jax.tree.map(lambda value: jnp.where(simplified, 0, value), chosen)

    # Both ordinary sweeps are stable until a new singleton appears. Any
    # later change still receives the complete next round and its evidence.
    changed = fresh | (jnp.max((valid & (words != counted[0])).astype(jnp.int32)) != 0)
    active = pending | (~simplified & changed)
    return _Current(words, low, high, chosen, simplified, active), changed


def _publish(output, number, row, current, observer=None):
    """Publish one complete owner stage, including both evidence channels.

    Args:
        output: SELF history or final foreign-owner arrays.
        number: Destination stage.
        row: Unique numerical owner.
        current: Settled or advanced owner result.
        observer: Physical SELF hand for intermediate donor snapshots.
    """
    # Every physical card has exactly one destination. Store active and
    # withdrawal decisions separately so foreign readers can tell them apart.
    cards = jnp.arange(32)
    table = output.words if output.words is not None else output.sources.masks
    valid = cards < 20
    if observer is not None:
        valid &= (number == 3) | (cards // 4 == observer)
    # Read addresses may reuse the same slot. Writes must use unique slots,
    # including masked lanes in the CPU interpreter. Shift the SELF hand to
    # its four destinations, keeping other lanes outside those positions.
    key = (number, row, cards)
    if table.shape[-1] == 32:
        start = 4 * number - jnp.where(number == 3, 0, 4 * observer)
        key = (0, row, (start + cards) & 31)
    packet = current.certificates
    claims = output.sources
    if output.words is not None:
        pl.store(output.words, key, current.words, mask=valid)
        pl.store(output.proof, (*key, 0), current.low, mask=valid)
        pl.store(output.proof, (*key, 1), current.high, mask=valid)
    if claims is not None:
        pl.store(claims.masks, key, packet.mask, mask=valid)
        if claims.dependencies is not None:
            pl.store(claims.dependencies, (*key, 0), packet.low, mask=valid)
            pl.store(claims.dependencies, (*key, 1), packet.high, mask=valid)
        pl.store(claims.readers, (*key, 0), packet.visible_low, mask=valid)
        pl.store(claims.readers, (*key, 1), packet.visible_high, mask=valid)
        pl.store(claims.established, key, packet.established, mask=valid)
    if output.simplified is not None:
        output.simplified[number, row] = current.simplified.astype(jnp.uint32)
    if output.active is not None:
        output.active[number, row] = current.active.astype(jnp.uint32)


def _fanout(imports):
    """Count the foreign jobs whose result must appear beside one fresh SELF."""
    # Actor questions read frozen evidence and return just one foreign answer.
    if imports is None or imports.counts is None:
        return 0
    return 4 if imports.original is None else 8


def _finish(program, output, row, final):
    """Write each foreign result directly to its caller's original position.

    Args:
        program: The foreign jobs and their immutable donor histories.
        output: Final positions for each complete group of owners.
        row: Current program's position in the compact foreign queue.
        final: Last round of that worker's numerical hand.
    """
    # Normal boundary jobs run clockwise from the observer. Clue questions
    # already follow their requested order, with position zero left for SELF.
    width = _fanout(program.imports)
    if not width:
        _publish(output, 0, row, final)
        return
    donor = row // width
    offset = row % width
    base = donor * (width + 1)
    own = program.reader.observer[row] if width == 4 else 0
    destination = base + (own + offset + 1) % (width + 1)
    _publish(output, 0, destination, final)

    # The first foreign worker also publishes the one complete SELF row.
    # Every other worker reads the same frozen source without writing it.
    @pl.when(offset == 0)
    def copy_self():
        """Publish all of the original evidence, including unclaimed slots."""
        # No import exclusion or foreign permission applies to SELF itself.
        history = program.imports.stages
        cards, _ = _coordinates()
        key = _stage_key(history.words, 3, donor, cards)
        packet = _packet(history.sources, (3, donor), jnp.bool_(True))
        value = _Current(history.words[key], history.proof[(*key, 0)],
                         history.proof[(*key, 1)], packet,
                         history.simplified[3, donor], history.active[3, donor])
        _publish(output, 0, base + own, value)


def _match(program, row, final, output):
    """Match a conditioned scope while its fourth-round words are still live.

    Args:
        program: Current reader with its already bound physical premises.
        row: Position of this reader in the changed jobs.
        final: Fourth-round support and withdrawal.
        output: Matched SELF hand or all nine affected answers.
    """
    # One clue alters both directions of each recipient pair. Restore the
    # owner from the original question, preserving its clockwise donor.
    reader = program.reader
    scope = reader.scope
    observer = reader.observer[row]
    column = destination = diagonal = row
    owner = observer
    donor = claims = frozen = None
    if program.imports is not None:
        column = row // 8
        offset = row % 8
        step = row % 4 + 1
        owner = (observer + jnp.where(offset < 4, step, 5 - step)) % 5
        diagonal = column * 9
        destination = diagonal + offset + 1
        frozen = program.imports.frozen
        donor = program.imports.stages.matched
        claims = program.imports.permissions

    # The imported fourth-stage words remain distinct from the matched SELF.
    # Only final matching is allowed to use the newly matched donor.
    words = semantic_kernel._Registers(owner, observer, final.words)
    proof = semantic_kernel._Registers(owner, observer, final.low, final.high)
    physical = _Constant(program.physical[reader.game[row]])
    data = semantic_kernel._Data(words, proof, scope.ground, scope.cards, scope.hidden,
                                 scope.capacity, None, _Constant(final.simplified),
                                 physical, frozen)
    semantic_kernel.publish(data, claims, donor, row, column, observer, owner, row, row,
                            destination, diagonal, output)


def _kernel(program, words, proof, output, counts, row=None):
    """Process all four stages of this owner within a single program.

    Args:
        program: Original numerical owner rows and prepared observer evidence.
        words: Temporary card-addressable support within this warp.
        proof: Corresponding mutable dependencies.
        output: Four SELF snapshots or the single final foreign evaluation.
        counts: Optional ordinary SELF certificates for the foreign pass.
        row: Existing reader index when called inside a conditional.
    """
    # Starting from the exact original domain lets an untouched owner finish
    # immediately after its first complete count, join and supplier pass.
    if row is None:
        row = pl.program_id(0)
    cards, _ = _coordinates()
    if output.grants is not None:
        _permissions(program.reader, row, output.grants, program.prior)
    program = program._replace(reader=_located(program.reader, row))
    program = _prepare(program, row)
    reader = program.reader
    if counts is not None:
        _count_sources(reader, row, counts)
    withdrawn = jnp.bool_(False) if program.withdrawn is None else program.withdrawn[row]
    # An unused question has no observer to consume its answer. Keep the
    # original premises in every output slot without advancing those rows.
    active = jnp.bool_(True) if program.active is None else program.active[row]
    initial = _Current(reader.support[row, cards], reader.proof[row, cards, 0],
                       reader.proof[row, cards, 1], suppliers._empty((32,)),
                       withdrawn, active)

    if program.imports is None:
        def snapshot(number, previous):
            """Publish every SELF stage, including a settled donor."""
            # Even a repeated packet must be present at its expected address.
            result = jax.lax.cond(
                previous.active,
                lambda: _advance(program, (words, proof), row, previous, jnp.bool_(False))[0],
                lambda: previous)
            _publish(output, number, row, result, reader.observer[row])
            return result

        final = jax.lax.fori_loop(0, 4, snapshot, initial)
    else:
        def unfinished(carry):
            """Stop after the last useful import or a convention withdrawal."""
            # An initial withdrawal still needs its first recovery barrier.
            # It clears evidence and restores Grounded. Later imports cannot
            # revive a withdrawal, even if another SELF stage remains active.
            number, previous, _ = carry
            return (number < 4) & previous.active & ((number == 0) | ~previous.simplified)

        def visit(carry):
            """Import one donor and reconsider only affected conclusions."""
            # Imported suppliers can improve despite identical support.
            number, prior, dirty = carry
            incoming, pending = _import(program.imports, row, number, prior)
            changed = jnp.max((incoming.words != prior.words).astype(jnp.int32)) != 0
            revisit = dirty | changed | incoming.simplified
            result, dirty = jax.lax.cond(
                revisit,
                lambda: _advance(program, (words, proof), row, incoming, pending),
                lambda: (incoming._replace(active=pending | revisit), revisit))
            return number + 1, result, dirty

        start = jnp.int32(0), initial, jnp.bool_(True)
        _, final, _ = jax.lax.while_loop(unfinished, visit, start)
        _finish(program, output, row, final)
    if output.matched is not None:
        _match(program, row, final, output.matched)


def _question(program, words, proof, output, counts):
    """Enter the conditioning sweep only when a clue has a reader.

    Args:
        program: One selected recipient and its eight changing readers.
        words: Scratch support used by the chronological walk.
        proof: Scratch evidence for each support word.
        output: Deposited SELF snapshots or final foreign answers.
        counts: Ordinary certificates prepared for the four fresh donors.
    """
    # A masked training clue can neither register a record nor affect the
    # actual public state. No other game can import one of its snapshots.
    row = pl.program_id(0)
    asked = program.active[row]

    @pl.when(asked)
    def evaluate():
        """Apply every ordinary rule to the live questions."""
        # All nine participating hands still use the same chronology.
        _kernel(program, words, proof, output, counts, row=row)

    @pl.when(~asked)
    def unused():
        """Pass through the original physical hand for each inactive answer."""
        # All eight foreign rows have the same decision as this donor.
        reader = _located(program.reader, row)
        cards, _ = _coordinates()
        zero = jnp.zeros((32,), jnp.uint32)
        empty = _Current(reader.scope.ground[row, cards], zero, zero,
                         suppliers._empty((32,)), jnp.bool_(False), jnp.bool_(False))
        if program.imports is None:
            return

        # Muted clues never carry a usable answer. Keep the published order
        # fully defined without fetching any inactive SELF or proof history.
        answer = output.matched

        def publish(place):
            """Give one recipient perspective its temporary placeholder."""
            # Omitted evidence cannot reappear through a surviving source.
            _publish(output, 0, place, empty)
            semantic_kernel._write(answer, place, jnp.arange(32), jnp.arange(32) < 20,
                                   empty.words, zero, zero)
            answer.feasible[place] = jnp.uint32(1)
            answer.simplified[place] = jnp.uint32(0)

        base = row // 8 * 9
        publish(base + row % 8 + 1)

        @pl.when(row % 8 == 0)
        def publish_self():
            """Fill the recipient diagonal for this skipped question."""
            # Exactly one worker is responsible for the shared answer.
            publish(base)


def _shape(rows, imports, match=False):
    """Reserve addressable work rows and the exact public stage outputs.

    Args:
        rows: Number of owners in this call.
        imports: Donor schedule, or None for fresh SELF.
        match: Publish the final assignment directly in this pass.

    Returns:
        Scratch and result shape descriptors with native unsigned words.
    """
    # Keeping all stage arrays game-major within each round makes the
    # clockwise donor index independent of the hand's physical seat.
    def field(*axes):
        """Reserve one numerical output without retaining a geometry copy."""
        # Native words also carry flags across the two kernel calls.
        return jax.ShapeDtypeStruct(axes, jnp.uint32)

    stages = 4 if imports is None else 1
    width = _fanout(imports)
    results = rows + rows // width if width else rows
    # Three narrow imports followed by the complete twenty-card answer.
    slots = 32 if imports is None else 20
    words = field(1, results, slots)
    pairs = field(1, results, slots, 2)
    flag = field(stages, results)
    sources = None
    if imports is None or width:
        sources = clue_sources.SourceProofs(words, pairs, pairs, words)
    history = _History(words, pairs, sources, flag, flag if imports is None else None)
    if match:
        # After the last donor import no dependent reader consumes a proof.
        # Keep just the original independent supplier permissions and masks.
        status = field(results)
        evidence = field(results, 20, 2) if imports is None else None
        matched = semantic_kernel._Answer(field(results, 20), evidence, status, status)
        history = history._replace(matched=matched)
        if imports is not None:
            history = history._replace(words=None, proof=None, simplified=None,
                                       sources=sources._replace(dependencies=None))
    words, pairs = field(rows, 20), field(rows, 20, 2)
    counts = _Counts(field(rows, 4), field(rows, 4, 2)) if stages == 4 else None
    return words, pairs, history, counts


def _program(reader, bank, geometry, physical, imports, withdrawn, active, prior=None):
    """Bind each physical reader to the exact history and owner evidence."""
    # Only immutable group coordinates are shared between different readers.
    from . import storage
    games = reader.game
    if isinstance(bank, storage.History):
        # Repeated questions share the observer's original public evidence.
        games, bank = bank.rows[games], bank.original
    agenda = suppliers._Agenda(games, reader.observer, None, None, None,
                               bank.focus_card_ids, geometry)
    return _Program(reader, None, None, agenda, bank.accepted, bank.save_routes,
                    physical, withdrawn, imports, active, prior=prior)


def _execute(reader, bank, geometry, physical, imports, withdrawn=None,
             active=None, prior=None):
    """Run every prepared owner together, keeping the four rounds local.

    Args:
        reader: Original flattened reader rows.
        bank: Retained original records in game and observer order.
        geometry: Corresponding original candidate positions and permissions.
        physical: Per-game physical feasibility.
        imports: None for SELF, otherwise four donor stages and exclusions.
        withdrawn: Pre-existing withdrawals when conditioning a clue.
        active: One flag per owner row, or None for an unconditional sweep.
        prior: Original observer grounds when conditioning a clue.

    Returns:
        In-order history for every participating owner.
    """
    # Only concealed positions can change inside a chronological walk. The
    # same hidden slots, visible suppliers and capacities serve every round.
    program = _program(reader, bank, geometry, physical, imports, withdrawn, active, prior)
    count = reader.game.shape[0]
    match = prior is not None or (imports is not None and imports.frozen is not None)
    output = _shape(count, imports, match)
    if imports is None:
        from . import knowledge
        width = 4 if prior is None else 8
        grants = knowledge.SelfImport(
            jax.ShapeDtypeStruct((count, width, 4), jnp.bool_),
            jax.ShapeDtypeStruct((count, width, 2), jnp.uint32),
            jax.ShapeDtypeStruct((count, width, 4), jnp.uint32))
        output = (*output[:2], output[2]._replace(grants=grants), output[3])
    name = "hsm_four_self" if imports is None else "hsm_four_foreign"
    call = pallas_backend.call(
        _question if match and active is not None else _kernel,
        out_shape=output, grid=(count,), name=name,
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    return call(program)[-2:]


def _flatten(fields, axes):
    """Combine just the original job axes for one set of parallel owners.

    Args:
        fields: Card or evidence arrays with a shared leading job shape.
        axes: Number of leading owner coordinates.

    Returns:
        All numerical fields in the corresponding flattened job order.
    """
    # The order of games, then observers, then clockwise owners is fixed.
    return jax.tree.map(lambda value: value.reshape((-1,) + value.shape[axes:]), fields)


def _readers(inputs, index, seats):
    """Read each incoming hand once in its actual physical frame.

    Args:
        inputs: Working count and original unary premises.
        index: SELF or clockwise foreign coordinates.
        seats: Actual observer seat of every owner.

    Returns:
        A reader queue addressing immutable geometry through original games.
    """
    # Each reader needs only a physical row address. The two calls share
    # the entire immutable bank without gathering its thirteen fields twice.
    games, columns, owners = index
    positions = ((games * inputs.ground.shape[1] + columns) * 5 + owners).ravel()
    shape = owners.shape
    game = jnp.broadcast_to(games, shape).ravel()
    observer = jnp.broadcast_to(seats, shape).ravel()
    scope = _flatten(inputs, 3)._replace(
        cards=inputs.cards[:, 0, 0], revealed=inputs.revealed[:, 0, 0],
        dead=inputs.dead[:, 0, 0], playable=inputs.playable[:, 0, 0],
        bits=inputs.bits[:, 0, 0], owned=None,
        raw=_flatten(inputs.raw[:, :, 0], 2),
        positive=_flatten(inputs.positive[:, :, 0], 2),
        strong=_flatten(inputs.strong[:, :, 0], 2),
        original_dependencies=_flatten(inputs.original_dependencies[:, :, 0], 2))
    return scope_wave.Reader(None, None, scope, game, observer, positions)


def _results(history, shape, seats=None):
    """Restore one numerical history to the caller's original observer axes.

    Args:
        history: Four SELF snapshots or the final foreign answer.
        shape: Game, observer and optional clockwise-owner dimensions.
        seats: Observer seats when gathering the four compact donor snapshots.

    Returns:
        Stage-indexed support, evidence, source certificates and withdrawals.
    """
    # Callers use Boolean qualification and withdrawal, not numeric metadata.
    sources = history.sources
    if sources is not None:
        sources = sources._replace(established=sources.established != 0)
    values = history.words, history.proof, sources
    if seats is not None:
        # Each chronological stage contributes exactly the observer's hand,
        # including its true physical offset in the final full snapshot.
        number = jnp.arange(4)[:, None, None]
        rows = jnp.arange(seats.size)[None, :, None]
        cards = seats.ravel()[None, :, None] * 4 + jnp.arange(4)
        key = _stage_key(history.words, number, rows, cards)
        values = jax.tree.map(lambda field: field[key], values)
    values += (history.simplified != 0,)
    return jax.tree.map(
        lambda field: field.reshape((field.shape[0],) + shape + field.shape[2:]), values)


def advance(inputs, geometry, support, proof, physical, bank, own, foreign, query=None):
    """Publish identical complete owner answers after two bounded GPU phases.

    Args:
        inputs: Original immutable working premises for all owners.
        geometry: Shared original geometry and reading masks.
        support: Original numerical identity domains.
        proof: Original dependencies of those domains.
        physical: Whether physical matching is feasible for each game.
        bank: Retained chronology for every observer.
        own: Actual observer coordinates.
        foreign: Other owners in clockwise order.

    Returns:
        Complete owner answers, four SELF stages, count claims and foreign imports.
    """
    # SELF has no foreign dependency. Each of the other four hands can now
    # consume its donor sequence independently, stopping at its own last change.
    seats = own[2]
    self_rows = _readers(inputs, own, seats)
    self_history, counts = _execute(self_rows, bank, geometry, physical, None)
    owned = seats.reshape((-1, 1)) == jnp.arange(20) // 4
    imports = jax.tree.map(lambda field: field.reshape(seats.shape + field.shape[1:]),
                           self_history.grants)
    self_history = self_history._replace(grants=None)
    sources = _Imports(self_history, owned, None, _flatten(imports, 3), counts, None)
    other_rows = _readers(inputs, foreign, seats[..., None])
    # Every observer finishes SELF, but other owners only contribute
    # to that particular hand. They cannot feed their answers back into SELF.
    requested = None if query is None else query[foreign].reshape(-1)
    other_history, _ = _execute(other_rows, bank, geometry, physical, sources, active=requested)
    stages = _results(self_history, seats.shape, seats)
    complete = _results(other_history, seats.shape + (5,))

    masks = counts.masks.reshape(seats.shape + (4,))
    proof = counts.dependencies.reshape(seats.shape + (4, 2))
    ordinary = clue_sources.SourceProofs(
        masks, proof, jnp.zeros_like(proof), jnp.zeros_like(masks, dtype=jnp.bool_))
    return jax.tree.map(lambda value: value[0], complete), stages[:3], ordinary, imports


def _donors(original, fresh, new_counts, imports, jobs):
    """Keep the changed recipient beside the immutable original SELF stages.

    Args:
        original: Original pre-clue evidence for every donor.
        fresh: Newly conditioned stages of that recipient alone.
        new_counts: Ordinary certificates from that same changed SELF.
        imports: Circular exceptions for the eight affected foreign scopes.
        jobs: Original game and observer positions for those scopes.

    Returns:
        Numerically aligned donor evidence and each foreign job's read index.
    """
    # Changed SELF is the sole donor whose recovery can simplify new owners.
    # Other observers lend their already prepared sequence. Keep their four
    # reads live, including any later change in the evidence alone.
    def flatten(values):
        """Keep the four stages separate while combining game and observer."""
        # Clockwise jobs read the physical seat that supplied the snapshot.
        return values.reshape((4, -1) + values.shape[3:])

    stages = original.self_support, original.self_dependencies, original.self_sources
    counts = _Counts(original.self_count_sources.masks, original.self_count_sources.dependencies)
    valid = jnp.all(original.physical.feasible, axis=-1)
    prepared = _Original(*jax.tree.map(flatten, stages), _flatten(counts, 2), valid)
    addresses = (jobs.games * 5 + jobs.columns).ravel()
    return _Imports(fresh, None, addresses, _flatten(imports, 2), new_counts, prepared)


def _changed_readers(queue):
    """Read only the original hand positions changed by this clue.

    Args:
        queue: One changing SELF or the eight affected foreign scopes.

    Returns:
        Independent numerical owners carrying their original coordinates.
    """
    # The queue already contains both concealed halves and the occupied
    # positions. Replace padding with the ordinary concealed-card sentinel.
    scope = queue.inputs
    reader = scope_wave.Reader(scope.ground & scope.raw, scope.original_dependencies,
                               scope, queue.games, queue.observers, None)
    return _flatten(reader, 2)


def condition(original, queue, bank, active=None):
    """Advance the affected scopes using the same two complete GPU passes.

    Args:
        original: Pre-clue context including committed simplification.
        queue: Recipient SELF and the eight affected foreign readers.
        bank: Unmodified earlier group histories.
        active: Games asking a real question, or None to run every game.

    Returns:
        Matched support, absent proof, sources, feasibility and withdrawal.
    """
    from . import conditioning

    # Conditioning only alters the recipient's original SELF. Other observers
    # keep their unchanged donors and reconsider the recipient's hand alone.
    physical = jnp.all(original.physical.feasible, axis=-1)
    initial = original.simplified[queue.games, queue.columns, queue.owners]
    rest = conditioning._slice_queue(queue._replace(inputs=None), slice(1, None))
    index = queue.games, queue.columns, queue.owners
    shared = _readers(queue.inputs, index, queue.observers)
    rows = shared.indices.reshape(queue.games.shape)
    own = shared._replace(game=queue.games[:, 0], observer=queue.observers[:, 0],
                          indices=rows[:, 0])
    updated, counts = _execute(
        own, bank, original.geometry, physical, None, initial[:, 0], active,
        prior=original.inputs.ground)
    imports = updated.grants
    updated = updated._replace(grants=None)
    donors = _donors(original, updated, counts, imports, rest)
    donors = donors._replace(frozen=(original.support, original.dependencies))
    readers = shared._replace(game=rest.games.ravel(), observer=rest.observers.ravel(),
                              indices=rows[:, 1:].ravel())
    # One SELF row has eight foreign readers. All nine follow the same clue.
    enabled = None if active is None else active[readers.game]
    foreign, _ = _execute(readers, bank, original.geometry, physical, donors,
                          initial[:, 1:].ravel(), enabled)

    # The final proof halves ended at the last donor import. All changes
    # retain their separate supplier permission and failure decisions.
    shape = queue.games.shape
    sources = jax.tree.map(lambda x: x.reshape(shape + x.shape[2:]), foreign.sources)
    sources = sources._replace(established=sources.established != 0)
    answer = foreign.matched
    return (answer.words.reshape((*shape, 20)), None, sources,
            answer.feasible.reshape(shape) != 0, answer.simplified.reshape(shape) != 0)


def evaluate_actor(original, queue, history, imports, active=None):
    """Read the original full observer bank for every discard alternative.

    Args:
        original: Candidate-specific donor inputs and original shared geometry.
        queue: One changed recipient scope per candidate.
        history: Shared bank and each candidate's actual game position.
        imports: Immutable donor exceptions for this question.
        active: Enabled compact candidates, or None for every candidate.

    Returns:
        Final candidate words, evidence, absent sources and withdrawal flags.
    """
    # Each alternative gets the same four fixed actor stages.
    rows, physical, donors, start = actor_inputs(original, queue, history, imports)
    result, _ = _execute(
        rows, history.original, original.geometry, physical, donors, start, active)
    words, proof, _, withdrawn = _results(result, queue.games.shape)
    return words[0], proof[0], None, withdrawn[0]


def actor_inputs(original, queue, history, imports=None):
    """Prepare one immutable actor hand per alternative.

    Args:
        original: Frozen observer evidence.
        queue: Changed recipient coordinates.
        history: Original group bank and game index.
        imports: Existing permissions if prepared in a separate pass.

    Returns:
        Numerical readers, physical status, four donor views and withdrawals.
    """
    # Several questions can read the same original game. Each has its own
    # mutable hand and immutable SELF snapshots in compact candidate order.
    physical = jnp.all(original.physical.feasible, axis=-1)
    start = original.simplified[queue.games, queue.columns, queue.owners].ravel()
    if queue.indices is None:
        # Fused witnesses keep the physical table in source-game order.
        scope = _flatten(queue.inputs, 3)
        rows = scope_wave.Reader(None, None, scope, history.rows, queue.observers.ravel(), None)
    else:
        rows = _changed_readers(queue)._replace(game=history.rows)
    frozen = _History(original.self_support[:, :, 0], original.self_dependencies[:, :, 0],
                      None, None, None)
    source = history.rows if queue.indices is None else None
    donors = _Imports(frozen, None, source, _flatten(imports, 2), None, None)
    return rows, physical, donors, start
