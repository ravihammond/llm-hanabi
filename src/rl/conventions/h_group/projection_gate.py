"""Plan every original group once per owner in a single parallel pass."""

from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu

from . import pallas_backend
from . import duplicates, provenance, record_geometry, role_projection, round_kernel
from .matching_kernel import copy_limits, union


class _Ledger(NamedTuple):
    """Immutable observer history projected onto the current physical frame."""

    geometry: object
    accepted: jax.Array
    interpreted: jax.Array
    retired: jax.Array
    alive: jax.Array
    reserved: jax.Array
    target: jax.Array
    positive: jax.Array


class _Readers(NamedTuple):
    """Keep each owner and the four target cards in the same numerical row."""

    games: jax.Array
    observers: jax.Array
    targets: jax.Array
    counts: jax.Array
    order: jax.Array | None = None


class _Members(NamedTuple):
    """Name current cards in this reader's hand and its evidence frame."""

    owned: tuple
    visible: tuple
    mutable: tuple


def _members(frame, row):
    """Summarize the current numerical hand once for all original groups.

    Args:
        frame: Existing owner-specific support and card geometry.
        row: Numerical owner requested by this warp.

    Returns:
        Stable-ID membership words for each projection test.
    """
    # Only actual held cards can be current readers. A replacement draw
    # cannot take a departed supplier's place in a reservation.
    slots = jnp.arange(32)
    cards = jnp.minimum(slots, 19)
    held = (slots < 20) & (frame.cards[row, cards] >= 0)
    hidden = frame.hidden[row, cards]
    mutable = hidden & ~duplicates.singleton(frame.support[row, cards])
    words = tuple(frame.bits[row, cards, half] for half in range(2))

    def select(mask):
        """Retain both halves of a set of original stable IDs."""
        # Cards 32 through 49 occupy the second word.
        return tuple(union(jnp.where(held & mask, word, 0), 0) for word in words)

    return _Members(select(frame.owned[row, cards]), select(~hidden), select(mutable))


def _intersects(words, index, members):
    """Check whether a recorded premise reads any current member."""
    # A match in either half identifies a common original.
    low = words[(*index, 0)] & members[0]
    high = words[(*index, 1)] & members[1]
    return (low | high) != 0


def _needed(frame, ledger, row, group, members, accepted, settled):
    """Apply every owner-specific projection test using the current focus.

    Args:
        frame: Hand premises after factual deductions.
        ledger: Shared immutable observer records.
        row: Current owner.
        group: Physical observer and original clue positions.
        members: Positions that can still be narrowed.
        accepted: Original factual permissions.
        settled: Whether the original physical and useful passes are inert.

    Returns:
        Original clues whose permissions need their complete alternative walk.
    """
    # Apply the same focus restriction to each independent permission word.
    geometry = ledger.geometry
    masks = geometry.projections
    slot = geometry.focus_position[group].astype(jnp.int32)
    position = jnp.maximum(slot, 0)
    held = slot >= 0
    owned = held & frame.owned[row, position]
    focus = jnp.where(held, frame.support[row, position], geometry.focus_public[group])
    possible = masks.possible[group]
    compatible = (possible & focus) != 0
    active = (masks.active[group] & focus) != 0
    linked = (masks.linked[group] & focus) != 0
    writer = (masks.writers[group] & focus) != 0

    # A nonfocus card can still lose a veto after a local narrowing. Never
    # dismiss a rejected interpretation on the strength of factual support.
    narrows = writer & _intersects(geometry.supplier_bits, group, members.mutable)
    narrows |= ~duplicates.singleton(focus) | ~settled
    # A settled foreign focus cannot grant an unrelated card a role. The
    # only remaining effects are touch permissions or independent claims.
    # One visible member already rules out every wholly concealed claim.
    visible = _intersects(geometry.supplier_bits, group, members.visible)
    reader = _intersects(geometry.supplier_bits, group, members.owned)
    # A conditional Finesse can still reserve a lower rank after that veto.
    fallback = (geometry.stage_plan[group] & jnp.uint32(record_geometry.VISIBLE_FINESSE)) != 0
    linked &= reader | ~visible | fallback
    live = owned | (held & linked) | narrows
    live |= held & active & frame.hidden[row, position] & ~visible
    live &= accepted & compatible
    # Rejected readings can borrow only their Grounded focus identities.
    # A missing response or unavailable card cannot be rescued by closure.
    hears = (possible & frame.ground[row, position]) != 0
    return live | (~accepted & owned & ~ledger.retired[group] & hears)


def _schedule(frame, ledger, queue, row, owned, settled):
    """Pack all three chronological orders using this warp's own premises.

    Args:
        frame: Original numerical owner support and visibility.
        ledger: Shared physical observer records.
        queue: Game, observer, group count and settlement positions.
        row: Current independent numerical owner.
        owned: Ownership flags of the four positions receiving permissions.
        settled: Whether this exact hand needs another copy pass.

    Returns:
        Original owner group flags, reserved flags and independent touch flags.
    """
    # Real groups remain in original order. Padded registers may read a
    # valid address but never publish their contents into a membership word.
    slots = jnp.arange(64)
    game = queue.games[row]
    group = game, queue.observers[row], jnp.minimum(slots, ledger.accepted.shape[2] - 1)
    members = _members(frame, row)
    accepted = ledger.accepted[group]
    admitted = accepted | ledger.interpreted[group]
    # A touched card stays in its original recipient's hand until it leaves
    # play. A held focus therefore already selects the only touched owner.
    owner = queue.targets[row, 0] // 4
    # A positive literal clue permanently removes that stable card from
    # touch.new. Only its first touch can supply permission or a reservation,
    # so an accepted inactive touch cannot release another group's exclusion.
    # Rejected interpretations can still add an independent receiver belief.
    # Even after a focus departure the original side can be occupied.
    # Its independent rejected touch must have had a positive word.
    if ledger.alive is None:
        # The original clue records retain a precomputed side flag. Only
        # survivors read the exact current dead-identity mask in _reserved.
        table = ledger.geometry.table
        positive = (table[(*group, 0)] >> jnp.uint32(31)) != 0
        reserve = (table[(*group, 1)] >> jnp.uint32(31)) != 0
    else:
        positive = ledger.positive[group]
        reserve = ledger.alive[group] & ((ledger.reserved[group] & ~frame.dead[row]) != 0)
    touches = admitted & ~accepted & positive
    touches &= ledger.target[game, group[2]] == owner

    # The existing reservation worker checks every card and visible reader.
    # Only a live reservation can justify visiting it in the first place.
    reserved = accepted & reserve
    live = _needed(frame, ledger, row, group, members, accepted, settled)
    live |= jnp.max((~owned).astype(jnp.int32)) != 0
    mask = slots < queue.counts[game].astype(jnp.int32)
    bits = jnp.uint32(1) << (slots & 31).astype(jnp.uint32)

    def order(flags):
        """Keep each original group's exact chronological bit."""
        # The upper twelve occupied slots follow all of the lower 32.
        words = jnp.where(flags & mask, bits, 0)
        return union(jnp.where(slots < 32, words, 0), 0), union(jnp.where(slots >= 32, words, 0), 0)

    return order(admitted & live), (order(reserved), order(touches & ~live))


def _limits(owners, row, capacity):
    """Check both copy rules and count the hazards for later group visits.

    Args:
        owners: Independently prepared hands with all physical source facts.
        row: Current owner and observer.
        capacity: Identity masks with zero, one, two and three copies.

    Returns:
        Whether the original hand is settled and three direct-pin bounds.
    """
    # Keep each physical card in its own lane. A known concealed card
    # consumes a copy whether or not a clue also makes the card useful.
    cards, valid = round_kernel._coordinates()
    scope = owners.scope
    hidden = valid & scope.hidden[row, cards]
    words = owners.support[row, cards]
    singleton = duplicates.singleton(words)
    donors = jnp.where(hidden & singleton, words, 0)
    once, twice, third = copy_limits(donors, three=True)
    zero, one, two, three = capacity
    exhausted = zero | (one & once) | (two & twice) | (three & third)
    reduced = words & ~exhausted
    changed = (reduced != words) & (reduced != 0)
    last = zero | one | (two & once) | (three & twice)

    # Useful cards count visible donors too. Only a hidden receiver can
    # change the result of the settled-hand test.
    strong = valid & (scope.cards[row, cards] >= 0) & scope.strong[row, cards]
    promised = jnp.where(strong & singleton, words & ~scope.dead[row], 0)
    present, repeated = copy_limits(promised)
    denied = (present & ~promised) | repeated
    changed |= strong & ((words & denied) != 0)
    settled = union((hidden & changed).astype(jnp.uint32), 0) == 0

    # A single direct pin can create another singleton only in a two-choice
    # slot. These two masks let every later focus exclude its own pair.
    pair = jax.lax.population_count(words.astype(jnp.int32)) == 2
    any_pair, shared = copy_limits(jnp.where(hidden & pair, words, 0))
    # A duplicate visible promise bars a direct pin even when settled.
    _, external = copy_limits(jnp.where(hidden, 0, promised))
    return settled, (any_pair, shared, last), external == 0


def qualify(frame, row, position):
    """Qualify just one proof or one pending attempt in the original order.

    Args:
        frame: Immutable owner facts, masks and visible sources.
        row: Numerical owner consuming the evidence.
        position: Supplier positions in original response order.

    Returns:
        Local source permissions and original words for conditional attempts.
    """
    # A direct group usually needs neither proof nor attempted response.
    # Dynamic positions stay in registers throughout an actual lookup.
    scope, suppliers = frame.qualified
    slots = position.reshape((32,))
    keys = row, slots[:, None], jnp.arange(2)[None, :]

    def read(field):
        """Read the requested supplier or both halves of its evidence."""
        # Source references keep their complete original card layout.
        return field[keys] if field.ndim == 3 else field[row, slots]

    sources, visible = jax.tree.map(read, suppliers)
    facts = SimpleNamespace(
        raw=read(scope.raw), ground=read(scope.ground), positive=read(scope.positive),
        strong=read(scope.strong), hidden=read(scope.hidden), owned=read(scope.owned),
        dead=scope.dead[row], playable=scope.playable[row], bits=read(scope.bits),
        original_dependencies=read(scope.original_dependencies))
    if len(visible) == 3:
        # The observation pass may have replaced a visible supplier even
        # where no original touch exists. Keep its proof beside its word.
        marked = ~facts.hidden & (visible[0] != 0)
        visible = (jnp.where(marked, facts.ground, visible[1]),
                   jnp.where(marked[:, None], facts.bits, visible[2]))
    involved = jnp.zeros_like(slots, dtype=jnp.uint32)
    own = frame.targets[row, jnp.arange(4)]
    for half in (0, 1):
        held = union(scope.bits[row, own, half], 0)
        involved |= suppliers[0].readers[row, slots, half] & held
    independent = sources.established & (involved == 0)
    external = facts.raw & facts.ground
    external &= jnp.where(independent, sources.masks, jnp.uint32((1 << 25) - 1))
    words = jnp.where(facts.hidden & ~facts.owned, external, read(frame.support))
    values = role_projection._group_supplier_inputs(
        read(frame.proof), sources, facts, visible)
    return tuple(x.reshape(position.shape + x.shape[1:]) for x in values), words.reshape(position.shape)


def _kernel(owners, ledger, queue, laws, reserve, touches, counts, stable, pins):
    """Prepare the complete scheduling and supplier premises in one warp.

    Args:
        owners: Existing final scopes with ordinary support and proofs.
        ledger: Physical records for all five observers.
        queue: Owner-to-observer and hand coordinates.
        laws: Chronological role schedule for each owner.
        reserve: Independent reservation order.
        touches: Independent touch order.
        counts: Number of required chronological visits.
        stable: Whether ordinary closure has already settled.
        pins: Copy limits that every direct alternative can reuse.
    """
    # Use one actual hand and its current evidence for every original group.
    outputs = laws, reserve, touches, counts, stable, pins
    if queue.order is None:
        return _prepare(pl.program_id(0), owners, ledger, queue, *outputs)
    from . import requested_owner

    row, active = requested_owner.position(queue.order)
    owners = requested_owner.bind(owners, row, queue.order.shape[0])
    pl.when(active)(lambda: _prepare(row, owners, ledger, queue, *outputs))


def _prepare(row, owners, ledger, queue, laws, reserve, touches, counts, stable, pins):
    """Build all three chronological orders only for a demanded hand."""
    # Deferred rows have no reader in the owner kernel.
    scope = owners.scope
    capacity = round_kernel._capacities(scope, row)
    frame = SimpleNamespace(cards=scope.cards, hidden=scope.hidden, bits=scope.bits,
                            owned=scope.owned, dead=scope.dead, support=owners.support,
                            ground=scope.ground)
    owned = scope.owned[row, queue.targets[row, jnp.arange(4)]]
    settled, bounds, direct = _limits(owners, row, capacity)
    for output, word in zip(pins, bounds, strict=True):
        output[row] = word
    stable[row] = settled & direct
    law, side = _schedule(frame, ledger, queue, row, owned, settled)
    for dest, values in zip((laws, reserve, touches), (law, *side), strict=True):
        dest[row, 0], dest[row, 1] = values
    counts[row] = (jax.lax.population_count(law[0].astype(jnp.int32))
                   + jax.lax.population_count(law[1].astype(jnp.int32)))


def _shapes(rows):
    """Use the existing card, proof and concealed-hand dimensions for output."""
    # Each scheduled owner needs the same four-card hand and eight slots.
    def field(*axes, dtype=jnp.uint32):
        """Describe an owner operand in its unpadded output layout."""
        # A scalar is also a separate slot for each owner.
        return jax.ShapeDtypeStruct((rows, *axes), dtype)

    fields = field(dtype=jnp.int32), field(dtype=bool)
    return (field(2),) * 3 + fields + ((field(),) * 3,)


def plan(bank, geometry, owners, suppliers, order=None):
    """Prepare all three orders beside the owner-specific proof fields.

    Args:
        bank: Shared original ledger.
        geometry: Positions and immutable projection eligibility.
        owners: Numerical reader rows.
        suppliers: Original and visible sources for the same owners.
        order: Optional physical owner permutation derived from action demand.

    Returns:
        Complete owner inputs, group and side schedules, and group counts.
    """
    # No owner needs copies of the shared physical history.
    alive = reserved = positive = None
    if not isinstance(geometry, record_geometry.PackedGroups):
        alive = bank.play_routes.alive.any(-1) | bank.save_routes.alive.any(-1)
        reserved = provenance.union(bank.side_reserved_masks, -1)
        positive = (bank.touch_belief_masks != 0).any(-1)
    ledger = _Ledger(geometry, bank.accepted, bank.interpreted, bank.belief_retired,
                     alive, reserved, bank.target, positive)
    queue = _Readers(owners.game, owners.observer, owners.targets, bank.count, order)
    rows = owners.game.size
    run = pallas_backend.call(
        _kernel, out_shape=_shapes(rows), grid=(rows,), name="hsm_owner_plan",
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    keep, reserve, touched, counts, stable, pins = run(owners, ledger, queue)
    final = owners._replace(qualified=(owners.scope, suppliers), settled=stable)
    return final, keep, (reserve, touched, pins), counts
