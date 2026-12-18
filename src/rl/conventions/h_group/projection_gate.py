"""Plan every original group once per owner in a single parallel pass."""

from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu

from . import duplicates, lane_closure, provenance, record_geometry, role_projection, round_kernel
from .matching_kernel import union


class _Ledger(NamedTuple):
    """Immutable observer history projected onto the current physical frame."""

    geometry: object
    accepted: jax.Array
    interpreted: jax.Array
    retired: jax.Array
    alive: jax.Array
    reserved: jax.Array
    target: jax.Array


class _Readers(NamedTuple):
    """Keep each owner and the four target cards in the same numerical row."""

    games: jax.Array
    observers: jax.Array
    targets: jax.Array
    counts: jax.Array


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
    compatible = (masks.possible[group] & focus) != 0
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
    return live | (~accepted & owned & ~ledger.retired[group])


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
    touches = admitted & (ledger.target[game, group[2]] == owner)

    # The existing reservation worker checks every card and visible reader.
    # Only a live reservation can justify visiting it in the first place.
    reserved = accepted & ledger.alive[group] & ((ledger.reserved[group] & ~frame.dead[row]) != 0)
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


def _settled(frame, row):
    """Check the two original copy passes on this warp's concealed positions.

    Args:
        frame: Final owner support and compact two-hand closure inputs.
        row: Numerical owner.

    Returns:
        Whether another local pass would preserve all final owner words.
    """
    # The tuple operations use exactly the standard physical and useful
    # rules. Neither operation can restore an identity lost by the other.
    closure = frame.closure
    hidden = tuple(closure.hidden[row, i] for i in range(8))
    strong = tuple(closure.strong[row, i] for i in range(8))
    capacity = tuple(closure.capacity_words[row, i] for i in range(4))
    indices = tuple(jnp.minimum(closure.indices[row, i], 19) for i in range(8))
    words = tuple(jnp.where(flag, frame.support[row, index], 0)
                  for flag, index in zip(hidden, indices, strict=True))
    counted = lane_closure._count(words, hidden, capacity)
    geometry = lane_closure.Geometry(
        indices, hidden, hidden, strong, capacity, closure.external_once[row],
        closure.external_twice[row], None, frame.dead[row])
    useful, _ = lane_closure._strong(words, jnp.bool_(True), strong, geometry)
    unchanged = jnp.bool_(True)
    for i in range(8):
        unchanged &= (counted[i] & useful[i]) == words[i]
    return unchanged


def _qualify(owners, suppliers, row, targets, original):
    """Apply the shared supplier laws in the same physical card registers.

    Args:
        owners: Immutable evidence of all observers and modeled owners.
        suppliers: Established ordinary and permitted visible sources.
        row: Current numerical owner.
        targets: Output qualifications and original reader words.
        original: Output independent cards for conditional attempts.
    """
    # Use the same four fields that qualify a supplier in a diagnostic scope.
    offsets = jnp.arange(32)
    slots = jnp.minimum(offsets, 19)
    keys = row, slots[:, None], jnp.arange(2)[None, :]

    def read(field):
        """Read a card word or both halves of its transitive proof."""
        # Padded lanes use the last real position and are never published.
        return field[keys] if field.ndim == 3 else field[row, slots]

    sources, visible = jax.tree.map(read, suppliers)
    scope = owners.scope
    facts = SimpleNamespace(
        raw=read(scope.raw), ground=read(scope.ground), positive=read(scope.positive),
        strong=read(scope.strong), hidden=read(scope.hidden), owned=read(scope.owned),
        dead=scope.dead[row], playable=scope.playable[row], bits=read(scope.bits),
        original_dependencies=read(scope.original_dependencies))
    # A hidden donor can use an independent certificate only when none of
    # its readers belongs to the modeled owner's hand.
    involved = jnp.zeros_like(slots, dtype=jnp.uint32)
    for half in (0, 1):
        bits = scope.bits[row, slots, half]
        held = union(jnp.where(facts.owned, bits, 0), 0)
        involved |= suppliers[0].readers[row, slots, half] & held
    independent = sources.established & (involved == 0)
    external = facts.raw & facts.ground
    external &= jnp.where(independent, sources.masks, jnp.uint32((1 << 25) - 1))
    words = jnp.where(facts.hidden & ~facts.owned, external, read(owners.support))
    pl.store(original, (row, offsets), words, mask=offsets < 20)

    result = role_projection._group_supplier_inputs(
        read(owners.proof), sources, facts, visible)
    for value, target in zip(result, targets, strict=True):
        if value.ndim == 1:
            pl.store(target, (row, offsets), value, mask=offsets < 20)
        else:
            key = row, offsets[:, None], jnp.arange(2)[None, :]
            live = jnp.broadcast_to(offsets[:, None] < 20, value.shape)
            pl.store(target, key, value, mask=live)


def _retain(owners, closure, row, target):
    """Publish the same two concealed hands used for all four original rounds.

    Args:
        owners: Independent final owner evidence.
        closure: Physical limits in this warp's registers.
        row: Corresponding numerical owner.
        target: Unpadded limits for this owner's chronological consequences.
    """
    # Occupied concealed slots alone can change under an owner interpretation.
    for index in range(8):
        key = row, index
        target.indices[key] = closure.indices[key]
        target.valid[key] = closure.valid[key]
        target.strong[key] = closure.strong[key]
    for index in range(4):
        target.capacity_words[row, index] = closure.capacity_words[row, index]
    target.external_once[row] = closure.external_once[row]
    target.external_twice[row] = closure.external_twice[row]

    # The remaining occupied cards have a fixed visible assignment.
    offsets = jnp.arange(32)
    slots = jnp.minimum(offsets, 19)
    scope = owners.scope
    visible = (scope.cards[row, slots] >= 0) & ~scope.hidden[row, slots]
    pl.store(target.external, (row, offsets), visible, mask=offsets < 20)


def _kernel(owners, suppliers, ledger, queue, laws, reserve, touches,
            counts, closure, qualified, original, stable):
    """Prepare the complete scheduling and supplier premises in one warp.

    Args:
        owners: Existing final scopes with ordinary support and proofs.
        suppliers: Independently permitted sources for these scopes.
        ledger: Physical records for all five observers.
        queue: Owner-to-observer and hand coordinates.
        laws: Chronological role schedule for each owner.
        reserve: Independent reservation order.
        touches: Independent touch order.
        counts: Number of required chronological visits.
        closure: Shared copy limits for each alternative of this owner.
        qualified: Final useful-supplier and visible-copy permissions.
        original: Conditional observer permissions before local conditioning.
        stable: Whether ordinary closure has already settled.
    """
    # Use one actual hand and its current evidence for every original group.
    row = pl.program_id(0)
    scope = owners.scope
    capacity = round_kernel._capacities(scope, row)
    limits = round_kernel._closure(owners, row, capacity)
    _retain(owners, limits, row, closure)
    _qualify(owners, suppliers, row, qualified, original)
    frame = SimpleNamespace(cards=scope.cards, hidden=scope.hidden, bits=scope.bits,
                            owned=scope.owned, dead=scope.dead, support=owners.support,
                            closure=limits)
    owned = scope.owned[row, queue.targets[row, jnp.arange(4)]]
    settled = _settled(frame, row)
    stable[row] = settled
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

    closure = lane_closure.Geometry(
        field(8, dtype=jnp.int32), field(8, dtype=bool), None, field(8, dtype=bool),
        field(4), field(), field(), field(20, dtype=bool), None)
    words = field(20)
    flags = field(20, dtype=bool)
    proof = field(20, 2)
    qualified = words, flags, flags, proof, words, proof, words, proof
    return (field(2),) * 3 + (field(dtype=jnp.int32), closure, qualified, words, field(dtype=bool))


def plan(bank, geometry, owners, suppliers):
    """Prepare all three orders beside the owner-specific proof fields.

    Args:
        bank: Shared original ledger.
        geometry: Positions and immutable projection eligibility.
        owners: Numerical reader rows.
        suppliers: Original and visible sources for the same owners.

    Returns:
        Complete owner inputs, group and side schedules, and group counts.
    """
    # No owner needs copies of the shared physical history.
    alive = bank.play_routes.alive.any(-1) | bank.save_routes.alive.any(-1)
    reserved = provenance.union(bank.side_reserved_masks, -1)
    ledger = _Ledger(geometry, bank.accepted, bank.interpreted, bank.belief_retired,
                     alive, reserved, bank.target)
    queue = _Readers(owners.game, owners.observer, owners.targets, bank.count)
    rows = owners.game.size
    run = pl.pallas_call(
        _kernel, out_shape=_shapes(rows), grid=(rows,), name="hsm_owner_plan",
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    keep, reserve, touched, counts, limits, qualified, original, stable = run(
        owners, suppliers, ledger, queue)
    limits = limits._replace(hidden=limits.valid, dead=owners.scope.dead)
    final = owners._replace(closure=limits, qualified=qualified, original=original,
                            settled=stable)
    return final, keep, (reserve, touched), counts
