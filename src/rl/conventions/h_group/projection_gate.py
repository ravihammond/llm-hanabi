"""Plan every original group once per owner in a single parallel pass."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu

from . import duplicates
from .matching_kernel import union


class _Ledger(NamedTuple):
    """Immutable observer history projected onto the current physical frame."""

    geometry: object
    accepted: jax.Array
    interpreted: jax.Array
    retired: jax.Array
    alive: jax.Array
    reserved: jax.Array
    members: jax.Array
    touches: jax.Array
    beliefs: jax.Array
    strength: jax.Array


class _Readers(NamedTuple):
    """Keep each owner and the four target cards in the same numerical row."""

    games: jax.Array
    observers: jax.Array
    targets: jax.Array
    counts: jax.Array
    settled: jax.Array


class _Members(NamedTuple):
    """Name current cards in this reader's hand and its evidence frame."""

    owned: tuple
    hidden: tuple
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

    return _Members(select(frame.owned[row, cards]), select(hidden),
                    select(~hidden), select(mutable))


def _intersects(words, index, members):
    """Check whether a recorded premise reads any current member."""
    # A match in either half identifies a common original.
    low = words[(*index, 0)] & members[0]
    high = words[(*index, 1)] & members[1]
    return (low | high) != 0


def _sides(frame, ledger, row, group, members, accepted, admitted):
    """Keep side touches and original reservation proofs independently.

    Args:
        frame: Current public identity availability.
        ledger: Original observer-specific touches and proofs.
        row: Current numerical owner.
        group: One physical observer and all original clue positions.
        members: Stable-ID words shared by this owner's tests.
        accepted: Factual acceptance of each original group.
        admitted: Factual or receiver interpretation of the original group.

    Returns:
        Side reservations and positive touches in original group order.
    """
    # A side reservation must read an original that remains hidden, and
    # cannot use a reader that is now visible.
    game, observer, slot = group
    index = game, observer, slot[:, None], jnp.arange(4)[None, :]
    hidden = _intersects(ledger.members, index, members.hidden)
    visible = _intersects(ledger.members, index, members.visible)
    useful = (ledger.reserved[index] & ~frame.dead[row]) != 0
    eligible = union((hidden & ~visible & useful).astype(jnp.uint32), 1) != 0
    reserved = accepted & ledger.alive[group] & eligible

    # Positive touches on the requested hand can either establish their
    # own belief or constrain an accepted reading of the same focus.
    card = ledger.touches[game, slot[:, None], jnp.arange(4)[None, :]].astype(jnp.int32)
    bit = jnp.uint32(1) << (card & 31).astype(jnp.uint32)
    word = jnp.where(card < 32, members.owned[0], members.owned[1])
    present = (card >= 0) & ((bit & word) != 0)
    positive = (ledger.beliefs[index] != 0) | (accepted[:, None] & (ledger.strength[index] != 0))
    touched = union((present & positive).astype(jnp.uint32), 1) != 0
    return reserved, admitted & touched


def _needed(frame, ledger, row, group, members, touches, accepted, settled):
    """Apply every owner-specific projection test using the current focus.

    Args:
        frame: Hand premises after factual deductions.
        ledger: Shared immutable observer records.
        row: Current owner.
        group: Physical observer and original clue positions.
        members: Positions that can still be narrowed.
        touches: Positive contributions touching the requested hand.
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
    live = owned | (held & linked) | narrows
    live |= held & active & (frame.hidden[row, position] | touches)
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
    reserved, touches = _sides(frame, ledger, row, group, members, accepted, admitted)
    live = _needed(frame, ledger, row, group, members, touches, accepted, settled)
    live |= jnp.max((~owned).astype(jnp.int32)) != 0
    mask = slots < queue.counts[game].astype(jnp.int32)
    bits = jnp.uint32(1) << (slots & 31).astype(jnp.uint32)

    def order(flags):
        """Keep each original group's exact chronological bit."""
        # The upper twelve occupied slots follow all of the lower 32.
        words = jnp.where(flags & mask, bits, 0)
        return union(jnp.where(slots < 32, words, 0), 0), union(jnp.where(slots >= 32, words, 0), 0)

    return order(admitted & live), (order(reserved), order(touches & ~live))


def _kernel(scope, support, ledger, queue, laws, reserve, touches):
    """Write all three chronological plans directly to their consuming rows.

    Args:
        scope: Original visibility and proof fields for each owner.
        support: Factual support before any local alternative.
        ledger: Shared original clues and focus eligibility.
        queue: Numerical owner and target positions.
        laws: Output role contribution schedules.
        reserve: Output reservation schedules.
        touches: Output positive touch schedules.
    """
    from types import SimpleNamespace

    # Hold one observer's complete clue history in two 32-bit registers.
    row = pl.program_id(0)
    frame = SimpleNamespace(cards=scope.cards, hidden=scope.hidden, bits=scope.bits,
                            owned=scope.owned, dead=scope.dead, support=support)
    owned = scope.owned[row, queue.targets[row, jnp.arange(4)]]
    law, side = _schedule(frame, ledger, queue, row, owned, queue.settled[row])
    for dest, values in zip((laws, reserve, touches), (law, *side), strict=True):
        dest[row, 0], dest[row, 1] = values


def plan(bank, geometry, owners, settled):
    """Prepare each original owner without copying hand-wide reservation arrays.

    Args:
        bank: The unchanged original ledger.
        geometry: Positions and immutable projection eligibility.
        owners: Numerical reader rows.
        settled: Whether physical and useful counts are both settled.

    Returns:
        Two chronological words per role, reservation and touch schedule.
    """
    # Share all original observations. Only the owner words leave this pass.
    alive = bank.play_routes.alive.any(-1) | bank.save_routes.alive.any(-1)
    ledger = _Ledger(geometry, bank.accepted, bank.interpreted, bank.belief_retired,
                     alive, bank.side_reserved_masks, bank.side_reserved_dependencies,
                     bank.touched_card_ids, bank.touch_belief_masks, bank.touch_strength)
    queue = _Readers(owners.game, owners.observer, owners.targets, bank.count, settled)
    packet = jax.ShapeDtypeStruct((settled.size, 2), jnp.uint32)
    run = pl.pallas_call(
        _kernel, out_shape=(packet,) * 3, grid=(settled.size,), name="hsm_owner_plan",
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    keep, reservations, touched = run(owners.scope, owners.support, ledger, queue)
    return keep, (reservations, touched)
