# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read each concealed supplier once for all four targets of an owner."""

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu
import jax.numpy as jnp

from . import pallas_backend, requested_owner
from . import duplicates
from .matching_kernel import union


def _crowded(room, allowed, committed, members, total, words, identities):
    """Check each distinct and potentially exhausted hidden domain only once.

    Args:
        room: Target and identity pairs passing direct copy limits.
        allowed: Independent hidden positions after charging the suppliers.
        committed: Current physical debt for each target and identity.
        members: Equal-domain membership words for all eight hidden slots.
        total: Number of available copies across each domain.
        words: Supported identity words in hidden hand order.
        identities: One identity bit per lane.

    Returns:
        Target and identity pairs that also satisfy the collective copy limit.
    """
    # Every surviving debt is bounded by the available copies of one identity.
    # No domain can fail if its total covers that debt and every member slot.
    slots = jnp.uint32(1) << jnp.arange(8, dtype=jnp.uint32)
    first = members & (jnp.uint32(0) - members)
    size = jax.lax.population_count(members.astype(jnp.int32))
    limit = jnp.max(jnp.max(jnp.where(room, committed, 0), 1), 0)
    tight = (first == slots) & (words != 0) & ~duplicates.singleton(words)
    pending = union(jnp.where(tight & (total < size + limit), slots, 0), 0)

    def test(_, state):
        """Apply one representative's exact occupancy bound to all targets."""
        # The lowest outstanding position uniquely identifies the member set.
        remaining, eligible = state
        bit = remaining & (jnp.uint32(0) - remaining)
        selected = slots == bit
        affected = union(jnp.where(selected, words, 0), 0)
        group = union(jnp.where(selected, members, 0), 0)
        capacity = jnp.sum(jnp.where(selected, total, 0))
        occupancy = jax.lax.population_count((allowed & group).astype(jnp.int32))
        enough = committed + occupancy <= capacity
        return remaining ^ bit, eligible & (enough | ((identities[None, :] & affected) == 0))

    count = jax.lax.population_count(pending.astype(jnp.int32))
    return jax.lax.fori_loop(0, count, test, (pending, room))[1]


def _suppliers(fields, raw, target, frame, publication, visible):
    """Read one visible row or just the concealed positions of an owner.

    Args:
        fields: Physical and qualified independent evidence in this scope.
        raw: Unary identity masks.
        target: Four current owner positions.
        frame: Eight concealed positions and their validity.
        publication: Ready hand evidence including positive clues.
        visible: Whether to fold visible witnesses into identity words.

    Returns:
        Visible words, or concealed membership and its donor masks.
    """
    support, ground, hidden, dead, proof, cards, _, given, readers, _, _ = fields
    _, _, belief, positive, strong, _, _, _ = publication
    slots, valid = frame
    if visible:
        slots = jnp.minimum(jnp.arange(32), 19)
        valid = ~hidden[slots] & (jnp.arange(32) < 20)

    # The first four positions of each concealed frame belong to the owner.
    base = duplicates._sources(
        support[slots], raw[slots], ground[slots], positive[slots], strong[slots],
        jnp.bool_(not visible), jnp.arange(slots.size) < 4, dead[()])
    if visible:
        base = jnp.where(belief[slots] != 0, ground[slots], base)

    # Prefer a shorter independent certificate only for a single identity.
    original = cards if visible else proof
    low, high = original[slots, 0], original[slots, 1]
    left, right = readers[slots, 0], readers[slots, 1]
    def size(word):
        """Count occupied evidence bits on this game board."""
        # The Triton population count instruction reads signed words.
        return jax.lax.population_count(word.astype(jnp.int32))

    better = size(left) + size(right) < size(low) + size(high)
    replace = duplicates.singleton(given[slots]) & ((base == 0) | better)
    donors = jnp.where(replace, given[slots], base)
    lo = cards[slots, 0] | jnp.where(replace, left, low)
    hi = cards[slots, 1] | jnp.where(replace, right, high)
    overlap = (cards[target, 0][:, None] & lo) | (cards[target, 1][:, None] & hi)
    independent = valid & (overlap == 0)
    if visible:
        return union(jnp.where(independent, donors, 0), 1)
    return duplicates._slots(independent, union), donors


def _duplicates(fields, raw, target, hand, publication):
    """Count only when a live target could have another copy."""
    # Every independent duplicate needs a visible copy, a hidden donor or
    # an admitted collective promise. Check that union before counting.
    visible = _suppliers(fields, raw, target, hand, publication, True)
    eligible, donors = _suppliers(fields, raw, target, hand, publication, False)
    possible = union(donors, 0) | fields[9][0][()] | fields[10][0][()]
    relevant = (visible | possible) & fields[1][target] & ~fields[3][()]

    def count():
        """Apply all independent proof and physical occupancy limits."""
        # Keep the ordinary copy test shared with the non-packed path.
        prepared = fields[:7] + ((visible, eligible, donors), None) + fields[9:]
        lanes = jnp.arange(32)
        return duplicates._coverage(
            prepared, target, hand, lanes, lanes, union, _crowded)

    return jax.lax.cond(union(relevant, 0) != 0, count, lambda: jnp.zeros_like(relevant))


def _publish(fields, targets, duplicate, publication, outputs, active=True):
    """Retire old promises and add any ordinary safe response before writing.

    Args:
        fields: Physical evidence and source proofs for this owner.
        targets: Positions in the public hand.
        duplicate: Independently qualified duplicate words.
        publication: Roles, beliefs, public progress and useful membership.
        outputs: Compact fields to retain in ReadyFacts.
        active: Whether this publication can supply facts to the current move.
    """
    # Keep supported identities even in a failed scope. Only valid scopes
    # may publish conventional permissions and useful-copy guarantees.
    roles, ready, belief, positive, strong, playable, members, withheld = publication
    cards, useful, repeated, duties, responses, guaranteed, required = outputs
    slots = jnp.arange(4)
    supported = fields[0][targets]
    dead = fields[3][()]
    permitted = ~withheld[()] & active
    good = supported & (positive[targets] | belief[targets]) & ~dead & ~duplicate
    cards[slots] = supported
    useful[slots] = jnp.where(permitted, good, 0)
    repeated[slots] = jnp.where(permitted, duplicate, 0)
    guaranteed[slots] = (strong[targets] & permitted).astype(jnp.uint32)
    required[()] = jnp.where(permitted, members[()], 0)

    # Play is the first role and the first response. A uniformly playable
    # word in either the full or useful domain independently enables it.
    live = jnp.where(permitted, ~dead, 0)
    channels = jnp.arange(8)
    index = slots[:, None], channels[None, :]
    word = roles[slots[:, None], jnp.minimum(channels[None, :], 5)] & live
    requested_owner.store(duties, index, word, mask=jnp.broadcast_to(channels < 6, word.shape))
    ordinary = (supported != 0) & ((supported & ~playable[()]) == 0)
    ordinary |= (good != 0) & ((good & ~playable[()]) == 0)
    extra = jnp.where(ordinary, roles[slots, 0] & playable[()], 0)
    base = ready[slots[:, None], jnp.minimum(slots[None, :], 2)]
    word = (base | jnp.where(slots[None, :] == 0, extra[:, None], 0)) & live
    requested_owner.store(responses, (slots[:, None], slots[None, :]), word,
                          mask=jnp.broadcast_to(slots < 3, word.shape))


def _kernel(fields, frame, targets, publication, raw, *outputs):
    """Read all four targets and every identity from one original owner scope.

    Args:
        fields: Physical capacity and all independent supplier evidence.
        frame: Concealed slots and their occupancy, in owner-first order.
        targets: Four positions whose duplicate words are requested.
        publication: Optional final hand evidence for the training path.
        raw: Original identity masks in the full publication path.
        *outputs: Duplicate masks alone or the full published hand.
    """
    # Keep the duplicate word in registers through the final readiness rules.
    slots = jnp.arange(4)
    hand = tuple(value[jnp.arange(8)] for value in frame)
    lanes = jnp.arange(32)
    if publication:
        duplicate = _duplicates(fields, raw, targets[slots], hand, publication)
        _publish(fields, targets[slots], duplicate, publication, outputs)
    else:
        outputs[0][slots] = duplicates._coverage(
            fields, targets[slots], hand, lanes, lanes, union, _crowded)


def _selected(order, fields, frame, targets, publication, raw, *outputs):
    """Retain every SELF support and count only requested owner duplicates."""
    # Independent hidden deferral reads SELF even when no role is requested.
    row, active = requested_owner.position(order)
    def hand(field):
        """Use the same physical coordinate for every input and result."""
        return requested_owner.Hand(field, row // (order.shape[0] // field.shape[0]))

    fields, publication, outputs = jax.tree.map(hand, (fields, publication, outputs))
    positions = targets[row, jnp.arange(4)]

    def count():
        """Read supplies, copy capacity and promises of this hand only."""
        if frame[0].shape[-1] == 20:
            # One row per observer supplies the second concealed hand.
            # Diagonal hands occupy the first four lanes alone.
            lanes = jnp.arange(8)
            observer = frame[1][row // 5]
            owner = row % 5
            slots = 4 * jnp.where(lanes < 4, owner, observer) + lanes % 4
            held = frame[0][row, slots] & ((lanes < 4) | (observer != owner))
            concealed = slots, held
        else:
            concealed = tuple(value[row, jnp.arange(8)] for value in frame)
        return _duplicates(fields, hand(raw), positions, concealed, publication)

    needed = active & ~publication[-1][()]
    duplicate = jax.lax.cond(needed, count, lambda: jnp.zeros((4,), jnp.uint32))
    _publish(fields, positions, duplicate, publication, outputs, active)


def project(fields, frame, targets, publication=(), raw=None, order=None):
    """Evaluate four requested owner positions with the same supplier inputs.

    Args:
        fields: Original physical and convention evidence in this scope.
        frame: Concealed positions and occupancy shared with cohort matching.
        targets: Four requested positions in physical hand order.
        publication: Additional evidence for publishing an entire ready hand.
        raw: Original unary identity possibilities in the complete publication.
        order: Optional compact order of the consumers of role and copy facts.

    Returns:
        Duplicate answers or all finished hand facts when requested.
    """
    # The caller maps the original game, observer and owner axes together.
    def shape(*axes):
        """Describe one final word tensor in a single owner scope."""
        # Boolean guarantees are returned as words then converted together.
        prefix = () if order is None else order.shape
        return jax.ShapeDtypeStruct(prefix + axes, jnp.uint32)

    card = shape(4)
    outputs = (card, card, card, shape(4, 6), shape(4, 3), card, shape())
    if order is not None:
        run = pallas_backend.call(
            _selected, out_shape=outputs, grid=order.shape, name="hsm_requested_copies",
            compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
        return run(order, fields, frame, targets, publication, raw)
    call = pallas_backend.call(
        _kernel, out_shape=outputs if publication else card, grid=(1,),
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1),
        name="hsm_copy_projection")
    return call(fields, frame, targets, publication, raw)
