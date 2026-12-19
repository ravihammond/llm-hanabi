"""Address only owner publications that the current action consumes."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from . import pallas_backend


def all_hands(support, geometry):
    """Recognize full owner coverage at either the ordinary or revision width."""
    # An actor-only candidate has no reader map. Only explicit revision rows
    # can address the entire five-seat chronology through a single column.
    mapping = getattr(geometry, "focus_position", None)
    if getattr(mapping, "single_reader", False):
        return support.shape[1:] == (1, 5, 20)
    return support.shape[1:] == (5, 5, 20)


def premises(inputs, query):
    """Keep each immutable field at the width of its original producer."""
    # The conventional API needs all three axes. Selected packed owners can
    # address singleton axes directly in the game or observer that owns them.
    from . import knowledge
    if query is None:
        return knowledge.expand_inputs(inputs)
    return inputs._replace(owned=jnp.broadcast_to(inputs.owned, inputs.ground.shape))


def layout(context, targets, visible):
    """Flatten each premise independently without repeating private cards."""
    # The physical coordinates suffice for every field of this hand.
    from .projection_batch import Owner
    prefix = context.support.shape[:3]
    games = jnp.broadcast_to(jnp.arange(prefix[0])[:, None, None], prefix)
    observers = jnp.broadcast_to(context.observer_ids[..., None], prefix)
    owners = Owner(games, observers, context.support, context.dependencies,
                   context.inputs, targets, None, None, None)
    fields = owners, (context.sources, visible), None
    return jax.tree.map(lambda x: x.reshape((-1,) + x.shape[3:]), fields)


def bind(tree, row, size):
    """Address any shared row by its original game or observer number."""
    # Each field has one row per game, per observer or per hand.
    from . import round_kernel
    def address(field):
        """Translate one owner's address to a physical input row."""
        # The axis ratio is static and at most 25.
        stride = size // field.shape[0]
        if stride == 1:
            return field
        local = round_kernel._Row(field, row // stride)
        local.ndim = field.ndim
        return local
    return jax.tree.map(address, tree)


def _pack(words, offsets, order):
    """Put requested hands first and deferred SELF publications at the back."""
    # Each game scatters disjoint active ranks and disjoint inactive ranks.
    game = pl.program_id(0)
    seats = jnp.arange(32)
    row = game * 25 + seats
    word = words[game]
    bit = jnp.uint32(1) << seats.astype(jnp.uint32)
    used = (word & bit) != 0
    before = jax.lax.population_count((word & (bit - jnp.uint32(1))).astype(jnp.int32))
    start = offsets[game] - jax.lax.population_count(word.astype(jnp.int32))
    rank = start + before
    # The complement is ranked from the other end, leaving no padding.
    rest = (order.shape[0] - 1) - (row - rank)
    index = jnp.where(used, rank, rest)
    index = jnp.where(seats < 25, index, order.shape[0] + seats)
    code = jnp.where(used, row, row + order.shape[0])
    pl.store(order, (index,), code, mask=seats < 25)


def addresses(query):
    """Keep the actor column, any alternate giver row and all real clues."""
    # All SELF supports still feed deferral and deduction. A non-acting
    # seat's own role and duplicate words have no consumer in a card move.
    # Clues request the entire matrix. Early discards also need the actor's
    # whole reader row for questions about any recipient.
    if query is None:
        return None
    if query.shape[1] == 1:
        # Sparse revisions ask every owner of their selected reader.
        return jnp.arange(query.size, dtype=jnp.int32)
    requested = jnp.all(query, 1, keepdims=True) | jnp.all(query, 2, keepdims=True)
    bit = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    words = jnp.sum(jnp.where(requested.reshape((-1, 25)), bit, 0), axis=1)
    offsets = jnp.cumsum(jax.lax.population_count(words.astype(jnp.int32)))
    shape = jax.ShapeDtypeStruct((query.size,), jnp.int32)
    run = pallas_backend.call(_pack, grid=words.shape, out_shape=shape,
                              name="hsm_requested_owners",
                              compiler_params={"triton": {"num_warps": 1, "num_stages": 1}})
    return run(words, offsets)


def position(order):
    """Decode the immutable physical hand and its publication demand."""
    # Both parts of the permutation refer to the same physical row layout.
    code = order[pl.program_id(0)]
    active = code < order.shape[0]
    return jnp.where(active, code, code - order.shape[0]), active


class Hand:
    """Expose one owner's evidence through its original physical address."""

    def __init__(self, field, row):
        """Bind the physical hand without gathering the surrounding batch."""
        # The wrapped copy rule expects a single owner, without a batch axis.
        self.field = field
        self.row = row
        self.shape = field.shape[1:]

    def address(self, index):
        """Prefix a hand-local lookup with its immutable owner row."""
        # Scalar evidence passes an empty tuple.
        return (self.row, *index) if isinstance(index, tuple) else (self.row, index)

    def __getitem__(self, index):
        """Read only the requested original positions."""
        # Never realign another owner's proof when moving a card.
        return self.field[self.address(index)]

    def __setitem__(self, index, value):
        """Publish one answer in its original position."""
        # Each owner row has a unique program, selected or deferred.
        self.field[self.address(index)] = value


def store(field, index, value, mask):
    """Keep masked writes in physical order for either scope layout."""
    # Ordinary vmapped copies already have their original row indexed.
    if isinstance(field, Hand):
        index, field = field.address(index), field.field
    pl.store(field, index, value, mask=mask)
