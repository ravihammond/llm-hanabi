"""Exact residual-capacity subset DP for a bounded Hanabi card frontier.

This prototype owns only the physical standard-deck feasibility seam.  It
accepts either an already compacted frontier or a canonical 50-row Knowledge
Frame domain matrix and returns every identity edge occurring in at least one
complete physical assignment.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

NUM_IDENTITIES = 25
MAX_CARDS = 50
IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
STANDARD_COPY_COUNTS = (3, 2, 2, 2, 1) * 5

_IDENTITY_BITS = jnp.left_shift(
    jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
)
_STANDARD_COUNTS = jnp.asarray(STANDARD_COPY_COUNTS, dtype=jnp.int32)
_LOW_MASK = jnp.uint32(IDENTITY_MASK)


class CompactResult(NamedTuple):
    """Result for a caller-supplied compact frontier."""

    valid_input: jax.Array
    satisfiable: jax.Array
    supported_domains: jax.Array


class FrameResult(NamedTuple):
    """Result for a canonical 50-row physical frame."""

    valid_input: jax.Array
    frontier_within_bound: jax.Array
    satisfiable: jax.Array
    supported_domains: jax.Array
    frontier_count: jax.Array
    residual_counts: jax.Array


class _Geometry(NamedTuple):
    """Static subset topology for one frontier width."""

    choices: jax.Array
    popcounts: jax.Array
    pair_prefix: jax.Array
    pair_choice: jax.Array
    pair_union: jax.Array
    card_bits: jax.Array


def _make_geometry(width: int) -> _Geometry:
    """Build each disjoint prefix/current-subset pair exactly once."""

    choices = np.arange(1 << width, dtype=np.uint32)
    popcounts = np.asarray([int(value).bit_count() for value in choices], np.int32)
    prefix: list[int] = []
    current: list[int] = []
    union: list[int] = []
    for code in range(3**width):
        value = code
        left = 0
        right = 0
        for card in range(width):
            digit = value % 3
            value //= 3
            left |= (digit == 1) << card
            right |= (digit == 2) << card
        prefix.append(left)
        current.append(right)
        union.append(left | right)
    return _Geometry(
        choices=jnp.asarray(choices),
        popcounts=jnp.asarray(popcounts),
        pair_prefix=jnp.asarray(prefix, dtype=jnp.int32),
        pair_choice=jnp.asarray(current, dtype=jnp.int32),
        pair_union=jnp.asarray(union, dtype=jnp.int32),
        card_bits=jnp.left_shift(
            jnp.uint32(1), jnp.arange(width, dtype=jnp.uint32)
        ),
    )


_GEOMETRY_4 = _make_geometry(4)
_GEOMETRY_8 = _make_geometry(8)


def _transition(
    reachable: jax.Array, choice_valid: jax.Array, geometry: _Geometry
) -> jax.Array:
    """Add one identity's disjoint card subset to a reachable prefix."""

    contributes = (
        reachable[geometry.pair_prefix] & choice_valid[geometry.pair_choice]
    )
    return jnp.zeros_like(reachable).at[geometry.pair_union].max(contributes)


def _choice_matrix(
    domains: jax.Array, residual: jax.Array, geometry: _Geometry
) -> jax.Array:
    """Return valid card subsets for every identity."""

    allowed_edges = (domains[:, None] & _IDENTITY_BITS[None, :]) != 0
    allowed_masks = jnp.bitwise_or.reduce(
        jnp.where(
            allowed_edges.T,
            geometry.card_bits[None, :],
            jnp.uint32(0),
        ),
        axis=1,
    )
    contained = (
        geometry.choices[None, :] & ~allowed_masks[:, None]
    ) == jnp.uint32(0)
    fits = geometry.popcounts[None, :] <= residual[:, None]
    return contained & fits


def _reachability_tables(
    choice_valid: jax.Array, geometry: _Geometry
) -> tuple[jax.Array, jax.Array]:
    """Construct exact forward and reverse subset reachability tables."""

    empty = jnp.zeros((geometry.choices.shape[0],), dtype=jnp.bool_).at[0].set(True)

    def step(reachable, valid_choices):
        next_reachable = _transition(reachable, valid_choices, geometry)
        return next_reachable, next_reachable

    _, forward_tail = lax.scan(step, empty, choice_valid)
    forward = jnp.concatenate((empty[None, :], forward_tail), axis=0)
    _, reverse_rows = lax.scan(step, empty, choice_valid[::-1])
    backward = jnp.concatenate((reverse_rows[::-1], empty[None, :]), axis=0)
    return forward, backward


def _supported_domains(
    forward: jax.Array,
    backward: jax.Array,
    choice_valid: jax.Array,
    target: jax.Array,
    geometry: _Geometry,
) -> jax.Array:
    """Union every identity edge used by any complete DP path."""

    remaining = jnp.bitwise_xor(target, geometry.pair_union)

    def collect(supported, inputs):
        identity, prefix_row, suffix_row, valid_choices = inputs
        complete = (
            prefix_row[geometry.pair_prefix]
            & valid_choices[geometry.pair_choice]
            & suffix_row[remaining]
        )
        used_cards = jnp.bitwise_or.reduce(
            jnp.where(
                complete,
                geometry.pair_choice.astype(jnp.uint32),
                jnp.uint32(0),
            )
        )
        has_support = (used_cards & geometry.card_bits) != 0
        identity_bit = jnp.left_shift(jnp.uint32(1), identity.astype(jnp.uint32))
        return supported | jnp.where(has_support, identity_bit, jnp.uint32(0)), None

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    initial = jnp.zeros_like(geometry.card_bits)
    supported, _ = lax.scan(
        collect,
        initial,
        (identity_axis, forward[:-1], backward[1:], choice_valid),
    )
    return supported


def _solve_compact(
    domains: jax.Array,
    frontier_count: jax.Array,
    residual_counts: jax.Array,
    geometry: _Geometry,
) -> CompactResult:
    """Solve one statically padded compact frontier."""

    domains = jnp.asarray(domains, dtype=jnp.uint32)
    frontier_count = jnp.asarray(frontier_count, dtype=jnp.int32)
    residual_counts = jnp.asarray(residual_counts, dtype=jnp.int32)
    width = domains.shape[0]
    safe_count = jnp.clip(frontier_count, 0, width)
    active = jnp.arange(width, dtype=jnp.int32) < safe_count
    count_valid = (frontier_count >= 0) & (frontier_count <= width)
    low_bits_only = jnp.all((domains & ~_LOW_MASK) == 0)
    padding_zero = jnp.all(active | (domains == 0))
    residual_valid = jnp.all(
        (residual_counts >= 0) & (residual_counts <= _STANDARD_COUNTS)
    )
    valid_input = count_valid & low_bits_only & padding_zero & residual_valid
    normalized = jnp.where(active, domains & _LOW_MASK, jnp.uint32(0))
    safe_residual = jnp.clip(residual_counts, 0, _STANDARD_COUNTS)
    choice_valid = _choice_matrix(normalized, safe_residual, geometry)
    forward, backward = _reachability_tables(choice_valid, geometry)
    target = jnp.left_shift(jnp.uint32(1), safe_count.astype(jnp.uint32)) - 1
    raw_satisfiable = forward[-1, target.astype(jnp.int32)]
    satisfiable = valid_input & raw_satisfiable
    supported = _supported_domains(
        forward, backward, choice_valid, target, geometry
    )
    supported = jnp.where(active & satisfiable, supported, jnp.uint32(0))
    return CompactResult(valid_input, satisfiable, supported)


def _compact_ambiguous(
    domains: jax.Array, ambiguous: jax.Array, width: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compact ambiguous full-frame rows into a bounded static prefix."""

    ranks = jnp.cumsum(ambiguous.astype(jnp.int32)) - 1
    frontier_count = jnp.sum(ambiguous, dtype=jnp.int32)
    fits = ambiguous & (ranks < width)
    safe_slots = jnp.clip(ranks, 0, width - 1)
    compact_domains = jnp.zeros((width,), dtype=jnp.uint32).at[safe_slots].max(
        jnp.where(fits, domains, jnp.uint32(0))
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    compact_cards = jnp.full((width,), -1, dtype=jnp.int32).at[safe_slots].max(
        jnp.where(fits, card_axis, jnp.int32(-1))
    )
    return compact_domains, compact_cards, frontier_count


def _solve_frame(
    identity_domains: jax.Array,
    card_valid: jax.Array,
    width: int,
    geometry: _Geometry,
) -> FrameResult:
    """Preprocess, solve, and reconstruct one canonical 50-row frame."""

    domains = jnp.asarray(identity_domains, dtype=jnp.uint32)
    valid_cards = jnp.asarray(card_valid, dtype=jnp.bool_)
    # Protected preparation leaves the full identity mask in unused rows. Their
    # payload is irrelevant because ``card_valid`` owns frame membership.
    normalized = jnp.where(
        valid_cards, domains & _LOW_MASK, jnp.uint32(0)
    )
    low_bits_only = jnp.all(
        ~valid_cards | ((domains & ~_LOW_MASK) == jnp.uint32(0))
    )
    valid_input = low_bits_only
    nonempty = jnp.all(~valid_cards | (normalized != 0))
    singleton = valid_cards & (normalized != 0) & (
        (normalized & (normalized - jnp.uint32(1))) == 0
    )
    singleton_counts = jnp.sum(
        singleton[:, None] & ((normalized[:, None] & _IDENTITY_BITS) != 0),
        axis=0,
        dtype=jnp.int32,
    )
    residual = _STANDARD_COUNTS - singleton_counts
    ambiguous = valid_cards & (normalized != 0) & ~singleton
    compact, compact_cards, frontier_count = _compact_ambiguous(
        normalized, ambiguous, width
    )
    within_bound = frontier_count <= width
    safe_residual = jnp.clip(residual, 0, _STANDARD_COUNTS)
    compact_result = _solve_compact(
        compact, jnp.minimum(frontier_count, width), safe_residual, geometry
    )
    satisfiable = (
        valid_input
        & nonempty
        & within_bound
        & jnp.all(residual >= 0)
        & compact_result.satisfiable
    )
    live_slots = jnp.arange(width, dtype=jnp.int32) < jnp.minimum(
        frontier_count, width
    )
    safe_cards = jnp.maximum(compact_cards, 0)
    ambiguous_support = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32).at[
        safe_cards
    ].max(
        jnp.where(
            live_slots,
            compact_result.supported_domains,
            jnp.uint32(0),
        )
    )
    supported = jnp.where(singleton, normalized, ambiguous_support)
    supported = jnp.where(valid_cards & satisfiable, supported, jnp.uint32(0))
    return FrameResult(
        valid_input,
        within_bound,
        satisfiable,
        supported,
        frontier_count,
        residual,
    )


def _compact_4(domains, frontier_count, residual_counts):
    """Unjitted four-card compact kernel used by JAX transforms."""

    return _solve_compact(domains, frontier_count, residual_counts, _GEOMETRY_4)


def _compact_8(domains, frontier_count, residual_counts):
    """Unjitted eight-card compact kernel used by JAX transforms."""

    return _solve_compact(domains, frontier_count, residual_counts, _GEOMETRY_8)


def _frame_4(identity_domains, card_valid):
    """Unjitted ONTIC full-frame kernel used by JAX transforms."""

    return _solve_frame(identity_domains, card_valid, 4, _GEOMETRY_4)


def _frame_8(identity_domains, card_valid):
    """Unjitted general full-frame kernel used by JAX transforms."""

    return _solve_frame(identity_domains, card_valid, 8, _GEOMETRY_8)


solve_compact_4 = jax.jit(_compact_4)
solve_compact_8 = jax.jit(_compact_8)
solve_compact_4_batch = jax.jit(jax.vmap(_compact_4))
solve_compact_8_batch = jax.jit(jax.vmap(_compact_8))
solve_frame_4 = jax.jit(_frame_4)
solve_frame_8 = jax.jit(_frame_8)
solve_frame_4_batch = jax.jit(jax.vmap(_frame_4))
solve_frame_8_batch = jax.jit(jax.vmap(_frame_8))
