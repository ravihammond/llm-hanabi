# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Prove a foreign chronology cannot affect a settled ordinary import."""

import jax
import jax.numpy as jnp

from . import duplicates
from .matching_kernel import copy_limits, union


def _effects(words, domain, possible, writes, sources, simple, mutable):
    """Identify any uncertain reading, supplier and ambiguous focus choice."""
    # A singleton can only be changed by a real writer. A supplier is
    # admissible now or after another reading removes the remaining veto.
    shared = (words & possible) != 0
    fixed = duplicates.singleton(words)
    uncertain = shared & ((words & ~simple) != 0) & (~fixed | ((words & writes) != 0))
    selected = domain & possible
    useful = ((selected & sources) != 0) & (mutable | ((selected & ~sources) == 0))
    return uncertain | useful, jnp.where(shared & ~fixed, words, 0)


def partitions(accepted, position, observer, current, domain, raw, permissions):
    """Bound every clockwise reader in the observer's one chronological pass.

    Args:
        accepted: Admitted records with padding removed.
        position: Current focus positions or minus one for departed originals.
        observer: Actual seat of this observer.
        current: Exact initial SELF focus support.
        domain: Exact initial SELF supplier view.
        raw: Unary promises, shared with every owner.
        permissions: Possible, writer, supplier, and simple identity masks.

    Returns:
        Five seats that may need a full chronology and all ambiguous choices.
    """
    # A departed focus stays public for all four other hands. A held focus
    # remains visible to the other three unless it belongs to this observer.
    hidden = jnp.uint32(1) << (jnp.maximum(position, 0) // 4).astype(jnp.uint32)
    seats = jnp.uint32(31)
    shared = jnp.where(position // 4 == observer, seats, hidden)
    shared = jnp.where(position >= 0, shared, jnp.uint32(0))
    actual, choices = _effects(current, domain, *permissions, False)

    # Hidden focus is always a subset of raw. An initially ambiguous
    # upper bound covers every later singleton. Allow every source
    # intersecting raw, even when another choice might veto it.
    possible, ambiguous = _effects(raw, raw, *permissions, True)
    affected = jnp.where(actual, seats ^ shared, 0) | jnp.where(possible, shared, 0)
    choices = jnp.where(shared != seats, choices, 0) | jnp.where(shared != 0, ambiguous, 0)
    return union(jnp.where(accepted, affected, 0), 0), union(jnp.where(accepted, choices, 0), 0)


def publish(output, row, frame, active, group, key, position, current, domain):
    """Store two words for this observer's entire foreign-owner fanout."""
    # One original accepted record may span all four or only one reader.
    masks = group.readings
    permissions = masks.possible[key], masks.writers[key], masks.sources[key], masks.simple[key]
    original = frame.raw[row, jnp.maximum(position, 0)]
    first, second = partitions(active, position, frame.owned.seat, current,
                               domain, original, permissions)
    output[row, 0] = first
    output[row, 1] = second


def quiet(scope, row, words, flags, choices):
    """Exclude every count, useful promise and pair pin that could narrow."""
    # Any physical exclusion requires a donor or no remaining local copy.
    # If all domain bits survive even one such collision test, no later
    # import-free repetition can receive a new singleton or evidence.
    valid = jnp.arange(32) < 20
    cards = jnp.minimum(jnp.arange(32), 19)
    held = valid & scope.hidden[row, cards]
    fixed = duplicates.singleton(words)
    broad = union(jnp.where(held & ~fixed, words, 0), 0)
    donors = union(jnp.where(held & fixed, words, 0), 0)
    index = jnp.arange(32)
    positive = scope.capacity[row, jnp.minimum(index, 24)] > 0
    bit = jnp.uint32(1) << index.astype(jnp.uint32)
    available = union(jnp.where((index < 25) & positive, bit, 0), 0)
    spent = (broad & (donors | ~available)) != 0

    # Check singletons of the live domain as well as ordinary singletons.
    # This simultaneously covers mixed strong promises and repeated donors.
    live = jnp.where(valid & scope.strong[row, cards], words & ~scope.dead[row], 0)
    unique = union(jnp.where(duplicates.singleton(live), live, 0), 0)
    _, repeated = copy_limits(live)
    claim = (unique & repeated) != 0
    pair = valid & (jax.lax.population_count(words.astype(jnp.int32)) == 2)
    unstable = (union(jnp.where(pair, words, 0), 0) & choices) != 0
    linked = (flags & (jnp.uint32(1) << scope.owned.seat.astype(jnp.uint32))) != 0
    fault = valid & (scope.cards[row, cards] >= 0) & (words == 0)
    return ~(spent | claim | linked | unstable | (jnp.max(fault.astype(jnp.int32)) != 0))


def apply(program, row, initial, residual):
    """Admit exact imports directly or restart the original ordered solver."""
    from . import round_kernel as rounds

    # An unasked hand keeps its original words without reading a donor.
    def asked():
        """Import the first SELF snapshot and test the shared seat limits."""
        # Every active certificate retains the original proof and tie order.
        imported, pending = rounds._import(program.imports, row, jnp.int32(0), initial)
        flags = program.imports.stages.risk
        donor = row // 4
        valid = quiet(program.reader.scope, row, imported.words,
                      flags[donor, 0], flags[donor, 1])
        done = valid & ~pending & ~imported.simplified
        return jax.lax.cond(done, lambda: imported._replace(active=~done), residual)

    if program.active is None:
        return asked()
    omitted = initial._replace(simplified=initial.active)
    return jax.lax.cond(initial.active, asked, lambda: omitted)
