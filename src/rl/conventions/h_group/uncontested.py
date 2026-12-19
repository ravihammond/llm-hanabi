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


def publish(raw, accepted, table, focus, ground, game, column, observer, risk):
    """Classify the whole accepted history once for every observer.

    Args:
        raw: Final unary constraints before any further clue.
        accepted: Original accepted groups in their chronological positions.
        table: Existing position, evidence and source masks.
        focus: Physical focus position or minus one after departure.
        ground: Current physical domains of every owner.
        game: Local game reference.
        column: Column in the current observer layout.
        observer: Physical seat of this observer.
        risk: Per-observer masks of possible writers and ambiguous choices.
    """
    from . import record_geometry

    # A clue changes one concealed hand. A visible or public focus keeps
    # its identity. Every changing focus remains inside its unary domain.
    slots = jnp.arange(64)
    width = accepted.shape[-1]
    groups = jnp.minimum(slots, width - 1)
    key = game, column, groups
    first = table[(*key, 0)]
    second = table[(*key, 1)]
    public = record_geometry._public_identity(table[(*key, 7)])
    masks = tuple(record_geometry._permission(first, i) for i in (0, 2, 3))
    masks += (record_geometry._permission(second, 5),)
    held = focus[key].astype(jnp.int32)
    card = jnp.maximum(held, 0)
    unary = raw[game, column, card]
    visible = ground[game, column, observer, card]
    current = jnp.where(held >= 0, unary & visible, public)
    domain = jnp.where(held >= 0, visible, public)
    live = (slots < width) & accepted[game, observer, groups]
    flags, choices = partitions(live, held, observer, current, domain, unary, masks)
    risk[game, column, 0] = flags
    risk[game, column, 1] = choices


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


def settled(program, row, words):
    """Look up shared risk at the observer's original physical address."""
    # Explicit revised readers carry a single column. A question retains
    # its actual observer ID even when its history has a different address.
    game = program.reader.game[row]
    observer = program.reader.observer[row] if program.risk.shape[1] == 5 else 0
    flags = program.risk[game, observer, 0]
    choices = program.risk[game, observer, 1]
    return quiet(program.reader.scope, row, words, flags, choices)


def apply(program, row, initial, residual):
    """Use direct one- or two-packet import only for settled hands."""
    from . import round_kernel as rounds

    # The first complete import is necessary even if no history is live.
    def asked():
        """Do not restart the numerical solver after an unchanged donor."""
        # A frozen donor always offers its second snapshot. Even if none
        # of its words change, it can replace an earlier supplier claim.
        updated, pending = rounds._import(program.imports, row, jnp.int32(0), initial)
        exact = settled(program, row, updated.words) & ~updated.simplified
        if program.imports.original is not None:
            def second():
                """Keep proof-only replacements in chronological order."""
                # A changed support or pending donor still uses full recovery.
                later, more = rounds._import(program.imports, row, jnp.int32(1), updated)
                changed = jnp.max((later.words != updated.words).astype(jnp.int32)) != 0
                return later, more | changed | later.simplified

            updated, pending = jax.lax.cond(pending & exact, second, lambda: (updated, pending))
        done = exact & ~pending
        return jax.lax.cond(done, lambda: updated._replace(active=~done), residual)

    if program.active is None:
        return asked()
    omitted = initial._replace(simplified=initial.active)
    return jax.lax.cond(initial.active, asked, lambda: omitted)


def _repeat(program, row, initial, output, idle):
    """Fill the four compact timestamps together for a settled SELF."""
    # All positions and both proof halves are unchanged by this certificate.
    reader = program.reader
    number = jnp.arange(4)
    card = reader.observer[row] * 4 + number
    key = number[:, None], row, number[None, :]
    zero = jnp.zeros((4, 4), jnp.uint32)
    output.words[key] = reader.support[row, card][None, :] | zero
    output.sources.masks[key] = zero
    output.sources.established[key] = jnp.zeros((4, 4), jnp.bool_)
    for half in range(2):
        output.proof[(*key, half)] = reader.proof[row, card, half][None, :] | zero
        output.sources.dependencies[(*key, half)] = zero
        output.sources.readers[(*key, half)] = zero
    output.simplified[number, row] = jnp.zeros(4, jnp.bool_)
    output.active[number, row] = jnp.zeros(4, jnp.bool_)
    return initial._replace(active=~idle, simplified=~idle)


def donor(program, row, initial, words, proof, output):
    """Write one complete SELF or use the original ordered recovery path."""
    from . import round_kernel as rounds

    # If any possibility survives the shared bound, keep every stage.
    def ordered():
        """Read all admissible groups and write the required chronology."""
        # Current scope permissions come from the same immutable reader.
        prepared = rounds._prepare(program, row)

        def snapshot(number, previous):
            """Publish one timestamp even if no new reading is required."""
            # Any remaining slot receives the previous full proof packet.
            result = jax.lax.cond(
                previous.active,
                lambda: rounds._advance(prepared, (words, proof), row, previous, jnp.bool_(False))[0],
                lambda: previous)
            rounds._publish(output, number, row, result, program.reader.observer[row])
            return result

        return jax.lax.fori_loop(0, 4, snapshot, initial)

    if program.risk is None:
        return ordered()
    idle = settled(program, row, initial.words)
    if program.withdrawn is not None:
        idle &= ~initial.simplified
    return jax.lax.cond(idle, lambda: _repeat(program, row, initial, output, idle), ordered)
