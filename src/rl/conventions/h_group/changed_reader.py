# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Solve just the observer rows touched by a prospective response."""

from flax import struct
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from . import game_topology, knowledge, literal, pallas_backend, preview_history, scope_recovery, storage


@struct.dataclass
class _Rows:
    """Keep original game and reader identities on the shared clue ledger."""

    single_reader = True
    values: jax.Array
    games: jax.Array
    readers: jax.Array

    @property
    def ndim(self):
        """Keep every original record coordinate."""
        # Row lookup changes only an address.
        return self.values.ndim

    @property
    def dtype(self):
        """Maintain the original encoding precision."""
        # All temporal and ownership bits retain their meanings.
        return self.values.dtype

    @property
    def shape(self):
        """Expose the full original ledger axes with the revised leading size."""
        # A candidate can still point to any original stage or source.
        return self.games.shape + self.values.shape[1:]

    def __getitem__(self, key):
        """Return the physical observer's original record in its new row."""
        # Geometry calls use either a local column or the physical seat.
        # The same lookup handles both, keeping the original bit positions.
        row, *rest = key if isinstance(key, tuple) else (key,)
        if self.values.shape[1:3] == (5, storage.GROUPS):
            rest[0] = self.readers[row]
        return self.values[(self.games[row], *rest)]


def _deduce(data, slots):
    """Run the four original stages on the chosen readers and every owner."""
    # The rows are (game, seat) pairs and remain independent throughout.
    state, physical, base, inputs, geometry, _ = data
    games, readers = slots // 5, slots % 5
    seats = readers[:, None]

    def select(field):
        """Select the immutable premise once at its original physical width."""
        # A shared physical card has only one observer position.
        return field[games, readers if field.shape[1] == 5 else 0][:, None]

    base, inputs = jax.tree.map(select, (base, inputs))
    bank, geometry = jax.tree.map(
        lambda x: _Rows(x, games, readers), (state.clues, geometry))
    frames = literal.LiteralSupport(select(physical.grounded_masks), physical.feasible[games],
                                    inputs.capacity, None)
    valid = jnp.all(frames.feasible, axis=-1)
    support, proof = inputs.ground & inputs.raw, inputs.original_dependencies
    revised = state.replace(clues=bank)
    final, stages, counts, imports = knowledge._deduction_rounds(
        revised, inputs, seats, geometry, support, proof, valid)
    context = knowledge._settle_context(revised, frames, base, inputs, geometry, seats, None,
                                        final, stages, counts, imports, valid)
    return context, bank


def _publish(context, bank, withdrawn):
    """Resolve all five original hands of this reader with ordinary projection."""
    # A hypothetical response cannot restore a withdrawn physical claim.
    context = scope_recovery.repair(context, withdrawn)
    requested = jnp.ones(context.feasible.shape, bool)
    topology = game_topology.Topology.standard(5)
    return knowledge.project_ready(context, bank, topology, requested).ready


def _deliver(previous, updates, rows, *outputs):
    """Read a single version for each final observer's hand and proof."""
    # Each destination row corresponds to exactly one real reader.
    row = pl.program_id(0)
    source = rows[row]
    for before, new, answer in zip(previous, updates, outputs, strict=True):
        columns = jnp.arange(pl.next_power_of_2(before.shape[1]))
        live = columns < before.shape[1]
        old = pl.load(before, (row, columns), mask=live)
        current = pl.load(new, (jnp.maximum(source, 0), columns), mask=live & (source >= 0))
        pl.store(answer, (row, columns), jnp.where(source >= 0, current, old), mask=live)


def _merge(original, snapshot, slots, changed, donors):
    """Preserve unchanged observers, including those in a changed game."""
    # All fresh evidence comes from an already verified physical frame.
    initial = snapshot._replace(valid=None, giver=None)
    update = donors._replace(valid=None, giver=None)
    values, layout = jax.tree.flatten((original, initial))
    fresh = layout.flatten_up_to((changed, update))
    size = snapshot.giver.size * 5
    rows = jnp.full((size,), -1, jnp.int32).at[slots].set(jnp.arange(slots.size), mode="drop")
    before = tuple(x.reshape(size, -1) for x in values)
    after = tuple(x.reshape(slots.size, -1) for x in fresh)
    specs = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in before)
    run = pallas_backend.call(_deliver, out_shape=specs, grid=rows.shape,
        name="hsm_patch_observers", compiler_params={"triton": {"num_warps": 1, "num_stages": 1}})
    merged = run(before, after, rows)
    ready, history = layout.unflatten(x.reshape(y.shape) for x,y in zip(merged, values, strict=True))
    return ready, history._replace(valid=snapshot.valid, giver=snapshot.giver)


def small(snapshot, original, data, giver, slots):
    """Revise every requested observer without expanding it to a full game."""
    # Padded rows can read a real position but always have a dropped destination.
    source = jnp.minimum(slots, giver.size * 5 - 1)
    context, bank = _deduce(data, source)
    donors = preview_history.capture(context, giver[source // 5])
    withdrawn = original.simplified[source // 5, source % 5][:, None]
    ready = _publish(context, bank, withdrawn)
    return _merge(original, snapshot, slots, ready, donors)


def refresh(snapshot, original, data, giver, changed, affected, derive, project):
    """Use a dense reconstruction if any observer lacks prior evidence."""
    # A missing prior, changed actor or failed physical match can invalidate
    # all five hands, including unqueried observer rows.
    case, slots = schedule(snapshot, data[1], giver, changed, affected)
    if snapshot.support is None:
        # Ephemeral snapshots can point straight at the unmodified SELF rows.
        from . import donor_handoff
        return donor_handoff.prepare(data, snapshot, original, changed, case, slots, giver, derive, project)

    def dense():
        """Use the original changed-hand reduction for a complete game grid."""
        # All commitments and old decisions survive overflow.
        fresh = derive(*data)
        ready = preview_history._project(data[0], fresh, changed, project)
        return ready, preview_history.capture(fresh, giver)

    options = lambda: (original, snapshot), lambda: small(snapshot, original, data, giver, slots), dense
    ready, donors = jax.lax.switch(case, options)
    failed = original.simplified | ready.simplified
    return preview_history._restore_compact(donors, data, giver, failed), ready


def schedule(snapshot, physical, giver, changed, affected):
    """Choose ordinary, sparse or dense work without truncating a long queue."""
    # Width limits the scratch storage only. A failed frame or a forty-first
    # reader escalates the entire calculation to the exact full-width path.
    invalid = ~snapshot.valid | (snapshot.giver != giver) | ~physical.feasible.all(-1)
    case, slots = preview_history._affected_rows(changed.ravel(), min(40, changed.size))
    return jnp.where(jnp.any(affected & invalid), 2, case), slots
