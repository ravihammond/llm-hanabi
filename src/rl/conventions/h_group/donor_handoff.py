# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Transfer prepared hands straight from the selected reader's original solve."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from . import changed_reader, clue_sources, index_kernel, knowledge, pallas_backend
from . import preview_history, workers


def pending(context, giver):
    """Retain the true numerical rows until a response selects its readers."""
    # Pointers stay within this one training transition. Concealed contains
    # every available hand, including hands we can later leave unread.
    final = preview_history._Hand(context.support, context.dependencies, context.sources)
    own = preview_history._Hand(context.self_support, context.self_dependencies, context.self_sources)
    counts = context.self_count_sources
    return preview_history.PreviewHistory(
        giver, jnp.all(context.physical.feasible, -1), None, None, final, own,
        context.feasible, context.simplified, counts.masks, counts.dependencies)


def save(context, giver, packed, query, batch):
    """Keep raw rows only when one packed transition owns the whole request."""
    # External capture and tiled CPU calls retain the public batch-first form.
    # The size of a single workspace may conceal a multi-tile caller. Only
    # an entire batch can retain time as the leading axis of a SELF field.
    if (query is not None and packed and giver.size == batch and workers.parallel_tiles()
            and context.self_count_sources.masks.shape[-1] == 4
            and context.self_support.shape[-1] == 4):
        return pending(context, giver)._replace(physical=context.physical,
                                              indexed=index_kernel.snapshot(context.geometry))
    history = preview_history.capture(context, giver, keep_index=packed)
    return history if query is None else history._replace(physical=context.physical)


def _receive(original, updated, previous, read, write, frames, answer):
    """Deliver the selected five hands and proofs under cumulative withdrawals."""
    # The original observer is still the owner of SELF, independently of
    # where a revision was solved. Projected withdrawals persist until play.
    actor, seat, valid, ground, hidden = frames
    owners = jnp.arange(8)
    slots = jnp.arange(4)
    owner = jnp.minimum(owners, 4)
    masks = original[(*write, owner)] | updated[(*read, owner)]
    masks |= previous.simplified[(*read, owner)]
    own = (jnp.max((masks & (owners == seat)).astype(jnp.int32)) != 0) & valid
    failed = (masks | own) & valid
    possible = (previous.feasible[(*read, owner)] | failed) & valid
    pl.store(answer.feasible, (*write, owners), possible, mask=owners < 5)
    pl.store(answer.simplified, (*write, owners), failed, mask=owners < 5)

    # Only the giver supplies each observer's hidden hand for the preview.
    withdrawn = jnp.max((failed & (owners == actor)).astype(jnp.int32)) != 0
    concealed = (*read, actor, seat * 4 + slots)
    target = (*write, slots)
    preview_history._move_hand(previous.concealed, answer.concealed, concealed, target,
                               withdrawn, hidden[(*write, actor, slots)])
    rows = slots[:, None]
    history = (rows, *read, slots[None, :])
    stages = (rows, *write, slots[None, :])
    preview_history._move_hand(previous.stages, answer.stages, history, stages,
                               own, ground[(*write, seat, slots)])
    answer.count_masks[target] = jnp.where(own, 0, previous.count_masks[(*read, slots)])
    for half in (0, 1):
        proof = previous.count_proofs[(*read, slots, half)]
        answer.count_proofs[(*target, half)] = jnp.where(own, 0, proof)

    # Owner-local sources stay in the original twenty-card frame to this point.
    cards = owner[:, None] * 4 + slots[None, :]
    values = (*read, owner[:, None], cards)
    targets = (*write, owners[:, None], slots[None, :])
    mask = jnp.broadcast_to(owners[:, None] < 5, (8, 4))
    literal = ground[(*write, owner[:, None], slots[None, :])]
    words = jnp.where(failed[:, None], literal, previous.concealed.support[values])
    pl.store(answer.support, targets, words, mask=mask)
    for half in (0, 1):
        proof = previous.concealed.dependencies[(*values, half)]
        pl.store(answer.dependencies, (*targets, half), jnp.where(failed[:, None], 0, proof),
                 mask=mask)


def _kernel(facts, original, previous, revised, rows, ready, answer, *outputs):
    """Use either the complete previous row or its complete replacement."""
    # Address selection happens once before the first certificate is read.
    actor, observer, valid, ground, hidden = facts
    game, column = pl.program_id(0), pl.program_id(1)
    frames = actor[game], observer[game, column], valid[game], ground, hidden
    target = game, column
    if rows is None:
        _receive(original, revised, previous, target, target, frames, answer)
        return

    row = game * 5 + column
    source = rows[row]
    updated, fresh = revised

    def replace():
        """Read a revised observer at its new singleton coordinate."""
        # Only live revised rows receive a nonnegative source.
        _receive(original, updated, fresh, (source, 0), target, frames, answer)

    def keep():
        """Keep every other reader at the current physical coordinate."""
        # No respondent can restore an original failed hand.
        _receive(original, original, previous, target, target, frames, answer)

    jax.lax.cond(source >= 0, replace, keep)
    before, after = ready
    for old, new, out in zip(before, after, outputs, strict=True):
        cols = jnp.arange(pl.next_power_of_2(old.shape[1]))
        live = cols < old.shape[1]
        first = pl.load(old, (row, cols), mask=live)
        second = pl.load(new, (jnp.maximum(source, 0), cols), mask=live & (source >= 0))
        pl.store(out, (row, cols), jnp.where(source >= 0, second, first), mask=live)


def _shape(batch):
    """Arrange all four SELF snapshots in the final chronological order."""
    # Terminal hands carry owner-local columns. Time precedes games in SELF.
    empty = preview_history.empty(batch, 5, 4)
    history = preview_history._empty_hand((4, batch, 5, 4))
    empty = empty._replace(giver=None, valid=None, stages=history)
    return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), empty)


def deliver(facts, original, previous, ready, changes=None):
    """Read original and optional replacement hands exactly once."""
    # A padding entry has an out-of-range destination and cannot win a row.
    size = facts[0].size * 5
    values, layout = jax.tree.flatten(original)
    outputs = ()
    fields = rows = None
    revised = ready.simplified
    if changes is not None:
        slots, fresh = changes
        rows = jnp.full((size,), -1, jnp.int32).at[slots].set(jnp.arange(slots.size), mode="drop")
        revised = ready.simplified, fresh
        before = tuple(x.reshape(size, -1) for x in values)
        after = tuple(x.reshape(slots.size, -1) for x in layout.flatten_up_to(ready))
        outputs = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in before)
        fields = before, after
    run = pallas_backend.call(
        _kernel, out_shape=(_shape(facts[0].size), *outputs), grid=facts[1].shape,
        name="hsm_receive_donors", compiler_params={"triton": {"num_warps": 1, "num_stages": 1}})
    received, *merged = run(facts, original.simplified, previous, revised, rows, fields)
    if merged:
        ready = layout.unflatten(x.reshape(y.shape) for x, y in zip(merged, values, strict=True))
    return received, ready


def prepare(data, snapshot, original, changed, case, slots, giver, derive, project):
    """Repair only real revisions, retaining complete fallback for overflow."""
    # The same cards and owners are used to read every literal override.
    state, physical, base, inputs, geometry, observers = data
    facts = giver, observers, jnp.all(physical.feasible, -1), physical.grounded_masks, physical.observer_masks

    def sparse():
        """Ask the five owners of each changed reader at most once."""
        # Padded slots can read a real game but cannot replace any history.
        source = jnp.minimum(slots, observers.size - 1)
        context, bank = changed_reader._deduce(data, source)
        fresh = pending(context, giver[source // 5])
        withdrawn = original.simplified[source // 5, source % 5][:, None]
        ready = changed_reader._publish(context, bank, withdrawn)
        return deliver(facts, original, snapshot, ready, (slots, fresh))

    def dense():
        """Recover from stale history or an unusually broad response."""
        # A fresh ordinary computation supplies every requested hand.
        context = derive(*data)
        ready = preview_history._project(state, context, changed, project)
        return deliver(facts, original, pending(context, giver), ready)

    options = lambda: deliver(facts, original, snapshot, original), sparse, dense
    moved, ready = jax.lax.switch(case, options)
    counts = clue_sources.SourceProofs(
        moved.count_masks, moved.count_proofs,
        jnp.zeros_like(moved.count_proofs), jnp.zeros_like(moved.count_masks, bool))
    context = knowledge.PreparedContext(
        physical, base, knowledge.expand_inputs(inputs), moved.support, moved.dependencies, None,
        *moved.stages, counts, moved.feasible, observers, moved.simplified, geometry, moved.concealed)
    return context, ready
