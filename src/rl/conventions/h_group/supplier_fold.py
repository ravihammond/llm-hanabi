# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Select one original stage per channel before reading the winning proofs."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types, provenance


class SourceProofs(NamedTuple):
    """Keep identity restrictions, target dependencies and visibility separate.

    Attributes:
        masks: Identity words for each current card, or one sparse certificate.
        dependencies: Two-word evidence sets supporting the identity claim.
        readers: Two-word sets recording permitted visible-card reads.
        established: Whether the evidence establishes a usable supplier.
    """

    masks: jax.Array
    dependencies: jax.Array
    readers: jax.Array
    established: jax.Array


def _choice(channel, positions, base):
    """Carry the original stage position above its proof priority.

    Args:
        channel: Chosen cards and source fields in original stage order.
        positions: Current positions that might receive a proof.
        base: Starting location of this channel in the original packet list.

    Returns:
        Cost and location of the last qualifying stage per card.
    """
    # A later stage in one channel takes priority regardless of its price.
    # Once the channel is known, only the price and packet address matter.
    slots, packets = channel
    stage = jnp.arange(slots.size, dtype=jnp.uint32)
    count = jax.lax.population_count(packets.dependencies)
    cost = count[:, 0] + count[:, 1]
    # Four stages in each of two channels need three address bits. The
    # dependency count fits in seven bits and cannot change the stage.
    priority = ((stage + 1) << 16) | (cost << 4) | (stage + base)
    hit = slots[:, None] == positions
    latest = jnp.max(jnp.where(hit, priority[:, None], 0), axis=0)
    return jnp.where(latest != 0, latest & 0xFFFF, jnp.uint32(0xFFFF))


def winner(direct, prompt, cards, positions=None):
    """Choose a stage from two sparse four-stage channels in a single gather.

    Args:
        direct: Ordinary cards and the corresponding original proof packets.
        prompt: Prefix cards and packets, or None for active duties.
        cards: Number of hand positions in the reader.
        positions: Optional subset of positions whose proofs will be consumed.

    Returns:
        Winning source for each physical position, empty if no stage qualified.
    """
    # A direct stage has the earlier address, so a tied Prompt cannot win.
    if positions is None:
        positions = jnp.arange(cards)
    selected = _choice(direct, positions, 0)
    sources = direct[1]
    if prompt is not None:
        selected = jnp.minimum(selected, _choice(prompt, positions, hsm_types.MAX_STAGES))
        sources = jax.tree.map(lambda a, b: jnp.concatenate((a, b)), sources, prompt[1])

    # Keep the price separate from the five proof words. Never mix readers
    # from one claim with dependencies from a different stage.
    valid = selected != 0xFFFF
    index = jnp.where(valid, selected & 7, 0)
    header = sources.masks | (sources.established.astype(jnp.uint32) << 25)
    data = jnp.concatenate((header[:, None], sources.dependencies, sources.readers), -1)
    data = jnp.where(valid[:, None], data[index], 0)
    return SourceProofs(
        data[:, 0] & hsm_types.FULL_IDENTITY_MASK,
        data[:, 1:3], data[:, 3:5], (data[:, 0] >> 25) != 0)


def agreed(results, compatible, permitted):
    """Require exact agreement while combining all the original evidence.

    Args:
        results: Winning stage in each lane and position.
        compatible: All possible lanes, including counterexamples.
        permitted: Permission to establish evidence for each original lane.

    Returns:
        Unanimous claims, with the unions of reader and dependency sets.
    """
    # The bits present in any alternative must all be present in every
    # alternative. A compatible veto contributes an empty claim.
    live = compatible[:, None]
    use = live & permitted[:, None]
    word = jnp.where(use, results.masks, 0)
    missing = jnp.where(live, ~word, 0)
    blocked = live & ~(use & results.established)
    header = word | (blocked.astype(jnp.uint32) << 25)
    evidence = jnp.concatenate((results.dependencies, results.readers), -1)
    values = jnp.concatenate((header[..., None], missing[..., None],
                              jnp.where(use[..., None], evidence, 0)), -1)
    total = provenance.union(values, 0)
    some = total[:, 0] & hsm_types.FULL_IDENTITY_MASK
    same = (some & total[:, 1]) == 0
    return SourceProofs(
        jnp.where(same, some, 0), total[:, 2:4], total[:, 4:6],
        (total[:, 0] >> 25) == 0)
