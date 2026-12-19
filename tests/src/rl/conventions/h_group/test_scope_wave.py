"""Check the parallel supplier reduction against chronological proof selection."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import clue_sources, scope_wave, workers


@pytest.mark.jax
@pytest.mark.parametrize("count", [0, 1, 3, 4, 5, 6])
def test_parallel_proofs_preserve_first_identity_and_earliest_cheapest_witness(count):
    """Preserve the complete original certificate, including readers and ties.

    Args:
        count: Number of contributing packets after the unrelated leading row.
    """
    # Different identities cannot displace the first one. Among matching
    # identities, the last two have equal cost but different readers.
    masks = jnp.array([[32, 32, 32], [1, 0, 0], [2, 4, 0], [1, 4, 0],
                       [1, 8, 0], [1, 4, 0], [1, 4, 0]], jnp.uint32)
    dependencies = jnp.array([[0, 0], [7, 7], [0, 7], [1, 3],
                              [3, 1], [0, 1], [1, 0]], jnp.uint32)
    proof = jnp.broadcast_to(dependencies[:, None], masks.shape + (2,))
    readers = jnp.arange(proof.size, dtype=jnp.uint32).reshape(proof.shape)
    packets = clue_sources.SourceProofs(masks, proof, readers, readers[..., 0] % 4 == 0)

    # Reuse the ordinary rule as the independent chronological reference.
    expected = clue_sources.empty(masks.shape[1])
    for index in range(1, count + 1):
        candidate = jax.tree.map(lambda field: field[index], packets)
        expected = clue_sources.choose(expected, candidate)

    actual = scope_wave._choose(packets, jnp.int32(1), jnp.int32(count))
    for observed, reference in zip(actual, expected):
        np.testing.assert_array_equal(observed, reference)


@pytest.mark.jax
def test_active_readers_keep_original_premises_at_the_queue_boundary(monkeypatch):
    """Check the short queue and full path with scattered active addresses.

    Args:
        monkeypatch: Select the parallel layout for this CPU comparison.
    """
    # Each owner has unique evidence. The physical bit is shared by a game,
    # even when its active owners occupy widely separated slots in the queue.
    monkeypatch.setattr(workers, "parallel_tiles", lambda: True)
    bank = SimpleNamespace(accepted=jnp.ones((3, 2, 40), bool))
    geometry = SimpleNamespace(readings=True, program=True)
    games, seats, owners = jnp.indices((3, 2, 5))
    ranks = (jnp.arange(30).reshape(games.shape) * 7 + 1) % 30
    valid = jnp.array([True, False, True])
    evidence = jnp.stack((ranks, 100 + ranks), axis=-1)

    def advance(proof, owner, bank, game, observer, physical, geometry, live):
        """Read each gathered field and report the chosen workspace width."""
        # A full batch broadcasts feasibility. Packed owners get it directly.
        shape = (physical.size,) + (1,) * (live.ndim - 1)
        shown = jnp.broadcast_to(physical.reshape(shape), live.shape)
        return proof, owner, game, observer, shown, jnp.full(live.shape, live.size)

    for count in (0, 1, 5, 6, 7, 30):
        active = ranks < count
        result = scope_wave.advance_needed(
            advance, evidence, owners, bank, games, seats, valid, geometry, active)
        width = 6 if count <= 6 else 30
        expected = evidence, owners, games, seats, valid[games], jnp.full(games.shape, width)
        for actual, original in zip(result, expected, strict=True):
            np.testing.assert_array_equal(actual[active], original[active])


@pytest.mark.jax
def test_frozen_self_offers_follow_the_original_observer_through_compaction(monkeypatch):
    """Check the shared SELF donor with multiple recipients and a short queue.

    Args:
        monkeypatch: Exercise the full parallel schedule on CPU.
    """
    # Each observer offers a different pair of evidence words. Two owners in
    # one game can consume the same offer, including at the exact queue limit.
    monkeypatch.setattr(workers, "parallel_tiles", lambda: True)
    bank = SimpleNamespace(accepted=jnp.ones((3, 2, 40), bool))
    geometry = SimpleNamespace(readings=True, program=True)
    games, columns, owners = jnp.indices((3, 2, 5))
    observers = 4 - columns
    donor = jnp.arange(12, dtype=jnp.uint32).reshape(3, 2, 2)
    order = jnp.array([29, 0, 25, 11, 4, 15])

    def receive(current, inputs, bank, game, seat, physical, geometry, active, offered):
        """Read the two words at each selected owner and expose the queue size."""
        # The complete branch broadcasts its single donor axis across owners.
        words = jnp.broadcast_to(offered, active.shape + (2,))
        return words, seat, jnp.full(active.shape, active.size)

    for count in (1, 4, 5, 6):
        active = jnp.isin(jnp.arange(30), order[:count]).reshape(games.shape)
        words, seats, sizes = scope_wave.advance_needed(
            receive, owners, owners, bank, games, observers, jnp.ones(3, bool),
            geometry, active, width=5, donor=donor,
        )
        np.testing.assert_array_equal(words[active], donor[games, columns][active])
        np.testing.assert_array_equal(seats[active], observers[active])
        np.testing.assert_array_equal(sizes[active], jnp.full(count, 5 if count <= 5 else 30))
