# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check complete yes-or-no reasoning through the public numerical repair."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import batching
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import occurrence_counters


@pytest.mark.jax
@pytest.mark.parametrize("observer_width", [4, 5])
def test_feasibility_only_preserves_pair_exclusions_and_prior_failure(observer_width):
    """Three mutually distinct cards need three identities in each own game.

    Args:
        observer_width: Four- or five-card hands, with both real hands present.
    """
    # The first game can use A, B, C; the second has only A, B. The third
    # retains a previous rejection even though its newly supplied cards fit.
    fixed = [1 << identity for identity in range(3, 2 * observer_width)]
    domains = jnp.asarray([[7] * 3 + fixed, [3] * 3 + fixed, [7] * 3 + fixed], jnp.uint32)
    pairs = np.zeros((3, observer_width, observer_width, 25), np.uint32)
    for left in range(3):
        for right in range(3):
            if left != right:
                pairs[:, left, right, :3] = [1, 2, 4]

    def ask(domains, previous, pairs):
        """Return only complete feasibility for one mapped game.

        Args:
            domains: This game's card possibilities.
            previous: Whether the original premises were possible.
            pairs: This game's exclusions between observer cards.

        Returns:
            One Boolean per frame, without card notes or an assignment.
        """
        # Generous physical capacities cannot excuse a forbidden same-identity pair.
        return copy_grounding.repair_grounding(
            domains, jnp.ones_like(domains, dtype=jnp.bool_),
            jnp.full(domains.shape[:-1] + (25,), 3, jnp.int8), previous,
            jnp.full_like(domains, -1, dtype=jnp.int8),
            incompatibilities=pairs, feasibility_only=True,
        )

    result = jax.jit(lambda *args: batching.map_games(ask, *args))(
        domains, jnp.asarray([True, True, False]), jnp.asarray(pairs),
    )
    assert result.dtype == jnp.bool_
    assert result.shape == (3,)
    assert result.tolist() == [True, False, False]


@pytest.mark.jax
@pytest.mark.parametrize(
    ("copies", "strong", "minimum", "ceiling", "expected"),
    [(1, True, 0, 2, False), (2, True, 1, 1, False),
     (2, False, 1, 2, False), (2, True, 2, 2, True),
     (2, True, 3, 3, False), (2, True, -1, 2, False)],
)
def test_boolean_cuts_keep_physical_and_useful_copy_bounds(
    copies, strong, minimum, ceiling, expected,
):
    """Two known A cards must satisfy physical limits and useful promises.

    Args:
        copies: Physical A copies available to both occupied positions.
        strong: Whether both cards can satisfy a useful-copy promise.
        minimum: Required useful A copies.
        ceiling: Maximum useful A copies.
        expected: Feasibility obtained by counting the two known cards directly.
    """
    # The only assignment is A, A. Weak cards cannot discharge a useful floor,
    # and no explanation can spend more physical or useful copies than allowed.
    result = copy_grounding.repair_grounding(
        jnp.asarray([1, 1], jnp.uint32), jnp.ones((2,), jnp.bool_),
        jnp.zeros((25,), jnp.int8).at[0].set(copies), jnp.bool_(True),
        jnp.full((2,), -1, jnp.int8), promised=strong,
        promise_minimums=jnp.zeros((25,), jnp.int8).at[0].set(minimum),
        promise_capacities=jnp.ones((25,), jnp.int8).at[0].set(ceiling),
        feasibility_only=True,
    )
    assert result.shape == ()
    assert bool(result) is expected


@pytest.mark.jax
@pytest.mark.parametrize(("a_positions", "expected"), [(5, True), (3, False), (7, False)])
def test_boolean_occurrences_keep_exact_card_sets_after_self_compaction(a_positions, expected):
    """Require the exact A positions even after removing the empty second hand.

    Args:
        a_positions: Bitset of the positions that must hold A together.
        expected: Whether this set fits the literal cards and two available A copies.
    """
    # The third card must be A. Positions zero and one may be A or B, but
    # exactly the requested whole set must supply A, with at most two copies.
    domains = jnp.asarray([[[3, 3, 1, 0, 0, 0, 0, 0]]], jnp.uint32)
    occurrences = jnp.full((25, 8), 0xFFFFFFFF, jnp.uint32)
    occurrences = occurrences.at[0].set(0).at[0, 0].set(1 << a_positions)
    result = copy_grounding.repair_grounding(
        domains, domains != 0, jnp.full((1, 1, 25), 2, jnp.int8),
        jnp.ones((1, 1), jnp.bool_), jnp.full_like(domains, -1, dtype=jnp.int8),
        occurrence_masks=occurrences, self_hand_size=4, feasibility_only=True,
    )
    assert result.shape == (1, 1)
    assert result.tolist() == [[expected]]


@pytest.mark.jax
def test_boolean_counter_query_keeps_color_resets_and_game_independence():
    """A one-color promise cannot combine cards from opposite color boundaries."""
    # Each of the first two games can keep three cards in one color. The last
    # necessarily mixes red and yellow, even though rank five is unused.
    domains = jnp.asarray([
        [1, 2 | 32, 4 | 64, 1 << 20],
        [32, 64 | 1024, 128 | 2048, 1 << 20],
        [1, 32, 64, 1 << 20],
    ], jnp.uint32)
    counters = occurrence_counters.Counters(
        jnp.zeros((3, 4), jnp.uint32).at[:, 0].set(7),
        jnp.zeros((3, 4), jnp.uint32).at[:, 0].set(
            occurrence_counters.color_mask((1 << 25) - 1),
        ),
        jnp.zeros((3, 4), jnp.int32).at[:, 0].set(1),
    )

    def ask(domains, counters):
        """Keep the counter and card premises together in each mapped game.

        Args:
            domains: Original possibilities in one observer's hand.
            counters: That game's one-color limit on the first three cards.

        Returns:
            Whether a complete assignment satisfies every counter and reset.
        """
        # Zero pair exclusions supply observer geometry without inventing a rule.
        return copy_grounding.repair_grounding(
            domains, domains != 0, jnp.full((1, 25), 3, jnp.int8),
            jnp.ones((1,), jnp.bool_), jnp.full_like(domains, -1, dtype=jnp.int8),
            incompatibilities=jnp.zeros((4, 4, 25), jnp.uint32), counters=counters,
            feasibility_only=True,
        )

    mapped = jax.jit(lambda *args: batching.map_games(ask, *args))
    assert mapped(domains, counters).tolist() == [True, True, False]
    order = jnp.asarray([2, 0, 1])
    reordered = mapped(domains[order], jax.tree.map(lambda value: value[order], counters))
    assert reordered.tolist() == [False, True, True]
