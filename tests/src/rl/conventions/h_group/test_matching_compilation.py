# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check reusable compilation through the public matching repair interface."""

import functools

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import batching, copy_grounding, occurrence_counters


def _repair_trace_count(caplog):
    """Count actual JAX tracing diagnostics for the public repair operation.

    Args:
        caplog: Captured logging from the current test.

    Returns:
        Number of repair traces reported by JAX's compilation diagnostics.
    """
    # Observe real compiler preparation without replacing any matching work.
    return sum(
        record.getMessage().startswith(
            "Finished tracing + transforming repair_grounding for pjit"
        )
        for record in caplog.records
    )


@pytest.mark.jax
def test_repair_reuses_tracing_for_values_and_specializes_configuration(caplog):
    """Reuse preparation while preserving dynamic repairs and static output configuration.

    Args:
        caplog: Captured JAX diagnostics establishing actual trace reuse.
    """
    # Start independently of earlier tests, then force two assignments to swap.
    jax.clear_caches()
    valid = jnp.asarray([True, True])
    capacities = jnp.ones((25,), dtype=jnp.int8)
    feasible = jnp.asarray(True)
    matching = jnp.asarray([0, 1], dtype=jnp.int8)
    original = jnp.asarray([1, 2], dtype=jnp.uint32)
    changed = jnp.asarray([2, 1], dtype=jnp.uint32)
    arguments = (valid, capacities, feasible, matching)
    caplog.set_level("WARNING", logger="jax._src.dispatch")

    with jax.log_compiles(True):
        first = copy_grounding.repair_grounding(original, *arguments)
        second = copy_grounding.repair_grounding(changed, *arguments)
        jax.block_until_ready((first, second))
        assert first.matching.tolist() == [0, 1]
        assert second.matching.tolist() == [1, 0]
        assert _repair_trace_count(caplog) == 1

        duplicates = copy_grounding.repair_grounding(
            changed, *arguments, project_duplicate_trash=True
        )
        assert duplicates.matching.tolist() == [1, 0]
        assert duplicates.duplicate_identity_masks.tolist() == [0, 0]
        assert _repair_trace_count(caplog) == 2


@pytest.mark.jax
def test_mapped_repair_preserves_independent_bounded_frame_batches():
    """Keep sparse and full lanes independent when mapping the shared repair."""
    # Keep one sparse lane beside another lane whose every frame is active.
    domains = jnp.broadcast_to(
        jnp.asarray([[1, 2], [2, 1]], dtype=jnp.uint32)[:, None], (2, 9, 2)
    )
    feasible = jnp.ones((2, 9), dtype=jnp.bool_)
    feasible = feasible.at[0, 1:8].set(False)
    matching = jnp.broadcast_to(jnp.asarray([0, 1], dtype=jnp.int8), (2, 9, 2))
    arguments = (
        domains, jnp.ones_like(domains, dtype=jnp.bool_),
        jnp.ones((2, 9, 25), dtype=jnp.int8), feasible, matching,
    )
    repair = functools.partial(
        copy_grounding.repair_grounding,
        project_duplicate_trash=True,
    )

    # Mapping callers and native leading axes must expose identical results.
    direct = repair(*arguments)
    mapped = jax.jit(jax.vmap(repair))(*arguments)
    for expected, actual in zip(jax.tree.leaves(direct), jax.tree.leaves(mapped)):
        assert jnp.array_equal(expected, actual)
    assert mapped.feasible.tolist() == [[True] + [False] * 7 + [True], [True] * 9]
    assert mapped.matching[0, 0].tolist() == [0, 1]
    assert mapped.matching[1].tolist() == [[1, 0]] * 9


@pytest.mark.jax
def test_game_mapped_repair_keeps_distinct_families_and_failed_neighbours():
    """Keep independent, equal, excluded and impossible questions in their games."""
    # A is known on card zero. The other card is A/B until its own game's
    # equality or pair exclusion proves A, B, or a contradiction respectively.
    domains = jnp.asarray([[1, 3, 0, 0]] * 7, jnp.uint32)
    capacities = jnp.zeros((7, 25), jnp.int8).at[:, :2].set(2)
    occurrences = jnp.full((7, 25, 1), 0xFFFF, jnp.uint32)
    occurrences = occurrences.at[jnp.asarray([1, 3]), :2, 0].set(9)
    pairs = jnp.zeros((7, 2, 2, 25), jnp.uint32)
    pairs = pairs.at[jnp.asarray([2, 3]), 0, 1, 0].set(1)
    counters = occurrence_counters.Counters(
        jnp.zeros((7, 4), jnp.uint32).at[5, 0].set(3),
        jnp.zeros((7, 4), jnp.uint32).at[5, 0].set(3),
        jnp.zeros((7, 4), jnp.int32).at[5, 0].set(1).at[6, 0].set(-1),
    )
    arguments = (
        domains, domains != 0, capacities,
        jnp.asarray([True, True, True, True, False, True, True]),
        jnp.full((7, 4), -1, jnp.int8), occurrences, pairs, counters,
    )

    def repair(domains, valid, capacities, feasible, previous, factors, pairs, counters):
        """Use the public numerical boundary with each game's original facts.

        Args:
            domains: Literal identity masks, including two absent positions.
            valid: Occupied-card flags.
            capacities: Original physical-copy ceilings.
            feasible: Previous feasibility; the fifth game must remain failed.
            previous: Missing witnesses that require canonical reconstruction.
            factors: Original identity-local occurrence restrictions.
            pairs: Original directed identity-pair exclusions.
            counters: A one-identity bound and an impossible negative bound.

        Returns:
            Complete support and deterministic assignments for every question.
        """
        # All numerical families use this same production operation.
        return copy_grounding.repair_grounding(
            domains, valid, capacities, feasible, previous,
            occurrence_masks=factors, incompatibilities=pairs, counters=counters,
        )

    # Warm the ordinary JIT first, then use the canonical named game map and
    # return to the ordinary caller. Their compilation contexts must coexist.
    direct = repair(*arguments)
    mapped = jax.jit(lambda *values: batching.map_games(repair, *values))
    result = mapped(*arguments)
    again = repair(*arguments)
    for actual in (direct, result, again):
        assert actual.identity_masks.tolist() == [
            [1, 3, 0, 0], [1, 1, 0, 0], [1, 2, 0, 0], [0] * 4, [0] * 4,
            [1, 1, 0, 0], [0] * 4,
        ]
        assert actual.feasible.tolist() == [True, True, True, False, False, True, False]
        assert actual.matching.tolist() == [
            [0, 0, -1, -1], [0, 0, -1, -1], [0, 1, -1, -1], [-1] * 4, [-1] * 4,
            [0, 0, -1, -1], [-1] * 4,
        ]
        assert actual.duplicate_identity_masks is None
    # Moving neighbours must move only their own answers and failed sentinels.
    order = jnp.asarray([3, 1, 6, 4, 0, 5, 2])
    reordered = mapped(*jax.tree.map(lambda value: value[order], arguments))
    for original, moved in zip(jax.tree.leaves(result), jax.tree.leaves(reordered)):
        assert jnp.array_equal(moved, original[order])


@pytest.mark.jax
@pytest.mark.parametrize("support_only", (False, True))
def test_cross_repair_changes_assignment_demand_without_changing_card_answers(support_only):
    """Keep each game's complete possibilities when its witness request changes.

    Args:
        support_only: Whether this entire consumer has no assignment output.
    """
    # The first game has one assignment: R2/R1/Y1/G1 beside fixed R5/Y3.
    # The second permits three permutations and already has a valid preference.
    domains = jnp.asarray([
        [3, 3, 96, 1024, 16, 128, 0, 0],
        [7, 7, 7, 8, 16, 32, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0],
    ], jnp.uint32)
    occurrences = jnp.full((3, 25, 8), 0xFFFFFFFF, jnp.uint32)
    occurrences = occurrences.at[:2, 0].set(0)
    occurrences = occurrences.at[0, 0, 0].set(1 << 2).at[1, 0, 0].set(6)
    pairs = jnp.zeros((3, 4, 4, 25), jnp.uint32)
    pairs = pairs.at[0, 0, 2, 1].set(1 << 6).at[1, 0, 1, 0].set(1 << 1)
    previous = jnp.full((3, 8), -1, jnp.int8)
    previous = previous.at[1].set(jnp.asarray([1, 0, 2, 3, 4, 5, -1, -1], jnp.int8))

    def repair(cards, factors, exclusions, preferred, requested):
        """Answer one mapped game's original question with its requested witness.

        Args:
            cards: Original card domains, with one leading game coordinate.
            factors: Original exact occurrence restrictions.
            exclusions: Directed pair restrictions on the observer's hand.
            preferred: Previous assignment in the same original card positions.
            requested: One game's dynamic assignment-request flag.

        Returns:
            Full card support, feasibility, duplicate masks and optional witness.
        """
        # Changing output demand never changes the physical or semantic premises.
        return copy_grounding.repair_grounding(
            cards, cards != 0, jnp.ones((1, 25), jnp.int8),
            jnp.ones((1,), jnp.bool_), preferred, occurrence_masks=factors,
            incompatibilities=exclusions,
            recover_matching=None if support_only else requested[0],
            project_duplicate_trash=True,
        )

    mapped = jax.jit(lambda *values: batching.map_games(repair, *values))
    expected = [[2, 1, 32, 1024, 16, 128, 0, 0], [7, 5, 6, 8, 16, 32, 0, 0], [0] * 8]
    witnesses = [[1, 0, 5, 10, 4, 7, -1, -1], [1, 0, 2, 3, 4, 5, -1, -1], [-1] * 8]
    # Reuse the same compiled operation with opposite requests in its neighbours.
    for requests in ([False, True, True], [True, False, False]):
        result = mapped(domains, occurrences, pairs, previous, jnp.asarray(requests))
        assert result.identity_masks.tolist() == expected
        assert result.feasible.tolist() == [True, True, False]
        assert result.duplicate_identity_masks.tolist() == [[0] * 8] * 3
        assert result.matching.tolist() == [
            witness if requested and not support_only else [-1] * 8
            for witness, requested in zip(witnesses, requests)
        ]
