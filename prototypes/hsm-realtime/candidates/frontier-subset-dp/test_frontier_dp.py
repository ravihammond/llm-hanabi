"""Correctness tests for the isolated frontier subset-DP prototype."""

from __future__ import annotations

import contextlib
import io
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from frontier_dp import (
    MAX_CARDS,
    NUM_IDENTITIES,
    STANDARD_COPY_COUNTS,
    solve_compact_4,
    solve_compact_4_batch,
    solve_compact_8,
    solve_compact_8_batch,
    solve_frame_4,
    solve_frame_4_batch,
    solve_frame_8,
    solve_frame_8_batch,
)
from oracle import brute_force_oracle, matching_oracle


def _residual(**overrides: int) -> np.ndarray:
    """Return standard residual counts with decimal identity keys overridden."""

    values = np.asarray(STANDARD_COPY_COUNTS, dtype=np.int32)
    for identity, value in overrides.items():
        values[int(identity)] = value
    return values


def _as_host(result) -> tuple[bool, bool, tuple[int, ...]]:
    """Convert a compact JAX result into the oracle's comparable fields."""

    return (
        bool(result.valid_input),
        bool(result.satisfiable),
        tuple(int(value) for value in result.supported_domains),
    )


def _make_full_frame(
    fixed_counts: np.ndarray, ambiguous_domains: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Build one canonical padded frame from singleton counts and a frontier."""

    rows: list[int] = []
    for identity, count in enumerate(fixed_counts):
        rows.extend([1 << identity] * int(count))
    rows.extend(ambiguous_domains)
    assert len(rows) <= MAX_CARDS
    domains = np.zeros(MAX_CARDS, dtype=np.uint32)
    valid = np.zeros(MAX_CARDS, dtype=np.bool_)
    domains[: len(rows)] = rows
    valid[: len(rows)] = True
    return domains, valid


def test_empty_exhausted_duplicate_and_unsupported_edges() -> None:
    """Exercise the core physical edge cases and exact support filtering."""

    capacities = np.zeros(NUM_IDENTITIES, dtype=np.int32)
    capacities[0] = 1
    capacities[1] = 1
    result = solve_compact_4(
        jnp.asarray([1, 3, 0, 0], dtype=jnp.uint32), 2, capacities
    )
    assert _as_host(result) == (True, True, (1, 2, 0, 0))

    empty = solve_compact_4(
        jnp.asarray([0, 0, 0, 0], dtype=jnp.uint32), 1, capacities
    )
    assert _as_host(empty) == (True, False, (0, 0, 0, 0))

    exhausted = solve_compact_4(
        jnp.asarray([1, 0, 0, 0], dtype=jnp.uint32),
        1,
        np.zeros(NUM_IDENTITIES, dtype=np.int32),
    )
    assert _as_host(exhausted) == (True, False, (0, 0, 0, 0))

    duplicate_capacity = np.zeros(NUM_IDENTITIES, dtype=np.int32)
    duplicate_capacity[0] = 2
    duplicate = solve_compact_4(
        jnp.asarray([1, 1, 0, 0], dtype=jnp.uint32), 2, duplicate_capacity
    )
    assert _as_host(duplicate) == (True, True, (1, 1, 0, 0))


@pytest.mark.parametrize(
    ("domains", "count", "residual"),
    [
        ([1 << 25, 0, 0, 0], 1, _residual()),
        ([1, 2, 0, 0], 1, _residual()),
        ([0, 0, 0, 0], -1, _residual()),
        ([0, 0, 0, 0], 5, _residual()),
        ([0, 0, 0, 0], 0, _residual(**{"0": -1})),
        ([0, 0, 0, 0], 0, _residual(**{"4": 2})),
    ],
)
def test_malformed_compact_inputs_are_rejected(domains, count, residual) -> None:
    """Return an explicit invalid status instead of approximating bad inputs."""

    result = solve_compact_4(jnp.asarray(domains, dtype=jnp.uint32), count, residual)
    assert not bool(result.valid_input)
    assert not bool(result.satisfiable)
    assert not np.asarray(result.supported_domains).any()


def test_n_zero_four_eight_and_padding() -> None:
    """Cover both static kernels and their prefix-padding convention."""

    empty = solve_compact_4(
        jnp.zeros(4, dtype=jnp.uint32), 0, _residual()
    )
    assert _as_host(empty) == (True, True, (0, 0, 0, 0))

    four_domains = np.asarray([3, 3, 12, 12], dtype=np.uint32)
    four = solve_compact_4(four_domains, 4, _residual())
    assert _as_host(four) == (
        True,
        True,
        tuple(int(value) for value in four_domains),
    )

    eight_domains = np.asarray([(1 << card) | (1 << (card + 1)) for card in range(8)], dtype=np.uint32)
    eight = solve_compact_8(eight_domains, 8, _residual())
    expected = matching_oracle(eight_domains, 8, STANDARD_COPY_COUNTS)
    assert _as_host(eight) == (
        expected.valid_input,
        expected.satisfiable,
        expected.supported_domains,
    )


def test_exhaustive_two_card_three_identity_reduction() -> None:
    """Exhaust every reduced domain/capacity instance, including empties."""

    cases: list[tuple[np.ndarray, int, np.ndarray]] = []
    for domain_a, domain_b in product(range(8), repeat=2):
        for cap_a, cap_b, cap_c in product(range(4), range(3), range(3)):
            residual = np.zeros(NUM_IDENTITIES, dtype=np.int32)
            residual[:3] = (cap_a, cap_b, cap_c)
            domains = np.asarray([domain_a, domain_b, 0, 0], dtype=np.uint32)
            cases.append((domains, 2, residual))
    batch_domains = jnp.asarray(np.stack([case[0] for case in cases]))
    batch_counts = jnp.asarray([case[1] for case in cases], dtype=jnp.int32)
    batch_residual = jnp.asarray(np.stack([case[2] for case in cases]))
    actual = solve_compact_4_batch(batch_domains, batch_counts, batch_residual)
    actual = jax.device_get(actual)
    for index, case in enumerate(cases):
        expected = brute_force_oracle(*case)
        assert bool(actual.valid_input[index]) == expected.valid_input
        assert bool(actual.satisfiable[index]) == expected.satisfiable
        assert tuple(int(value) for value in actual.supported_domains[index]) == expected.supported_domains


def test_fixed_seed_random_differential_and_vmap() -> None:
    """Compare 128 heterogeneous width-eight cases with scalar matching."""

    rng = np.random.default_rng(20260826)
    cases: list[tuple[np.ndarray, int, np.ndarray]] = []
    for _ in range(128):
        count = int(rng.integers(0, 9))
        residual = np.asarray(
            [rng.integers(0, limit + 1) for limit in STANDARD_COPY_COUNTS],
            dtype=np.int32,
        )
        domains = np.zeros(8, dtype=np.uint32)
        for card in range(count):
            allowed = rng.choice(NUM_IDENTITIES, size=int(rng.integers(0, 7)), replace=False)
            domains[card] = np.bitwise_or.reduce(
                np.left_shift(np.uint32(1), allowed.astype(np.uint32)),
                initial=np.uint32(0),
            )
        cases.append((domains, count, residual))
    actual = solve_compact_8_batch(
        jnp.asarray(np.stack([case[0] for case in cases])),
        jnp.asarray([case[1] for case in cases], dtype=jnp.int32),
        jnp.asarray(np.stack([case[2] for case in cases])),
    )
    actual = jax.device_get(actual)
    for index, case in enumerate(cases):
        expected = matching_oracle(*case)
        assert bool(actual.valid_input[index]) == expected.valid_input
        assert bool(actual.satisfiable[index]) == expected.satisfiable
        assert tuple(int(value) for value in actual.supported_domains[index]) == expected.supported_domains


def test_full_frame_preprocessing_reconstruction_and_bound_status() -> None:
    """Keep singleton consumption and ambiguity-bound failure observable."""

    fixed = np.asarray(STANDARD_COPY_COUNTS, dtype=np.int32)
    fixed[0] -= 1
    fixed[1] -= 1
    domains, valid = _make_full_frame(fixed, [3, 3])
    result = solve_frame_4(domains, valid)
    assert bool(result.valid_input) and bool(result.frontier_within_bound)
    assert bool(result.satisfiable) and int(result.frontier_count) == 2
    assert tuple(int(value) for value in result.residual_counts[:2]) == (1, 1)
    np.testing.assert_array_equal(np.asarray(result.supported_domains), domains)

    overflow_domains, overflow_valid = _make_full_frame(
        np.zeros(NUM_IDENTITIES, dtype=np.int32), [3] * 5
    )
    narrow = solve_frame_4(overflow_domains, overflow_valid)
    wide = solve_frame_8(overflow_domains, overflow_valid)
    assert bool(narrow.valid_input) and not bool(narrow.frontier_within_bound)
    assert not bool(narrow.satisfiable)
    assert bool(wide.frontier_within_bound) and bool(wide.satisfiable)


def test_full_frame_empty_negative_residual_and_source_padding() -> None:
    """Distinguish infeasibility, malformed live rows, and ignored padding."""

    domains = np.zeros(MAX_CARDS, dtype=np.uint32)
    valid = np.zeros(MAX_CARDS, dtype=np.bool_)
    valid[0] = True
    empty = solve_frame_4(domains, valid)
    assert bool(empty.valid_input) and not bool(empty.satisfiable)

    domains[:4] = 1
    valid[:4] = True
    negative = solve_frame_4(domains, valid)
    assert bool(negative.valid_input) and int(negative.residual_counts[0]) == -1
    assert not bool(negative.satisfiable)

    domains[:] = 0
    valid[:] = False
    domains[49] = 1
    padded = solve_frame_4(domains, valid)
    assert bool(padded.valid_input) and bool(padded.satisfiable)
    assert not np.asarray(padded.supported_domains).any()

    domains[:] = 0
    domains[0] = 1 << NUM_IDENTITIES
    valid[0] = True
    malformed = solve_frame_4(domains, valid)
    assert not bool(malformed.valid_input) and not bool(malformed.satisfiable)


def test_source_shaped_full_padding_matches_protected_matcher() -> None:
    """Differ against the matcher on full-mask unused rows and deal geometry."""

    from obl.obl_train.conventions.h_group.solver.matching import (
        enforce_copy_feasibility,
    )

    full = np.uint32((1 << NUM_IDENTITIES) - 1)
    domains = np.full((2, MAX_CARDS), full, dtype=np.uint32)
    valid = np.zeros((2, MAX_CARDS), dtype=np.bool_)
    domains[0, 0] = 1
    valid[0, 0] = True
    domains[1, :16] = np.left_shift(
        np.uint32(1), np.arange(16, dtype=np.uint32)
    )
    valid[1, :20] = True

    candidate = solve_frame_4_batch(jnp.asarray(domains), jnp.asarray(valid))
    protected = jax.jit(jax.vmap(enforce_copy_feasibility))(
        jnp.asarray(domains), jnp.asarray(valid)
    )
    candidate, protected = jax.device_get((candidate, protected))
    assert np.asarray(candidate.valid_input).all()
    assert np.asarray(candidate.frontier_within_bound).all()
    np.testing.assert_array_equal(candidate.satisfiable, protected.satisfiable)
    np.testing.assert_array_equal(
        candidate.supported_domains, protected.identity_domains
    )


def test_actual_prepared_turn_zero_frame_matches_protected_matcher() -> None:
    """Differ on one bounded frame produced by protected preparation."""

    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl

    from llm_hanabi.game_seed import key_from_game_seed
    from obl.obl_train.conventions.h_group.replay import CanonicalReplay
    from obl.obl_train.conventions.h_group.solver.capacities import (
        selected_runtime_shape,
    )
    from obl.obl_train.conventions.h_group.solver.cardinality import (
        propagate_cardinalities,
    )
    from obl.obl_train.conventions.h_group.solver.matching import (
        enforce_copy_feasibility,
    )
    from obl.obl_train.conventions.h_group.solver.plan_compilation import (
        compile_action_local_plan,
        knowledge_frame_id,
    )
    from obl.obl_train.conventions.h_group.solver.propagation import (
        prepare_knowledge_frame_domains,
    )
    from obl.obl_train.conventions.h_group.solver.state import initialize_solver_state
    from obl.obl_train.conventions.h_group.solver.vocabulary import (
        KnowledgeFrameKind,
    )

    environment = jaxmarl.make("hanabi", num_agents=5)
    key = key_from_game_seed(0)
    _, authority = environment.reset(key)
    replay = CanonicalReplay()
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(key), authority_state=authority
    )
    boundary_index = lane.archive.transition_count.astype(jnp.int16)
    request = replay.selected_evaluation_request(
        lane.archive,
        boundary=boundary_index,
        perspective_player=lane.archive.current_player[boundary_index],
        mcvp_enabled=False,
    )
    boundary = replay.prepare(lane.archive, request)
    plan = compile_action_local_plan(boundary.replay, request, selected_runtime_shape(5))
    frame_id = knowledge_frame_id(
        request.target_boundary,
        boundary.actor,
        boundary.replay.num_players,
        KnowledgeFrameKind.CURRENT_ACTOR,
    )
    state = initialize_solver_state(plan)
    domains, card_valid, nonempty = prepare_knowledge_frame_domains(
        plan,
        frame_id,
        state,
        jnp.asarray(-1, dtype=jnp.int32),
        jnp.asarray((1 << NUM_IDENTITIES) - 1, dtype=jnp.uint32),
        jnp.zeros((MAX_CARDS,), dtype=jnp.uint32),
    )
    domains, cardinalities_consistent, _ = propagate_cardinalities(
        plan, frame_id, domains, state
    )
    candidate = solve_frame_4(domains, card_valid)
    protected = jax.jit(enforce_copy_feasibility)(domains, card_valid)
    candidate, protected, domains, card_valid = jax.device_get(
        (candidate, protected, domains, card_valid)
    )
    full = np.uint32((1 << NUM_IDENTITIES) - 1)
    assert bool(nonempty) and bool(cardinalities_consistent)
    assert np.all(domains[~card_valid] == full)
    assert bool(candidate.valid_input) and bool(candidate.frontier_within_bound)
    assert bool(candidate.satisfiable) == bool(protected.satisfiable)
    np.testing.assert_array_equal(
        candidate.supported_domains, protected.identity_domains
    )


def test_protected_current_matcher_differential() -> None:
    """Compare canonical bounded frames with the read-only current matcher."""

    from obl.obl_train.conventions.h_group.solver.matching import (
        enforce_copy_feasibility,
    )

    rng = np.random.default_rng(1701)
    frames: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(16):
        fixed = np.asarray(
            [rng.integers(0, limit + 1) for limit in STANDARD_COPY_COUNTS],
            dtype=np.int32,
        )
        frontier_count = int(rng.integers(0, 9))
        ambiguous = []
        for _card in range(frontier_count):
            identities = rng.choice(NUM_IDENTITIES, size=int(rng.integers(2, 7)), replace=False)
            ambiguous.append(sum(1 << int(identity) for identity in identities))
        frames.append(_make_full_frame(fixed, ambiguous))
    domains = jnp.asarray(np.stack([frame[0] for frame in frames]))
    valid = jnp.asarray(np.stack([frame[1] for frame in frames]))
    candidate = solve_frame_8_batch(domains, valid)
    protected = jax.jit(jax.vmap(enforce_copy_feasibility))(domains, valid)
    candidate, protected = jax.device_get((candidate, protected))
    assert np.asarray(candidate.valid_input).all()
    assert np.asarray(candidate.frontier_within_bound).all()
    np.testing.assert_array_equal(candidate.satisfiable, protected.satisfiable)
    np.testing.assert_array_equal(
        candidate.supported_domains, protected.identity_domains
    )
