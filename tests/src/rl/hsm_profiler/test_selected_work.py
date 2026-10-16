"""Check production selected-update work accounting against actual transitions."""

import functools

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
import pytest

from rl.game import game_seed
from rl.game.authority_state import normalize_authority
from tests.src.rl.conventions.h_group import scenario_support


@pytest.fixture(scope="module")
def selected_profiler():
    """Compile the production profiler and ordinary training entry points.

    Returns:
        Shared environment, initializer, ordinary update, and profiled update.
    """
    from rl.conventions.h_group import HSM
    from rl.conventions.h_group.game_topology import Topology
    from rl.conventions.h_group.profiler_evidence import profile_selected

    # Both consumers advance the same real tracker. The profiler additionally
    # exposes scheduler work without changing the training-facing result.
    environment = jaxmarl.make("hanabi", num_agents=5)
    topology = Topology.standard(5)
    machine = HSM(topology)
    profile = functools.partial(profile_selected, topology=topology)
    return (environment, jax.jit(machine.initialize),
            jax.jit(machine.step_selected), jax.jit(profile))


def opening_transition(environment, action):
    """Apply a legal opening action through the real Hanabi authority.

    Args:
        environment: Five-player Hanabi environment.
        action: Selected canonical clue or play action.

    Returns:
        Batched before and after authorities, with actual authority legality.
    """
    # Preserve the actual seeded seating, then delegate movement to the same
    # real-authority adapter as arranged scenarios. No HSM update runs here.
    _, before = environment.reset(game_seed.key_from_game_seed(0))
    before = normalize_authority(before)
    before = jax.tree.map(lambda value: value[None], before)
    after, _ = scenario_support.advance_authority(
        before, action, game_seed.runtime_key_from_game_seed(0))
    return before, after, jnp.asarray([True], jnp.bool_)


@pytest.mark.jax
@pytest.mark.parametrize(("action", "expected_jobs"), ((28, 144), (4, 65)))
def test_selected_work_counts_real_jobs_without_changing_update(
        selected_profiler, action, expected_jobs):
    """Count shared scheduled calculations while preserving the public update.

    Args:
        selected_profiler: Shared real production entry points.
        action: An opening clue or ordinary play.
        expected_jobs: Independently specified logical graph budget for the move.
    """
    environment, initialize, advance, profile = selected_profiler
    from rl.hsm_profiler.performance import PerformanceMetrics

    before, after, legal = opening_transition(environment, action)
    state = initialize(before)
    arguments = (state, before, after, jnp.asarray([action], jnp.int32),
                 legal, jnp.asarray([False]))

    # The workload is observed from the same operation that returns the update,
    # rather than inferred by replaying a separate scheduler after the action.
    profiled = profile(*arguments)
    ordinary = advance(*arguments)
    assert np.asarray(profiled.work.logical).shape == (1, 3)
    assert int(np.asarray(profiled.work.logical).sum()) == expected_jobs
    assert not np.asarray(profiled.work.inactive).any()
    assert not np.asarray(profiled.work.worker_padding).any()
    for actual, expected in zip(jax.tree.leaves(profiled.update),
                                jax.tree.leaves(ordinary), strict=True):
        np.testing.assert_array_equal(actual, expected)

    # The real measured runtime consumes these same counters and returns the
    # normal update, so training-shaped callers never receive a profile wrapper.
    metrics = PerformanceMetrics(num_players=5)
    measured = metrics.run_turn(profile, *arguments)
    for actual, expected in zip(jax.tree.leaves(measured),
                                jax.tree.leaves(ordinary), strict=True):
        np.testing.assert_array_equal(actual, expected)
    recorded = metrics.snapshot(state_bytes=0)["graph_work"]
    assert recorded["kinds"] == ["literal", "semantic", "cohort"]
    assert recorded["turns"] == [{
        name: np.asarray(getattr(profiled.work, name)).tolist()
        for name in ("logical", "inactive", "worker_padding")}]


@pytest.mark.jax
def test_mixed_selected_work_keeps_game_counts_and_charges_padded_rows(selected_profiler):
    """Separate nine real game results from repeated homogeneous worker rows.

    Args:
        selected_profiler: Shared real production entry points.
    """
    environment, initialize, advance, profile = selected_profiler
    opening, clue_after, _ = opening_transition(environment, 28)
    _, play_after, _ = opening_transition(environment, 4)
    actions = (28, 4, 28, 28, 4, 28, 28, 4, 28)
    before = jax.tree.map(lambda value: jnp.repeat(value, 9, axis=0), opening)
    after = jax.tree.map(lambda clue, play: jnp.concatenate(
        [clue if action == 28 else play for action in actions], axis=0),
        clue_after, play_after)
    state = initialize(before)
    arguments = (state, before, after, jnp.asarray(actions, jnp.int32),
                 jnp.ones(9, jnp.bool_), jnp.zeros(9, jnp.bool_))
    profiled, ordinary = profile(*arguments), advance(*arguments)

    # Six clue games occupy two five-game tiles, leaving four inactive rows.
    # Nine next boundaries occupy ten rows, adding one repeated boundary.
    expected = [(35, 59, 50) if action == 28 else (15, 25, 25)
                for action in actions]
    np.testing.assert_array_equal(profiled.work.logical, expected)
    np.testing.assert_array_equal(profiled.work.inactive, (95, 161, 125))
    assert int(np.asarray(profiled.work.inactive).sum()) == 381
    assert not np.asarray(profiled.work.worker_padding).any()
    for actual, expected in zip(jax.tree.leaves(profiled.update),
                                jax.tree.leaves(ordinary), strict=True):
        np.testing.assert_array_equal(actual, expected)


def early_discard_transition(initialize, advance):
    """Reach a genuine Early Game discard through a public twelve-move prefix.

    Args:
        initialize: Canonical public tracker initializer.
        advance: Canonical selected-update operation.

    Returns:
        Real selected-step arguments for the next legal discard.
    """
    from tests.support.hgroup_benchmark.runtime import AuthorityDriver, batch_authority

    # These are public action IDs only. JAXMARL deals and advances the cards;
    # every retained fact comes from the production tracker's preceding result.
    driver = AuthorityDriver(seed=0)
    before = batch_authority(driver.authority)
    state = initialize(before)
    for action in (28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5):
        legal = jnp.asarray([bool(driver.legal_mask()[action])])
        after = batch_authority(driver.advance(action))
        updated = advance(state, before, after, jnp.asarray([action], jnp.int32),
                          legal, jnp.asarray([False]))
        state, before = updated.next_state, after
    actor = int(np.argmax(driver.authority.cur_player_idx))
    assert bool(state.early_game[0, actor])
    legal = jnp.asarray([bool(driver.legal_mask()[0])])
    after = batch_authority(driver.advance(0))
    return state, before, after, jnp.asarray([0], jnp.int32), legal, jnp.asarray([False])


@pytest.mark.jax
def test_early_discard_work_counts_only_executed_candidate_questions(selected_profiler):
    """Measure a real availability search within the forty-clue game bound.

    Args:
        selected_profiler: Shared real production entry points.
    """
    _, initialize, advance, profile = selected_profiler
    arguments = early_discard_transition(initialize, advance)
    profiled, ordinary = profile(*arguments), advance(*arguments)
    literal, semantic, cohort = np.asarray(profiled.work.logical[0]).tolist()

    # A five-player game offers forty distinct color/rank clues. The actual
    # queue may stop at a witness; each attempted clue adds exactly two graphs
    # after one actor context and the once-only next-boundary preparation.
    questions = literal - 20
    assert 1 <= questions <= 40
    assert semantic == 30 + questions
    assert cohort == 30
    assert 65 < literal + semantic + cohort <= 160
    assert not np.asarray(profiled.work.inactive).any()
    assert not np.asarray(profiled.work.worker_padding).any()
    for actual, expected in zip(jax.tree.leaves(profiled.update),
                                jax.tree.leaves(ordinary), strict=True):
        np.testing.assert_array_equal(actual, expected)
