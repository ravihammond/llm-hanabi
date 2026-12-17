"""Keep original game and question answers independent of bounded padding."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import hsm_types, jobs, work_counts, workers


def _shift_original(cards, increment, enabled):
    """Apply one requested adjustment to this job's original card words.

    Args:
        cards: Two distinct original values supplied for this individual job.
        increment: Independent runtime adjustment for this job.
        enabled: Whether the caller requests this job's adjusted answer.

    Returns:
        Compact answers and unchanged optional metadata for this job alone.
    """
    # A disabled job keeps its own originals, rather than borrowing a neighbor.
    return {"cards": cards + jnp.where(enabled, increment, 0), "optional": None}


_SHIFT_JOBS = jax.jit(partial(workers.map_jobs, _shift_original))


@pytest.mark.jax
@pytest.mark.parametrize("job_count", (1, 3, 128, 129, 257))
def test_runtime_jobs_keep_original_answers_through_partial_worker_tiles(job_count):
    """Keep one shared algorithm across singleton, full and padded job queues.

    Args:
        job_count: Original jobs, including one- and two-tile overflow controls.
    """
    # Historical game_mapping keeps its two known examples at counts1/3;
    # the larger current controls cross the actual 128-job workspace boundary.
    originals = np.asarray(((2, 3), (5, 7), (11, 13)), np.int32)
    cards = originals[np.arange(job_count) % 3]
    increments = (np.arange(job_count, dtype=np.int32) + 1) * 10
    enabled = np.arange(job_count) % 5 != 4
    expected = cards + np.where(enabled, increments, 0)[:, None]
    result = _SHIFT_JOBS(jnp.asarray(cards), jnp.asarray(increments), jnp.asarray(enabled))
    np.testing.assert_array_equal(result["cards"], expected)
    assert result["optional"] is None

    # Reordered and isolated jobs receive the identical runtime calculation.
    # Even the final real row cannot receive a padded worker's answer.
    order = np.arange(job_count)[::-1]
    moved = _SHIFT_JOBS(jnp.asarray(cards[order]), jnp.asarray(increments[order]),
                        jnp.asarray(enabled[order]))
    np.testing.assert_array_equal(moved["cards"], expected[order])
    alone = _SHIFT_JOBS(jnp.asarray(cards[-1:]), jnp.asarray(increments[-1:]),
                        jnp.asarray(enabled[-1:]))
    np.testing.assert_array_equal(alone["cards"], expected[-1:])


def _original_activity_pattern_inputs(job_count, pattern):
    """Declare distinct original jobs under each historical activity pattern.

    Args:
        job_count: Positive queue length around the current 128-worker boundary.
        pattern: Original none, all, every-seventh hole or final-only activity.

    Returns:
        Original value pairs, per-job adjustments and independent activity flags.
    """
    # Keep all original positions present, including inactive jobs. These host
    # inputs neither compact the queue nor manufacture a production answer.
    positions = np.arange(job_count, dtype=np.int32)
    cards = np.column_stack((positions + 1, -positions - 1))
    enabled = {"none": np.zeros(job_count, bool), "all": np.ones(job_count, bool),
               "holes": positions % 7 == 3, "last": positions == job_count - 1}[pattern]
    return cards, positions + 10, enabled


@pytest.mark.jax
@pytest.mark.parametrize("job_count", (127, 128, 129, 257))
@pytest.mark.parametrize("pattern", ("none", "all", "holes", "last"))
def test_original_activity_patterns_keep_every_job_across_worker_boundaries(job_count, pattern):
    """Preserve all four historical activity controls around current tile limits.

    Args:
        job_count: Nonempty current queue just below, at or beyond a worker tile.
        pattern: Original none, all, every-seventh hole or final-only activity.
    """
    # Source grounding_batches17's deleted compaction API is unnecessary. The
    # actual worker consumes a valid nonempty queue even when no row is active.
    cards, increments, enabled = _original_activity_pattern_inputs(job_count, pattern)
    positions = np.arange(job_count, dtype=np.int32)
    active = {"none": positions[:0], "all": positions,
              "holes": positions[3::7], "last": positions[-1:]}[pattern]
    np.testing.assert_array_equal(np.flatnonzero(enabled), active)

    # Every original row has its own positive/negative pair. The hand-worked
    # active answer is[2*position+11,9]; inactive answers retain their originals.
    # Unique rows expose lost, duplicated or misplaced work even in the none case.
    expected = np.column_stack((positions + 1, -positions - 1))
    np.testing.assert_array_equal(cards, expected)
    np.testing.assert_array_equal(increments, positions + 10)
    expected[active, 0] = 2 * positions[active] + 11
    expected[active, 1] = 9
    result = _SHIFT_JOBS(jnp.asarray(cards), jnp.asarray(increments), jnp.asarray(enabled))
    np.testing.assert_array_equal(result["cards"], expected)
    assert result["optional"] is None

    # Reordering preserves each original gate. The last real row also agrees
    # alone, so repeated worker padding cannot masquerade as its returned answer.
    order = positions[::-1]
    moved = _SHIFT_JOBS(jnp.asarray(cards[order]), jnp.asarray(increments[order]),
                        jnp.asarray(enabled[order]))
    np.testing.assert_array_equal(moved["cards"], expected[order])
    assert moved["optional"] is None
    alone = _SHIFT_JOBS(jnp.asarray(cards[-1:]), jnp.asarray(increments[-1:]),
                        jnp.asarray(enabled[-1:]))
    np.testing.assert_array_equal(alone["cards"], expected[-1:])
    assert alone["optional"] is None


def _sum_original_questions(values, offsets):
    """Consume only this bounded game's original three runtime questions.

    Args:
        values: Original question values for the current bounded game tile.
        offsets: Independent contribution from each original game in this tile.

    Returns:
        One compact sum per game and unchanged optional metadata.
    """
    # The enclosing worker releases temporary rows after these sums are returned.
    return {"totals": jnp.sum(values + offsets[:, None], axis=-1), "optional": None}


_SUM_GAMES = jax.jit(partial(workers.map_batches, _sum_original_questions, width=2))


@pytest.mark.jax
def test_original_five_games_keep_exact_sums_alone_together_and_reordered():
    """Preserve all five historical totals through the partial final game tile."""
    # The exact original game_blocks16 inputs expose both runtime contributions
    # and the fifth game's padding. Expected values are independently worked.
    values = jnp.asarray(((1, 2, 3), (5, 7, 11), (13, 17, 19),
                          (23, 29, 31), (37, 41, 43)), jnp.int32)
    offsets = jnp.asarray((0, 10, 20, 30, 40), jnp.int32)
    result = _SUM_GAMES(values, offsets)
    np.testing.assert_array_equal(result["totals"], (6, 53, 109, 173, 241))
    assert result["optional"] is None
    order = jnp.asarray((4, 1, 3, 0, 2))
    np.testing.assert_array_equal(_SUM_GAMES(values[order], offsets[order])["totals"],
                                  (241, 53, 173, 6, 109))
    np.testing.assert_array_equal(_SUM_GAMES(values[2:3], offsets[2:3])["totals"], (109,))


@pytest.mark.jax
@pytest.mark.parametrize("all_enabled, expected", ((False, (14, 65)), (True, (28, 101))))
def test_original_requested_questions_keep_disabled_holes_in_their_own_games(
        all_enabled, expected):
    """Retain the historical independent question masks and exact game totals.

    Args:
        all_enabled: Also request each of the original deliberately disabled holes.
        expected: Independently worked total for each original game.
    """
    # Source query_schedule238 used a four-worker wave. Current jobs share a
    # 128-wide tile; the preceding129/257 controls separately exercise padding.
    values = jnp.asarray(((2, 3, 5, 7, 11), (13, 17, 19, 23, 29)), jnp.int32)
    enabled = jnp.asarray(((True, False, True, True, False),
                           (False, True, True, False, True)))
    enabled = jnp.ones_like(enabled) if all_enabled else enabled

    def answer(value, active):
        """Return this requested scalar or zero for its original disabled hole.

        Args:
            value: Runtime question contribution from one original coordinate.
            active: This coordinate's independent original request flag.

        Returns:
            The compact requested contribution, without cross-game accumulation.
        """
        # Aggregation happens only after the original coordinates are restored.
        return jnp.where(active, value, 0)

    result = jax.jit(partial(workers.map_jobs, answer))(values.reshape(-1), enabled.reshape(-1))
    np.testing.assert_array_equal(result.reshape((2, 5)).sum(axis=-1), expected)


@pytest.mark.jax
@pytest.mark.parametrize("size", (129, 1024))
def test_parallel_schedule_preserves_games_without_a_serial_scan(monkeypatch, size):
    """Check the GPU schedule on partial queues and the full MaxEnt batch.

    Args:
        monkeypatch: Select the vectorized schedule on any test host.
        size: Number of real games in this invocation.
    """
    # Distinct values at every position expose lost rows and reused padding.
    monkeypatch.setattr(workers, "parallel_tiles", lambda: True)
    positions = jnp.arange(size)
    cards = jnp.stack((positions, -positions), axis=-1)
    enabled = positions % 7 == 3

    def together(values, offsets, active):
        """Apply a per-game shift before summing each game's two cards."""
        # The original workspace holds only five games at this boundary.
        shifted = workers.map_jobs(_shift_original, values, offsets, active)
        return workers.map_batches(
            _sum_original_questions, shifted["cards"], offsets, width=5)

    result = jax.jit(together)(cards, positions, enabled)
    assert workers.batch_layout(size, 5) == (size, 1, 0)
    np.testing.assert_array_equal(work_counts.boundary(size, 5).inactive, np.zeros(3))
    expected = 2 * positions * (1 + enabled.astype(jnp.int32))
    np.testing.assert_array_equal(result["totals"], expected)
    assert result["optional"] is None
    graph = jax.make_jaxpr(together)(cards, positions, enabled)
    assert all(eqn.primitive.name not in ("scan", "while") for eqn in graph.jaxpr.eqns)


@pytest.mark.jax
@pytest.mark.parametrize("size", (129, 1024))
def test_parallel_questions_keep_inactive_answers_and_count_work(monkeypatch, size):
    """Check the empty, sparse and dense GPU question paths.

    Args:
        monkeypatch: Select the vectorized schedule on any test host.
        size: Number of games in one question queue.
    """
    # Make even the final row observable, including partial worker tiles.
    monkeypatch.setattr(workers, "parallel_tiles", lambda: True)
    positions = jnp.arange(size)
    initial = -positions - 1

    def evaluate(indices, enabled):
        """Answer every row, so an inactive write would be visible."""
        # Inactive answers deliberately differ from their original values.
        assert enabled.shape == (size,)
        work = work_counts.record(work_counts.empty(size), enabled, "selected", 5)
        return positions[indices] + 10, work

    run = jax.jit(partial(jobs._run_queue, width=5, initial=initial,
                          evaluate=evaluate, record_work=True))
    for active in (positions < 0, positions == size - 1, positions % 7 == 0, positions >= 0):
        answers, work = run(active)
        expected = jnp.where(active, positions + 10, initial)
        np.testing.assert_array_equal(answers, expected)
        counts = np.array([20, 34, 25])
        np.testing.assert_array_equal(work.logical, np.asarray(active)[:, None] * counts)
        inactive = int((~active).sum()) if active.any() else 0
        np.testing.assert_array_equal(work.inactive, inactive * counts)
        assert not np.asarray(work.worker_padding).any()


@pytest.mark.jax
@pytest.mark.parametrize("size", (129, 1024))
def test_discard_questions_use_idle_rows_without_sharing_witnesses(size):
    """Keep each discard witness and every extra question in its own game.

    Args:
        size: Original game count for partial and full training queues.
    """
    # The first and last games can use the spare rows for different clues.
    # Every padded worker points at game zero and would corrupt its answer
    # if its synthetic witness escaped into the reduction.
    rows = jnp.arange(size)
    pending = jnp.zeros((size, 40), bool)
    pending = pending.at[0, 5:8].set(True).at[-1, 2:4].set(True)
    chosen, games, codes, enabled = jax.jit(jobs._pack_alternatives)(pending)
    np.testing.assert_array_equal(chosen, pending)
    np.testing.assert_array_equal(games[:5], [0, 0, 0, size - 1, size - 1])
    np.testing.assert_array_equal(codes[:5], [5, 6, 7, 2, 3])
    np.testing.assert_array_equal(enabled, rows < 5)

    # One real witness belongs to the last game. The first game has a failed
    # proof and no witness. Every numerical question still counts as work.
    empty = rows < 0
    verdict = hsm_types.HSMClassification((rows == 4) | ~enabled, empty, empty, rows == 1)
    answers = jobs.ActorAnswers(None, empty, empty)
    progress = jobs.QuestionProgress(jnp.zeros_like(chosen), answers, work_counts.empty(size))
    result = jobs._store_alternatives(
        progress, chosen, games, enabled, verdict, ~empty, 5)
    np.testing.assert_array_equal(result.seen, pending)
    np.testing.assert_array_equal(result.answers.available, rows == size - 1)
    np.testing.assert_array_equal(result.answers.incomplete, rows == 0)
    counts = np.array([1, 1, 0])
    np.testing.assert_array_equal(result.work.logical, pending.sum(-1)[:, None] * counts)
    np.testing.assert_array_equal(result.work.inactive, (size - 5) * counts)

    # Under full load each game gets one question, including the final row.
    dense = jnp.ones_like(pending)
    chosen, games, codes, enabled = jax.jit(jobs._pack_alternatives)(dense)
    np.testing.assert_array_equal(games, rows)
    np.testing.assert_array_equal(codes, jnp.zeros_like(rows))
    assert enabled.all() and chosen[:, 0].all() and chosen.sum() == size


@pytest.mark.jax
def test_shared_clue_and_discard_work_is_charged_once_per_game():
    """Charge each observer to the original clue, discard or unused row."""
    # A clue needs all five observers. A discard can reuse just the acting
    # observer, leaving the rest of its computed facts unused.
    clues = jnp.array([True, False, False])
    actors = jnp.array([False, True, False])
    shared = work_counts.preparation(actors, clues, 5)
    np.testing.assert_array_equal(shared.logical, [[20, 34, 25], [5, 5, 5], [0, 0, 0]])
    np.testing.assert_array_equal(shared.inactive, [35, 63, 45])

    # When a clue passes no old responses, all collective facts are reusable.
    # No real or unused row enters that graph, even alongside a discard.
    reused = work_counts.preparation(actors, clues, 5, projected=False)
    np.testing.assert_array_equal(reused.logical, [[20, 34, 0], [5, 5, 0], [0, 0, 0]])
    np.testing.assert_array_equal(reused.inactive, [35, 63, 0])

    # Without selected clues the same queue uses only the acting observer.
    alone = work_counts.preparation(actors, jnp.zeros_like(clues), 5)
    np.testing.assert_array_equal(alone.logical, [[0, 0, 0], [5, 5, 5], [0, 0, 0]])
    np.testing.assert_array_equal(alone.inactive, [10, 10, 10])


@pytest.mark.jax
@pytest.mark.parametrize(("affected", "scheduled"), ((0, 0), (1, 32), (32, 32), (33, 129)))
def test_shared_preview_counts_only_consumed_observers(affected, scheduled):
    """Check empty, compact and dense previews after reusing physical frames.

    Args:
        affected: Number of games in which observer two changed.
        scheduled: Expected number of whole-game collective projections.
    """
    # The first two games ask about discards. Observer two acts in the first
    # game only, so changes to their answers in the second game are unused.
    games = jnp.arange(129)
    actors = games < 2
    seats = jnp.where(games == 0, 2, 3)
    changed = (games[:, None] < affected) & (jnp.arange(5) == 2)
    prepare = jax.jit(partial(work_counts.preparation, players=5))
    work = prepare(actors, ~actors, changed=changed, seats=seats, grounded=True)

    # Each selected clue solves its five recipient pairs. The full semantic
    # batch still runs even when every old role projection can be reused.
    expected = np.tile([5, 34, 0], (129, 1))
    expected[:2] = [0, 5, 0]
    expected[:affected, 2] = 5
    expected[1, 2] = 0
    np.testing.assert_array_equal(work.logical, expected)
    unused = scheduled * 25 - expected[:, 2].sum()
    np.testing.assert_array_equal(work.inactive, [10, 58, unused])
    assert not np.asarray(work.worker_padding).any()


@pytest.mark.jax
def test_shared_preview_recomputes_failed_frames_without_charging_idle_rows():
    """Keep failed physical pairs and unrequested projections in their queues."""
    # A failed fourth game forces a physical solve across the batch. Its
    # roles are also refreshed, but no caller requested a verdict for it.
    actors = jnp.array([False, True, False, False])
    clues = jnp.array([True, False, True, False])
    seats = jnp.array([0, 3, 1, 2])
    changed = jnp.array([[True] * 5, [True] * 5, [False] * 5, [True] * 5])
    work = work_counts.preparation(
        actors, clues, 5, changed=changed, seats=seats, grounded=False)
    expected = [[20, 34, 25], [5, 5, 5], [20, 34, 0], [0, 0, 0]]
    np.testing.assert_array_equal(work.logical, expected)
    np.testing.assert_array_equal(work.inactive, [35, 63, 70])
    assert not np.asarray(work.worker_padding).any()


@pytest.mark.jax
def test_actor_only_fallback_bypasses_shared_preview_reuse():
    """Charge the ordinary actor queue when no game selects a clue."""
    # A valid old boundary can be reused only by a shared full-observer pass.
    # The actor-only fallback still solves and projects the acting hand.
    actors = jnp.array([False, True, False])
    work = work_counts.preparation(
        actors, jnp.zeros_like(actors), 5, changed=jnp.zeros((3, 5), bool),
        seats=jnp.array([1, 0, 3]), grounded=True)
    np.testing.assert_array_equal(work.logical, [[0, 0, 0], [5, 5, 5], [0, 0, 0]])
    np.testing.assert_array_equal(work.inactive, [10, 10, 10])
