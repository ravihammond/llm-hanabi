"""Check training outputs and the strict boundary between learning and reporting."""

import jax
import pytest

from rl.training.train import make_train
from tests.src.rl.training.test_training_modes import tiny_config
from tests.src.rl.training.training_test_support import compare_training_states

pytestmark = pytest.mark.jax


def test_clipped_decisions_remain_exact_in_large_training_blocks():
    """A clipped decision past float32's exact range must still count."""
    from rl.metrics.training import TrainingMetrics

    # One four-epoch block can already cover 2**24 actor decisions.
    metrics = TrainingMetrics(frozenset({"clip_fraction"}), 1024)
    totals = metrics.combine(
        metrics.empty(), {"actor_count": 2**24 + 1, "clip_fraction": 2**24}
    )
    totals = metrics.combine(totals, {"actor_count": 1, "clip_fraction": 1})
    assert (
        metrics.report(jax.device_get(totals))["clip_fraction"] == 16777217 / 16777218
    )


def test_debug_initialization_never_reports_unperformed_updates(tmp_path, monkeypatch):
    """A dry run cannot move the experiment axis or publish a learned model.

    Args:
        tmp_path: Empty checkpoint destination.
        monkeypatch: Observe the external W&B boundary.
    """
    # Debug mode initializes the full learner but skips its optimization loop.
    config = tiny_config(tmp_path, "ippo_maxent")
    config.update(DEBUG=True, METRICS={"train": ["episodes_completed"]})
    rows = []
    monkeypatch.setattr("wandb.log", rows.append)
    result = make_train(config, "dry", "dry")(jax.random.PRNGKey(10))
    assert int(result["update_states"][1][0]) == 0
    assert not rows
    assert not list(tmp_path.glob("*.safetensors"))


def test_turning_off_all_measurements_keeps_the_entire_training_state(
    tmp_path, monkeypatch
):
    """Disable optional measurements without changing RNG, optimizer or game state.

    Args:
        tmp_path: Temporary inference exports.
        monkeypatch: Capture the external W&B boundary locally.
    """
    # Both policies must see the same four updates, including a short final window.
    records = []
    monkeypatch.setattr("wandb.log", records.append)
    config = tiny_config(tmp_path, "ippo_maxent")
    config.update(LOG_INTERVAL=3, TOTAL_TIMESTEPS=24, METRICS={})
    key = jax.random.PRNGKey(10)
    silent = make_train(dict(config), "silent", "silent")(key)
    assert not records

    # A requested training diagnostic is aggregated across each complete period.
    config["METRICS"] = {"train": ["policy_entropy"]}
    logged = make_train(config, "logged", "logged")(key)
    assert [row["environment_steps"] for row in records] == [18, 24]
    assert [row["UpdateStep"] for row in records] == [3, 4]
    for row in records:
        assert set(row) == {"environment_steps", "UpdateStep", "train/policy_entropy"}
        assert row["train/policy_entropy"] > 0
    compare_training_states(silent["update_states"], logged["update_states"])


def test_episodes_count_games_once_and_skip_undefined_returns():
    """Repeated player rows contribute one return per completed game."""
    import jax.numpy as jnp

    from rl.metrics.training import TrainingMetrics

    # Two players share two games. Before either finishes, no mean exists.
    metrics = TrainingMetrics(
        frozenset({"episodes_completed", "episode_return_mean"}), 2
    )
    info = {
        "returned_episode": jnp.zeros((2, 4), bool),
        "returned_episode_returns": jnp.array([[9, 0, 9, 0], [9, 5, 9, 5]]),
    }
    totals = metrics.reduce({}, info)
    assert metrics.report(totals) == {"episodes_completed": 0}

    # The stale return in the first game must be ignored on the second turn.
    info["returned_episode"] = jnp.array([[1, 0, 1, 0], [0, 1, 0, 1]], bool)
    completed = metrics.reduce({}, info)
    assert metrics.report(completed) == {
        "episodes_completed": 2,
        "episode_return_mean": 7,
    }


def test_episode_selection_uses_existing_game_scores_across_resets(tmp_path):
    """Measure completed games without carrying per-player log counters.

    Args:
        tmp_path: Local path for the two otherwise identical policies.
    """
    import numpy as np

    from rl.game.game_seed import keys_from_game_seed_range
    from rl.training.training_setup import (
        build_training_context,
        initialize_update_state,
    )

    # Observe more than one complete game per lane. Changing which measurements
    # are enabled must preserve the actions, resets and final game state.
    config = tiny_config(tmp_path, "ippo_maxent")
    # Give an untrained actor enough lives to finish with a nonzero score.
    config["ENV_KWARGS"]["max_life_tokens"] = 50
    names = ["episodes_completed", "episode_return_mean", "env_reward"]
    games = keys_from_game_seed_range(10, 2)
    states = []
    for selection in ([], names):
        config["METRICS"] = {"train": selection}
        context = build_training_context(config, "episodes")
        state, _ = initialize_update_state(
            context, jax.random.PRNGKey(0), None, None, games
        )
        state, turns = jax.lax.scan(context.production_step, state, None, length=192)
        states.append((state, turns.action))
        if not selection:
            assert not turns.info
            assert not hasattr(state.game, "episode_lengths")

    # Independently sum the raw first-seat rewards between actual game resets.
    compare_training_states(*states)
    returns = []
    rewards = np.asarray(turns.reward[:, :2])
    done = np.concatenate([turns.done[1:, :2], state.done[None, :2]])
    for lane in range(2):
        start = 0
        for end in np.flatnonzero(done[:, lane]) + 1:
            returns.append(rewards[start:end, lane].sum())
            start = end
    assert len(returns) > 2 and max(returns) > 0
    totals = context.metrics.reduce({}, turns.info)
    assert context.metrics.report(totals) == pytest.approx(
        dict(
            episodes_completed=len(returns),
            episode_return_mean=np.mean(returns),
            env_reward=rewards.mean(),
        )
    )


def test_trainer_binds_the_entire_selection_before_learning(tmp_path, monkeypatch):
    """Changing a launcher's mutable lists cannot change an existing run.

    Args:
        tmp_path: Temporary inference export directory.
        monkeypatch: Capture W&B history without opening a remote run.
    """
    # A pipeline can reuse the same configuration to prepare another experiment.
    rows = []
    monkeypatch.setattr("wandb.log", rows.append)
    config = tiny_config(tmp_path, "ippo_maxent")
    config["METRICS"] = {"train": [], "eval": ["self_play_score"], "system": []}
    config["EVAL_NUM_GAMES"] = 2
    run = make_train(config, "frozen", "frozen")
    config["METRICS"]["eval"].clear()
    config["METRICS"]["system"].append("steps_per_second")
    result = run(jax.random.PRNGKey(1))

    # Verify the actual report and the named learner state at the same boundary.
    assert [set(row) for row in rows] == [
        {"environment_steps", "UpdateStep", "eval/self_play_score"}
    ]
    runner, completed = result["update_states"]
    assert int(runner.actor.step[0]) == int(completed[0]) == 1


def test_stop_during_resumed_evaluation_precedes_next_update(tmp_path, monkeypatch):
    """A warning while reporting a restored period must leave the learner paused.

    Args:
        tmp_path: Recovery directory shared by three short allocations.
        monkeypatch: Simulate an interrupt at the external W&B boundary.
    """
    from rl.training.recovery import training_session
    from rl.training.training_loop import run_training
    from rl.training.training_setup import build_training_context

    # Two updates fill one reporting period. A third closes the final short one.
    config = tiny_config(tmp_path, "ippo_maxent")
    config.update(TOTAL_TIMESTEPS=18, LOG_INTERVAL=2, EVAL_NUM_GAMES=2)
    config["METRICS"] = {"train": ["policy_entropy"], "eval": ["self_play_score"]}
    context = build_training_context(config, "policy")
    key = jax.random.PRNGKey(21)
    rows = []

    # The first allocation runs out of time just before playing the games.
    with training_session(
        "train", config, tmp_path, resume=False, mode="disabled"
    ) as session:
        monkeypatch.setattr("wandb.log", rows.append)
        session.request_stop(None, None)
        before = run_training(context, key, session=session)["update_states"]
        assert int(before[1][0]) == 2 and not rows

    def pause_after_report(row):
        """Accept the completed report and simulate a second timeout.

        Args:
            row: Selected measurements sent to W&B.
        """
        # The restored evaluation has just completed, so no further work is due.
        rows.append(row)
        session.request_stop(None, None)

    with training_session(
        "train", config, tmp_path, resume=True, mode="disabled"
    ) as session:
        monkeypatch.setattr("wandb.log", pause_after_report)
        paused = run_training(context, key, session=session)["update_states"]
        assert int(paused[1][0]) == 2
        compare_training_states(before, paused)

    # A new allocation starts at update two with its report already committed.
    with training_session(
        "train", config, tmp_path, resume=True, mode="disabled"
    ) as session:
        monkeypatch.setattr("wandb.log", rows.append)
        final = run_training(context, key, session=session)["update_states"]
        assert int(final[1][0]) == 3
    assert [row["UpdateStep"] for row in rows] == [2, 3]
    assert [row["environment_steps"] for row in rows] == [12, 18]
    assert all("eval/self_play_score" in row for row in rows)
