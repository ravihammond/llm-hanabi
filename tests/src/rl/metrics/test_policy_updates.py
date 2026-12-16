"""Check selected diagnostics against seeded, real optimizer updates."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.metrics.training import TrainingMetrics
from rl.training.production_step import Transition
from rl.training.train import make_train
from tests.src.rl.training.test_training_modes import tiny_config
from tests.src.rl.training.training_test_support import compare_training_states

pytestmark = pytest.mark.jax


def test_recurrent_hdr_distinguishes_initial_ratio_from_epoch_mean(
    tmp_path, monkeypatch
):
    """Measure policy agreement before any minibatch changes the actor.

    Args:
        tmp_path: Directory for the initial actor and evaluated checkpoints.
        monkeypatch: Record reports without contacting W&B.
    """
    from tests.src.rl.training.test_hdr_recovery import (
        _recurrent_experiment,
        _run_recurrent,
    )

    # Two updates share a report. The first minibatch of each update still
    # uses the rollout policy, while subsequent minibatches see new weights.
    config = _recurrent_experiment(tmp_path)
    config.update(
        num_minibatches=2,
        update_epochs=3,
        lr=0.01,
        LOG_INTERVAL=2,
        METRICS={"train": ["ratio_0", "ratio"]},
    )
    _, reports = _run_recurrent(monkeypatch, config)
    (row,) = reports
    assert row["UpdateStep"] == 2
    assert row["train/ratio_0"] == pytest.approx(1.0, abs=1e-6)
    assert not np.isclose(row["train/ratio"], row["train/ratio_0"])


@pytest.mark.parametrize("experiment", ["ippo_maxent", "obl"])
def test_idle_minibatch_preserves_finite_updates_and_decision_counts(
    tmp_path, monkeypatch, experiment
):
    """An idle player's minibatch contributes no actor decisions or invalid gradients.

    Args:
        tmp_path: Directory for the exported policy.
        monkeypatch: Record W&B output without sending any network request.
        experiment: Choose a critic trained on every row or just acting players.
    """
    # One game and one turn guarantee one real choice and one forced no-op.
    config = tiny_config(tmp_path, experiment)
    config.update(
        NUM_ENVS=1,
        NUM_STEPS=1,
        NUM_MINIBATCHES=2,
        TOTAL_TIMESTEPS=1,
        METRICS={"train": ["policy_loss", "policy_entropy", "ratio", "value_loss"]},
    )
    records = []
    monkeypatch.setattr("wandb.log", records.append)
    result = make_train(config, "idle", "idle")(jax.random.PRNGKey(10))

    # Both updates must leave usable weights and optimizer moments.
    runner, _ = result["update_states"]
    assert int(runner.actor.step[0]) == 2
    assert all(np.isfinite(value).all() for value in jax.tree.leaves(runner.actor))

    # Only the active player enters the mean. Counting the idle lane would
    # halve the near-unit probability ratio of the newly initialized policy.
    (row,) = records
    assert row["train/ratio"] == pytest.approx(1.0, abs=0.05)
    assert row["train/policy_loss"] == pytest.approx(0.0)
    assert row["train/policy_entropy"] > 0
    assert np.isfinite(row["train/value_loss"])


def test_measuring_belief_samples_preserves_obl_training(tmp_path, monkeypatch):
    """Replay identical OBL samples with and without their diagnostics.

    Args:
        tmp_path: Directory for the two inference exports.
        monkeypatch: Capture reports at the external W&B boundary.
    """
    # One rollout feeds several optimizer steps, but each hand is sampled once.
    config = tiny_config(tmp_path, "obl")
    config.update(NUM_MINIBATCHES=2, UPDATE_EPOCHS=2)
    records = []
    monkeypatch.setattr("wandb.log", records.append)
    key = jax.random.PRNGKey(10)
    names = ["valid_percentage_hands", "entropy_legal", "entropy_count"]
    measured = make_train(dict(config, METRICS={"train": names}), "measured", "obl")(
        key
    )

    # A counting belief model uses the same card distribution for both entropies.
    assert len(records) == 1
    row = records[0]
    assert set(row) == {"UpdateStep", "environment_steps"} | {
        f"train/{name}" for name in names
    }
    assert 0 < row["train/valid_percentage_hands"] <= 1
    assert row["train/entropy_legal"] == pytest.approx(row["train/entropy_count"])
    assert row["train/entropy_count"] > 0

    # Reporting must leave the learned policy, game, optimizer and keys intact.
    records.clear()
    silent = make_train(dict(config, METRICS={}), "silent", "obl")(key)
    assert not records
    compare_training_states(measured["update_states"], silent["update_states"])


def test_ppo_distinguishes_critic_rows_from_real_action_choices():
    """Count only eligible choices when reporting clipped actor statistics."""
    from rl.training.algorithms.ppo import PolicyBatch, policy_objective

    # A forced move has a large prediction error but no say in the policy loss.
    available = jnp.array([[1, 1], [1, 1], [1, 0]])
    trajectory = Transition(
        done=jnp.zeros(3, bool),
        action=jnp.zeros(3, int),
        value=jnp.zeros(3),
        reward=jnp.zeros(3),
        log_prob=jnp.log(jnp.array([0.25, 0.5, 1.0])),
        obs=None,
        hand=None,
        avail_actions=available,
        info=None,
        env_state=None,
        hidden_state=None,
        encoded_state=None,
        hand_plus_deck=None,
        card_knowledge=None,
    )
    batch = PolicyBatch(
        hidden=None,
        trajectory=trajectory,
        advantages=jnp.array([2.0, 0.0, 100.0]),
        costs=None,
        targets=jnp.array([1.0, 0.0, 0.0]),
    )
    config = dict(CLIP_EPS=0.2, ENT_COEF=0.0, VF_COEF=0.5, ACTING_PLAYER_ONLY=True)
    names = frozenset({"value_loss", "policy_loss", "policy_entropy", "clip_fraction"})
    metrics = TrainingMetrics(names, 1)
    logits = jnp.array([[0.0, 0.0], [0.0, 0.0], [0.0, -1e10]])
    values = jnp.array([1.0, 0.0, 4.0])

    # Only the first ratio clips. The two normalized advantages are +1 and -1.
    total, totals = policy_objective(config, metrics, 0.0, batch, logits, values)
    assert float(total) == pytest.approx(-0.02, abs=1e-6)
    assert metrics.report(totals) == pytest.approx(
        dict(
            policy_loss=-0.1,
            value_loss=0.16,
            policy_entropy=0.693147,
            clip_fraction=0.5,
        )
    )

    # Ordinary IPPO also trains the critic on the forced move's squared error of 16.
    config["ACTING_PLAYER_ONLY"] = False
    _, totals = policy_objective(config, metrics, 0.0, batch, logits, values)
    assert metrics.report(totals)["value_loss"] == pytest.approx(2.7733333)
