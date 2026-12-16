"""Exercise real training across two allocations using the same recovery directory."""

import pytest

from tests.src.rl.training.test_training_modes import tiny_config
from tests.src.rl.training.training_test_support import compare_training_states


def test_training_horizon_is_independent_of_logging(tmp_path):
    """Keep every full rollout, including a short final evaluation period.

    Args:
        tmp_path: Local destination for the composed policy settings.
    """
    from types import SimpleNamespace

    from rl.training.recovery import run_chunks
    from rl.training.training_setup import configure_training_flags

    # The standard MaxEnt run has 293 updates left after its 76th evaluation.
    config = tiny_config(tmp_path, "ippo_maxent")
    config.update(NUM_ENVS=1024, NUM_STEPS=128, LOG_INTERVAL=1000)
    env = SimpleNamespace(num_agents=5)
    config["TOTAL_TIMESTEPS"] = 10_000_000_000
    configure_training_flags(config, env)
    assert config["NUM_UPDATES"] == 76_293
    assert config["NUM_OUTER_UPDATES"] == 77
    assert config["NUM_UPDATES_PER_INNER_LOOP"] == 1000

    # Resume just before that boundary and check both remaining evaluations.
    chunks = run_chunks(75_999, 77, 1000, total_updates=config["NUM_UPDATES"])
    assert list(chunks) == [(75, 1, True)] + [(76, 32, False)] * 9 + [(76, 5, True)]

    # A single complete rollout still needs a final export.
    config["TOTAL_TIMESTEPS"] = 131_072
    configure_training_flags(config, env)
    assert config["NUM_OUTER_UPDATES"] == 1
    assert list(run_chunks(0, 1, 1000, total_updates=1)) == [(0, 1, True)]


@pytest.mark.jax
@pytest.mark.parametrize(
    "experiment",
    ["ippo_maxent", "ippo", "mappo", "obl", "belief", "ippo_maxent_hsm_rcpo"],
)
def test_resume_matches_uninterrupted_training(tmp_path, monkeypatch, experiment):
    """Recover the optimizer and game streams without changing the final policy.

    Args:
        tmp_path: Temporary experiment directory.
        monkeypatch: Control the allocation boundary.
        experiment: Training preset under test.
    """
    import numpy as np
    from safetensors.numpy import load_file

    from rl.training.train import single_run

    # Keep the full schedule identical and stop only the second run halfway.
    uninterrupted = tmp_path / "continuous"
    split = tmp_path / "split"
    preset = "ippo" if experiment == "mappo" else experiment
    config = tiny_config(uninterrupted, preset)
    config.update(TOTAL_TIMESTEPS=12, BM_NUM_STEPS=3, BM_TOTAL_TIMESTEPS=12)
    if experiment == "mappo":
        config["CRITIC_CENTRALIZED"] = True
    uninterrupted_result = single_run(dict(config))
    monkeypatch.setenv("HANABI_STOP_AFTER", "1")
    single_run(dict(config, SAVE_PATH=str(split)))
    assert not (split / "recovery" / "complete").exists()
    assert not list(split.glob("*.safetensors"))

    # A new allocation needs only the run directory to continue the same game.
    monkeypatch.delenv("HANABI_STOP_AFTER")
    resumed_result = single_run(None, resume=split)
    assert (split / "recovery" / "complete").is_file()
    expected = load_file(next(uninterrupted.glob("*.safetensors")))
    actual = load_file(next(split.glob("*.safetensors")))
    assert actual.keys() == expected.keys()
    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name])

    # The next allocation must also inherit the optimizer, controllers and game keys.
    compare_training_states(
        uninterrupted_result["update_states"], resumed_result["update_states"]
    )


def test_concurrent_training_cannot_replace_a_running_experiment(tmp_path):
    """Prevent a second allocation from writing to an active run.

    Args:
        tmp_path: Temporary experiment directory.
    """
    from rl.training.recovery import training_session

    # No process may replace a run's identity or progress while its owner is alive.
    with training_session("train", {}, tmp_path, resume=False, mode="disabled"):
        with pytest.raises(RuntimeError, match="writer"):
            with training_session("train", {}, tmp_path, resume=False, mode="disabled"):
                pytest.fail("A second trainer obtained the same run")
    with pytest.raises(FileExistsError):
        with training_session("train", {}, tmp_path, resume=False, mode="disabled"):
            pytest.fail("A new trainer replaced a previous run")


def test_durable_progress_distinguishes_pauses_and_completion(tmp_path, monkeypatch):
    """Report durable progress and exclude time in the queue from the ETA.

    Args:
        tmp_path: Directory shared by both allocations.
        monkeypatch: Control the clock across allocations.
    """
    import json
    import time

    import wandb

    from rl.training.recovery import training_session

    # Four policies train together. Two updates in one hour leave four hours to go.
    now = [time.monotonic()]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    root = tmp_path / "recovery"
    config = {"METRICS": {"system": ["remaining_hours"]}}
    with training_session(
        "train", config, tmp_path, resume=False, mode="disabled"
    ) as run:
        run.restore({"updates": ((), [0] * 4)}, target=10)
        now[0] += 3600
        run.request_stop(None, None)
        assert run.save({"updates": ((), [2] * 4)})
        assert wandb.run.summary["Training/CompletedUpdates"] == 2
        assert wandb.run.summary["Training/TargetUpdates"] == 10
        assert wandb.run.summary["Training/Progress"] == 20
        assert wandb.run.summary["Training/Completed"] is False
        assert wandb.run.summary["Training/RemainingHours"] == 4
    assert json.loads((root / "progress.json").read_text()) == {
        "completed": 2,
        "target": 10,
        "unit": "updates",
        "checkpoint_generation": 1,
        "status": "paused",
    }
    assert not (root / "complete").exists()

    # A day later, four more updates in one hour leave only one hour to go.
    now[0] += 86_400
    with training_session(
        "train", config, tmp_path, resume=True, mode="disabled"
    ) as run:
        state = run.restore({"updates": ((), [0] * 4)}, target=10)
        assert state["updates"][1] == [2] * 4
        assert json.loads((root / "progress.json").read_text())["status"] == "running"
        now[0] += 3600
        run.save({"updates": ((), [6] * 4)})
        assert wandb.run.summary["Training/RemainingHours"] == 1
        now[0] += 3600
        run.save({"updates": ((), [10] * 4)}, final=True)
        assert wandb.run.summary["Training/RemainingHours"] == 0
        assert wandb.run.summary["Training/Completed"] is True
    progress = json.loads((root / "progress.json").read_text())
    assert progress["completed"] == 10 and progress["checkpoint_generation"] == 3
    assert progress["status"] == "completed"
    assert (root / "complete").is_file()


def test_recover_after_kill_or_corruption(tmp_path):
    """Use only committed generations after a sudden exit or damaged file.

    Args:
        tmp_path: Temporary experiment directory.
    """
    import os
    import signal
    import subprocess
    import sys

    from rl.training.recovery import training_session

    # Kill a real writer before it can produce a first generation or release its lock.
    script = """
import os, signal, sys
from rl.training.recovery import training_session
with training_session('train', {}, sys.argv[1], resume=False, mode='disabled'):
    os.kill(os.getpid(), signal.SIGKILL)
"""
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=False)
    assert result.returncode == -signal.SIGKILL

    # Reuse the original run even if setup was the only work completed.
    for update in range(1, 4):
        with training_session(
            "train", {}, tmp_path, resume=True, mode="disabled"
        ) as run:
            assert run.restore({"step": 0})["step"] == update - 1
            os.kill(os.getpid(), signal.SIGUSR1)
            assert run.save({"step": update})

    # Lose the newest checkpoint and check both the fallback and total corruption.
    first, last = sorted((tmp_path / "recovery").glob("state-*.msgpack"))
    last.write_bytes(b"corrupt")
    with training_session("train", {}, tmp_path, resume=True, mode="disabled") as run:
        assert run.restore({"step": 0})["step"] == 2
    first.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="No valid"):
        with training_session("train", {}, tmp_path, resume=True, mode="disabled"):
            pytest.fail("Resuming from a corrupt file could discard all progress")


def test_resume_requires_original_schedule_and_revision(tmp_path, monkeypatch):
    """Reject attempts to reinterpret stored optimizer steps using new settings.

    Args:
        tmp_path: Temporary experiment directory.
        monkeypatch: Supply the source revision.
    """
    from rl.training.recovery import training_session

    # Freeze the original schedule as part of the experiment identity.
    monkeypatch.setenv("HANABI_REVISION", "first")
    config = {"TOTAL_TIMESTEPS": 8}
    with training_session(
        "train", config, tmp_path, resume=False, mode="disabled"
    ) as run:
        run.request_stop(None, None)
        run.save({"step": 1})
    with pytest.raises(ValueError, match="Incompatible"):
        with training_session("train", {}, tmp_path, resume=True, mode="disabled"):
            pytest.fail("A different schedule was accepted")

    # Matching tensor shapes alone do not guarantee compatibility across revisions.
    monkeypatch.setenv("HANABI_REVISION", "second")
    with pytest.raises(ValueError, match="Incompatible"):
        with training_session("train", config, tmp_path, resume=True, mode="disabled"):
            pytest.fail("A different code revision was accepted")


def test_wandb_continues_across_upload_and_checkpoint_races(tmp_path, monkeypatch):
    """Replay missing rows and suppress duplicate rows already on the server.

    Args:
        tmp_path: Temporary experiment directory.
        monkeypatch: Substitute an in-memory W&B service.
    """
    import wandb

    from rl.training.recovery import record_metrics, training_session

    # Model only the external service, which can lag or lead the local checkpoint.
    history = []

    class Run:
        """Hold the server's advertised starting step when a process connects."""

        id, entity, project = "unique", "research", "policies"

        def __init__(self, **kwargs):
            """Accept new work only on the original W&B identity.

            Args:
                **kwargs: Tracking arguments supplied by the trainer.
            """
            # The first allocation creates the run, later ones must require it.
            self.starting_step = len(history)
            if history:
                assert kwargs["resume"] == "must"
                assert (kwargs["id"], kwargs["entity"], kwargs["project"]) == (
                    self.id,
                    self.entity,
                    self.project,
                )

        def log(self, document, *, step, commit):
            """Accept only consecutively numbered history.

            Args:
                document: Metrics received by the service.
                step: Requested history row.
                commit: Whether the row is complete.
            """
            # Catch any duplicate, gap or reset on the user-visible history.
            assert step == len(history) and commit
            history.append(document["UpdateStep"])

        def finish(self, **kwargs):
            """Close the simulated external connection.

            Args:
                **kwargs: Connection shutdown arguments.
            """
            # Uploaded records outlive the connection.
            del kwargs

    monkeypatch.setattr(wandb, "init", Run)
    with training_session("train", {}, tmp_path, resume=False, mode="online") as run:
        record_metrics({"UpdateStep": 1})
        record_metrics({"UpdateStep": 2})
        run.request_stop(None, None)
        run.save(2)
    history.pop()
    with training_session("train", {}, tmp_path, resume=True, mode="online") as run:
        assert run.restore(0) == 2
        assert history == [1, 2]
        record_metrics({"UpdateStep": 3})

    # The third row made it to W&B before an abrupt exit lost the training update.
    with training_session("train", {}, tmp_path, resume=True, mode="online") as run:
        assert run.restore(0) == 2
        record_metrics({"UpdateStep": 3})
        record_metrics({"UpdateStep": 4})
        run.save(4, final=True)
    assert history == [1, 2, 3, 4]


def _connected_run(monkeypatch, *, sweep_id):
    """Provide the active tracking connection and a way to reconnect on resume.

    Args:
        monkeypatch: Substitute the external W&B service.
        sweep_id: Trial's sweep, or None for an ordinary caller-owned run.

    Returns:
        The simulated tracking connection.
    """
    from unittest.mock import Mock

    import wandb

    # Both allocations target the same run, with no metrics uploaded at first.
    run = Mock(
        id="trial",
        entity="team",
        project="bc",
        offline=False,
        starting_step=0,
        sweep_id=sweep_id,
    )
    run.settings.mode = "online"
    monkeypatch.setattr(wandb, "run", run)
    monkeypatch.setattr(wandb, "init", Mock(return_value=run))
    return run


def test_sweep_worker_can_pause_and_resume_a_cloning_trial(tmp_path, monkeypatch):
    """Save a trial from the worker thread used by the W&B sweep agent.

    Args:
        tmp_path: Recovery directory shared by the two allocations.
        monkeypatch: Replace the external tracking service.
    """
    import signal
    from concurrent.futures import ThreadPoolExecutor

    import wandb

    from rl.training.recovery import training_session

    # W&B starts each trial on a worker with a connected run already in place.
    run = _connected_run(monkeypatch, sweep_id="sweep")
    config = {"HP_TUNE": True}
    handler = signal.getsignal(signal.SIGUSR1)

    def pause_trial():
        """Stop at the next safe batch boundary on the agent's worker."""
        # Only the main thread can own the process signal handler.
        with training_session(
            "bc", config, tmp_path, resume=False, mode="online"
        ) as session:
            session.request_stop(None, None)
            assert session.save(7)

    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(pause_trial).result()
    assert signal.getsignal(signal.SIGUSR1) == handler
    run.finish.assert_not_called()
    assert not (tmp_path / "recovery" / "complete").exists()

    # The next allocation reconnects to the trial and resumes after batch seven.
    monkeypatch.setattr(wandb, "run", None)
    with training_session(
        "bc", config, tmp_path, resume=True, mode="online"
    ) as session:
        assert session.restore(0) == 7
        session.save(8, final=True)
    assert (tmp_path / "recovery" / "complete").is_file()


def test_cloning_sweep_retries_failed_final_upload(tmp_path, monkeypatch):
    """Keep a sweep trial resumable until its final row reaches W&B.

    Args:
        tmp_path: Trial directory for both attempts.
        monkeypatch: Simulate a failed upload on the sweep's active connection.
    """
    import wandb

    from rl.training.recovery import record_metrics, training_session

    # The agent started this trial, but its last metric has yet to reach W&B.
    run = _connected_run(monkeypatch, sweep_id="sweep")
    run.finish.side_effect = OSError("upload failed")
    config = {"HP_TUNE": True}
    complete = tmp_path / "recovery" / "complete"
    with (
        pytest.raises(OSError, match="upload failed"),
        training_session(
            "bc", config, tmp_path, resume=False, mode="online"
        ) as session,
    ):
        record_metrics({"epoch": 1})
        session.save(1, final=True)
    assert not complete.exists()

    # Reconnect with the last epoch saved and replay its row without retraining.
    run.reset_mock(side_effect=True)
    monkeypatch.setattr(wandb, "run", None)
    with training_session(
        "bc", config, tmp_path, resume=True, mode="online"
    ) as session:
        assert session.restore(0) == 1
        run.log.assert_called_once_with({"epoch": 1}, step=0, commit=True)
        assert not complete.exists()
    run.finish.assert_called_once_with(exit_code=0)
    assert complete.is_file()


@pytest.mark.parametrize(
    "active,requested",
    [("disabled", "online"), ("online", "disabled"), ("online", "offline")],
)
def test_another_run_cannot_override_the_tracking_mode(
    tmp_path, monkeypatch, active, requested
):
    """Prevent an existing connection from hiding or uploading another run's rows.

    Args:
        tmp_path: Output directory of the new experiment.
        monkeypatch: Supply the existing tracking connection.
        active: Tracking mode already in effect in this process.
        requested: Mode selected by the new experiment.
    """
    from rl.training.recovery import training_session

    # No work should start under someone else's mode or change their session.
    run = _connected_run(monkeypatch, sweep_id=None)
    run.settings.mode = active
    with pytest.raises(ValueError, match="WANDB_MODE"):
        with training_session("train", {}, tmp_path, resume=False, mode=requested):
            pytest.fail("The existing connection replaced the requested tracking mode")
    assert not (tmp_path / "recovery/run.json").exists()
    run.log.assert_not_called()
    run.finish.assert_not_called()


def test_cloning_leaves_an_ordinary_borrowed_run_open(tmp_path, monkeypatch):
    """Keep a caller's shared tracking connection available after training.

    Args:
        tmp_path: Local recovery directory.
        monkeypatch: Provide an existing W&B run outside a sweep agent.
    """
    from rl.training.recovery import training_session

    # A caller can reuse sweep settings on a run it opened for several tasks.
    run = _connected_run(monkeypatch, sweep_id=None)
    config = {"HP_TUNE": True}
    with training_session(
        "bc", config, tmp_path, resume=False, mode="online"
    ) as session:
        session.save(1, final=True)
    run.finish.assert_not_called()


def test_timeout_during_tracking_startup_or_flush(tmp_path, monkeypatch):
    """Protect the allocation while W&B connects and flushes its last uploads.

    Args:
        tmp_path: Private experiment directory.
        monkeypatch: Substitute a W&B connection that receives real signals.
    """
    import signal
    from unittest.mock import Mock

    import wandb

    from rl.training.recovery import training_session

    # Ignore unhandled warnings so a broken handler fails the test safely.
    original = signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    run = Mock(id="pilot", entity="team", project="test")
    handlers = []

    def warn(**kwargs):
        """Simulate Slurm interrupting a call to the external service.

        Args:
            **kwargs: Arguments for the interrupted service call.

        Returns:
            The tracking run whose handler received the signal.
        """
        # Record the handler at both boundaries before sending the warning.
        del kwargs
        handlers.append(signal.getsignal(signal.SIGUSR1))
        signal.raise_signal(signal.SIGUSR1)
        return run

    monkeypatch.setattr(wandb, "init", warn)
    run.finish.side_effect = warn
    try:
        with training_session(
            "train", {}, tmp_path, resume=False, mode="disabled"
        ) as session:
            assert session.stopping and session.save(0)
        assert handlers == [session.request_stop, session.request_stop]
        assert signal.getsignal(signal.SIGUSR1) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGUSR1, original)


def test_periodic_save_between_evaluations(tmp_path, monkeypatch):
    """Check the five-minute boundary independently of the evaluation schedule.

    Args:
        tmp_path: Temporary experiment directory.
        monkeypatch: Control the host clock.
    """
    import time

    from rl.training.recovery import run_chunks, training_session

    # The clock advances under the control of the test, just as it would in Slurm.
    started = time.monotonic()
    now = [started]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    with training_session("train", {}, tmp_path, resume=False, mode="disabled") as run:
        chunks = iter(run_chunks(0, 2, 100))
        index, size, completed = next(chunks)
        assert index == 0 and size < 100 and not completed
        now[0] += 301
        assert not run.save(size)
        assert not run.save(size * 2)

    # A restart redoes only unsaved work and still evaluates at updates 100 and 200.
    with training_session("train", {}, tmp_path, resume=True, mode="disabled") as run:
        progress = run.restore(0)
        assert progress == size
        evaluations = []
        for index, count, due in run_chunks(progress, 2, 100):
            progress += count
            if due:
                evaluations.append((index, progress))
        assert evaluations == [(0, 100), (1, 200)]


@pytest.mark.jax
def test_timeout_saves_before_scheduled_evaluation(tmp_path, monkeypatch):
    """Carry unfinished evaluation over to the next allocation exactly once.

    Args:
        tmp_path: Stable run directory for the two allocations.
        monkeypatch: Redirect external W&B records into a local list.
    """
    import jax
    import wandb

    from rl.training.recovery import training_session
    from rl.training.training_loop import run_training
    from rl.training.training_setup import build_training_context

    # Simulate a warning in the last optimizer chunk with a real evaluation due.
    config = tiny_config(tmp_path, "ippo_maxent")
    config.update(EVAL_NUM_GAMES=2, EVAL_GAME_SEED=100000)
    config["METRICS"] = {
        "train": ["env_reward", "policy_entropy"],
        "eval": ["self_play_score"],
    }
    context = build_training_context(config, "policy")
    rows = []
    with training_session(
        "train", config, tmp_path, resume=False, mode="disabled"
    ) as run:
        monkeypatch.setattr(wandb, "log", rows.append)
        run.request_stop(None, None)
        run_training(context, jax.random.PRNGKey(0), session=run)
        assert not rows

    # Resume the remaining reporting work without training the same update twice.
    with training_session(
        "train", config, tmp_path, resume=True, mode="disabled"
    ) as run:
        monkeypatch.setattr(wandb, "log", rows.append)
        run_training(context, jax.random.PRNGKey(0), session=run)
    assert len(rows) == 1
    assert rows[0]["UpdateStep"] == 1 and rows[0]["environment_steps"] == 6
    assert 0 <= rows[0]["eval/self_play_score"] <= 25
    assert rows[0]["train/policy_entropy"] > 0
    assert "train/env_reward" in rows[0]
    assert (tmp_path / "recovery" / "complete").is_file()
