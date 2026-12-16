"""Exercise real training across two allocations using the same recovery directory."""

import pytest

from tests.src.rl.training.test_training_modes import tiny_config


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


def compare_training_states(expected, resumed):
    """Compare each dynamic leaf, including the payload of JAX random keys.

    Args:
        expected: Uninterrupted final state.
        resumed: Final state after a restart.
    """
    import jax
    import numpy as np

    # Recreated Python functions need not share object identity across processes.
    for left, right in zip(
        jax.tree.leaves(expected), jax.tree.leaves(resumed), strict=True
    ):
        if jax.dtypes.issubdtype(left.dtype, jax.dtypes.prng_key):
            left = jax.random.key_data(left)
            right = jax.random.key_data(right)
        np.testing.assert_array_equal(left, right)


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
    with training_session("train", {}, tmp_path, resume=False, mode="disabled") as run:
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
    with training_session("train", {}, tmp_path, resume=True, mode="disabled") as run:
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
    config.update(XP_LOGGING=True, EVAL_NUM_GAMES=2, EVAL_GAME_SEED=100000)
    context = build_training_context(config, "policy", "policy")
    rows = []
    with training_session(
        "train", config, tmp_path, resume=False, mode="disabled"
    ) as run:
        monkeypatch.setattr(wandb, "log", rows.append)
        run.request_stop(None, None)
        run_training(context, jax.random.PRNGKey(0), session=run)
        assert not any("Avg SP" in row for row in rows)

    # Resume the remaining reporting work without training the same update twice.
    with training_session(
        "train", config, tmp_path, resume=True, mode="disabled"
    ) as run:
        monkeypatch.setattr(wandb, "log", rows.append)
        run_training(context, jax.random.PRNGKey(0), session=run)
    assert [int(row["UpdateStep"]) for row in rows if "Avg SP" in row] == [1]
    assert [int(row["UpdateStep"]) for row in rows if "0/Env Reward" in row] == [0]
    assert (tmp_path / "recovery" / "complete").is_file()
