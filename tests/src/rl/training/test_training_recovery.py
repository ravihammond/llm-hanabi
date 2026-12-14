"""Exercise real training across two allocations using the same recovery directory."""

import pytest

from tests.src.rl.training.test_training_modes import tiny_config


@pytest.mark.jax
@pytest.mark.parametrize(
    "experiment",
    ["ippo_maxent", "ippo", "mappo", "obl", "belief", "ippo_maxent_hsm_rcpo"],
)
def test_resume_matches_uninterrupted_training(tmp_path, monkeypatch, experiment):
    """Recover the optimizer and game streams without changing the final policy."""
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
    _compare_states(
        uninterrupted_result["update_states"], resumed_result["update_states"]
    )


def _compare_states(expected, resumed):
    """Compare each dynamic leaf, including the payload of JAX random keys."""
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
    """Prevent a second allocation from writing to an active run."""
    from rl.training.recovery import training_session

    # No process may replace a run's identity or progress while its owner is alive.
    with training_session("train", {}, tmp_path, resume=False, mode="disabled"):
        with pytest.raises(RuntimeError, match="writer"):
            with training_session("train", {}, tmp_path, resume=False, mode="disabled"):
                pytest.fail("A second trainer obtained the same run")
    with pytest.raises(FileExistsError):
        with training_session("train", {}, tmp_path, resume=False, mode="disabled"):
            pytest.fail("A new trainer replaced a previous run")


def test_recover_after_kill_or_corruption(tmp_path):
    """Use only committed generations after a sudden exit or damaged file."""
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
    """Reject attempts to reinterpret stored optimizer steps using new settings."""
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
    """Replay missing rows and suppress duplicate rows already on the server."""
    import wandb
    from rl.training.recovery import record_metrics, training_session

    # Model only the external service, which can lag or lead the local checkpoint.
    history = []

    class Run:
        """Hold the server's advertised starting step when a process connects."""

        id, entity, project = "unique", "research", "policies"

        def __init__(self, **kwargs):
            """Accept new work only on the original W&B identity."""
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
            """Accept only consecutively numbered history."""
            # Catch any duplicate, gap or reset on the user-visible history.
            assert step == len(history) and commit
            history.append(document["UpdateStep"])

        def finish(self, **kwargs):
            """Close the simulated external connection."""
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


def test_periodic_save_between_evaluations(tmp_path, monkeypatch):
    """Check the five-minute boundary independently of the evaluation schedule."""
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
