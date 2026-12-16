"""Check the visible W&B contract independently of network access."""

from unittest.mock import Mock

import pytest
import wandb

from rl.training.recovery import resume_config, training_session


def test_resume_cannot_silently_replace_a_held_out_policy(tmp_path, monkeypatch):
    """Keep the original partner across working directories and allocations.

    Args:
        tmp_path: Shared recovery and checkpoint directory.
        monkeypatch: Run the first allocation alongside the partner.
    """
    # Recovery only needs to identify the file. The evaluator reads its weights.
    partner = tmp_path / "partner.safetensors"
    partner.write_bytes(b"first policy")
    config = {"METRICS": {"eval": ["held_out_score"]}, "EVAL_PARTNERS": [partner.name]}
    with monkeypatch.context() as launch:
        launch.chdir(tmp_path)
        with training_session(
            "train", config, tmp_path, resume=False, mode="disabled"
        ) as session:
            session.request_stop(None, None)
            session.save(0)

    # A new checkpoint under the old name must not change the learning curve.
    saved = resume_config(tmp_path, "train")
    assert saved["EVAL_PARTNERS"] == [str(partner.resolve())]
    partner.write_bytes(b"changed policy")
    with pytest.raises(ValueError, match="EVAL_PARTNERS"):
        with training_session("train", saved, tmp_path, resume=True, mode="disabled"):
            pytest.fail("Replaced a held-out partner during recovery")


def test_missing_report_restores_the_same_plot_and_learning_curves(
    tmp_path, monkeypatch
):
    """Recover the complete W&B row after the original figure is closed.

    Args:
        tmp_path: Recovery directory shared by the two allocations.
        monkeypatch: Supply a tracking connection with a missing upload.
    """
    import numpy as np
    from matplotlib import pyplot as plt

    from rl.metrics.reporting import publish

    # The service receives one record that includes both axes and the heatmap.
    service = Mock(
        id="run", entity="team", project="policies", starting_step=0, offline=False
    )
    monkeypatch.setattr(wandb, "init", Mock(return_value=service))
    train = {"value_loss": 0.25}
    evaluation = {"self_play_score": 14.0, "cross_play_matrix": np.eye(2)}
    config = {"METRICS": {"train": list(train), "eval": list(evaluation)}}
    figures = plt.get_fignums()
    with training_session(
        "train", config, tmp_path, resume=False, mode="online"
    ) as run:
        publish({"train": train, "eval": evaluation}, 3, steps_per_update=4)
        run.request_stop(None, None)
        run.save(3)
    assert plt.get_fignums() == figures
    service.log.assert_called_once()

    # Reconnect at row zero. Replay needs neither the original figure nor a model.
    with training_session("train", config, tmp_path, resume=True, mode="online") as run:
        assert run.restore(0) == 3
    first, replay = service.log.call_args_list
    assert first.kwargs == replay.kwargs == {"step": 0, "commit": True}
    original, recovered = dict(first.args[0]), dict(replay.args[0])
    key = "eval/cross_play_matrix"
    image = original.pop(key).image
    assert image is not None
    np.testing.assert_array_equal(image, recovered.pop(key).image)
    assert (
        original
        == recovered
        == {
            "UpdateStep": 3,
            "environment_steps": 12,
            "train/value_loss": 0.25,
            "eval/self_play_score": 14.0,
        }
    )


def test_durable_progress_omits_unrequested_time_estimates(tmp_path):
    """Even a silent run keeps a completion record without computing an ETA.

    Args:
        tmp_path: Recovery directory for a local training session.
    """
    # The scheduler needs the completion marker independently of the dashboard.
    config = {"METRICS": {"system": []}}
    with training_session(
        "train", config, tmp_path, resume=False, mode="disabled"
    ) as session:
        session.restore({"updates": ((), [0])}, target=1)
        session.save({"updates": ((), [1])}, final=True)
        assert wandb.run.summary["Training/Completed"] is True
        assert "Training/RemainingHours" not in wandb.run.summary


@pytest.mark.parametrize(
    "trainer,axis", [("train", "environment_steps"), ("bc", "epoch")]
)
def test_experiment_curves_use_the_completed_work_as_the_axis(
    tmp_path, monkeypatch, trainer, axis
):
    """Keep the history index independent of the scientific coordinate.

    Args:
        tmp_path: Temporary recovery directory.
        monkeypatch: Replace the external tracking service.
        trainer: Training entry point owning the run.
        axis: Expected horizontal coordinate for this trainer.
    """
    # Each selected section shares the experiment's coordinate across resumes.
    run = Mock(id="run", entity="research", project="policies")
    monkeypatch.setattr(wandb, "init", Mock(return_value=run))
    loss = "loss" if trainer == "bc" else "value_loss"
    config = {"METRICS": {"train": [loss], "eval": ["self_play_score"], "system": []}}
    with training_session(trainer, config, tmp_path, resume=False, mode="disabled"):
        run.define_metric.assert_any_call(axis)
        run.define_metric.assert_any_call("train/*", step_metric=axis)
        run.define_metric.assert_any_call("eval/*", step_metric=axis)
