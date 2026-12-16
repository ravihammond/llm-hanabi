"""Select behavioural-cloning measurements before tracing the model."""

from dataclasses import dataclass

from rl.metrics.selection import (
    BEHAVIOUR,
    SCORES,
    cloning_self_play_scheduled,
    validate_evaluation,
    validate_names,
)

BATCH = {"loss", "accuracy", "non_noop_accuracy"}
VALIDATION = {f"validation_{name}" for name in BATCH}
SELF_PLAY = SCORES | BEHAVIOUR
BEST = {"best_val_acc", "best_sp_mean"}


def sweep_fitness(config):
    """Resolve the W&B coordinate monitored by a cloning sweep.

    Args:
        config: Shared settings for the trials.

    Returns:
        The full name of the published objective.

    Raises:
        ValueError: A sweep cannot observe its configured objective.
    """
    # Both checkpoint scores are maximised, and both belong to evaluation.
    name = config.get("SWEEP_FITNESS", "best_sp_mean")
    if name not in BEST or name not in config.get("METRICS", {}).get("eval", ()):
        raise ValueError(f"SWEEP_FITNESS requires {name!r} in METRICS.eval.")
    return f"eval/{name}"


def validate_cloning(config, *, training):
    """Check a cloning experiment before reserving a run or launching a sweep.

    Args:
        config: Resolved behavioural-cloning settings.
        training: Whether a schedule and sweep must produce the chosen results.

    Raises:
        ValueError: The selected split or schedule cannot supply a measurement.
    """
    # This trainer has a single learned policy and no PPO or partner diagnostics.
    metrics = config.get("METRICS", {})
    validate_names(
        metrics, train=BATCH, evaluation=VALIDATION | SELF_PLAY | BEST, system=set()
    )
    # Final assessment plays the exported actor directly, outside the epochs.
    if not training:
        if SELF_PLAY.intersection(metrics.get("eval", ())):
            validate_evaluation(config)
        return

    scheduled = cloning_self_play_scheduled(config)
    requested = set(metrics.get("eval", ())) & (SELF_PLAY | {"best_sp_mean"})
    if requested and not scheduled:
        raise ValueError("METRICS.eval requires at least one self-play epoch.")
    if scheduled and (requested or config.get("SAVE_PATH") is not None):
        validate_evaluation(config)

    # Ordinary runs may hide their checkpoint-selection criteria.
    if config.get("HP_TUNE"):
        sweep_fitness(config)


def masked_cross_entropy_totals(logits, labels, mask):
    """Reduce the masked objective and expose the same totals to reporting.

    Args:
        logits: Time-major action logits for each batch lane.
        labels: Time-major integer action labels.
        mask: Time-major valid-timestep weights.

    Returns:
        The summed loss and number of valid action labels.
    """

    import optax

    # Weight each action loss by its valid-timestep mask before taking the mean.
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels)
    return (loss * mask).sum(), mask.sum()


@dataclass(frozen=True)
class BatchMetrics:
    """Accumulate only the selected masked action totals for one split."""

    names: frozenset[str]
    checkpoint: bool = False

    def empty(self):
        """Start an epoch with fixed-shape counters suitable for recovery.

        Returns:
            Zero totals shared by the selected measurements.
        """
        import jax.numpy as jnp

        # Loss and overall accuracy share the same valid action count.
        totals = {}
        if self.names & {"loss", "accuracy"}:
            totals["labels"] = jnp.int32(0)
        for name in self.names:
            totals[name] = jnp.float32(0) if name == "loss" else jnp.int32(0)
        if "non_noop_accuracy" in self.names:
            totals["acting"] = jnp.int32(0)
        if self.checkpoint:
            totals["checkpoint_sum"] = jnp.float32(0)
        return totals

    def accumulate(self, totals, logits, labels, mask, *, loss=None):
        """Add one batch, excluding padding and counting each real label once.

        Args:
            totals: Selected counters from earlier batches.
            logits: Legal action logits in time and batch order.
            labels: Recorded action indices.
            mask: Valid entries in the recorded sequence.
            loss: Optional sum and count already computed by the objective.

        Returns:
            Updated counters with the same shapes and types.
        """
        # Reuse the loss reduction when the training step already produced it.
        values = {}
        if "loss" in self.names:
            if loss is None:
                loss = masked_cross_entropy_totals(logits, labels, mask)
            values["loss"], values["labels"] = loss
        elif "accuracy" in self.names:
            values["labels"] = mask.sum() if loss is None else loss[1]

        # Both accuracies need the same prediction. The final class means no-op.
        if self.checkpoint or self.names - {"loss"}:
            correct = logits.argmax(axis=-1) == labels
            if "accuracy" in self.names:
                values["accuracy"] = (correct & mask).sum()
            if self.checkpoint or "non_noop_accuracy" in self.names:
                acting = mask & (labels != logits.shape[-1] - 1)
                count = acting.sum()
                hits = (correct & acting).sum()
                if "non_noop_accuracy" in self.names:
                    values.update(non_noop_accuracy=hits, acting=count)
                if self.checkpoint:
                    values["checkpoint_sum"] = hits / (count + 1e-8)
        return {name: total + values[name] for name, total in totals.items()}

    def report(self, totals):
        """Average each measurement over eligible actions in the entire split.

        Args:
            totals: Accumulated numerators and counts.

        Returns:
            Requested means with a nonempty denominator.
        """
        # A split without any acting labels cannot establish acting accuracy.
        report = {}
        for name in sorted(self.names):
            count = totals["acting" if name == "non_noop_accuracy" else "labels"]
            if count:
                report[name] = float(totals[name]) / int(count)
        return report

    def checkpoint_accuracy(self, totals, batches):
        """Keep equal batch weights for historical best-model selection.

        Args:
            totals: Validation counters through the final batch.
            batches: Number of completed validation batches.

        Returns:
            The original selection score for the validation split.
        """
        # Published action accuracy pools labels. Model selection weights batches.
        return float(totals["checkpoint_sum"] / batches)


@dataclass(frozen=True)
class EpochMetrics:
    """Resolve the two batch selections and the public epoch report together."""

    training: BatchMetrics
    validation: BatchMetrics
    evaluation: frozenset[str]

    @classmethod
    def for_run(cls, config):
        """Freeze the reporting selection before compiling a batch.

        Args:
            config: Validated cloning settings for the complete run.

        Returns:
            Split counters and selected evaluation outputs.
        """
        # The best export still needs its score when that score stays private.
        metrics = config.get("METRICS", {})
        evaluation = frozenset(metrics.get("eval", ()))
        validation = frozenset(
            name.removeprefix("validation_") for name in evaluation & VALIDATION
        )
        checkpoint = config["SAVE_PATH"] is not None or "best_val_acc" in evaluation
        return cls(
            BatchMetrics(frozenset(metrics.get("train", ()))),
            BatchMetrics(validation, checkpoint=checkpoint),
            evaluation,
        )

    def make_evaluator(self, config):
        """Build the scheduled self-play evaluator once for this run.

        Args:
            config: Validated model settings and epoch schedule.

        Returns:
            The deployment evaluator or None when nothing needs game results.
        """
        # A hidden best-model criterion can share the requested rollout.
        names = self.evaluation & SELF_PLAY
        if config["SAVE_PATH"] is not None or "best_sp_mean" in self.evaluation:
            names = names | {"self_play_score"}
        if not names or not cloning_self_play_scheduled(config):
            return None
        from rl.evaluation.cross_play import make_policy_evaluator

        settings = {**config, "METRICS": {"eval": list(names)}}
        return make_policy_evaluator(settings, num_policies=1)

    def publish_epoch(self, epoch, training, validation, scores):
        """Publish a completed epoch once, including any scheduled evaluation.

        Args:
            epoch: Number of completed epochs.
            training: Training totals for the completed epoch.
            validation: Validation totals for the completed epoch.
            scores: Available checkpoint and self-play results.
        """
        from rl.metrics.reporting import publish

        # Keep held-out validation labels separate from the deployment games.
        evaluation = {
            f"validation_{name}": value
            for name, value in self.validation.report(validation).items()
        }
        evaluation.update(
            (name, value)
            for name, value in scores.items()
            if name.partition("/")[0] in self.evaluation
        )
        publish(
            {"train": self.training.report(training), "eval": evaluation},
            epoch,
            steps_per_update=None,
        )
