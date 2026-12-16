"""Present a single completed training period at the host boundary."""

from contextlib import ExitStack, contextmanager

from rl.training.metric_history import record_metrics


def system_metrics(
    names, *, updates, remaining, steps_per_update, training_seconds, evaluation_seconds
):
    """Describe the just-completed period using only active time.

    Args:
        names: Selected host timings.
        updates: Completed updates within this reporting period.
        remaining: Updates left in the experiment.
        steps_per_update: Environment steps collected per policy update.
        training_seconds: Time in the compiled training chunks.
        evaluation_seconds: Duration of the scheduled evaluation, if any.

    Returns:
        Timings and throughput with well-defined denominators.
    """
    # Keep evaluation outside training throughput. Include it in the ETA.
    values = {}
    if "steps_per_second" in names and training_seconds > 0:
        values["steps_per_second"] = steps_per_update * updates / training_seconds
    if "evaluation_seconds" in names and evaluation_seconds is not None:
        values["evaluation_seconds"] = evaluation_seconds
    if "remaining_hours" in names:
        from rl.training.recovery import remaining_hours

        elapsed = training_seconds + (evaluation_seconds or 0)
        values["remaining_hours"] = remaining_hours(
            updates, updates + remaining, elapsed
        )
    return values


@contextmanager
def rendered_report(measurements):
    """Name the selected values and render only explicitly requested figures.

    Args:
        measurements: Completed report grouped into phases.

    Yields:
        Flat values for the console and tracking service.
    """
    # The figure lives until the writer has read its pixels, including on error.
    with ExitStack() as figures:
        values = {}
        for phase, section in measurements.items():
            for name, value in section.items():
                if name == "cross_play_matrix" or name.startswith("action_matrix/"):
                    from matplotlib import pyplot as plt

                    from rl.evaluation.evaluation_plots import (
                        generate_action_plots,
                        plot_xp_matrix,
                    )

                    if name == "cross_play_matrix":
                        value = plot_xp_matrix(value)
                    else:
                        value = generate_action_plots(value, name.split("/")[1])
                    figures.callback(plt.close, value)
                values[f"{phase}/{name}"] = value
        yield values


def publish(measurements, completed, *, steps_per_update):
    """Publish the selected values once using the completed work as an axis.

    Args:
        measurements: Named, non-overlapping sections of the report.
        completed: Completed policy updates or cloning epochs.
        steps_per_update: Environment steps per update, or None for cloning.
    """
    # Empty selections do not generate a history row, even for the step axis.
    if not any(measurements.values()):
        return
    with rendered_report(measurements) as values:
        if steps_per_update is None:
            values["epoch"] = completed
        else:
            values.update(
                UpdateStep=completed, environment_steps=completed * steps_per_update
            )
        print(" ".join(f"{key}={value}" for key, value in values.items()), flush=True)
        record_metrics(values)
