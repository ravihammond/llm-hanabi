"""Export evaluated recurrent policies and log metrics at the host boundary."""

from pathlib import Path

from jaxmarl.wrappers.baselines import save_params
from omegaconf import OmegaConf

from rl.evaluation.cross_play_rollout import (
    CrossPlayContext,
    make_joint_policy_evaluator,
)
from rl.metrics.episodes import policy_scores
from rl.metrics.reporting import publish


def _export_policy(config, params, score, *, recent):
    """Publish a best or recent model before retiring its previous export.

    Args:
        config: Resolved run settings and the inference export directory.
        params: Parameters of the policy that achieved the reported score.
        score: Mean greedy evaluation return.
        recent: Whether the model is the most recently evaluated policy.
    """
    # Preserve the established filenames and write both files before replacing
    # either one. A killed writer can leave a temporary file or just one sibling.
    directory = Path(config.save_path)
    directory.mkdir(parents=True, exist_ok=True)
    label = "recent_" if recent else ""
    prefix = f"{label}seed{config.seed}_score"
    suffix = f"_hrkl{config.bc_policy_kl_weight}_{config.num_players}p"
    stem = f"{prefix}{score:.3f}{suffix}"
    weights = directory / f"{stem}.safetensors"
    settings = directory / f"{stem}.yaml"
    staged_weights = directory / f".{label}policy.tmp"
    staged_settings = directory / f".{label}settings.tmp"
    save_params(params, str(staged_weights))
    OmegaConf.save(config.to_dict(), staged_settings)
    staged_weights.replace(weights)
    staged_settings.replace(settings)

    # Clean up only the superseded exports for this seed and policy type.
    for path in directory.glob(f"{prefix}*{suffix}.*"):
        if path.suffix in {".safetensors", ".yaml"} and path.stem != stem:
            path.unlink(missing_ok=True)


def build_evaluator(config, env, network):
    """Build a reusable greedy evaluation for recurrent checkpoint selection.

    Args:
        config: Frozen experiment settings and evaluation measurements.
        env: Raw game authority shared with recurrent training.
        network: Recurrent actor implementing deployment action selection.

    Returns:
        A callable scoring the supplied incoming policy on fixed deals.
    """
    # Every update needs a score for export. Extra observations only belong
    # to reported checkpoints, where the same games supply both kinds of data.
    names = frozenset(config.get("METRICS", {}).get("eval", ()))
    required = frozenset({"self_play_score"})
    context = CrossPlayContext(env, network, None, config, -1, required)
    select = make_joint_policy_evaluator(context)
    detailed = select
    if names - required - {"self_play_by_policy", "evaluated_update"}:
        detailed = make_joint_policy_evaluator(
            context._replace(measurements=required | names)
        )

    def evaluate(keys, params, report):
        """Score a single policy in every seat.

        Args:
            keys: Game Seed keys for this experiment's evaluation deals.
            params: Incoming policy parameters.
            report: Whether the current update ends a reporting period.

        Returns:
            The checkpoint score and any requested game summaries.
        """
        # Reuse parameter references across seats without copying the network.
        evaluator = detailed if report else select
        return evaluator(keys, [params] * env.num_agents)

    return evaluate


def record_update(config, previous, summary, completed, measurements):
    """Export the incoming policy and report the matching evaluation.

    Args:
        config: Recurrent experiment and export settings.
        previous: Incoming runner, update count and best greedy score.
        summary: Completed games aggregated on the accelerator.
        completed: Number of completed training updates.
        measurements: Completed period diagnostics or None between reports.
    """
    # Only the incoming policy has played the evaluation games.
    runner, (version, best) = previous
    if config.save_path is not None:
        score = float(summary["score"])
        if score > float(best):
            _export_policy(config, runner.actor.params, score, recent=False)
        if config.get("save_last_policy"):
            _export_policy(config, runner.actor.params, score, recent=True)

    # Include the policy version separately from the completed training work.
    if measurements is not None:
        names = frozenset(config.get("METRICS", {}).get("eval", ()))
        results = policy_scores(names, [summary], 1, [])
        if "evaluated_update" in names:
            results["evaluated_update"] = int(version)
        publish(
            {**measurements, "eval": results},
            completed,
            steps_per_update=config.num_envs * config.num_steps,
        )
