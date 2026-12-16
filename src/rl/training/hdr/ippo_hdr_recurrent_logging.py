"""Export evaluated recurrent policies and log metrics at the host boundary."""

from pathlib import Path

from jaxmarl.wrappers.baselines import save_params
from omegaconf import OmegaConf

from rl.training.recovery import record_metrics, remaining_hours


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


def record_update(config, previous, metric, index, elapsed):
    """Publish the evaluated policy and the optimization metrics on the host.

    Args:
        config: Recurrent experiment and export settings.
        previous: Incoming runner, update count and best greedy score.
        metric: Returns, losses and greedy evaluation statistics.
        index: Zero-based update number in the complete training schedule.
        elapsed: Accumulated active training time in seconds.
    """
    # Only the incoming policy has been evaluated, so export its weights.
    runner, (_, best) = previous
    if config.save_path is not None:
        score = float(metric["greedy_metrics"]["mean"])
        if score > float(best):
            _export_policy(config, runner[0].params, score, recent=False)
        if config.get("save_last_policy"):
            _export_policy(config, runner[0].params, score, recent=True)

    # Preserve the original step label counting games before this rollout.
    record_metrics(
        {
            "returns": metric["returns"],
            "env_step": index * config.num_envs * config.num_steps,
            **metric["loss"],
            "greedy_metrics": metric["greedy_metrics"],
            "time_elapsed_hours": elapsed / 3600,
            "time_remaining_hours": remaining_hours(
                index + 1, config.num_updates, elapsed
            ),
        }
    )
