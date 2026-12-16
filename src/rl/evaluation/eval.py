"""Evaluate trained policies through raw Hanabi authority and policy execution."""

import os
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxmarl

from rl.envs.evaluation_environment import get_verifier, uses_raw_evaluation
from rl.evaluation.cross_play import get_cross_play_scores, make_policy_evaluator
from rl.metrics.selection import final_evaluation_config
from rl.models.agent import Agent, configure_policy_inputs
from rl.models.checkpoint_storage import load_policy_parameters
from rl.models.networks import ActorCritic
from rl.training.configuration import load_experiment, parse_experiment_args


def _evaluation_environment(config):
    """Create authority and apply the existing evaluation-derived settings.

    Args:
        config: Mutable evaluation configuration and saved model locations.

    Returns:
        Configured evaluation environment and its observation shape.
    """

    # Read convention labels and observation dimensions before applying legacy policy flags.
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    _, config["CONVENTIONS_STR"] = get_verifier(config)
    obs_shape = env.observation_space(env.agents[0]).shape
    if not isinstance(obs_shape, tuple):
        # Ensure we always treat observation as tuple-shaped.
        obs_shape = (int(obs_shape),)
    configure_policy_inputs(config)
    if config.get("ACTING_PLAYER_ONLY"):
        if config["k"] % env.num_agents:
            raise ValueError("OBL acting-player steps must align with players")
        config["GAMMA"] = 1
        config["GAE_LAMBDA"] = 1
    config["NUM_ACTORS"] = env.num_agents * config["NUM_ENVS"]
    config["NUM_GPUS"] = jax.device_count()

    return env, obs_shape


def _initial_actor_parameters(config, env, obs_shape, rng):
    """Retain the existing parameter initialization when no folder is selected.

    Args:
        config: Mutable evaluation configuration and saved model locations.
        env: Authority supplying the existing observation and action dimensions.
        obs_shape: Tuple-shaped observation dimensions used by policy initialization.
        rng: Original configuration-seeded key used for policy initialization or evaluation.

    Returns:
        Per-model parameter list.
    """

    # Build the original dummy inputs and recurrent carry before initializing and stacking parameters.
    agent = Agent(config, env)
    init_x = (
        jnp.zeros((1, config["NUM_ACTORS"], *obs_shape)),  # obs
        jnp.zeros(
            (1, config["NUM_ACTORS"], env.hand_size * env.num_colors * env.num_ranks)
        ),  # hand
        jnp.zeros((1, config["NUM_ACTORS"])),  # done
        jnp.zeros(
            (1, config["NUM_ACTORS"], env.action_space(env.agents[0]).n)
        ),  # avail_actions
    )
    hidden = ActorCritic.initialize_hidden_state(
        config["RNN"],
        config["NUM_RNN_LAYERS"],
        config["NUM_ACTORS"],
        config["LAYER_WIDTH"],
    )
    return [agent.initialize_params(rng, hidden, init_x)] * config["NUM_GPUS"]


def _checkpoint_parameters(folder):
    """Load trained policies in filename order, independent of the device count.

    Args:
        folder: Directory of exported policy weights.

    Returns:
        Actor parameters in the checkpoint order.

    Raises:
        ValueError: No trained model is available.
    """
    # Only archived commands can request random initialisation.
    if not folder:
        raise ValueError("Set ACTOR_CRITIC_FOLDER to assess the final trained policy.")
    checkpoints = sorted(Path(folder).expanduser().glob("*.safetensors"))
    if not checkpoints:
        raise ValueError(
            f"No .safetensors checkpoints in ACTOR_CRITIC_FOLDER {folder}."
        )
    for checkpoint in checkpoints:
        print(f"Loaded ActorCritic weights from {checkpoint}")
    return [load_policy_parameters(path) for path in checkpoints]


def _report_final_policy(config, parameters):
    """Present the selected policy results on independent final-test deals.

    Args:
        config: Current settings for the selected checkpoint.
        parameters: One tree for each deployed policy.
    """
    from rl.metrics.reporting import rendered_report

    # Keep figures local to the command and close each one after it is saved.
    evaluate = make_policy_evaluator(config, len(parameters))
    with rendered_report({"eval": evaluate(parameters)}) as values:
        for name, value in values.items():
            if hasattr(value, "savefig"):
                os.makedirs("results", exist_ok=True)
                path = name.removeprefix("eval/").replace("/", "_")
                value.savefig(f"results/{path}.png")
            else:
                print(f"{name}={value}")


def _report_policy_metrics(rng, parameters, conv_idx, label, config):
    """Present checkpoints saved before experiments selected metric names.

    Args:
        rng: Game key used when the saved configuration omits explicit seeds.
        parameters: Loaded checkpoints in filename order.
        conv_idx: Historical convention column or -1 for overall game scores.
        label: Display name from the historical verifier.
        config: Saved settings used by the deployment actor.
    """
    # Preserve the aggregate labels used by historical command-line consumers.
    scores = get_cross_play_scores(rng, parameters, conv_idx, config)
    if conv_idx < 0:
        print("Avg SP:", scores.self_play.mean())
        if scores.cross_play.size:
            print("Avg XP:", scores.cross_play.mean())
        return

    # Only the archived verifier can supply these individual convention columns.
    for name in ("applies", "played", "broken"):
        for index, value in enumerate(scores.conventions[name]):
            print(f"{label} Seed {index} - FracConvention{name.title()}: {value}")


def evaluate_belief_models(*args, **kwargs):
    """Run the legacy belief evaluator only when its measurements are requested.

    Args:
        *args: Belief state, actor parameters, convention index and settings.
        **kwargs: Optional game keys for the legacy evaluator.

    Returns:
        Belief accuracy and convention adherence for each model.
    """
    # Keep the public entry point without importing belief rollouts for policy runs.
    from rl.evaluation.belief_evaluation import evaluate_belief_models as evaluate_batch

    return evaluate_batch(*args, **kwargs)


def evaluate(config):
    """Run configured policy and optional belief-model evaluation workloads.

    Plain and HSM checkpoints share raw authority legality and report scores
    and policy behaviour in one pass.

    Args:
        config: Mutable evaluation configuration and checkpoint locations.
    """

    # A disabled policy evaluation does not need a game or a checkpoint.
    raw_scores = uses_raw_evaluation(config)
    if raw_scores and ("METRICS" in config or "EVAL_POLICY" not in config):
        if not config.get("EVAL_POLICY", True):
            return
        config = final_evaluation_config(config)
        if config is not None:
            configure_policy_inputs(config)
            parameters = _checkpoint_parameters(config.get("ACTOR_CRITIC_FOLDER"))
            _report_final_policy(config, parameters)
        return

    # Only the historical interface needs dummy model inputs or split RNGs.
    env, obs_shape = _evaluation_environment(config)
    rng = jax.random.PRNGKey(config["SEED"])
    folder = config.get("ACTOR_CRITIC_FOLDER")
    actor_critic_params_list = (
        _checkpoint_parameters(folder)
        if folder
        else _initial_actor_parameters(config, env, obs_shape, rng)
    )
    rng, _rng = jax.random.split(rng)

    if config["EVAL_POLICY"]:
        if not raw_scores:
            for conv_idx, conv_str_repr in enumerate(config["CONVENTIONS_STR"]):
                rng, _rng = jax.random.split(rng)
                _report_policy_metrics(
                    _rng, actor_critic_params_list, conv_idx, conv_str_repr, config
                )

        rng, _rng = jax.random.split(rng)
        _report_policy_metrics(_rng, actor_critic_params_list, -1, "All", config)

    if not raw_scores and config.get("EVAL_BELIEF_MODEL"):
        from rl.evaluation.belief_evaluation import build_belief_evaluation_state

        # Only historical belief metrics require loading the companion model.
        actor_critic_params_stacked = jax.tree.map(
            lambda *xs: jnp.stack(xs), *actor_critic_params_list[: config["NUM_GPUS"]]
        )
        bm_train_state = build_belief_evaluation_state(config, env)
        for conv_idx, conv_str_repr in enumerate(config["CONVENTIONS_STR"]):
            bm_acc, conv_played = evaluate_belief_models(
                bm_train_state, actor_critic_params_stacked, conv_idx, config
            )
            print(f"{conv_str_repr} BM Accuracy:", bm_acc)
            print(f"{conv_str_repr} Conv Played Mean:", conv_played)


parse_args = partial(parse_experiment_args, "eval")


def main():
    """Measure the selected policies using the chosen experiment settings."""
    # Compilation tracing is useful for timing a new workload locally.
    if os.environ.get("DEBUG_JAX_COMPILES"):
        jax.config.update("jax_log_compiles", True)

    # Both sources reach the same validation and deployment game selection.
    config = load_experiment(parse_args(), "ippo")
    with jax.disable_jit(False):
        evaluate(config)


if __name__ == "__main__":
    main()
