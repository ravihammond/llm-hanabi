"""Evaluate trained policies through raw Hanabi authority and policy execution."""

import argparse
import jax
import jax.numpy as jnp
import jaxmarl
from hydra import initialize, compose
from omegaconf import OmegaConf
import os
from rl.evaluation.cross_play import get_cross_play_scores
from rl.evaluation.evaluation_plots import plot_xp_matrix, generate_action_plots
from rl.evaluation.belief_evaluation import (
    evaluate_belief_models,
    build_belief_evaluation_state,
)
from rl.models.checkpoint_storage import load_model_parameters
from rl.models.agent import Agent
from rl.models.networks import ActorCritic
from rl.conventions.unit import encode_convention
from rl.conventions.utils import get_verifier
import time


def _evaluation_environment(config):
    """Create authority and apply the existing evaluation-derived settings.

    Args:
        config: Mutable evaluation configuration and saved model locations.

    Returns:
        Configured evaluation environment and its observation shape.
    """

    # Read convention labels and observation dimensions before applying legacy policy flags.
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    if config.get("VERIFIER_TYPE") == "h-group":
        config["CONVENTIONS_STR"] = ["HSM"]
    else:
        _, convention_labels = get_verifier(config)
        config["CONVENTIONS_STR"] = convention_labels
    obs_shape = env.observation_space(env.agents[0]).shape
    if not isinstance(obs_shape, tuple):
        # Ensure we always treat observation as tuple-shaped.
        obs_shape = (int(obs_shape),)
    # Configure OBL-specific behaviour.
    if config["OBL"]:
        # Public RNN is used so the recurrent state sees only public info.
        config["PUBLIC_RNN"] = True
        if config["ACTING_PLAYER_ONLY"]:
            # For OBL_APO, discounting and GAE need to be 1.0.
            assert config["k"] % env.num_agents == 0
            config["GAMMA"] = 1
            config["GAE_LAMBDA"] = 1
    else:
        # Without OBL, we always compute values for both acting and non-acting players.
        config["ACTING_PLAYER_ONLY"] = (
            False  # Necessary since GAE always uses values from the perspective of both acting and non-acting player
        )

    # If we use a public RNN, we also add FF streams with private info.
    if config["PUBLIC_RNN"]:
        config["ACTOR_FF_STREAM"] = True
        config["CRITIC_FF_STREAM"] = True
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
        Per-model parameter list and its stacked parameter tree.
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
    init_hidden_state_L1W_ = ActorCritic.initialize_hidden_state(
        config["RNN"],
        config["NUM_RNN_LAYERS"],
        config["NUM_ACTORS"],
        config["LAYER_WIDTH"],
    )
    actor_critic_params_list = [
        agent.initialize_params(rng, init_hidden_state_L1W_, init_x)
    ] * config["NUM_GPUS"]
    actor_critic_params_stacked = jax.tree.map(
        lambda *xs: jnp.stack(xs), *actor_critic_params_list
    )

    return actor_critic_params_list, actor_critic_params_stacked


def _actor_parameters(config, env, obs_shape, rng):
    """Load ordered actor checkpoints or retain the existing initialization path.

    Args:
        config: Mutable evaluation configuration and saved model locations.
        env: Authority supplying the existing observation and action dimensions.
        obs_shape: Tuple-shaped observation dimensions used by policy initialization.
        rng: Original configuration-seeded key used for policy initialization or evaluation.

    Returns:
        Selected parameter list and its stacked parameter tree.
    """

    # Preserve filename sorting and device slicing before reporting loaded checkpoint paths.
    if config["ACTOR_CRITIC_FOLDER"] is not False:
        actor_critic_filenames = sorted(
            [
                f
                for f in os.listdir(config["ACTOR_CRITIC_FOLDER"])
                if f.endswith(".safetensors")
            ]
        )
        actor_critic_params_list = [
            load_model_parameters(os.path.join(config["ACTOR_CRITIC_FOLDER"], f))
            for f in actor_critic_filenames
        ]
        actor_critic_params_stacked = jax.tree.map(
            lambda *xs: jnp.stack(xs), *actor_critic_params_list[: config["NUM_GPUS"]]
        )
        print("Loaded ActorCritic Weights from: ")
        for f in actor_critic_filenames:
            print(os.path.join(config["ACTOR_CRITIC_FOLDER"], f))
    else:

        actor_critic_params_list, actor_critic_params_stacked = (
            _initial_actor_parameters(config, env, obs_shape, rng)
        )
    return actor_critic_params_list, actor_critic_params_stacked


def _print_policy_metrics(
    config,
    conv_idx,
    conv_str_repr,
    score_summary,
    sp_play_card_knowledge,
    sp_action_matrices,
    sp_convention_metrics,
):
    """Print the existing per-model policy and convention summaries.

    Args:
        config: Mutable evaluation configuration and saved model locations.
        conv_idx: Selected legacy convention index, or -1 for aggregate evaluation.
        conv_str_repr: Existing display label for the selected convention.
        score_summary: Original average self-play, average cross-play, minimum, and maximum scores.
        sp_play_card_knowledge: Original self-play card-knowledge fractions in public result order.
        sp_action_matrices: Mean action-pair count matrices for each self-play policy.
        sp_convention_metrics: Original self-play convention rates and counts.
    """

    # Report aggregate score and knowledge statistics, or the selected convention’s existing rates.
    avg_sp_score, avg_xp_score, min_sp_score, max_sp_score = score_summary
    for process_id in range(config["NUM_GPUS"]):

        if conv_idx == -1:
            print(f"Avg SP:", avg_sp_score)
            print(f"Avg XP:", avg_xp_score)
            print(f"Max SP:", max_sp_score)
            print(f"Min SP:", min_sp_score)

            print(
                f"Seed {process_id} - FracNeitherKnown: {sp_play_card_knowledge[0][process_id]}"
            )
            print(
                f"Seed {process_id} - FracColorKnown: {sp_play_card_knowledge[1][process_id]}"
            )
            print(
                f"Seed {process_id} - FracRankKnown: {sp_play_card_knowledge[2][process_id]}"
            )
            print(
                f"Seed {process_id} - FracBothKnown: {sp_play_card_knowledge[3][process_id]}"
            )

            fig = generate_action_plots(sp_action_matrices[process_id], process_id)
            save_dir = "./results/"
            os.makedirs(save_dir, exist_ok=True)
            fig.savefig(os.path.join(save_dir, f"action_matrix_{process_id}.png"))

        else:
            print(
                f"{conv_str_repr} Seed {process_id} - FracConventionApplies: {sp_convention_metrics[0][process_id]}"
            )
            print(
                f"{conv_str_repr} Seed {process_id} - FracConventionPlayed: {sp_convention_metrics[1][process_id]}"
            )
            print(
                f"{conv_str_repr} Seed {process_id} - FracConventionBroken: {sp_convention_metrics[2][process_id]}"
            )


def _report_policy_metrics(
    rng, actor_critic_params_list, conv_idx, conv_str_repr, config
):
    """Run and report one existing convention-specific evaluation.

    Args:
        rng: Original configuration-seeded key used for policy initialization or evaluation.
        actor_critic_params_list: Loaded policy parameter trees in checkpoint filename order.
        conv_idx: Selected legacy convention index, or -1 for aggregate evaluation.
        conv_str_repr: Existing display label for the selected convention.
        config: Mutable evaluation configuration and saved model locations.
    """

    # Time the original cross-play call before computing score summaries and emitting each model’s report.
    print()
    before_xp = time.time()
    print(
        f"[eval] starting get_cross_play_scores conv={conv_str_repr} conv_idx={conv_idx} "
        f"CONV_PI_INJECTION={config.get('CONV_PI_INJECTION')} VERIFIER_TYPE={config.get('VERIFIER_TYPE')}",
        flush=True,
    )
    (
        sp_scores,
        xp_scores,
        sp_play_card_knowledge,
        xp_play_card_knowledge,
        sp_action_matrices,
        xp_action_matrices,
        sp_convention_metrics,
        xp_convention_metrics,
        _,
    ) = get_cross_play_scores(rng, actor_critic_params_list, conv_idx, config)
    print(
        f"[eval] finished get_cross_play_scores conv={conv_str_repr} in {time.time()-before_xp:.2f}s",
        flush=True,
    )
    avg_sp_score, avg_xp_score = sp_scores.mean(), xp_scores.mean()
    min_sp_score, max_sp_score = sp_scores.min(), sp_scores.max()

    now = time.time()
    print(f"{conv_str_repr} Time for XP:", now - before_xp)

    _print_policy_metrics(
        config,
        conv_idx,
        conv_str_repr,
        (avg_sp_score, avg_xp_score, min_sp_score, max_sp_score),
        sp_play_card_knowledge,
        sp_action_matrices,
        sp_convention_metrics,
    )


def evaluate(config):
    """Run configured policy and optional belief-model evaluation workloads.

    Canonical HSM checkpoints use raw authority legality and publish only score
    and policy-behavior results; evaluation never constructs the HSM runtime.

    Args:
        config: Mutable evaluation configuration and checkpoint locations.
    """

    # Prepare existing model states before splitting evaluation keys and visiting conventions in order.
    env, obs_shape = _evaluation_environment(config)
    rng = jax.random.PRNGKey(config["SEED"])
    bm_train_state = build_belief_evaluation_state(config, env)
    actor_critic_params_list, actor_critic_params_stacked = _actor_parameters(
        config, env, obs_shape, rng
    )

    rng = jax.random.PRNGKey(config["SEED"])
    rng, _rng = jax.random.split(rng)

    if config["EVAL_POLICY"]:
        if config.get("VERIFIER_TYPE") != "h-group":
            for conv_idx, conv_str_repr in enumerate(config["CONVENTIONS_STR"]):
                rng, _rng = jax.random.split(rng)
                _report_policy_metrics(
                    _rng, actor_critic_params_list, conv_idx, conv_str_repr, config
                )

        rng, _rng = jax.random.split(rng)
        _report_policy_metrics(_rng, actor_critic_params_list, -1, "All", config)

    if config["EVAL_BELIEF_MODEL"] and config.get("VERIFIER_TYPE") != "h-group":
        for conv_idx, conv_str_repr in enumerate(config["CONVENTIONS_STR"]):
            bm_acc, conv_played = evaluate_belief_models(
                bm_train_state, actor_critic_params_stacked, conv_idx, config
            )
            print(f"{conv_str_repr} BM Accuracy:", bm_acc)
            print(f"{conv_str_repr} Conv Played Mean:", conv_played)


def parse_args() -> argparse.Namespace:
    """Parse the existing experiment-name argument.

    Returns:
        Parsed checkpoint, convention, and evaluation command options.
    """

    # Keep the default IPPO experiment and the existing optional positional argument.
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "experiment",
        nargs="?",
        default="ippo",
        help="Experiment config name (e.g. ippo, obl, oblpiconv, oblbeliefconv)",
    )
    return parser.parse_args()


def main():
    # Optional: enable compile logging to see if we're "stuck compiling".
    # Run with: DEBUG_JAX_COMPILES=1 make eval-detached ...
    """Compose the selected experiment and run its existing evaluation."""

    # Honor optional compile logging before composing Hydra configuration and entering evaluation.
    if os.environ.get("DEBUG_JAX_COMPILES", ""):
        try:
            jax.config.update("jax_log_compiles", True)
        except Exception:
            pass

    args = parse_args()
    config_name = args.experiment

    # Tell Hydra where configs live and compose the chosen one
    # This will create a Hydra output directory automatically
    with initialize(version_base=None, config_path="../config"):
        cfg = compose(config_name=config_name)

        print(OmegaConf.to_yaml(cfg))

        cfg_dict = OmegaConf.to_container(cfg, resolve=True)

        # disable jit
        with jax.disable_jit(False):
            evaluate(cfg_dict)


if __name__ == "__main__":
    main()
