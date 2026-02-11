import argparse
import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
import jaxmarl
from hydra import initialize, compose
from omegaconf import OmegaConf
import os
from networks import BeliefModel
from utils import get_cross_play_scores, generate_action_plots, evaluate_belief_models
from safetensors.flax import load_file
from flax.traverse_util import unflatten_dict
from agent import Agent
from networks import ActorCritic
from conventions.utils import get_verifier
import time

def _resolve_conventions_from_file(config: dict) -> None:
    """
    Backward-compatible convention resolution for eval.

    New convention system expects:
      - CONVENTIONS: list[list[atom]]
    but many configs still provide:
      - CONVENTION_FILE: e.g. "CRP4.json"

    Training resolves CONVENTIONS from CONVENTION_FILE (see train.py). Eval should do the same.
    Mutates config in-place.
    """
    if isinstance(config.get("CONVENTIONS"), list) and len(config["CONVENTIONS"]) > 0:
        config["NUM_CONVENTIONS"] = int(config.get("NUM_CONVENTIONS") or len(config["CONVENTIONS"]))
        return

    conv_spec = config.get("CONVENTION_FILE") or None
    if not conv_spec or conv_spec == "None":
        raise ValueError(
            "No conventions provided. Set CONVENTIONS (preferred) or set CONVENTION_FILE "
            "(e.g. CRP4.json in unit_conventions/)."
        )

    # Resolve path:
    # - if conv_spec exists as provided, use it
    # - otherwise treat it as a basename in this package's convention dirs
    if os.path.exists(conv_spec):
        conv_path = conv_spec
    else:
        here = os.path.dirname(os.path.abspath(__file__))
        basename = os.path.basename(str(conv_spec))
        candidate_paths = [
            # Preferred: under conventions/config (repo-relative to this file).
            os.path.join(here, "conventions", "config", "unit_conventions", basename),
            os.path.join(here, "conventions", "config", "h_group_conventions", basename),
            # Back-compat: older locations.
            os.path.join(here, "unit_conventions", basename),
            os.path.join(here, "h_group_conventions", basename),
        ]

        conv_path = None
        for p in candidate_paths:
            if os.path.exists(p):
                conv_path = p
                break
        if conv_path is None:
            # Default to the historical location for error messaging.
            conv_path = candidate_paths[0]

    conv_path = os.path.abspath(conv_path)
    if not os.path.exists(conv_path):
        raise ValueError(
            f"Convention file not found: {conv_spec} (resolved to {conv_path}). "
            "Place it under conventions/config/ (recommended) or pass a full/relative path via CONVENTION_FILE."
        )

    # Load into CONVENTIONS (shape: list[list[atom]])
    # NOTE: utils.load_json_list lives in src/obl/utils.py (already in PYTHONPATH when running eval.py here).
    from utils import load_json_list

    config["CONVENTION_FILE"] = os.path.basename(conv_path)
    config["CONVENTION_NAME"] = os.path.splitext(config["CONVENTION_FILE"])[0]
    config["CONVENTIONS"] = load_json_list(conv_path)
    if not isinstance(config["CONVENTIONS"], list) or len(config["CONVENTIONS"]) == 0:
        raise ValueError("CONVENTIONS must be a non-empty list (loaded from the convention JSON).")
    config["NUM_CONVENTIONS"] = len(config["CONVENTIONS"])


def evaluate(config):
    _resolve_conventions_from_file(config)
    env_kwargs = dict(config["ENV_KWARGS"])
    env_kwargs["num_cards_of_rank"] = np.array(env_kwargs["num_cards_of_rank"])
    env = jaxmarl.make(config["ENV_NAME"], **env_kwargs)
    verifier, convention_strs = get_verifier(config)
    config["CONVENTIONS_STR"] = convention_strs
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
        config["ACTING_PLAYER_ONLY"] = False # Necessary since GAE always uses values from the perspective of both acting and non-acting player

    # If we use a public RNN, we also add FF streams with private info.
    if config["PUBLIC_RNN"]:
        config["ACTOR_FF_STREAM"] = True
        config["CRITIC_FF_STREAM"] = True
    config["NUM_ACTORS"] = env.num_agents * config["NUM_ENVS"]
    config["NUM_GPUS"] = jax.device_count()

    rng = jax.random.PRNGKey(config["SEED"])

    belief_model = BeliefModel(
        hidden_size=config["LAYER_WIDTH"],
        num_colors=env.num_colors, 
        num_ranks=env.num_ranks,
        hand_size=env.hand_size,
        num_rnn_layers=config["NUM_RNN_LAYERS"],
        num_ff_layers_encoder=config["NUM_FF_LAYERS_ENCODER"],
        num_ff_layers_decoder=config["NUM_FF_LAYERS_DECODER"],
    )

    if config["BELIEF_MODEL_FOLDER"] is not False:
        belief_model_filenames = sorted([f for f in os.listdir(config["BELIEF_MODEL_FOLDER"]) if f.endswith(".safetensors")])
        belief_model_params_list = [unflatten_dict(load_file(os.path.join(config["BELIEF_MODEL_FOLDER"], f)), sep=",") for f in belief_model_filenames]
        belief_model_params_stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *belief_model_params_list[:config["NUM_GPUS"]])

    else:
        belief_model_params_stacked = jnp.zeros(config["NUM_GPUS"])

    bm_train_state = TrainState.create(
        apply_fn=belief_model.apply,
        params=belief_model_params_stacked,
        tx=optax.adam(learning_rate=config["BM_LR"]),
    )

    if config["ACTOR_CRITIC_FOLDER"] is not False:
        actor_critic_filenames = sorted([f for f in os.listdir(config["ACTOR_CRITIC_FOLDER"]) if f.endswith(".safetensors")])
        actor_critic_params_list = [unflatten_dict(load_file(os.path.join(config["ACTOR_CRITIC_FOLDER"], f)), sep=",") for f in actor_critic_filenames]
        actor_critic_params_stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *actor_critic_params_list[:config["NUM_GPUS"]])
        print("Loaded ActorCritic Weights from: ")
        for f in actor_critic_filenames:
            print(
                os.path.join(config["ACTOR_CRITIC_FOLDER"], f)
            )
    else:
        
        agent = Agent(config, env)
        init_x = (
            jnp.zeros((1, config["NUM_ACTORS"], *obs_shape)),  # obs
            jnp.zeros((1, config["NUM_ACTORS"], env.hand_size * env.num_colors * env.num_ranks)),  # hand
            jnp.zeros((1, config["NUM_ACTORS"])),  # done
            jnp.zeros((1, config["NUM_ACTORS"], env.action_space(env.agents[0]).n)),  # avail_actions
        )
        init_hidden_state_L1W_ = ActorCritic.initialize_hidden_state(
            config["RNN"], config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
        )
        actor_critic_params_list = [agent.initialize_params(rng, init_hidden_state_L1W_, init_x)]*config["NUM_GPUS"]
        actor_critic_params_stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *actor_critic_params_list)

    rng = jax.random.PRNGKey(config["SEED"])
    rng, _rng = jax.random.split(rng)

    if config["EVAL_POLICY"]:
        def log_eval_policy_metrics(rng, conv_idx, conv_str_repr):
            before_xp = time.time()
            print(
                f"[eval] starting get_cross_play_scores conv={conv_str_repr} conv_idx={conv_idx} "
                f"CONV_PI_INJECTION={config.get('CONV_PI_INJECTION')} VERIFIER_TYPE={config.get('VERIFIER_TYPE')}",
                flush=True,
            )
            sp_scores, xp_scores, sp_play_card_knowledge, xp_play_card_knowledge, sp_action_matrices, xp_action_matrices, sp_convention_metrics, xp_convention_metrics = get_cross_play_scores(rng, actor_critic_params_list, conv_idx, config)
            print(
                f"[eval] finished get_cross_play_scores conv={conv_str_repr} in {time.time()-before_xp:.2f}s",
                flush=True,
            )
            avg_sp_score, avg_xp_score = sp_scores.mean(), xp_scores.mean()
            min_sp_score, max_sp_score = sp_scores.min(), sp_scores.max()

            now = time.time()
            print(f"{conv_str_repr} Time for XP:", now-before_xp)

            for process_id in range(config["NUM_GPUS"]):

                if conv_idx == -1:
                    print("Avg SP:", avg_sp_score)
                    print("Avg XP:", avg_xp_score)
                    print("Max SP:", max_sp_score)
                    print("Min SP:", min_sp_score)

                    print(f"Seed {process_id} - FracNeitherKnown: {sp_play_card_knowledge[0][process_id]}")
                    print(f"Seed {process_id} - FracColorKnown: {sp_play_card_knowledge[1][process_id]}")
                    print(f"Seed {process_id} - FracRankKnown: {sp_play_card_knowledge[2][process_id]}")
                    print(f"Seed {process_id} - FracBothKnown: {sp_play_card_knowledge[3][process_id]}")

                    fig = generate_action_plots(sp_action_matrices[process_id], process_id)
                    save_dir= './results/'
                    os.makedirs(save_dir, exist_ok=True)
                    fig.savefig(os.path.join(save_dir, f"action_matrix_{process_id}.png"))

                else:
                    print(f"{conv_str_repr} Seed {process_id} - FracConventionApplies: {sp_convention_metrics[0][process_id]}")
                    print(f"{conv_str_repr} Seed {process_id} - FracConventionPlayed: {sp_convention_metrics[1][process_id]}")
                    print(f"{conv_str_repr} Seed {process_id} - FracConventionBroken: {sp_convention_metrics[2][process_id]}")

        for conv_idx, conv_str_repr in enumerate(config["CONVENTIONS_STR"]): 
            rng, _rng = jax.random.split(rng)
            log_eval_policy_metrics(_rng, conv_idx, conv_str_repr)

        rng, _rng = jax.random.split(rng)
        log_eval_policy_metrics(_rng, -1, "All")
        

    if config["EVAL_BELIEF_MODEL"]:
        for conv_idx, conv_str_repr in enumerate(config["CONVENTIONS_STR"]):
            bm_acc, conv_played = evaluate_belief_models(bm_train_state, actor_critic_params_stacked, conv_idx, config)
            print(f"{conv_str_repr} BM Accuracy:", bm_acc)
            print(f"{conv_str_repr} Conv Played Mean:", conv_played)

def parse_args() -> argparse.Namespace:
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
    if os.environ.get("DEBUG_JAX_COMPILES", ""):
        try:
            jax.config.update("jax_log_compiles", True)
        except Exception:
            pass

    args = parse_args()
    config_name = args.experiment

    # Tell Hydra where configs live and compose the chosen one
    # This will create a Hydra output directory automatically
    with initialize(version_base=None, config_path="config"):
        cfg = compose(config_name=config_name)
        
        print(OmegaConf.to_yaml(cfg))
        
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        
        # disable jit
        with jax.disable_jit(False):
            evaluate(cfg_dict)


if __name__ == "__main__":
    main()
