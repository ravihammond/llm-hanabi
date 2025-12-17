import argparse
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
import jaxmarl
from hydra import initialize, compose
from omegaconf import OmegaConf
import os
from networks import BeliefModel
from utils import get_cross_play_scores, plot_xp_matrix, generate_action_plots, evaluate_belief_models
from safetensors.flax import load_file
from flax.traverse_util import unflatten_dict
from agent import Agent
from networks import ActorCritic
from conventions.unit import encode_convention

def evaluate(config):
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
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
        actor_critic_params = [agent.initialize_params(rng, init_hidden_state_L1W_, init_x)]*config["NUM_GPUS"]
        actor_critic_params_stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *actor_critic_params)

    rng = jax.random.PRNGKey(config["SEED"])
    rng, _rng = jax.random.split(rng)

    if config["EVAL_POLICY"]:
        for convention in config["CONVENTIONS"]:
            conv_str_repr = convention[0] + str(convention[1]) + convention[2] + str(convention[3])
            convention_encoded = encode_convention(convention)
            # eval policy
            sp_scores, xp_scores, sp_play_card_knowledge, xp_play_card_knowledge, sp_action_matrices, xp_action_matrices, sp_convention_metrics, xp_convention_metrics = get_cross_play_scores(_rng, actor_critic_params_list, convention_encoded, config)
            avg_sp_score, avg_xp_score = sp_scores.mean(), xp_scores.mean()
            min_sp_score, max_sp_score = sp_scores.min(), sp_scores.max()
            print("Avg SP:", avg_sp_score)
            print("Avg XP:", avg_xp_score)
            print("Max SP:", max_sp_score)
            print("Min SP:", min_sp_score)

            for process_id in range(config["NUM_GPUS"]):
                print(f"{conv_str_repr} Seed {process_id} - FracConventionApplies: {sp_convention_metrics[0][process_id]}")
                print(f"{conv_str_repr} Seed {process_id} - FracConventionPlayed: {sp_convention_metrics[1][process_id]}")
                print(f"{conv_str_repr} Seed {process_id} - FracConventionBroken: {sp_convention_metrics[2][process_id]}")
                print(f"{conv_str_repr} Seed {process_id} - FracNeitherKnown: {sp_play_card_knowledge[0][process_id]}")
                print(f"{conv_str_repr} Seed {process_id} - FracColorKnown: {sp_play_card_knowledge[1][process_id]}")
                print(f"{conv_str_repr} Seed {process_id} - FracRankKnown: {sp_play_card_knowledge[2][process_id]}")
                print(f"{conv_str_repr} Seed {process_id} - FracBothKnown: {sp_play_card_knowledge[3][process_id]}")
                print(f"{conv_str_repr} Seed {process_id} - CumConventionActionTaken: {sp_convention_metrics[3][process_id]}")
                print(f"{conv_str_repr} Seed {process_id} - FracConvSlotNeitherKnown: {sp_play_card_knowledge[4][process_id]}")
                print(f"{conv_str_repr} Seed {process_id} - FracConvSlotColorKnown: {sp_play_card_knowledge[5][process_id]}")
                print(f"{conv_str_repr} Seed {process_id} - FracConvSlotRankKnown: {sp_play_card_knowledge[6][process_id]}")
                print(f"{conv_str_repr} Seed {process_id} - FracConvSlotBothKnown: {sp_play_card_knowledge[7][process_id]}")

                fig = generate_action_plots(sp_action_matrices[process_id], process_id)
                save_dir= f'./results/{conv_str_repr}'
                os.makedirs(save_dir, exist_ok=True)
                fig.savefig(os.path.join(save_dir, f"action_matrix_{process_id}.png"))
    
            fig = plot_xp_matrix(sp_scores, xp_scores)
            save_dir= './results/'
            os.makedirs(save_dir, exist_ok=True)
            fig.savefig(os.path.join(save_dir, "xp_matrix.png"))

    if config["EVAL_BELIEF_MODEL"]:
        for convention in config["CONVENTIONS"]:
            conv_str_repr = convention[0] + str(convention[1]) + convention[2] + str(convention[3])
            convention_encoded = encode_convention(convention)
            bm_acc, conv_played = evaluate_belief_models(bm_train_state, actor_critic_params_stacked, convention_encoded, config)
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
