"""Recurrent HDR training against a frozen AH2AC2 policy."""

import argparse
from typing import List, NamedTuple

import distrax
import flax.linen as nn
import hydra
import jax
import jax.numpy as jnp
import ml_collections
from flax.linen.initializers import constant, orthogonal
from jaxmarl import make
from jaxmarl.wrappers.baselines import LogWrapper
from omegaconf import OmegaConf

from rl.game.game_seed import keys_from_game_seed_range
from rl.models.checkpoint_storage import checkpoint_directory
from rl.models.recurrent import LstmCellWithHiddenStateReset
from rl.training.configuration import validate_training_config
from rl.training.hdr.ippo_hdr_recurrent_setup import (
    build_learning_rate_schedule,
    build_training_loop,
)
from rl.training.recovery import resume_config, training_session


class ActorLstm(nn.Module):
    """Recurrent actor retaining its original compact layer and carry layout."""

    preprocessing_features: List[int]
    lstm_features: List[int]
    postprocessing_features: List[int]
    action_dim: int
    dropout_rate: float
    activation_fn_name: str

    def setup(self):
        """Bind the scanned reset cell and configured activation.

        Returns:
            None.
        """
        # Broadcast parameters through the time scan and retain the fallback activation.
        self.lstm = nn.scan(
            LstmCellWithHiddenStateReset,
            variable_broadcast="params",
            in_axes=0,
            out_axes=0,
            split_rngs={"params": False},
        )

        if self.activation_fn_name == "relu":
            self.act_fn = nn.relu
        elif self.activation_fn_name == "gelu":
            self.act_fn = nn.gelu
        else:
            self.act_fn = nn.relu

    @nn.compact
    def __call__(self, carry, x, training: bool = False):
        """Encode observations through the stacked recurrent actor.

        Args:
            carry: Stacked cell-state and hidden-state arrays.
            x: Observation sequences paired with reset flags.
            training: Whether dropout is active.

        Returns:
            New stacked cell and hidden carries, action logits, and the critic embedding.
        """
        # Keep compact layer creation order unchanged so checkpoint parameter paths remain stable.
        x, resets = x

        for feature_size in self.preprocessing_features:
            x = nn.Dense(feature_size)(x)
            x = nn.LayerNorm()(x)
            x = self.act_fn(x)
        new_cs, new_hs = ([], [])

        for i, feature_size in enumerate(self.lstm_features):
            layer = self.lstm(feature_size)
            layer_carry = jax.tree_util.tree_map(lambda c: c[i], carry)
            rnn_in = (x, resets)
            layer_carry, x = layer(layer_carry, rnn_in)
            new_c, new_h = layer_carry
            new_cs.append(new_c)
            new_hs.append(new_h)

        # Expose the recurrent embedding before actor-only postprocessing.
        embedding = x

        for feature_size in self.postprocessing_features:
            x = nn.Dense(feature_size)(x)
            x = self.act_fn(x)
            x = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(x)
        x = nn.Dense(self.action_dim)(x)
        new_carry = (jnp.stack(new_cs), jnp.stack(new_hs))

        return (new_carry, x, embedding)

    @nn.nowrap
    def initialize_carry(self, batch_size):
        """Initialize each recurrent layer with the original zero-seed key.

        Args:
            batch_size: Number of independent actor lanes.

        Returns:
            Cell and hidden states stacked along the layer axis.
        """
        # Feed each layer width into the following layer carry shape.
        carry_hs = []
        carry_cs = []
        in_features = self.preprocessing_features[-1]

        for feature_size in self.lstm_features:
            layer = nn.OptimizedLSTMCell(feature_size)
            c, h = layer.initialize_carry(
                jax.random.PRNGKey(0), (batch_size, in_features)
            )
            carry_cs.append(c)
            carry_hs.append(h)
            in_features = feature_size

        return (jnp.stack(carry_cs), jnp.stack(carry_hs))


class ActorCriticRNN(nn.Module):
    """Actor and embedding-based critic with the original checkpoint names."""

    actor: ActorLstm
    critic_features: int

    @nn.compact
    def __call__(self, hidden, x):
        """Evaluate the masked actor distribution and scalar critic.

        Args:
            hidden: Current recurrent actor carry.
            x: Observation sequences, done flags, and available-action masks.

        Returns:
            Updated recurrent carry, categorical policy, and squeezed critic values.
        """
        # The critic reads the actor embedding before its postprocessing layers.
        obs, dones, avail_actions = x
        hidden, actor_mean, embedding = self.actor(hidden, (obs, dones))
        action_logits = actor_mean - (1 - avail_actions) * 10000000000.0
        pi = distrax.Categorical(logits=action_logits)
        critic = nn.Dense(
            self.critic_features, kernel_init=orthogonal(2), bias_init=constant(0.0)
        )(embedding)
        critic = nn.relu(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )

        return (hidden, pi, jnp.squeeze(critic, axis=-1))

    @nn.nowrap
    def initialize_carry(self, batch_size):
        """Initialize the actor recurrent carry for a batch.

        Args:
            batch_size: Number of independent actor lanes.

        Returns:
            The actor cell-state and hidden-state arrays.
        """
        # Delegate directly to the existing actor to preserve its layer layout.
        return self.actor.initialize_carry(batch_size)


class Transition(NamedTuple):
    """Time-major rollout fields consumed by recurrent PPO updates."""

    global_done: jnp.ndarray
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: jnp.ndarray
    avail_actions: jnp.ndarray


def batchify(x: dict, agent_list, num_actors):
    """Stack agent dictionaries into the original actor-major array.

    Args:
        x: Agent-keyed observation or transition arrays.
        agent_list: Agents in the original batching order.
        num_actors: Number of actor rows in the existing reshape.

    Returns:
        An array with one row per actor.
    """
    # Preserve agent-list order before flattening the environment axis.
    x = jnp.stack([x[a] for a in agent_list])

    return x.reshape((num_actors, -1))


def unbatchify(x: jnp.ndarray, agent_list, num_envs, num_actors):
    """Restore actor arrays to the original agent dictionary.

    Args:
        x: Actor-major action array.
        agent_list: Agents in the original batching order.
        num_envs: Number of batched environment instances.
        num_actors: Number of actor rows in the existing reshape.

    Returns:
        Agent-keyed arrays with the environment axis restored.
    """
    # Reshape before indexing so actor and environment ordering stay unchanged.
    x = x.reshape((num_actors, num_envs, -1))

    return {a: x[i] for i, a in enumerate(agent_list)}


def make_train(config, *, session=None):
    """Build the retained recurrent HDR training operation.

    Args:
        config: Mutable training and network configuration.
        session: Recovery session for the current allocation, if requested.

    Returns:
        A callable accepting the network key and training/evaluation game keys.
    """
    # Reject unavailable modes before constructing the recurrent trainer's games.
    validate_training_config(config, plain_only=True)
    env = make("hanabi", num_agents=config.num_players)
    config.num_actors = env.num_agents * config.num_envs
    config.num_updates = (
        int(config.total_timesteps) // config.num_steps // config.num_envs
    )
    config.minibatch_size = (
        config.num_actors * config.num_steps // config.num_minibatches
    )
    config.num_test_actors = env.num_agents * config.num_test_envs
    env = LogWrapper(env)
    linear_schedule = build_learning_rate_schedule(config)
    return build_training_loop(
        ActorCriticRNN,
        ActorLstm,
        Transition,
        batchify,
        config,
        env,
        linear_schedule,
        unbatchify,
        session,
    )


def single_run(config, *, resume=None):
    """Start or recover a recurrent HDR experiment.

    Args:
        config: Original Hydra configuration for a fresh run.
        resume: Saved directory replacing the fresh configuration.

    Returns:
        Last completed runner state and greedy evaluation record.
    """
    # Resolve the BC architecture only once so recovery needs no external files.
    if resume is None:
        validate_training_config(config, plain_only=True)
        network = OmegaConf.load(config.network.config_checkpoint_path)
        # Hydra locks the preset before the BC model supplies its own fields.
        combined = OmegaConf.merge(OmegaConf.to_container(config), {"network": network})
        settings = OmegaConf.to_container(combined, resolve=True)
        settings["seed"] = network.seed
    else:
        settings = resume_config(resume, "hdr-recurrent")
    validate_training_config(settings, plain_only=True)
    directory = resume or settings.get("save_path") or checkpoint_directory({})
    config = ml_collections.ConfigDict(settings)
    with training_session(
        "hdr-recurrent",
        settings,
        directory,
        resume=resume is not None,
        name=f"seed{config.seed}_{config.wandb_name}",
        project=config.wandb_project,
        mode=config.wandb_mode,
    ) as session:
        # Keep game identities as inputs to the compiled training and evaluation.
        train = make_train(config, session=session)
        games = keys_from_game_seed_range(config.seed, config.num_envs)
        evaluation = keys_from_game_seed_range(config.seed, config.num_test_envs)
        return train(jax.random.PRNGKey(config.seed), games, evaluation)


@hydra.main(
    version_base=None, config_path="../../config", config_name="ippo_hdr_ah2ac2"
)
def _hydra_run(config):
    """Run a fresh experiment with the original Hydra overrides.

    Args:
        config: Recurrent preset with the user's overrides.
    """
    # Preserve the original Hydra command when no saved directory is supplied.
    single_run(config)


def main(config=None):
    """Run an explicit experiment, a saved allocation or the Hydra command.

    Args:
        config: Recurrent settings supplied by a Python caller.

    Returns:
        Completed allocation state when invoked directly or with a saved run.
    """
    # Let Hydra own all command-line options except the frozen run selectors.
    if config is not None:
        return single_run(config)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", metavar="DIRECTORY")
    source.add_argument("--config-file", metavar="FILE")
    args, remaining = parser.parse_known_args()
    if not (args.resume or args.config_file):
        return _hydra_run()
    if remaining:
        parser.error("Cannot combine frozen settings with Hydra overrides.")
    if args.resume:
        return single_run(None, resume=args.resume)
    return single_run(OmegaConf.load(args.config_file))


if __name__ == "__main__":
    main()
