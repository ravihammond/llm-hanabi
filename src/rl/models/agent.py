"""Reconstruct and run the policy used for deployment games."""

import distrax
import jax.numpy as jnp

from rl.metrics.selection import is_cloning
from rl.models.networks import ActorCritic


def configure_policy_inputs(config):
    """Use the same public and private features in training and deployment.

    Args:
        config: Mutable model settings from an experiment or checkpoint.
    """
    # Cloning builds the network directly from the saved input settings.
    if is_cloning(config):
        return

    # OBL keeps private information out of the recurrent state. Both heads
    # still need the private features for the current decision.
    if config.get("OBL"):
        config["PUBLIC_RNN"] = True
    else:
        config["ACTING_PLAYER_ONLY"] = False
    if config.get("PUBLIC_RNN"):
        config["ACTOR_FF_STREAM"] = True
        config["CRITIC_FF_STREAM"] = True


class Agent:
    """Apply one configured actor to a batch of observations."""

    def __init__(self, config, env):
        """Construct the actor policy and retain its evaluation mode.

        Args:
            config: Training and inference configuration.
            env: Environment supplying agent and action dimensions.
        """

        # Use environment dimensions before selecting greedy or sampled evaluation.
        self.model = ActorCritic(env.action_space(env.agents[0]).n, config=config)
        self.env = env
        self.greedy_eval = config.get("GREEDY_EVAL", True)

    def act(self, params, obs_1O, done_1, avail_actions_1A, hidden_state_L1W_, rng):
        """Choose one actor action and return the updated recurrent carry.

        Args:
            params: Actor-critic parameter tree.
            obs_1O: One actor observation with an optional leading batch axis.
            done_1: Reset flag for the actor’s recurrent state.
            avail_actions_1A: Legal-action mask with an optional leading batch axis.
            hidden_state_L1W_: Current recurrent carry for the actor.
            rng: Random key owned by this operation.

        Returns:
            Updated recurrent carry and the selected action.
        """

        # Give a single observation the same batch layout as a vector of games.
        observations = jnp.atleast_2d(obs_1O)
        done = jnp.atleast_1d(done_1)
        legal = jnp.atleast_2d(avail_actions_1A)

        # The actor has no access to the hidden hand used by the training critic.
        width = self.env.hand_size * self.env.num_colors * self.env.num_ranks
        hands = jnp.zeros((observations.shape[0], width))
        inputs = (observations[None], hands[None], done[None], legal[None])

        # Both policies act for one step. Remove only the time axis so each
        # game in the batch keeps its own legal move.
        hidden, logits, _ = self.model.apply(params, hidden_state_L1W_, inputs)
        if self.greedy_eval:
            actions = jnp.argmax(logits, axis=-1)
        else:
            actions = distrax.Categorical(logits=logits).sample(seed=rng)
        return hidden, actions[0]

    def initialize_carry(self, batch_size):
        """Prepare fresh memory for a batch of deployment games.

        Args:
            batch_size: Number of independent agent observations.

        Returns:
            Initial carry for the configured network.
        """
        # The policy owns its architecture, so rollouts need only the batch size.
        config = self.model.config
        return self.initialize_hidden_state(
            config["RNN"], config["NUM_RNN_LAYERS"], batch_size, config["LAYER_WIDTH"]
        )

    def initialize_params(self, rng, init_hidden_state_L1W_, init_x):
        """Initialize actor-critic parameters through the existing model.

        Args:
            rng: Random key owned by this operation.
            init_hidden_state_L1W_: Initial recurrent carry passed to network initialization.
            init_x: Observation, hand, done, and action-mask initialization inputs.

        Returns:
            Initialized actor-critic variable tree.
        """

        # Pass the supplied random key, recurrent carry, and inputs through unchanged.
        return self.model.init(rng, init_hidden_state_L1W_, init_x)

    @staticmethod
    def initialize_hidden_state(rnn, num_rnn_layers, batch_size, hidden_size):
        """Construct the actor-critic’s configured initial recurrent carry.

        Args:
            rnn: Configured recurrent-cell kind or disabled recurrence.
            num_rnn_layers: Number of recurrent layers.
            batch_size: Number of independent actor lanes.
            hidden_size: Width of each recurrent layer.

        Returns:
            Initial recurrent carry for the configured actor-critic.
        """

        # Delegate carry construction to the same network implementation used for training.
        return ActorCritic.initialize_hidden_state(
            rnn, num_rnn_layers, batch_size, hidden_size
        )
