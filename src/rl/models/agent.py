from rl.models.networks import ActorCritic
import jax.numpy as jnp
import distrax


class Agent:
    def __init__(self, config, env):
        """Construct the actor policy and retain its evaluation mode.

        Args:
            config: Training and inference configuration.
            env: Environment supplying agent and action dimensions.
        """

        # Use environment dimensions before selecting greedy or sampled evaluation.
        self.model = ActorCritic(env.action_space(env.agents[0]).n, config=config)
        self.env = env
        self.greedy_eval = config["GREEDY_EVAL"]

    def act(self, params, obs_1O, done_1, avail_actions_1A, hidden_state_L1W_, rng):
        # Ensure batch dimension exists (vmap may pass (O,) instead of (1, O))
        # Use jnp.atleast_2d/1d which work in traced contexts - they add dimensions if needed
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

        # Normalize the input axes before applying the policy and selecting its action.
        obs_1O = jnp.atleast_2d(obs_1O)  # (O,) -> (1, O) or keep (1, O)
        done_1 = jnp.atleast_1d(done_1)  # () -> (1,) or keep (1,)
        avail_actions_1A = jnp.atleast_2d(
            avail_actions_1A
        )  # (A,) -> (1, A) or keep (1, A)

        hand_1Y = jnp.zeros(
            (
                obs_1O.shape[0],
                self.env.hand_size * self.env.num_colors * self.env.num_ranks,
            )
        )

        input = (obs_1O[None], hand_1Y[None], done_1[None], avail_actions_1A[None])

        # Add time dimension: (B, ...) -> (T=1, B, ...)
        hidden_state_L1W_, action_logits_11A, _ = self.model.apply(
            params, hidden_state_L1W_, input
        )
        if self.greedy_eval:
            action_1 = jnp.argmax(action_logits_11A, axis=-1).squeeze(axis=0)
        else:
            action_1 = (
                distrax.Categorical(action_logits_11A).sample(seed=rng).squeeze(axis=-1)
            )
        return hidden_state_L1W_, action_1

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
