"""Recurrent HDR policy and the reset cell shared with proxy actors."""

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import constant, orthogonal


class LstmCellWithHiddenStateReset(nn.OptimizedLSTMCell):
    """LSTM cell accepting optional reset flags alongside its input features."""

    def __call__(self, carry, x):
        """Apply the recurrent cell with the existing carry and parameter scopes.

        Args:
            carry: Cell and hidden arrays for this recurrent layer.
            x: Batched features, optionally paired with per-lane reset flags.

        Returns:
            Updated recurrent carry and network outputs.
        """

        # Reset flagged lanes before the cell update; plain inputs retain the carry.
        if isinstance(x, tuple):
            x, resets = x
            init_rnn_state = self.initialize_carry(
                jax.random.PRNGKey(0), (x.shape[0], x.shape[1])
            )
            carry = jax.tree.map(
                lambda init, old: jnp.where(resets[:, np.newaxis], init, old),
                init_rnn_state,
                carry,
            )

        out = super().__call__(carry, x)
        return out


class ActorLstm(nn.Module):
    """Recurrent actor retaining its original compact layer and carry layout."""

    preprocessing_features: tuple[int, ...]
    lstm_features: tuple[int, ...]
    postprocessing_features: tuple[int, ...]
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

        self.act_fn = nn.gelu if self.activation_fn_name == "gelu" else nn.relu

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
            layer_carry = jax.tree.map(lambda c: c[i], carry)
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

    @classmethod
    def from_config(cls, settings):
        """Build the same actor and critic for training and deployment.

        Args:
            settings: Resolved network dimensions saved beside the weights.

        Returns:
            A recurrent policy ready for parameter loading or initialisation.
        """
        # The YAML may use lists. Keep the layer widths immutable for JAX.
        actor = ActorLstm(
            preprocessing_features=tuple(settings["preprocessing_features"]),
            lstm_features=tuple(settings["lstm_features"]),
            postprocessing_features=tuple(settings["postprocessing_features"]),
            action_dim=settings["action_dim"],
            dropout_rate=settings["dropout"],
            activation_fn_name=settings["act_fn"],
        )
        return cls(actor=actor, critic_features=settings["critic_features"])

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

    @nn.nowrap
    def act(self, params, observations, done, legal, hidden, rng):
        """Choose a greedy move for the common deployment evaluator.

        Args:
            params: Incoming actor and critic parameters.
            observations: Current observations with a batch axis.
            done: Recurrent reset flags for this step.
            legal: Per-player legal action masks.
            hidden: Current actor memory.
            rng: Evaluator key reserved for stochastic actors.

        Returns:
            Updated actor memory and one legal action per observation.
        """
        # Use the same masked distribution as training with a single time step.
        del rng
        inputs = (observations[None], done[None], legal[None])
        hidden, policy, _ = self.apply(params, hidden, inputs)
        return hidden, jnp.argmax(policy.probs[0], axis=-1)
