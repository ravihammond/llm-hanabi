"""Actor-only proxy networks and inference with retained checkpoint scopes."""
from typing import List
import jax
import jax.numpy as jnp
import distrax
import flax.linen as nn
from flax.core import freeze, unfreeze
from rl.proxy_eval.multi_layer_lstm import LstmCellWithHiddenStateReset


def zeros_lstm_carry(lstm_features: List[int], batch_size: int):
    """Create zero-valued recurrent states with the original float32 shapes.

    Args:
        lstm_features: Recurrent layer widths.
        batch_size: Number of recurrent state lanes.

    Returns:
        Stacked zero cell and hidden states in layer order.
    """

    # Allocate matching zero cell and hidden states for every recurrent layer.

    cs = [jnp.zeros((batch_size, h), dtype=jnp.float32) for h in lstm_features]
    hs = [jnp.zeros((batch_size, h), dtype=jnp.float32) for h in lstm_features]
    return jnp.stack(cs), jnp.stack(hs)


class ActorLstm(nn.Module):
    preprocessing_features: List[int]
    lstm_features: List[int]
    postprocessing_features: List[int]
    action_dim: int
    dropout_rate: float
    activation_fn_name: str

    def setup(self):
        """Register the scanned recurrent cell and configured activation.

        Returns:
            None.
        """

        # Register the scanned recurrent cell before choosing the configured activation function.

        self.lstm = nn.scan(
            LstmCellWithHiddenStateReset,
            variable_broadcast="params",
            in_axes=0,
            out_axes=0,
            split_rngs={"params": False},
        )
        self.act_fn = {"relu": nn.relu, "gelu": nn.gelu}.get(self.activation_fn_name, nn.relu)

    @nn.compact
    def __call__(self, carry, x, z: jnp.ndarray = None, training: bool = False):
        """Apply the recurrent network while preserving its parameter scopes.

        Args:
            carry: LSTM cell and hidden states in layer order.
            x: Observation and reset arrays with shapes (time, batch, features)
                and (time, batch), respectively.
            z: Optional VAE latent vector or broadcast latent batch.
            training: Whether dropout is enabled for training.

        Returns:
            Updated recurrent carry, action logits, and postprocessing features.
        """

        # x: (obs, resets) with shapes obs:(T,B,D), resets:(T,B)
        # Broadcast the optional latent over time before processing observations.
        obs, resets = x

        # concat z if present
        if z is not None and z.size != 0:
            T = obs.shape[0]
            if z.ndim == 2:  # (B,L) -> (T,B,L)
                z = jnp.broadcast_to(z[None, ...], (T,) + z.shape)
            elif z.ndim == 3 and z.shape[0] == 1 and T != 1:
                z = jnp.broadcast_to(z, (T,) + z.shape[1:])
            obs = jnp.concatenate([obs, z], axis=-1)

        x = obs

        for feature_size in self.preprocessing_features:
            x = nn.Dense(feature_size)(x)
            x = nn.LayerNorm()(x)
            x = self.act_fn(x)

        # Reset and advance each layer while preserving its checkpoint scope.
        new_cs, new_hs = [], []
        for i, feature_size in enumerate(self.lstm_features):
            layer = self.lstm(feature_size)
            layer_carry = jax.tree.map(lambda c: c[i], carry)
            layer_carry, x = layer(layer_carry, (x, resets))
            new_c, new_h = layer_carry
            new_cs.append(new_c)
            new_hs.append(new_h)

        for feature_size in self.postprocessing_features:
            x = nn.Dense(feature_size)(x)
            x = self.act_fn(x)
            x = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(x)

        logits = nn.Dense(self.action_dim)(x)  # (T,B,A)
        new_carry = (jnp.stack(new_cs), jnp.stack(new_hs))
        return new_carry, logits, x

    @nn.nowrap
    def initialize_carry(self, batch_size):
        """Initialize recurrent cell and hidden states for the requested batch.

        Args:
            batch_size: Number of recurrent state lanes.

        Returns:
            Stacked cell and hidden states in layer order.
        """

        # Create each recurrent layer carry with the configured batch size and hidden width.

        return zeros_lstm_carry(self.lstm_features, batch_size)


class ActorLstmPolicyOut(nn.Module):
    preprocessing_features: List[int]
    lstm_features: List[int]
    postprocessing_features: List[int]
    action_dim: int
    dropout_rate: float
    activation_fn_name: str

    def setup(self):
        """Register the scanned recurrent cell and configured activation.

        Returns:
            None.
        """

        # Register the scanned recurrent cell before choosing the configured activation function.

        self.lstm = nn.scan(
            LstmCellWithHiddenStateReset,
            variable_broadcast="params",
            in_axes=0,
            out_axes=0,
            split_rngs={"params": False},
        )
        self.act_fn = {"relu": nn.relu, "gelu": nn.gelu}.get(self.activation_fn_name, nn.relu)

    @nn.compact
    def __call__(self, carry, x, z: jnp.ndarray = None, training: bool = False):
        """Apply the recurrent network while preserving its parameter scopes.

        Args:
            carry: LSTM cell and hidden states in layer order.
            x: Observation and reset arrays with shapes (time, batch, features)
                and (time, batch), respectively.
            z: Optional VAE latent vector or broadcast latent batch.
            training: Whether dropout is enabled for training.

        Returns:
            Updated recurrent carry, action logits, and postprocessing features.
        """

        # Broadcast the optional latent over time before processing observations.
        obs, resets = x

        if z is not None and z.size != 0:
            T = obs.shape[0]
            if z.ndim == 2:
                z = jnp.broadcast_to(z[None, ...], (T,) + z.shape)
            elif z.ndim == 3 and z.shape[0] == 1 and T != 1:
                z = jnp.broadcast_to(z, (T,) + z.shape[1:])
            obs = jnp.concatenate([obs, z], axis=-1)

        x = obs

        for feature_size in self.preprocessing_features:
            x = nn.Dense(feature_size)(x)
            x = nn.LayerNorm()(x)
            x = self.act_fn(x)

        # Reset and advance each layer while preserving its checkpoint scope.
        new_cs, new_hs = [], []
        for i, feature_size in enumerate(self.lstm_features):
            layer = self.lstm(feature_size)
            layer_carry = jax.tree.map(lambda c: c[i], carry)
            layer_carry, x = layer(layer_carry, (x, resets))
            new_c, new_h = layer_carry
            new_cs.append(new_c)
            new_hs.append(new_h)

        for feature_size in self.postprocessing_features:
            x = nn.Dense(feature_size)(x)
            x = self.act_fn(x)
            x = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(x)

        logits = nn.Dense(self.action_dim, name="policy_out")(x)  # (T,B,A)
        new_carry = (jnp.stack(new_cs), jnp.stack(new_hs))
        return new_carry, logits, x

    @nn.nowrap
    def initialize_carry(self, batch_size):
        """Initialize recurrent cell and hidden states for the requested batch.

        Args:
            batch_size: Number of recurrent state lanes.

        Returns:
            Stacked cell and hidden states in layer order.
        """

        # Create each recurrent layer carry with the configured batch size and hidden width.

        return zeros_lstm_carry(self.lstm_features, batch_size)


class Agent:
    def __init__(
        self,
        actor_module: nn.Module,
        actor_vars,            # freeze({"params": <actor>})
        z: jnp.ndarray,        # (L,) or (0,)
        num_agents: int,
        action_dim: int,
    ):
        """Initialize the policy and its checkpoint-compatible state.

        Args:
            actor_module: Actor-only Flax network.
            actor_vars: Frozen actor variables containing the params collection.
            z: Optional VAE latent vector or broadcast latent batch.
            num_agents: Number of environment agents.
            action_dim: Number of available action IDs.

        Returns:
            None.
        """

        self.actor = actor_module
        # normalize vars to {"params": ...}
        self.vars = freeze({"params": unfreeze(actor_vars)["params"]})
        self.z = z
        self.num_agents = num_agents
        self.action_dim = action_dim

    def initialize_hidden_state(self):
        """Initialize policy carry for the environment agents.

        Returns:
            Initialized policy recurrent state.
        """

        # Build the policy recurrent carry with the existing number of agent lanes.

        return self.actor.initialize_carry(self.num_agents)

    def _act_impl(self, vars, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, eval_mode: str = "greedy"):
        """Run policy inference and return selected actions with updated carry.

        Args:
            vars: Explicit actor variables including the params collection.
            obs_dict: Current observations indexed by environment agent.
            done_scalar: Scalar completion flag used to reset recurrent carries.
            legal_moves_dict: Legal-action masks indexed by environment agent.
            rng: JAX random key for this operation.
            hidden_state: Current recurrent policy state.
            eval_mode: Greedy or sampled policy execution mode.

        Returns:
            Integer action vector and updated recurrent carry.
        """

        agents = list(obs_dict.keys())
        B = len(agents)

        obs_batch = jnp.stack([obs_dict[a] for a in agents])[None, ...]          # (1,B,D)
        resets = jnp.repeat(jnp.array(done_scalar)[None, None], B, axis=1)       # (1,B)
        avail = jnp.stack([legal_moves_dict[a] for a in agents])[None, ...]      # (1,B,A)

        # Repeat the policy latent for each agent in the observation batch.
        if self.z is None or self.z.size == 0:
            z_arg = None
        else:
            z_arg = jnp.repeat(self.z[None, :], B, axis=0)                       # (B,L)

        hidden_state, logits, _ = self.actor.apply(
            vars, hidden_state, (obs_batch, resets), z=z_arg, training=False
        )

        # Mask illegal actions and pick action
        action_logits = logits - (1.0 - avail) * 1e10  # (1,B,A)

        if eval_mode == "greedy":
            action = jnp.argmax(action_logits, axis=-1)  # (1,B)
        else:
            action = distrax.Categorical(logits=action_logits).sample(seed=rng)  # (1,B)

        action = action.squeeze(0)  # (B,)
        return action.astype(jnp.int32), hidden_state

    def act(self, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, eval_mode: str = "greedy"):
        """Select actions using the policy stored parameters.

        Args:
            obs_dict: Current observations indexed by environment agent.
            done_scalar: Scalar completion flag used to reset recurrent carries.
            legal_moves_dict: Legal-action masks indexed by environment agent.
            rng: JAX random key for this operation.
            hidden_state: Current recurrent policy state.
            eval_mode: Greedy or sampled policy execution mode.

        Returns:
            Integer action vector and updated recurrent carry.
        """

        # Apply the policy with its stored parameters and return the action with its next carry.

        return self._act_impl(self.vars, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, eval_mode)

    def act_with_params(self, vars, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, eval_mode: str = "greedy"):
        """Same as act() but with explicit params (for vmap over params).

        Args:
            vars: Explicit actor variables including the params collection.
            obs_dict: Current observations indexed by environment agent.
            done_scalar: Scalar completion flag used to reset recurrent carries.
            legal_moves_dict: Legal-action masks indexed by environment agent.
            rng: JAX random key for this operation.
            hidden_state: Current recurrent policy state.
            eval_mode: Greedy or sampled policy execution mode.

        Returns:
            Integer action vector and updated recurrent carry.
        """

        # Pass the supplied parameters through the same action-selection path.
        return self._act_impl(vars, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, eval_mode)


