import chex
import jaxmarl
import jax
import numpy as np
import optax
from flax import linen as nn
from flax import struct
from flax.training.train_state import TrainState
from flax.traverse_util import flatten_dict
from jax import numpy as jnp
from pprint import pprint

from rejax.algos.algorithm import Algorithm, register_init
from rejax.algos.mixins import (
    NormalizeObservationsMixin,
    NormalizeRewardsMixin,
    OnPolicyMixin,
)
from rejax.networks import DiscretePolicy, GaussianPolicy, VNetwork

class Trajectory(struct.PyTreeNode):
    obs: chex.Array
    action: chex.Array
    log_prob: chex.Array
    reward: chex.Array
    value: chex.Array
    done: chex.Array


class AdvantageMinibatch(struct.PyTreeNode):
    trajectories: Trajectory
    advantages: chex.Array
    targets: chex.Array


class IPPO(OnPolicyMixin, NormalizeObservationsMixin, NormalizeRewardsMixin, Algorithm):
    actor : nn.Module = struct.field(pytree_node=False, default=None)
    critic: nn.Module = struct.field(pytree_node=False, default=None)
    actor_ts : TrainState = struct.field(pytree_node=True, default=None)
    critic_ts: TrainState = struct.field(pytree_node=True, default=None)
    num_epochs: int = struct.field(pytree_node=False, default=8)
    gae_lambda: chex.Scalar = struct.field(pytree_node=True, default=0.95)
    clip_eps: chex.Scalar = struct.field(pytree_node=True, default=0.2)
    vf_coef: chex.Scalar = struct.field(pytree_node=True, default=0.5)
    ent_coef: chex.Scalar = struct.field(pytree_node=True, default=0.01)

    def make_act(self, train_state):
        agents = self.env.agents          # ordered names
        num_agents = len(agents)

        def act(obs_dict, rng):
            # obs_batched = jnp.stack([obs_dict[a] for a in agents], axis=1)
            obs_list = [obs_dict[a] for a in agents]  # each (D,) for 1 env, or (E, D) for E envs
            first = obs_list[0]
            obs_batched = jnp.stack(obs_list, axis=0)

            if self.normalize_observations:
                obs_batched = self.normalize_obs(train_state.obs_rms_state, obs_batched)

            if first.ndim == 1:
                obs_flat = obs_batched
                total_samples = num_agents
                num_envs = 1
            else:
                obs_batched = jnp.swapaxes(obs_batched, 0, 1)
                num_envs = obs_batched.shape[0]
                obs_flat = obs_batched.reshape((num_envs * num_agents, *obs_batched.shape[2:]))
                total_samples = num_envs * num_agents

            rngs = jax.random.split(rng, total_samples)
            actions_flat = jax.vmap(
                lambda ob, rg: self.actor.apply(
                    train_state.actor_train_state.params, ob[None], rg, method="act"
                ).squeeze(0)
            )(obs_flat, rngs)

            if num_envs == 1:
                return {a: actions_flat[i] for i, a in enumerate(agents)}
            else:
                actions = actions_flat.reshape((num_envs, num_agents))
                return {a: actions[:, i] for i, a in enumerate(agents)}

        return act

    @classmethod
    def create_agents(cls, config, env, _):
        agent_kwargs = config.pop("agent_kwargs", {})
        activation   = agent_kwargs.pop("activation", "swish")
        agent_kwargs["activation"] = getattr(nn, activation)
        hidden_layer_sizes = agent_kwargs.pop("hidden_layer_sizes", (64, 64))
        agent_kwargs["hidden_layer_sizes"] = tuple(hidden_layer_sizes)

        action_space = env.action_space(env.agents[0])
        if cls.discrete:
            print("[create_agent()] action space:", action_space.n)
            actor = DiscretePolicy(action_space.n, **agent_kwargs)
        else:
            actor = GaussianPolicy(
                np.prod(action_space.shape),
                (action_space.low, action_space.high), 
                **agent_kwargs
            )

        critic = VNetwork(**agent_kwargs)

        return {"actor": actor, "critic": critic}

    @register_init
    def initialize_network_params(self, rng):
        rng, rng_actor, rng_critic = jax.random.split(rng, 3)

        shape   = self.obs_space.shape
        shape   = (int(shape),) if np.isscalar(shape) else tuple(shape)
        obs_ph  = jnp.empty((1, *shape))
        assert obs_ph.shape[1:] == shape

        actor_params = self.actor.init(rng_actor,  obs_ph, rng_actor)
        print("[initialize_network_params()] obs_ph:", obs_ph.shape)

        # 1) Print the whole param-tree of shapes (safe normal Python print).
        shape_tree = jax.tree.map(lambda x: getattr(x, "shape", None), actor_params)
        print("\n[initialize_network_params() ippo.py] Actor param shapes:\n", shape_tree)

        # 2) Or just the very first Dense in the features MLP:
        kshape = actor_params["params"]["features"]["Dense_0"]["kernel"].shape
        print("[initialize_network_params() ippo.py] features/Dense_0/kernel shape at INIT =", kshape)

        critic_params = self.critic.init(rng_critic, obs_ph)

        tx = optax.chain(
            optax.clip(self.max_grad_norm),
            optax.adam(learning_rate=self.learning_rate),
        )
        actor_train_state  = TrainState.create(apply_fn=(), params=actor_params,  tx=tx)
        critic_train_state = TrainState.create(apply_fn=(), params=critic_params, tx=tx)

        return {"actor_train_state": actor_train_state, "critic_train_state": critic_train_state}

    def train_iteration(self, train_state):
        train_state, trajectories = self.collect_trajectories(train_state)

        agents = self.env.agents
        num_agents  = len(agents)

        obs_batched = jnp.stack([train_state.last_obs[a] for a in agents], axis=1)

        obs_flat = (
            obs_batched.transpose(1, 0, *range(2, obs_batched.ndim))
            .reshape((self.num_envs * num_agents, *obs_batched.shape[2:]))
        )

        last_val_flat = self.critic.apply(
            train_state.critic_train_state.params,
            obs_flat
        )

        last_val = last_val_flat.reshape((self.num_envs, num_agents))


        # Mask out terminals exactly as before
        # last_val = jnp.where(train_state.last_done, 0, last_val)
        last_val = jnp.where(train_state.last_done[:, None], 0, last_val)
        advantages, targets = self.calculate_gae(trajectories, last_val)

        def update_epoch(train_state, unused):
            rng, minibatch_rng = jax.random.split(train_state.rng)
            train_state = train_state.replace(rng=rng)
            batch = AdvantageMinibatch(trajectories, advantages, targets)
            minibatches = self.shuffle_and_split(batch, minibatch_rng)
            train_state, _ = jax.lax.scan(
                lambda train_state, mbs: (self.update(train_state, mbs), None),
                train_state,
                minibatches,
            )
            return train_state, None

        train_state, _ = jax.lax.scan(update_epoch, train_state, None, self.num_epochs)
        return train_state

    def collect_trajectories(self, train_state):
        num_agents = len(self.env.agents)
        agents     = self.env.agents

        def env_step(train_state, _):
            # PRNG split
            rng, new_rng = jax.random.split(train_state.rng)
            rng_steps, rng_a = jax.random.split(new_rng, 2)
            rng_steps = jax.random.split(rng_steps, self.num_envs)
            train_state = train_state.replace(rng=rng)

            obs_batched = jnp.stack([train_state.last_obs[a] for a in agents], axis=1)

            obs_flat = (
                obs_batched.transpose(1, 0, *range(2, obs_batched.ndim))
                .reshape((self.num_envs * num_agents, *obs_batched.shape[2:]))
            )

            act_flat, logp_flat = self.actor.apply(
                train_state.actor_train_state.params, obs_flat, rng_a, method="action_log_prob"
            )

            act = act_flat.reshape((self.num_envs, num_agents, *act_flat.shape[1:]))
            log_p  = logp_flat.reshape((self.num_envs, num_agents))

            env_action = {a: act[:, i] for i, a in enumerate(agents)}

            # critic forward (local obs)
            value_flat = self.critic.apply(train_state.critic_train_state.params, obs_flat)
            value  = value_flat.reshape((self.num_envs, num_agents))

            # clip (only needed for continuous)
            if self.discrete:
                clipped_act = env_action
            else:
                low, high  = self.action_space.low, self.action_space.high
                clipped_act = {k: jnp.clip(v, low, high) for k, v in env_action.items()}

            # env step (vectorised over envs)
            nxt_obs, env_state, reward_dict, done_dict, _ = self.vmap_step(
                rng_steps, train_state.env_state, clipped_act
            )
            reward_all = reward_dict["__all__"]
            done_all = done_dict["__all__"]

            # normalisation wrappers
            if self.normalize_observations:
                obs_rms, nxt_obs = self.update_and_normalize_obs(train_state.obs_rms_state, nxt_obs)
                train_state = train_state.replace(obs_rms_state=obs_rms)
            if self.normalize_rewards:
                rew_rms, reward_all = self.update_and_normalize_rew(
                    train_state.rew_rms_state, reward_all, done_all
                )
                train_state = train_state.replace(rew_rms_state=rew_rms)

            # broadcast to (A, N) so GAE/loss code is unchanged
            # reward = jnp.broadcast_to(reward_all, (self.num_envs, num_agents))
            # done = jnp.broadcast_to(done_all, (self.num_envs, num_agents))
            reward = jnp.broadcast_to(reward_all[:, None], (self.num_envs, num_agents))
            done   = jnp.broadcast_to(done_all[:, None],   (self.num_envs, num_agents))

            transition = Trajectory(obs_batched, act, log_p, reward, value, done)

            # advance runner state
            train_state = train_state.replace(
                env_state = env_state,
                last_obs = nxt_obs,
                last_done = done_all,
                global_step = train_state.global_step + self.num_envs,
            )
            return train_state, transition

        train_state, trajectories = jax.lax.scan(env_step, train_state, None, self.num_steps)
        return train_state, trajectories

    def calculate_gae(self, trajectories, last_val):
        def get_advantages(advantage_and_next_value, transition):
            advantage, next_value = advantage_and_next_value
            delta = (
                transition.reward.squeeze()  # For gymnax envs that return shape (1, )
                + self.gamma * next_value * (1 - transition.done)
                - transition.value
            )
            advantage = (
                delta + self.gamma * self.gae_lambda * (1 - transition.done) * advantage
            )
            return (advantage, transition.value), advantage

        _, advantages = jax.lax.scan(
            get_advantages,
            (jnp.zeros_like(last_val), last_val),
            trajectories,
            reverse=True,
        )
        return advantages, advantages + trajectories.value

    def update_actor(self, train_state, batch):
        def actor_loss_fn(params):
            print("============================")
            print("obs:", batch.trajectories.obs.shape)
            print("action:", batch.trajectories.action.shape)
            # obs.shape: (B, A, O) -> (B * A, O)
            batched_obs = batch.trajectories.obs.reshape((-1, *batch.trajectories.obs.shape[2:]))
            batched_action = batch.trajectories.action.reshape((-1, *batch.trajectories.action.shape[2:]))
            print("batched_obs:", batched_obs)
            print("batched_action:", batched_action)
            log_prob, entropy = self.actor.apply(
                params,
                batched_obs,
                batched_action,
                method="log_prob_entropy",
            )
            entropy = entropy.mean()

            # Calculate actor loss
            ratio = jnp.exp(log_prob - batch.trajectories.log_prob)
            advantages = (batch.advantages - batch.advantages.mean()) / (
                batch.advantages.std() + 1e-8
            )
            clipped_ratio = jnp.clip(ratio, 1 - self.clip_eps, 1 + self.clip_eps)
            pi_loss1 = ratio * advantages
            pi_loss2 = clipped_ratio * advantages
            pi_loss = -jnp.minimum(pi_loss1, pi_loss2).mean()
            return pi_loss - self.ent_coef * entropy

        grads = jax.grad(actor_loss_fn)(train_state.actor_train_state.params)
        return train_state.replace(
            actor_train_state=train_state.actor_train_state.apply_gradients(grads=grads)
        )

    def update_critic(self, train_state, batch):
        def critic_loss_fn(params):
            value = self.critic.apply(params, batch.trajectories.obs)
            value_pred_clipped = batch.trajectories.value + (
                value - batch.trajectories.value
            ).clip(-self.clip_eps, self.clip_eps)
            value_losses = jnp.square(value - batch.targets)
            value_losses_clipped = jnp.square(value_pred_clipped - batch.targets)
            value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
            return self.vf_coef * value_loss

        grads = jax.grad(critic_loss_fn)(train_state.critic_train_state.params)
        return train_state.replace(
            critic_train_state=train_state.critic_train_state.apply_gradients(grads=grads)
        )

    def update(self, train_state, batch):
        train_state = self.update_actor(train_state, batch)
        train_state = self.update_critic(train_state, batch)
        return train_state
