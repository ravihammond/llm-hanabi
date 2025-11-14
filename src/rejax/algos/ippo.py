import chex
import jaxmarl
import jax
import numpy as np
import optax
from flax import linen as nn
from flax import struct
from flax.training.train_state import TrainState
from jax import numpy as jnp

from rejax.algos.algorithm import Algorithm, register_init
from rejax.algos.mixins import (
    NormalizeObservationsMixin,
    NormalizeRewardsMixin,
    OnPolicyMixin,
)
from rejax.networks import DiscretePolicy, GaussianPolicy, VNetwork
from rejax.logging.wandb_log import wb_log

class Trajectory(struct.PyTreeNode):
    obs: chex.Array
    action: chex.Array
    log_prob: chex.Array
    reward: chex.Array
    value: chex.Array
    done: chex.Array
    legal_actions: chex.Array


class LogStep(struct.PyTreeNode):
    ep_return: chex.Array
    ep_length: chex.Array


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

        def act(obs_dict, rng, legal_actions=None):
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

            if legal_actions is None:
                legal_flat = jnp.ones((total_samples, self.action_dim), dtype=obs_flat.dtype)
            else:
                legal_list = [legal_actions[a] for a in agents]
                if first.ndim == 1:
                    legal_flat = jnp.stack(legal_list, axis=0)  # (A, action_dim)
                else:
                    legal_batched = jnp.stack(legal_list, axis=1)  # (E, A, action_dim)
                    legal_flat = (
                        legal_batched.transpose(1, 0, 2)  # -> (A, E, action_dim)
                        .reshape((num_envs * num_agents, legal_batched.shape[-1]))
                    )

            rngs = jax.random.split(rng, total_samples)

            def _apply_one(ob, rg, av):
                if self.discrete:
                    return self.actor.apply(
                        train_state.actor_train_state.params, ob[None], rg,
                        legal_actions=av[None], method="act"
                    ).squeeze(0)
                else:
                    return self.actor.apply(
                        train_state.actor_train_state.params, ob[None], rg, method="act"
                    ).squeeze(0)

            actions_flat = jax.vmap(_apply_one)(obs_flat, rngs, legal_flat)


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
        discrete = isinstance(action_space, jaxmarl.environments.spaces.Discrete)

        if discrete:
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

        critic_params = self.critic.init(rng_critic, obs_ph)

        tx = optax.chain(
            optax.clip(self.max_grad_norm),
            optax.adam(learning_rate=self.learning_rate),
        )
        actor_train_state  = TrainState.create(apply_fn=(), params=actor_params,  tx=tx)
        critic_train_state = TrainState.create(apply_fn=(), params=critic_params, tx=tx)

        return {"actor_train_state": actor_train_state, "critic_train_state": critic_train_state}

    def train_iteration(self, train_state):
        train_state, trajectories, log_steps = self.collect_trajectories(train_state)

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

        ended = log_steps.ep_length > 0
        total_return = jnp.sum(jnp.where(ended, log_steps.ep_return, 0.0))
        num_ended = jnp.sum(ended)
        mean_return = jnp.where(num_ended > 0, total_return / num_ended, 0.0)

        wb_log(
            {
                "returns":  mean_return,                 # baseline key used in JaxMARL examples
                "env_step": train_state.global_step,     # x-axis
            },
            train_state.global_step,
        )

        return train_state

    def collect_trajectories(self, train_state):
        num_agents = len(self.env.agents)
        agents = self.env.agents

        def env_step(train_state, _):
            # PRNG split
            rng, new_rng = jax.random.split(train_state.rng)
            rng_steps, rng_a = jax.random.split(new_rng, 2)
            rng_steps = jax.random.split(rng_steps, self.num_envs)
            train_state = train_state.replace(rng=rng)

            # (E, A, D)
            obs_batched = jnp.stack([train_state.last_obs[a] for a in agents], axis=1)

            # (E*A, D)
            obs_flat = (
                obs_batched.transpose(1, 0, *range(2, obs_batched.ndim))
                .reshape((self.num_envs * num_agents, *obs_batched.shape[2:]))
            )

            # Legal-action mask 
            legal_dict = jax.vmap(self.env.get_legal_moves)(train_state.env_state.env_state)
            legal_batched = jnp.stack([legal_dict[a] for a in agents], axis=1)
            legal_flat = (
                legal_batched.transpose(1, 0, 2)
                .reshape((self.num_envs * num_agents, legal_batched.shape[-1]))
            )

            # Actor & critic forwards
            act_flat, logp_flat = self.actor.apply(
                train_state.actor_train_state.params,
                obs_flat,
                rng_a,
                legal_actions=legal_flat,
                method="action_log_prob",
            )

            # Unflatten back to (E, A, ...)
            act = act_flat.reshape((self.num_envs, num_agents, *act_flat.shape[1:]))
            log_p  = logp_flat.reshape((self.num_envs, num_agents))
            env_action = {a: act[:, i] for i, a in enumerate(agents)}
            value_flat = self.critic.apply(train_state.critic_train_state.params, obs_flat)
            value  = value_flat.reshape((self.num_envs, num_agents))

            # Clip for continuous
            if self.discrete:
                clipped_act = env_action
            else:
                low, high  = self.action_space.low, self.action_space.high
                clipped_act = {k: jnp.clip(v, low, high) for k, v in env_action.items()}

            # env step (vectorised over envs)
            nxt_obs, env_state, reward_dict, done_dict, info = self.vmap_step(
                rng_steps, train_state.env_state, clipped_act
            )
            reward_all = reward_dict["__all__"]
            done_all = done_dict["__all__"]

            # Normalisation
            if self.normalize_observations:
                obs_rms, nxt_obs = self.update_and_normalize_obs(train_state.obs_rms_state, nxt_obs)
                train_state = train_state.replace(obs_rms_state=obs_rms)
            if self.normalize_rewards:
                rew_rms, reward_all = self.update_and_normalize_rew(
                    train_state.rew_rms_state, reward_all, done_all
                )
                train_state = train_state.replace(rew_rms_state=rew_rms)

            # Broadcast reward/done to (E, A)
            reward = jnp.broadcast_to(reward_all[:, None], (self.num_envs, num_agents))
            done = jnp.broadcast_to(done_all[:, None], (self.num_envs, num_agents))

            # Build learning transition
            transition = Trajectory(
                obs_batched,
                act,
                log_p,
                reward,
                value,
                done,
                legal_actions=legal_batched
            )

            log_step = LogStep(
                ep_return = info["returned_episode_returns"],
                ep_length = info["returned_episode_lengths"],
            )

            # advance runner state
            train_state = train_state.replace(
                env_state = env_state,
                last_obs = nxt_obs,
                last_done = done_all,
                global_step = train_state.global_step + self.num_envs,
            )

            return train_state, (transition, log_step)

        train_state, (trajectories, log_steps) = jax.lax.scan(
            env_step, train_state, None, self.num_steps
        )

        return train_state, trajectories, log_steps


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
        B, A = batch.trajectories.log_prob.shape  # minibatch size, num_agents

        # Flatten obs/actions over agent axis (and keep feature axes)
        obs_flat = batch.trajectories.obs.reshape(
            (B * A, *batch.trajectories.obs.shape[2:])
        )
        act_flat = batch.trajectories.action.reshape(
            (B * A, *batch.trajectories.action.shape[2:])
        )

        # Also flatten the stored terms so shapes match (BA,)
        old_logp = batch.trajectories.log_prob.reshape(B * A)
        adv = batch.advantages.reshape(B * A)

        legal_flat = batch.trajectories.legal_actions.reshape(B * A, -1)
        legal_flat = legal_flat.astype(obs_flat.dtype)

        def actor_loss_fn(params):
            logp_new, entropy = self.actor.apply(
                params,
                obs_flat,
                act_flat,
                legal_actions=legal_flat,
                method="log_prob_entropy",
            )

            # Normalise advantages
            adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

            ratio = jnp.exp(logp_new - old_logp)   # (BA,)
            clipped = jnp.clip(ratio, 1 - self.clip_eps, 1 + self.clip_eps)

            pi_loss = -jnp.minimum(ratio * adv_norm, clipped * adv_norm).mean()
            # full actor loss (include entropy bonus)
            return pi_loss - self.ent_coef * entropy.mean()

        loss, grads = jax.value_and_grad(actor_loss_fn)(train_state.actor_train_state.params)
        train_state = train_state.replace(
            actor_train_state=train_state.actor_train_state.apply_gradients(grads=grads)
        )
        return train_state, loss

    def update_critic(self, train_state, batch):
        B, A = batch.targets.shape
        obs_flat      = batch.trajectories.obs.reshape((B * A, *batch.trajectories.obs.shape[2:]))
        targets_flat  = batch.targets.reshape(B * A)
        values_old_fl = batch.trajectories.value.reshape(B * A)

        def critic_loss_fn(params):
            value = self.critic.apply(params, obs_flat)  # (BA,)
            value_pred_clipped = values_old_fl + (value - values_old_fl).clip(-self.clip_eps, self.clip_eps)
            v_loss = 0.5 * jnp.maximum(
                jnp.square(value - targets_flat),
                jnp.square(value_pred_clipped - targets_flat)
            ).mean()
            return self.vf_coef * v_loss

        loss, grads = jax.value_and_grad(critic_loss_fn)(train_state.critic_train_state.params)
        train_state = train_state.replace(
            critic_train_state=train_state.critic_train_state.apply_gradients(grads=grads)
        )
        return train_state, loss#

    def update(self, train_state, batch):
        train_state, actor_loss  = self.update_actor(train_state, batch)
        train_state, critic_loss = self.update_critic(train_state, batch)
        total_loss = actor_loss + critic_loss

        # JIT-safe W&B logging via your helper (uses io_callback underneath)
        wb_log(
            {
                "actor_loss": actor_loss,
                "critic_loss": critic_loss,
                "loss": total_loss,
            },
            train_state.global_step,
        )
        return train_state
