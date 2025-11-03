import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import functools
import distrax
from flax.linen.initializers import constant, orthogonal
from typing import Sequence, Dict
import orbax.checkpoint as orbax_checkpoint
from jaxmarl.wrappers.baselines import load_params
from jaxmarl.environments.hanabi.pretrained.obl_r2d2_agent import OBLAgentR2D2
import os
from functools import partial
import matplotlib.pyplot as plt

def batchify(x: dict, agent_list, num_actors):
    x = jnp.stack([x[a] for a in agent_list])
    return x.reshape((num_actors, -1))

def unbatchify(x: jnp.ndarray, agent_list, num_envs, num_actors):
    x = x.reshape((num_actors, num_envs, -1))
    return {a: x[i] for i, a in enumerate(agent_list)}

class ScannedRNN(nn.Module):
    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        """Applies the module."""
        rnn_state = carry
        ins, resets = x
        rnn_state = jnp.where(
            resets[:, np.newaxis],
            self.initialize_carry(ins.shape[0], ins.shape[1]),
            rnn_state,
        )
        new_rnn_state, y = nn.GRUCell(features=ins.shape[1])(rnn_state, ins)
        return new_rnn_state, y

    @staticmethod
    def initialize_carry(batch_size, hidden_size):
        # Use a dummy key since the default state init fn is just zeros.
        cell = nn.GRUCell(features=hidden_size)
        return cell.initialize_carry(
            jax.random.PRNGKey(0), (batch_size, hidden_size)
        )


class ActorCriticRNN(nn.Module):
    action_dim: Sequence[int]
    config: Dict

    @nn.compact
    def __call__(self, hidden, x):
        obs, dones, avail_actions = x
        embedding = nn.Dense(
            self.config["FC_DIM_SIZE"], kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(obs)
        embedding = nn.relu(embedding)

        rnn_in = (embedding, dones)
        hidden, embedding = ScannedRNN()(hidden, rnn_in)

        actor_mean = nn.Dense(self.config["GRU_HIDDEN_DIM"], kernel_init=orthogonal(2), bias_init=constant(0.0))(
            embedding
        )
        actor_mean = nn.relu(actor_mean)
        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)
        unavail_actions = 1 - avail_actions
        action_logits = actor_mean - (unavail_actions * 1e10)
        pi = distrax.Categorical(logits=action_logits)

        critic = nn.Dense(self.config["FC_DIM_SIZE"], kernel_init=orthogonal(2), bias_init=constant(0.0))(
            embedding
        )
        critic = nn.relu(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )

        return hidden, pi, jnp.squeeze(critic, axis=-1)

class OBLAgentR2D2Agent:
    def __init__(self, weight_file, config):
        self.params = load_params(weight_file)
        self.model = OBLAgentR2D2()
        self.config = config

    def initialize_carry(self):
        return self.model.initialize_carry(jax.random.PRNGKey(0), batch_dims=(self.config['NUM_ACTORS'],))

    def act(self, carry, obs_batch, dones_batch, legal_moves_batch, rng):
        carry, actions = self.model.greedy_act(
            self.params, carry, (obs_batch, legal_moves_batch)
        )
        return carry, actions

class IPPOAgent:
    def __init__(self, model_dir, action_dim, config):
        orbax_checkpointer = orbax_checkpoint.PyTreeCheckpointer()
        checkpoint = orbax_checkpointer.restore(os.path.abspath(f'{model_dir}/'))[0]
        self.params = checkpoint['params']
        self.model = ActorCriticRNN(action_dim, config=config)
        self.config = config

    def initialize_carry(self):
        return ScannedRNN.initialize_carry(self.config['NUM_ACTORS'], self.config['GRU_HIDDEN_DIM'])

    @partial(jax.jit, static_argnums=(0,))
    def act(self, carry, obs_batch, dones_batch, legal_moves_batch, rng):
        # obs_batch: (NUM_ACTORS, obs_shape), already batched
        # dones_batch: (NUM_ACTORS,), already batched  
        # legal_moves_batch: (NUM_ACTORS, action_dim),
        carry, pi, _ = self.model.apply(
            self.params, carry, (obs_batch[None,...], dones_batch[None,...], legal_moves_batch[None,...])
        )
        actions = pi.sample(seed=rng)  # shape (NUM_ACTORS,)

        return carry, actions

# NOTE: this is for 2P Hanabi only
action_encoding =  {0: 'D0', 1: 'D1', 2: 'D2', 3: 'D3', 4: 'D4', 5: 'P0', 6: 'P1', 7: 'P2', 8: 'P3', 9: 'P4', 10: 'HR', 11: 'HY', 12: 'HG', 13: 'HW', 14: 'HB', 15: 'H1', 16: 'H2', 17: 'H3', 18: 'H4', 19: 'H5', 20: 'N'}
def generate_action_plots(actions_unbatched, dones, name=''):
    # filter actions
    def combine_actions(actions_unbatched, dones):
        # actions_unbatched: {agent_i: (TIME_LIMIT, NUM_ENVS)}
        # done: (TIME_LIMIT,NUM_ENVS)
        time_limit = actions_unbatched['agent_0'].shape[0]
        n_envs = actions_unbatched['agent_0'].shape[1]
        assert dones.shape == (time_limit, n_envs)
        # convert actions_unbatched to lists
        actions_unbatched_list = {a: actions_unbatched[a].tolist() for a in actions_unbatched}   # (later) this is slow rn, need to optimize
        actions = []
        for e in range(n_envs):
            ep_len = 0
            for t in range(time_limit):
                ep_len += 1
                cur_player = f"agent_{t%2}"
                actions.append(actions_unbatched_list[cur_player][t][e])
                if dones[t, e]:
                    break # stop at the first done
            print(f'Episode {e} length: {ep_len}')
        return actions
        

    actions_flat = combine_actions(actions_unbatched, dones)
    print('Total actions:', len(actions_flat))
    
    # generate 2D grid plot of actions
    num_moves = 20        # skipping no-op action
    action_pair_hist = np.zeros((num_moves, num_moves), dtype=np.int32)           # (later) this is slow rn, need to optimize
    for t in range(len(actions_flat)-1):
        action_pair_hist[actions_flat[t], actions_flat[t+1]] += 1
    # normalize across next action axis
    action_pair_hist = action_pair_hist / action_pair_hist.sum(axis=1, keepdims=True)

    # plot heatmap for all actions
    save_dir = ('./plots/')
    os.makedirs(save_dir, exist_ok=True)
    # make figure larger for better label separation
    plt.figure(figsize=(16, 12))
    # give x and y labels as action encoding with increased tick size
    plt.xticks(range(num_moves), [action_encoding[i] for i in range(num_moves)], fontsize=15)
    plt.yticks(range(num_moves), [action_encoding[i] for i in range(num_moves)], fontsize=15)
    plt.imshow(action_pair_hist, cmap='viridis')
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'action_pair_hist_{name}.png'))
    plt.close()

    # plot heatmap for hint, play pairs
    hint_rows = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    play_cols = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    hint_play_hist = action_pair_hist[jnp.array(hint_rows), :][:, jnp.array(play_cols)]
    plt.figure(figsize=(16, 12))
    plt.imshow(hint_play_hist, cmap='viridis')
    plt.yticks(range(hint_play_hist.shape[0]), [action_encoding[i] for i in hint_rows], fontsize=15)
    plt.xticks(range(hint_play_hist.shape[1]), [action_encoding[i] for i in play_cols], fontsize=15)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'hint_play_hist_{name}.png'))
    plt.close()
