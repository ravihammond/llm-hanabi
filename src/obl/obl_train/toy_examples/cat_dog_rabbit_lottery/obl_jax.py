import jax
import jax.numpy as jnp
import numpy as np
import os
import functools

from q_learning_jax import (play_game, train_loop, eval_xp_matrix,
                             Q1_SHAPE, Q2_SHAPE, NUM_ANIMALS, O2_DUMMY)
from q_learning import plot_q_values, plot_policy, plot_xp_matrix  # reuse numpy plotting


def get_belief(key, q1, q2, T, bail_p1, bail_p2, bias,
               p_lottery, r_lottery, p_ticket, reveal_reward,
               n_rollout=10000, conv_aware_dog_signal_2=False):
    """
    Estimate belief[o2, hidden] via n_rollout greedy rollouts.

    P2 guesses the animal (Cat/Dog/Rabbit), not the lottery status.
    Only episodes where P2 actually acts (o2 != O2_DUMMY) contribute.

    Returns [7, 3] float (Laplace-smoothed counts, normalised per o2 row).
    """
    keys = jax.random.split(key, n_rollout)

    def one_rollout(k):
        _, _, _, o2, state, _ = play_game(
            k, q1, q2, T=T, epsilon=0.0, step_size=0.0,
            bail_p1=bail_p1, bail_p2=bail_p2, bias=bias,
            train1=0.0, train2=0.0, belief=None,
            p_lottery=p_lottery, r_lottery=r_lottery,
            p_ticket=p_ticket, reveal_reward=reveal_reward)
        return o2, state

    o2s, states = jax.vmap(one_rollout)(keys)
    # o2s: [n_rollout], states: [n_rollout], has_lotteries: [n_rollout]

    # Mask: only count episodes where P2 acted
    p2_acted = (o2s != O2_DUMMY).astype(jnp.float32)   # [n_rollout]

    # Scatter-count: belief[o2, state] — P2 guesses the animal, not the lottery status
    o2_oh     = jax.nn.one_hot(o2s,    2 * NUM_ANIMALS + 1, dtype=jnp.float32)  # [n_rollout, 7]
    state_oh  = jax.nn.one_hot(states, NUM_ANIMALS,          dtype=jnp.float32)  # [n_rollout, 3]
    counts    = jnp.einsum('ni,nj->ij', o2_oh * p2_acted[:, None], state_oh)    # [7, 3]
    counts    = counts + 1.0   # Laplace smoothing
    belief    = counts / counts.sum(axis=1, keepdims=True)

    # conv_aware override: Sig1 obs (index 4)
    # no ticket → convention holds: all prob on dog
    # has ticket → lottery could be held by any animal: uniform
    sig1_belief = (1 - p_ticket) * jnp.array([0., 1., 0.]) \
                + p_ticket       * jnp.array([1/3, 1/3, 1/3])
    belief = jnp.where(
        conv_aware_dog_signal_2,
        belief.at[4].set(sig1_belief),
        belief)
    return belief


def get_OBL_policy(key, n_levels, T=1.0, epsilon=1.0, step_size=0.01,
                   n_episode=100000, n_rollout=10000,
                   bail_p1=1.0, bail_p2=0.5, bias=0.0, reveal_reward=-5.0,
                   p_lottery=0.5, r_lottery=5.0, p_ticket=0.5,
                   conv_aware_dog_signal_2=False):
    """
    Build OBL hierarchy of depth n_levels for cat_dog_rabbit_lottery.

    Level 0 = q1_init/q2_init if provided (e.g. a convention), else all-10 Q-values (uniform).
    Level k (k>=1) = trained against belief estimated from level k-1.
    n_levels is a static Python int — the loop unrolls at trace time,
    making the function end-to-end JIT/vmap-able over key.

    Returns:
        q1s : [n_levels+1, 6, 5]
        q2s : [n_levels+1, 7, 4]
    """
    q1_fresh = jnp.full(Q1_SHAPE, 10.0)
    q2_fresh = jnp.full(Q2_SHAPE, 10.0)

    q1s = [q1_fresh]
    q2s = [q2_fresh]

    game_kw = dict(bail_p1=bail_p1, bail_p2=bail_p2, bias=bias,
                   p_lottery=p_lottery, r_lottery=r_lottery,
                   p_ticket=p_ticket, reveal_reward=reveal_reward)

    for level in range(n_levels):
        key, k_b, k_t = jax.random.split(key, 3)

        belief = get_belief(k_b, q1s[level], q2s[level], T,
                            n_rollout=n_rollout,
                            conv_aware_dog_signal_2=conv_aware_dog_signal_2,
                            **game_kw)

        q1_l, q2_l, _ = train_loop(
            k_t, q1_fresh, q2_fresh, n_episode, T, epsilon, step_size,
            bail_p1, bail_p2, bias, 1.0, 1.0,
            belief=belief,
            p_lottery=p_lottery, r_lottery=r_lottery,
            p_ticket=p_ticket, reveal_reward=reveal_reward)

        q1s.append(q1_l)
        q2s.append(q2_l)

    return jnp.stack(q1s), jnp.stack(q2s)   # [n_levels+1, 6, 5], [n_levels+1, 7, 4]


if __name__ == "__main__":
    rng       = jax.random.PRNGKey(42)
    n_levels  = 5
    n_seeds   = 5
    n_trials  = 100
    T         = 0.5
    epsilon   = 1.0
    step_size = 0.01
    n_episode = 100000
    n_rollout = 10000
    bias      = 0.0
    conv_aware_dog_signal_2 = True

    configs = [
        # dict(p_lottery=0.01, r_lottery=100000.0, p_ticket=0.1,
        #      bail_p1=1.0, bail_p2=1.0, bias=0.01, reveal_reward=-8.0),
        dict(p_lottery=1.0, r_lottery=100.0, p_ticket=0.30,
             bail_p1=1.0, bail_p2=1.0, bias=0.01, reveal_reward=-8.0),
    ]

    for cfg in configs:
        p_lottery     = cfg['p_lottery']
        r_lottery     = cfg['r_lottery']
        p_ticket      = cfg['p_ticket']
        bail_p1       = cfg['bail_p1']
        bail_p2       = cfg['bail_p2']
        bias          = cfg['bias']
        reveal_reward = cfg['reveal_reward']

        ca_str = "_ca" if conv_aware_dog_signal_2 else ""
        tag = (f"rev{reveal_reward}_abail{bail_p1}_bbail{bail_p2}"
               f"_plot{p_lottery}_rlot{r_lottery}_ptick{p_ticket}{ca_str}")
        results_dir = os.path.join("./results/obl_jax", tag)
        os.makedirs(results_dir, exist_ok=True)
        print(f"\n=== {tag} ===")

        rng, k = jax.random.split(rng)
        seed_keys = jax.random.split(k, n_seeds)

        _train = functools.partial(
            get_OBL_policy,
            n_levels=n_levels, T=T, epsilon=epsilon, step_size=step_size,
            n_episode=n_episode, n_rollout=n_rollout,
            bail_p1=bail_p1, bail_p2=bail_p2, bias=bias,
            reveal_reward=reveal_reward,
            p_lottery=p_lottery, r_lottery=r_lottery, p_ticket=p_ticket,
            conv_aware_dog_signal_2=conv_aware_dog_signal_2)

        print("  Compiling and training all seeds...")
        q1_all, q2_all = jax.jit(jax.vmap(_train))(seed_keys)
        jax.block_until_ready(q1_all)
        # q1_all: [n_seeds, n_levels+1, 6, 5]
        # q2_all: [n_seeds, n_levels+1, 7, 4]

        for level in range(n_levels + 1):
            level_dir = os.path.join(results_dir, f"level_{level}")
            q1_l = np.array(q1_all[:, level])   # [n_seeds, 6, 5]
            q2_l = np.array(q2_all[:, level])   # [n_seeds, 7, 4]

            # Slice off dummy row 6 for the numpy plotting functions
            agents = [(q1_l[s], q2_l[s, :6], np.zeros(1), np.zeros(1))
                      for s in range(n_seeds)]

            rng, k_xp = jax.random.split(rng)
            XPs = np.array(eval_xp_matrix(
                k_xp,
                jnp.array(q1_l), jnp.array(q2_l), n_trials,
                bail_p1, bail_p2, bias,
                p_lottery, r_lottery, p_ticket, reveal_reward))

            title = f"OBL-JAX  level={level}  {tag}"
            plot_q_values(agents, save_dir=level_dir,
                          filename="q_values.png",  title=title)
            plot_policy(agents,   save_dir=level_dir,
                        filename="policy.png",      title=title)
            plot_xp_matrix(XPs,   save_dir=level_dir,
                           filename="xp_matrix.png", title=title)
            print(f"  Level {level} saved to {level_dir}/")
