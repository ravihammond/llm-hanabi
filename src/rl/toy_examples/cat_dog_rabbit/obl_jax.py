"""Retained cat/dog/rabbit obl jax example."""

import jax
import jax.numpy as jnp
import numpy as np
import os
import functools

from rl.toy_examples.cat_dog_rabbit.q_learning_jax import (play_game, train_loop, eval_xp_matrix,
                             Q1_SHAPE, Q2_SHAPE, NUM_ANIMALS)
from rl.toy_examples.cat_dog_rabbit.q_learning_jax_exact import compute_exact_belief
from rl.toy_examples.cat_dog_rabbit.q_learning import plot_q_values, plot_xp_matrix  # reuse numpy plotting


def get_belief(key, q1, q2, T, bail_p1, bail_p2, bias,
               reveal_reward, signal_penalty,
               n_rollout=10000, conv_aware_dog_signal_2=False, exact=False):
    """Build conditional animal beliefs from the preceding policy level.

    Args:
        key: JAX random key for the draws performed by this function.
        q1: First player Q table, indexed by hidden animal and action.
        q2: Second player Q table, indexed by observation and action.
        T: Inverse temperature multiplying the action values.
        bail_p1: Reward when the first player bails out.
        bail_p2: Reward when the second player bails out.
        bias: Probability of replacing a dog signal with signal zero.
        reveal_reward: Reward added when the first player reveals the animal.
        signal_penalty: Reward adjustment for signalling when the animal is dog.
        n_rollout: Number of episodes used to estimate the conditional belief.
        conv_aware_dog_signal_2: Whether to force the signal-one belief to dog.
        exact: Whether to compute the belief analytically instead of from rollouts.

    Returns:
        Animal probabilities for each second-player observation.
    """

    # Collect or compute the observation evidence before applying the convention override.
    keys = jax.random.split(key, n_rollout)

    if not exact:

        # T=100.0   # deterministic for belief estimation (matches numpy obl.py)
        def one_rollout(k):
            """Sample the observation and hidden animal for one belief episode.

            Args:
                k: JAX random key for one belief-estimation episode.

            Returns:
                Second-player observation and hidden animal index.
            """

            # Run the supplied policy pair without updating either table.
            _, _, _, o2, state = play_game(
                k, q1, q2, T=T, epsilon=0.0, step_size=0.0,
                bail_p1=bail_p1, bail_p2=bail_p2, bias=bias,
                train1=False, train2=False,
                belief=None, r_mix=0.0, use_conv=False,
                reveal_reward=reveal_reward, signal_penalty=signal_penalty)
            return o2, state

        o2s, states = jax.vmap(one_rollout)(keys)   # each [n_rollout]

        # Scatter-count via one-hot einsum: belief[o2, state]
        o2_oh    = jax.nn.one_hot(o2s,    7, dtype=jnp.float32)   # [n_rollout, 7]
        state_oh = jax.nn.one_hot(states, NUM_ANIMALS, dtype=jnp.float32)  # [n_rollout, 3]
        counts   = jnp.einsum('ni,nj->ij', o2_oh, state_oh)       # [7, 3]
        counts   = counts + 1.0   # Laplace smoothing (matches numpy version)
        belief   = counts / counts.sum(axis=1, keepdims=True)

    else:
        belief = compute_exact_belief(q1, T, bias=bias)


    # conv_aware override: sig1 obs (index 4) → always dog
    belief = jnp.where(
        conv_aware_dog_signal_2,
        belief.at[4].set(jnp.array([0., 1., 0.])),
        belief)
    return belief


def get_OBL_policy(key, n_levels, T=1.0, epsilon=1.0, step_size=0.01,
                   n_episode=100000, n_rollout=10000,
                   bail_p1=1.0, bail_p2=0.5, bias=0.0,
                   reveal_reward=-5.0, signal_penalty=0.0,
                   conv_aware_dog_signal_2=False,
                   use_conv=False, r_mix=0.0):
    """Build successive policy levels using the preceding level's belief.

    Args:
        key: JAX random key for the draws performed by this function.
        n_levels: Number of belief-response levels after the initial policy.
        T: Inverse temperature multiplying the action values.
        epsilon: Probability of choosing a uniformly random action.
        step_size: Step size used for the policy or Q-value update.
        n_episode: Number of training episodes at each policy level.
        n_rollout: Number of episodes used to estimate the conditional belief.
        bail_p1: Reward when the first player bails out.
        bail_p2: Reward when the second player bails out.
        bias: Probability of replacing a dog signal with signal zero.
        reveal_reward: Reward added when the first player reveals the animal.
        signal_penalty: Reward adjustment for signalling when the animal is dog.
        conv_aware_dog_signal_2: Whether to force the signal-one belief to dog.
        use_conv: Whether to apply the dog-signal convention reward.
        r_mix: Signed convention reward added to the task reward.

    Returns:
        Stacked Q tables with shapes [n_levels + 1, 3, 5] and [n_levels + 1, 7, 4].
    """

    # Start from the untrained tables and append each completed response level.
    q1_fresh = jnp.full(Q1_SHAPE, 10.0)
    q2_fresh = jnp.full(Q2_SHAPE, 10.0)

    # Level 0: untrained all-10 Q-values (no SP training — matches numpy obl.py)
    q1s = [q1_fresh]
    q2s = [q2_fresh]

    for level in range(n_levels):
        key, k_b, k_t = jax.random.split(key, 3)

        belief = get_belief(
            k_b, q1s[level], q2s[level], T, bail_p1, bail_p2, bias,
            reveal_reward, signal_penalty, n_rollout,
            conv_aware_dog_signal_2)

        q1_l, q2_l, _ = train_loop(
            k_t, q1_fresh, q2_fresh, n_episode, T, epsilon, step_size,
            bail_p1, bail_p2, bias, True, True,
            belief=belief, r_mix=r_mix, use_conv=use_conv,
            reveal_reward=reveal_reward, signal_penalty=signal_penalty)

        q1s.append(q1_l)
        q2s.append(q2_l)

    return jnp.stack(q1s), jnp.stack(q2s)   # [n_levels+1, 3, 5], [n_levels+1, 7, 4]


if __name__ == "__main__":
    rng      = jax.random.PRNGKey(42)
    n_levels  = 5
    n_seeds   = 10
    n_trials  = 100
    T         = 0.5
    # T         = 10.0
    epsilon   = 1.0
    step_size = 0.01
    n_episode = 100000
    n_rollout = 10000
    bias      = 0.0
    conv_aware_dog_signal_2 = False   # belief manipulation
    use_conv  = True                  # reward shaping
    # r_mix_values = np.arange(0.0, 10.5, 1.0)
    r_mix_values = [5.0]

    game_configs = [
        # (bail_p1, bail_p2, reveal_reward, signal_penalty)
        # (1.0, 0.5, -5.0, 0.0),
        # (1.0, 1.0, -3.0, 0.0),
        (1.0, 1.0, -8.0, 0.0),
    ]

    for bail_p1, bail_p2, reveal_reward, signal_penalty in game_configs:
        for r_mix in r_mix_values:
            # Hierarchy: game config → algorithm config → level
            sp_str   = f"_sp{signal_penalty:.0f}" if signal_penalty != 0.0 else ""
            game_dir = f"rev{int(reveal_reward)}_bail{bail_p1}-{bail_p2}{sp_str}"

            alg_dir  = f"rm{r_mix:.1f}"
            if conv_aware_dog_signal_2: alg_dir += "_ca"
            if use_conv:                alg_dir += "_cv"

            results_dir = os.path.join("./results/obl_jax", game_dir, alg_dir)
            os.makedirs(results_dir, exist_ok=True)
            print(f"\n=== {game_dir} / {alg_dir} ===")

            rng, k = jax.random.split(rng)
            seed_keys = jax.random.split(k, n_seeds)

            _train = functools.partial(
                get_OBL_policy,
                n_levels=n_levels, T=T, epsilon=epsilon, step_size=step_size,
                n_episode=n_episode, n_rollout=n_rollout,
                bail_p1=bail_p1, bail_p2=bail_p2, bias=bias,
                reveal_reward=float(reveal_reward), signal_penalty=signal_penalty,
                conv_aware_dog_signal_2=conv_aware_dog_signal_2,
                use_conv=use_conv, r_mix=float(r_mix))

            print("  Compiling and training all seeds...")
            q1_all, q2_all = jax.jit(jax.vmap(_train))(seed_keys)
            jax.block_until_ready(q1_all)
            # q1_all: [n_seeds, n_levels+1, 3, 5]
            # q2_all: [n_seeds, n_levels+1, 7, 4]

            for level in range(n_levels + 1):
                level_dir = os.path.join(results_dir, f"level_{level}")
                q1_l = np.array(q1_all[:, level])   # [n_seeds, 3, 5]
                q2_l = np.array(q2_all[:, level])   # [n_seeds, 7, 4]

                # Slice off dummy row 6 for the numpy plotting functions
                agents = [(q1_l[s], q2_l[s, :6], np.zeros(1), np.zeros(1))
                          for s in range(n_seeds)]

                rng, k_xp = jax.random.split(rng)
                XPs = np.array(eval_xp_matrix(
                    k_xp,
                    jnp.array(q1_l), jnp.array(q2_l),
                    n_trials, bail_p1, bail_p2, bias,
                    float(reveal_reward), signal_penalty))

                title = f"OBL-JAX  {game_dir}/{alg_dir}  level={level}"
                plot_q_values(agents, save_dir=level_dir,
                              filename="q_values.png",  title=title)
                plot_xp_matrix(XPs,   save_dir=level_dir,
                               filename="xp_matrix.png", title=title)
                print(f"  Level {level} saved to {level_dir}/")
