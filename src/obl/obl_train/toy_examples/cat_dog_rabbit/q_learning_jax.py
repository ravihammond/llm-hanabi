import jax
import jax.numpy as jnp
import numpy as np
import os

from q_learning import plot_q_values, plot_xp_matrix  # reuse numpy plotting

# ── Game constants ────────────────────────────────────────────────────────────
# P1: [Cat|Dog|Rabbit] × [Sig0|Sig1|Sig2|Show|Bail]
# P2: [Cat(show)|Dog(show)|Rab(show)|Sig0|Sig1|Sig2|Dummy] × [Cat|Dog|Rab|Bail]
NUM_ANIMALS       = 3
P1_BARRIER_ACTION = 3   # show
P1_BAIL_ACTION    = 4   # P1 bails
P2_BAIL_ACTION    = 3   # P2 bails
SIGNAL_OFFSET     = 3   # P2 signal obs start at index 3
O2_DUMMY          = 6   # dummy row when P1 bails; never trained, always safe to index
Q1_SHAPE          = (3, 5)   # [NUM_ANIMALS, NUM_ANIMALS+2]
Q2_SHAPE          = (7, 4)   # [2*NUM_ANIMALS+1, NUM_ANIMALS+1] — row 6 is dummy


def get_action(key, q, T, epsilon):
    """Epsilon-greedy with softmax policy (temperature T)."""
    k_eps, k_rand, k_pol = jax.random.split(key, 3)
    rand_a   = jax.random.randint(k_rand, (), 0, q.shape[0])
    pol_a    = jax.random.categorical(k_pol, T * q)
    use_rand = jax.random.uniform(k_eps) < epsilon
    return jnp.where(use_rand, rand_a, pol_a).astype(jnp.int32)


def play_game(key, q1, q2, T, epsilon, step_size,
              bail_p1, bail_p2, bias, train1, train2,
              belief, r_mix, use_conv, reveal_reward, signal_penalty):
    """
    One episode.  Returns (q1, q2, r, o2, state).

    belief   : [7, 3] float  — pass None for SP (no OBL fictitious reward).
    use_conv : bool           — apply dog-signal-2 r_mix shaping on P1.
    train1/2 : bool/float     — 0/False → no Q update for that player.
    Note: alpha_ent not supported (always 0); add if needed.
    """
    k_state, k_a1, k_bias, k_a2, k_fict = jax.random.split(key, 5)
    state  = jax.random.randint(k_state, (), 0, NUM_ANIMALS)
    q1_row = q1[state]  # [5]

    # ── P1 action ─────────────────────────────────────────────────────────────
    a1        = get_action(k_a1, q1_row, T, epsilon * train1)
    p1_signal = a1 < NUM_ANIMALS           # 0, 1, 2
    p1_show   = a1 == P1_BARRIER_ACTION    # 3
    p1_bail   = a1 == P1_BAIL_ACTION       # 4

    # ── P2 observation ────────────────────────────────────────────────────────
    bias_flip = (jax.random.uniform(k_bias) < bias) & (state == 1)
    o2_sig = jnp.where(bias_flip, SIGNAL_OFFSET, a1 + SIGNAL_OFFSET)
    o2 = jnp.where(p1_signal, o2_sig,
         jnp.where(p1_show,   state, O2_DUMMY)).astype(jnp.int32)

    # ── P1 reward shaping (dog-signal-2) ──────────────────────────────────────
    r_conv_sp  = signal_penalty * p1_signal * (state == 1)
    r_conv_mix = jnp.where(
        use_conv & p1_signal,
        jnp.where((a1 == 1) & (state == 1) & (r_mix > 0), r_mix,
        jnp.where((a1 == 1) & (state != 1) & (r_mix < 0), r_mix, 0.0)),
        0.0)
    r_conv = r_conv_sp + r_conv_mix

    # ── Reward before P2 ──────────────────────────────────────────────────────
    r_pre = jnp.where(p1_bail, bail_p1,
            jnp.where(p1_show, float(reveal_reward), 0.0))

    # ── P2 action ─────────────────────────────────────────────────────────────
    q2_row  = q2[o2]   # row 6 = dummy; safe to index, update masked below
    a2      = get_action(k_a2, q2_row, T, epsilon * train2)
    p2_bail = a2 == P2_BAIL_ACTION
    r_p2    = jnp.where(p2_bail, bail_p2,
              jnp.where(a2 == state, 10.0, -10.0))
    r       = r_pre + jnp.where(p1_bail, 0.0, r_p2)

    # ── OBL fictitious reward ─────────────────────────────────────────────────
    if belief is not None:
        state_fict = jax.random.categorical(k_fict, jnp.log(belief[o2] + 1e-10))
        r_fic_obl  = r_pre + jnp.where(p2_bail, bail_p2,
                     jnp.where(a2 == state_fict, 10.0, -10.0))
        r_fic = jnp.where(p1_bail, r, r_fic_obl)
    else:
        r_fic = r

    # ── Q updates ────────────────────────────────────────────────────────────
    q1 = q1.at[state, a1].add(
        train1 * step_size * ((r + r_conv) - q1_row[a1]))
    q2 = q2.at[o2, a2].add(
        train2 * jnp.where(p1_bail, 0.0, 1.0) * step_size * (r_fic - q2_row[a2]))

    return q1, q2, r, o2, state


def train_loop(key, q1_init, q2_init, n_episode, T, epsilon, step_size,
               bail_p1, bail_p2, bias, train1, train2,
               belief, r_mix, use_conv, reveal_reward, signal_penalty):
    """Train via lax.scan. Returns (q1, q2, rewards[n_episode])."""
    keys  = jax.random.split(key, n_episode)
    steps = jnp.arange(n_episode, dtype=jnp.float32)

    def body(carry, xs):
        q1, q2 = carry
        k, i   = xs
        eps    = epsilon * (1.0 - i / n_episode)
        q1, q2, r, _, _ = play_game(
            k, q1, q2, T, eps, step_size,
            bail_p1, bail_p2, bias, train1, train2,
            belief, r_mix, use_conv, reveal_reward, signal_penalty)
        return (q1, q2), r

    (q1, q2), rewards = jax.lax.scan(body, (q1_init, q2_init), (keys, steps))
    return q1, q2, rewards


def eval_episode(key, q1, q2, bail_p1, bail_p2, bias, reveal_reward, signal_penalty):
    """Single greedy eval episode (no training). Returns scalar reward."""
    _, _, r, _, _ = play_game(
        key, q1, q2, T=10.0, epsilon=0.0, step_size=0.0,
        bail_p1=bail_p1, bail_p2=bail_p2, bias=bias,
        train1=False, train2=False,
        belief=None, r_mix=0.0, use_conv=False,
        reveal_reward=reveal_reward, signal_penalty=signal_penalty)
    return r


def eval_xp_matrix(key, q1s, q2s, n_trials, bail_p1, bail_p2, bias,
                   reveal_reward, signal_penalty):
    """
    Cross-play matrix via vmap.
    q1s: [n, 3, 5],  q2s: [n, 7, 4].  Returns XP: [n, n].
    """
    n    = q1s.shape[0]
    keys = jax.random.split(key, n * n * n_trials).reshape(n, n, n_trials, 2)

    def eval_pair(q1_i, q2_j, pair_keys):
        # pair_keys: [n_trials, 2]
        rs = jax.vmap(lambda k: eval_episode(
            k, q1_i, q2_j, bail_p1, bail_p2, bias,
            reveal_reward, signal_penalty))(pair_keys)
        return jnp.mean(rs)

    # vmap over j for fixed i, then vmap over i
    eval_j  = jax.vmap(eval_pair, in_axes=(None, 0, 0))
    eval_ij = jax.vmap(lambda q1_i, keys_i: eval_j(q1_i, q2s, keys_i),
                       in_axes=(0, 0))
    return eval_ij(q1s, keys)   # [n, n]


if __name__ == "__main__":
    import functools
    rng      = jax.random.PRNGKey(0)
    n_seeds  = 5
    n_trials = 100

    conv_values     = [False, True]
    r_mix_values    = [0.0, 5.0, 10.0]
    signal_penalty  = 0.0
    n_episode       = 10000
    results_dir     = "./results/q_learning_jax"
    os.makedirs(results_dir, exist_ok=True)

    for use_conv in conv_values:
        sweep = r_mix_values if use_conv else [0.0]
        for r_mix in sweep:
            cv_str   = "_cvdog-signal-2" if use_conv else ""
            rm_str   = f"_rm{r_mix:.1f}"
            tag      = f"sp{cv_str}{rm_str}"
            save_dir = os.path.join(results_dir, tag)
            print(f"Training: {tag}")

            rng, k = jax.random.split(rng)
            seed_keys = jax.random.split(k, n_seeds)

            _train = functools.partial(
                train_loop,
                q1_init=jnp.full(Q1_SHAPE, 10.0),
                q2_init=jnp.full(Q2_SHAPE, 10.0),
                n_episode=n_episode,
                T=1.0, epsilon=0.3, step_size=0.1,
                bail_p1=1.0, bail_p2=0.5, bias=0.01,
                train1=True, train2=True,
                belief=None, r_mix=r_mix, use_conv=use_conv,
                reveal_reward=-5.0, signal_penalty=signal_penalty)

            q1s, q2s, res_all = jax.jit(jax.vmap(_train))(seed_keys)
            jax.block_until_ready(q1s)
            # q1s: [n_seeds, 3, 5],  q2s: [n_seeds, 7, 4]

            q1_np = np.array(q1s)
            q2_np = np.array(q2s)
            agents = [(q1_np[s], q2_np[s, :6], np.array(res_all[s]),
                       np.zeros(n_episode))
                      for s in range(n_seeds)]

            rng, k_xp = jax.random.split(rng)
            XPs = np.array(eval_xp_matrix(
                k_xp, jnp.array(q1_np), jnp.array(q2_np), n_trials,
                1.0, 0.5, 0.01, -5.0, signal_penalty))

            title = f"SP-JAX  {tag}"
            plot_q_values(agents, save_dir=save_dir, filename="q_values.png",  title=title)
            plot_xp_matrix(XPs,   save_dir=save_dir, filename="xp_matrix.png", title=title)
            print(f"  Saved to {save_dir}/")
