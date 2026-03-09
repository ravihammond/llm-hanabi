import jax
import jax.numpy as jnp
import numpy as np
import os

from q_learning import plot_q_values, plot_policy, plot_xp_matrix  # reuse numpy plotting

# ── Game constants ────────────────────────────────────────────────────────────
# P1: obs = has_lottery * NUM_ANIMALS + state  (0..5)
#     actions: [Sig0|Sig1|Sig2|Show|Bail]
# P2: obs = [Cat(show)|Dog(show)|Rab(show)|Sig0|Sig1|Sig2|Dummy]
#     actions: [Cat|Dog|Rab|Bail]
# P2 does NOT observe the lottery ticket.
NUM_ANIMALS       = 3
NUM_P1_OBS        = 2 * NUM_ANIMALS   # 6
P1_BARRIER_ACTION = 3                 # show
P1_BAIL_ACTION    = 4
SIGNAL_1_ACTION   = 1                 # lottery trigger
P2_BAIL_ACTION    = 3
SIGNAL_OFFSET     = 3                 # P2 signal obs start at 3
O2_DUMMY          = 6                 # dummy row — never trained, always safe to index
Q1_SHAPE          = (NUM_P1_OBS, NUM_ANIMALS + 2)   # (6, 5)
Q2_SHAPE          = (2 * NUM_ANIMALS + 1, NUM_ANIMALS + 1)  # (7, 4); row 6 = dummy


def get_action(key, q, T, epsilon):
    """Epsilon-greedy with softmax policy (temperature T)."""
    k_eps, k_rand, k_pol = jax.random.split(key, 3)
    rand_a   = jax.random.randint(k_rand, (), 0, q.shape[0])
    pol_a    = jax.random.categorical(k_pol, T * q)
    use_rand = jax.random.uniform(k_eps) < epsilon
    return jnp.where(use_rand, rand_a, pol_a).astype(jnp.int32)


def play_game(key, q1, q2, T, epsilon, step_size,
              bail_p1, bail_p2, bias, train1, train2,
              belief, p_lottery, r_lottery, p_ticket, reveal_reward):
    """
    One episode of cat_dog_rabbit_lottery.

    Returns (q1, q2, r, o2, state, has_lottery).

    Lottery mechanic (all in JAX, no Python branches):
      If a1==Sig1 and has_lottery==1 → flip coin with p_lottery:
        fire  → r_lottery bonus added; game continues, P2 still observes signal and guesses.
        ~fire → game continues normally (signal goes through).

    belief : [7, 6] float  — distribution over (has_lottery*NUM_ANIMALS+state)
                             for each P2 obs.  Pass None for SP.
    train1/2 : float  — 0.0 → no Q update.
    """
    k_state, k_ticket, k_a1, k_lottery, k_bias, k_a2, k_fict = \
        jax.random.split(key, 7)

    state       = jax.random.randint(k_state, (), 0, NUM_ANIMALS)
    has_lottery = (jax.random.uniform(k_ticket) < p_ticket).astype(jnp.int32)
    obs1        = has_lottery * NUM_ANIMALS + state   # P1 Q-table row [0..5]
    q1_row      = q1[obs1]                            # [5]

    # ── P1 action ─────────────────────────────────────────────────────────────
    a1           = get_action(k_a1, q1_row, T, epsilon * train1)
    p1_signal    = a1 < NUM_ANIMALS
    p1_show      = a1 == P1_BARRIER_ACTION
    p1_bail      = a1 == P1_BAIL_ACTION
    p1_sig1      = a1 == SIGNAL_1_ACTION

    # ── Lottery fire ──────────────────────────────────────────────────────────
    lottery_fire = p1_sig1 & (has_lottery == 1) & \
                   (jax.random.uniform(k_lottery) < p_lottery)

    # ── P2 observation ────────────────────────────────────────────────────────
    bias_flip  = (jax.random.uniform(k_bias) < bias) & (state == 1)
    o2_sig     = jnp.where(bias_flip, SIGNAL_OFFSET, a1 + SIGNAL_OFFSET)
    o2_normal  = jnp.where(p1_signal, o2_sig,
                 jnp.where(p1_show,   state, O2_DUMMY))
    # lottery fires but game continues: P2 still observes signal and guesses
    o2 = o2_normal.astype(jnp.int32)

    # ── Reward base (before P2 guess): lottery bonus is joint ─────────────────
    r_pre = jnp.where(lottery_fire, r_lottery, 0.0) \
          + jnp.where(p1_bail, bail_p1,
            jnp.where(p1_show, reveal_reward, 0.0))

    # ── P2 acts unless P1 bails ───────────────────────────────────────────────
    p2_acts = ~p1_bail

    q2_row  = q2[o2]
    a2      = get_action(k_a2, q2_row, T, epsilon * train2)
    p2_bail = a2 == P2_BAIL_ACTION
    r_p2    = jnp.where(p2_bail, bail_p2,
              jnp.where(a2 == state, 10.0, -10.0))
    r       = r_pre + jnp.where(p2_acts, r_p2, 0.0)

    # ── OBL fictitious reward ─────────────────────────────────────────────────
    if belief is not None:
        # belief[o2]: [6] distribution over has_lottery*NUM_ANIMALS+state
        hidden_fict = jax.random.categorical(k_fict, jnp.log(belief[o2] + 1e-10))
        state_fict  = hidden_fict % NUM_ANIMALS
        r_fic_obl   = r_pre + jnp.where(p2_bail, bail_p2,
                      jnp.where(a2 == state_fict, 10.0, -10.0))
        r_fic = jnp.where(p2_acts, r_fic_obl, r)
    else:
        r_fic = r

    # ── Q updates ─────────────────────────────────────────────────────────────
    q1 = q1.at[obs1, a1].add(train1 * step_size * (r - q1_row[a1]))
    q2 = q2.at[o2, a2].add(
        train2 * jnp.where(p2_acts, 1.0, 0.0) * step_size * (r_fic - q2_row[a2]))

    return q1, q2, r, o2, state, has_lottery


def train_loop(key, q1_init, q2_init, n_episode, T, epsilon, step_size,
               bail_p1, bail_p2, bias, train1, train2,
               belief, p_lottery, r_lottery, p_ticket, reveal_reward):
    """Train via lax.scan. Returns (q1, q2, rewards[n_episode])."""
    keys  = jax.random.split(key, n_episode)
    steps = jnp.arange(n_episode, dtype=jnp.float32)

    def body(carry, xs):
        q1, q2 = carry
        k, i   = xs
        eps    = epsilon * (1.0 - i / n_episode)
        q1, q2, r, _, _, _ = play_game(
            k, q1, q2, T, eps, step_size,
            bail_p1, bail_p2, bias, train1, train2,
            belief, p_lottery, r_lottery, p_ticket, reveal_reward)
        return (q1, q2), r

    (q1, q2), rewards = jax.lax.scan(body, (q1_init, q2_init), (keys, steps))
    return q1, q2, rewards


def eval_episode(key, q1, q2, bail_p1, bail_p2, bias,
                 p_lottery, r_lottery, p_ticket, reveal_reward):
    """Single greedy eval episode (no training). Returns scalar reward."""
    _, _, r, _, _, _ = play_game(
        key, q1, q2, T=10.0, epsilon=0.0, step_size=0.0,
        bail_p1=bail_p1, bail_p2=bail_p2, bias=bias,
        train1=0.0, train2=0.0,
        belief=None,
        p_lottery=p_lottery, r_lottery=r_lottery,
        p_ticket=p_ticket, reveal_reward=reveal_reward)
    return r


def eval_xp_matrix(key, q1s, q2s, n_trials,
                   bail_p1, bail_p2, bias, p_lottery, r_lottery, p_ticket,
                   reveal_reward):
    """
    Cross-play matrix via vmap.
    q1s: [n, 6, 5],  q2s: [n, 7, 4].  Returns XP: [n, n].
    """
    n    = q1s.shape[0]
    keys = jax.random.split(key, n * n * n_trials).reshape(n, n, n_trials, 2)

    def eval_pair(q1_i, q2_j, pair_keys):
        rs = jax.vmap(lambda k: eval_episode(
            k, q1_i, q2_j, bail_p1, bail_p2, bias,
            p_lottery, r_lottery, p_ticket, reveal_reward))(pair_keys)
        return jnp.mean(rs)

    eval_j  = jax.vmap(eval_pair, in_axes=(None, 0, 0))
    eval_ij = jax.vmap(lambda q1_i, keys_i: eval_j(q1_i, q2s, keys_i),
                       in_axes=(0, 0))
    return eval_ij(q1s, keys)   # [n, n]


if __name__ == "__main__":
    import functools
    rng      = jax.random.PRNGKey(0)
    n_seeds  = 3
    n_trials = 100
    n_episode = 10000
    results_dir = "./results/q_learning_jax"
    os.makedirs(results_dir, exist_ok=True)

    configs = [
        dict(p_lottery=1.0, r_lottery=100.0,  p_ticket=0.01,
             bail_p1=1.0, bail_p2=1.0, bias=0.01, reveal_reward=-8.0),
        # dict(p_lottery=0.5, r_lottery=15.0, p_ticket=0.5,
        #      bail_p1=1.0, bail_p2=0.5, bias=0.01, reveal_reward=-5.0),
        # dict(p_lottery=0.9, r_lottery=5.0,  p_ticket=0.5,
        #      bail_p1=1.0, bail_p2=0.5, bias=0.01, reveal_reward=-5.0),
    ]

    for cfg in configs:
        tag = (f"plot{cfg['p_lottery']}_rlot{cfg['r_lottery']}"
               f"_ptick{cfg['p_ticket']}")
        save_dir = os.path.join(results_dir, tag)
        print(f"Training: {tag}")

        rng, k = jax.random.split(rng)
        seed_keys = jax.random.split(k, n_seeds)

        _train = functools.partial(
            train_loop,
            q1_init=jnp.full(Q1_SHAPE, 10.0),
            q2_init=jnp.full(Q2_SHAPE, 10.0),
            n_episode=n_episode, T=1.0, epsilon=0.3, step_size=0.1,
            bail_p1=cfg['bail_p1'], bail_p2=cfg['bail_p2'], bias=cfg['bias'],
            train1=1.0, train2=1.0, belief=None,
            p_lottery=cfg['p_lottery'], r_lottery=cfg['r_lottery'],
            p_ticket=cfg['p_ticket'], reveal_reward=cfg['reveal_reward'])

        q1s, q2s, res_all = jax.jit(jax.vmap(_train))(seed_keys)
        jax.block_until_ready(q1s)
        # q1s: [n_seeds, 6, 5],  q2s: [n_seeds, 7, 4]

        q1_np = np.array(q1s)
        q2_np = np.array(q2s)
        agents = [(q1_np[s], q2_np[s, :6], np.array(res_all[s]),
                   np.zeros(n_episode))
                  for s in range(n_seeds)]

        rng, k_xp = jax.random.split(rng)
        XPs = np.array(eval_xp_matrix(
            k_xp, jnp.array(q1_np), jnp.array(q2_np), n_trials,
            cfg['bail_p1'], cfg['bail_p2'], cfg['bias'],
            cfg['p_lottery'], cfg['r_lottery'], cfg['p_ticket'],
            cfg['reveal_reward']))

        title = f"SP-JAX  {tag}"
        plot_q_values(agents, save_dir=save_dir, filename="q_values.png",  title=title)
        plot_policy(agents,   save_dir=save_dir, filename="policy.png",    title=title)
        plot_xp_matrix(XPs,   save_dir=save_dir, filename="xp_matrix.png", title=title)
        print(f"  Saved to {save_dir}/")
