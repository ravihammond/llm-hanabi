"""Exact value hierarchies for the retained animal lottery example."""

import jax.numpy as jnp
import numpy as np
import os

from rl.toy_examples.cat_dog_rabbit_lottery.q_learning_jax import eval_xp_matrix, Q1_SHAPE, Q2_SHAPE
from rl.toy_examples.cat_dog_rabbit_lottery.q_learning_jax_exact import compute_exact_q
from rl.toy_examples.cat_dog_rabbit_lottery.q_learning import plot_q_values, plot_policy, plot_xp_matrix


def exact_obl(n_levels, T, bail_p1, bail_p2, bias, reveal_reward,
              p_lottery, r_lottery, p_ticket):
    """Build exact OBL levels starting from zero action values.

    Args:
        n_levels: Number of hierarchy updates after the initial level.
        T: Temperature divisor applied to values before softmax.
        bail_p1: Reward when player one bails out.
        bail_p2: Reward when player two bails out.
        bias: Probability that a dog signal is replaced with signal zero.
        reveal_reward: Reward assigned when player one reveals the animal.
        p_lottery: Probability that a ticket triggers the signal-one lottery bonus.
        r_lottery: Joint reward bonus when the lottery fires.
        p_ticket: Probability that player one receives a lottery ticket.

    Returns:
        Stacked Q-tables of shapes [n_levels + 1, 6, 5] and [n_levels + 1, 7, 4].
    """

    # Keep the zero-value level before appending each exact successor.
    Q1 = jnp.zeros(Q1_SHAPE)
    Q2 = jnp.zeros(Q2_SHAPE)

    Q1s = [Q1]
    Q2s = [Q2]

    for _ in range(n_levels):
        Q1, Q2 = compute_exact_q(
            Q1, T,
            p_ticket=p_ticket, bias=bias,
            bail_p1=bail_p1, bail_p2=bail_p2,
            reveal_reward=reveal_reward,
            p_lottery=p_lottery, r_lottery=r_lottery)
        Q1s.append(Q1)
        Q2s.append(Q2)

    return jnp.stack(Q1s), jnp.stack(Q2s)


if __name__ == "__main__":
    import jax.random as jr

    rng      = jr.PRNGKey(0)
    n_levels = 5
    n_trials = 200
    T        = 1.0

    configs = [
        dict(p_lottery=1.0, r_lottery=100.0, p_ticket=0.30,
             bail_p1=1.0, bail_p2=1.0, bias=0.01, reveal_reward=-8.0),
    ]

    for cfg in configs:
        tag = (f"exact_rev{cfg['reveal_reward']}_abail{cfg['bail_p1']}"
               f"_bbail{cfg['bail_p2']}_plot{cfg['p_lottery']}"
               f"_rlot{cfg['r_lottery']}_ptick{cfg['p_ticket']}")
        results_dir = os.path.join("./results/exact_obl", tag)
        os.makedirs(results_dir, exist_ok=True)
        print(f"\n=== {tag} ===")

        Q1s, Q2s = exact_obl(
            n_levels=n_levels, T=T,
            bail_p1=cfg['bail_p1'], bail_p2=cfg['bail_p2'],
            bias=cfg['bias'], reveal_reward=cfg['reveal_reward'],
            p_lottery=cfg['p_lottery'], r_lottery=cfg['r_lottery'],
            p_ticket=cfg['p_ticket'])

        for level in range(n_levels + 1):
            level_dir = os.path.join(results_dir, f"level_{level}")
            q1_l = np.array(Q1s[level])   # [6, 5]
            q2_l = np.array(Q2s[level])   # [7, 4]

            agents = [(q1_l, q2_l[:6], np.zeros(1), np.zeros(1))]

            rng, k_xp = jr.split(rng)
            XPs = np.array(eval_xp_matrix(
                k_xp,
                jnp.array(q1_l[None]), jnp.array(q2_l[None]), n_trials,
                cfg['bail_p1'], cfg['bail_p2'], cfg['bias'],
                cfg['p_lottery'], cfg['r_lottery'], cfg['p_ticket'],
                cfg['reveal_reward']))

            title = f"Exact OBL  level={level}  {tag}"
            plot_q_values(agents, save_dir=level_dir, filename="q_values.png", title=title)
            plot_policy(agents,   save_dir=level_dir, filename="policy.png",   title=title)
            plot_xp_matrix(XPs,   save_dir=level_dir, filename="xp_matrix.png", title=title)
            print(f"  Level {level} saved to {level_dir}/")
