"""Retained cat/dog/rabbit q learning jax exact example."""

import jax
import jax.numpy as jnp
import numpy as np
import os

from rl.toy_examples.cat_dog_rabbit.q_learning_jax import (
    eval_xp_matrix,
    Q1_SHAPE, Q2_SHAPE, NUM_ANIMALS,
    SIGNAL_OFFSET, P1_BARRIER_ACTION, P1_BAIL_ACTION, P2_BAIL_ACTION,
)
from rl.toy_examples.cat_dog_rabbit.q_learning import plot_q_values, plot_xp_matrix

_SIGNAL_1 = 1   # action index for Sig1 (lottery trigger / convention signal)


def compute_exact_belief(q1, T, bias=0.0, conv_aware=False):
    """Compute the animal posterior for every second-player observation.

    Args:
        q1: First player Q table, indexed by hidden animal and action.
        T: Temperature divisor for the action logits.
        bias: Probability of replacing a dog signal with signal zero.
        conv_aware: Convention override for the inferred belief.

    Returns:
        Posterior array of shape [7, 3], including the unused dummy row.
    """

    # Marginalize the first player actions into joint observation/animal probabilities.
    pi1      = jax.nn.softmax(q1 / T, axis=1)   # [3, 5]
    p_animal = jnp.ones(NUM_ANIMALS) / NUM_ANIMALS

    # joint[o2, animal] = P(o2, animal), marginalising over a1
    joint = jnp.zeros((2 * NUM_ANIMALS + 1, NUM_ANIMALS))

    for animal in range(NUM_ANIMALS):
        for a1 in range(Q1_SHAPE[1]):
            prob = p_animal[animal] * pi1[animal, a1]

            if a1 < NUM_ANIMALS:                          # signal
                o2 = a1 + SIGNAL_OFFSET
                if animal == 1:                           # dog: bias may flip to Sig0
                    joint = joint.at[o2,            animal].add(prob * (1.0 - bias))
                    joint = joint.at[SIGNAL_OFFSET, animal].add(prob * bias)
                else:
                    joint = joint.at[o2, animal].add(prob)
            elif a1 == P1_BARRIER_ACTION:                 # show
                joint = joint.at[animal, animal].add(prob)
            # bail: P2 does not act, excluded from belief

    p_o2   = joint.sum(axis=1, keepdims=True)            # [7, 1]
    belief = joint / (p_o2 + 1e-10)                      # [7, 3]

    if conv_aware:
        # Sig1 obs (o2 = SIGNAL_OFFSET + 1 = 4) -> always dog
        belief = belief.at[SIGNAL_OFFSET + _SIGNAL_1].set(jnp.array([0., 1., 0.]))

    return belief


def compute_exact_q(q1_prev, T, bias, bail_p1, bail_p2, reveal_reward,
                    r_mix=0.0, use_conv=False, signal_penalty=0.0,
                    conv_aware=False):
    """Compute one exact belief-based response for both Q tables.

    Args:
        q1_prev: First player Q table from the preceding belief level.
        T: Temperature divisor for the action logits.
        bias: Probability of replacing a dog signal with signal zero.
        bail_p1: Reward when the first player bails out.
        bail_p2: Reward when the second player bails out.
        reveal_reward: Reward added when the first player reveals the animal.
        r_mix: Signed convention reward added to the task reward.
        use_conv: Whether to apply the dog-signal convention reward.
        signal_penalty: Reward adjustment for signalling when the animal is dog.
        conv_aware: Convention override for the inferred belief.

    Returns:
        First-player [3, 5] and second-player [7, 4] Q tables.
    """

    # Build the belief first, then value Bob's responses before Alice's actions.
    belief = compute_exact_belief(q1_prev, T, bias=bias,
                                  conv_aware=conv_aware)  # [7, 3]

    # ── Q2 ────────────────────────────────────────────────────────────────────
    Q2 = jnp.zeros(Q2_SHAPE)
    for o2 in range(2 * NUM_ANIMALS + 1):
        for a2 in range(NUM_ANIMALS + 1):
            if a2 == P2_BAIL_ACTION:
                Q2 = Q2.at[o2, a2].set(bail_p2)
            else:
                val = sum(float(belief[o2, animal]) * (10.0 if a2 == animal else -10.0)
                          for animal in range(NUM_ANIMALS))
                Q2 = Q2.at[o2, a2].set(val)

    pi2 = jax.nn.softmax(Q2 / T, axis=1)   # [7, 4]

    # V2_true[o2, animal] = E_{a2 ~ pi2[o2]}[R_true(a2, actual_animal)]
    # P1 knows the true animal, so uses true reward not the belief-averaged Q2.
    V2_true = np.zeros((2 * NUM_ANIMALS + 1, NUM_ANIMALS))
    for o2 in range(2 * NUM_ANIMALS + 1):
        for animal in range(NUM_ANIMALS):
            V2_true[o2, animal] = sum(
                float(pi2[o2, a2]) * (bail_p2 if a2 == P2_BAIL_ACTION
                                      else 10.0 if a2 == animal else -10.0)
                for a2 in range(NUM_ANIMALS + 1))

    # ── Q1 ────────────────────────────────────────────────────────────────────
    Q1 = jnp.zeros(Q1_SHAPE)
    for animal in range(NUM_ANIMALS):
        for a1 in range(Q1_SHAPE[1]):
            if a1 < NUM_ANIMALS:                          # signal
                o2 = a1 + SIGNAL_OFFSET
                if animal == 1:                           # dog: bias
                    ev2 = ((1.0 - bias) * V2_true[o2, animal]
                           + bias * V2_true[SIGNAL_OFFSET, animal])
                else:
                    ev2 = V2_true[o2, animal]

                # Reward shaping (mirrors play_game r_conv_sp + r_conv_mix)
                r_sp = signal_penalty if animal == 1 else 0.0
                r_rm = 0.0
                if use_conv and a1 == _SIGNAL_1:
                    if animal == 1 and r_mix > 0:
                        r_rm = r_mix
                    elif animal != 1 and r_mix < 0:
                        r_rm = r_mix

                Q1 = Q1.at[animal, a1].set(ev2 + r_sp + r_rm)
            elif a1 == P1_BARRIER_ACTION:                 # show
                Q1 = Q1.at[animal, a1].set(reveal_reward + V2_true[animal, animal])
            else:                                         # bail
                Q1 = Q1.at[animal, a1].set(bail_p1)

    return Q1, Q2


if __name__ == "__main__":
    import jax.random as jr

    rng            = jr.PRNGKey(0)
    n_iters        = 20      # best-response iterations until convergence
    n_trials       = 200
    T              = 1.0
    bail_p1        = 1.0
    bail_p2        = 1.0
    bias           = 0.0
    reveal_reward  = -8.0
    signal_penalty = 0.0
    results_dir    = "./results/sp_exact"
    os.makedirs(results_dir, exist_ok=True)

    conv_values  = [False, True]
    r_mix_values = [0.0, 5.0, 10.0]

    for use_conv in conv_values:
        sweep = r_mix_values if use_conv else [0.0]
        for r_mix in sweep:
            cv_str = "_cv" if use_conv else ""
            rm_str = f"_rm{r_mix:.1f}"
            tag    = f"sp{cv_str}{rm_str}"
            save_dir = os.path.join(results_dir, tag)
            print(f"\nRunning: {tag}")

            Q1 = jnp.zeros(Q1_SHAPE)
            Q2 = jnp.zeros(Q2_SHAPE)
            for _ in range(n_iters):
                Q1, Q2 = compute_exact_q(
                    Q1, T, bias=bias,
                    bail_p1=bail_p1, bail_p2=bail_p2,
                    reveal_reward=reveal_reward,
                    r_mix=r_mix, use_conv=use_conv,
                    signal_penalty=signal_penalty)

            q1_np = np.array(Q1)
            q2_np = np.array(Q2)
            agents = [(q1_np, q2_np[:6], np.zeros(1), np.zeros(1))]

            rng, k_xp = jr.split(rng)
            XPs = np.array(eval_xp_matrix(
                k_xp,
                jnp.array(Q1[None]), jnp.array(Q2[None]), n_trials,
                bail_p1, bail_p2, bias, reveal_reward, signal_penalty))

            title = f"SP-Exact  {tag}"
            plot_q_values(agents, save_dir=save_dir, filename="q_values.png",  title=title)
            plot_xp_matrix(XPs,   save_dir=save_dir, filename="xp_matrix.png", title=title)
            print(f"  Saved to {save_dir}/")
