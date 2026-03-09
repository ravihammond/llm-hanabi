import jax
import jax.numpy as jnp

from q_learning_jax import (
    Q1_SHAPE, Q2_SHAPE, NUM_ANIMALS,
    SIGNAL_OFFSET, P1_BARRIER_ACTION, P1_BAIL_ACTION, P2_BAIL_ACTION,
    SIGNAL_1_ACTION,
)


def compute_exact_belief(q1, T, p_ticket=0.0, bias=0.0):
    """
    Analytically compute belief[o2, animal] = P(animal | o2).

    q1 : [6, 5]  P1 Q-values  (has_lottery * NUM_ANIMALS + state, action)
    Returns [7, 3] — posterior P(animal | o2) for each P2 observation.
    """
    pi1 = jax.nn.softmax(q1 / T, axis=1)   # [6, 5]

    p_has_lottery = jnp.array([1.0 - p_ticket, p_ticket])
    p_animal      = jnp.ones(NUM_ANIMALS) / NUM_ANIMALS

    # joint[o2, animal] = P(o2, animal), marginalising over has_lottery and a1
    joint = jnp.zeros((2 * NUM_ANIMALS + 1, NUM_ANIMALS))

    for has_lottery in range(2):
        for animal in range(NUM_ANIMALS):
            hidden = has_lottery * NUM_ANIMALS + animal
            for a1 in range(Q1_SHAPE[1]):
                prob = p_has_lottery[has_lottery] * p_animal[animal] * pi1[hidden, a1]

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

    p_o2   = joint.sum(axis=1, keepdims=True)                # [7, 1]
    belief = joint / (p_o2 + 1e-10)                          # [7, 3]
    return belief


def compute_exact_q(q1_prev, T, p_ticket, bias,
                    bail_p1, bail_p2, reveal_reward, p_lottery, r_lottery):
    """
    Exact one-step OBL Q-value update.

      1. Derive belief = P(animal | o2) from q1_prev.
      2. Q2[o2, a2] = E_{animal ~ belief[o2]}[R_p2(a2, animal)]
      3. pi2 = softmax(Q2 / T)
      4. Q1[hidden, a1] = r_immediate + E_{o2 | a1, hidden}[V2(o2)]

    Returns Q1 [6, 5], Q2 [7, 4].
    """
    belief = compute_exact_belief(q1_prev, T, p_ticket=p_ticket, bias=bias)  # [7, 3]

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
    V2  = jnp.sum(pi2 * Q2, axis=1)        # [7]  expected value under pi2

    # ── Q1 ────────────────────────────────────────────────────────────────────
    Q1 = jnp.zeros(Q1_SHAPE)
    for has_lottery in range(2):
        for animal in range(NUM_ANIMALS):
            hidden = has_lottery * NUM_ANIMALS + animal
            for a1 in range(Q1_SHAPE[1]):
                if a1 < NUM_ANIMALS:
                    o2      = a1 + SIGNAL_OFFSET
                    r_lotto = (p_lottery * r_lottery
                               if (a1 == SIGNAL_1_ACTION and has_lottery == 1) else 0.0)
                    if animal == 1:   # dog: bias
                        ev2 = (1.0 - bias) * float(V2[o2]) + bias * float(V2[SIGNAL_OFFSET])
                    else:
                        ev2 = float(V2[o2])
                    Q1 = Q1.at[hidden, a1].set(r_lotto + ev2)
                elif a1 == P1_BARRIER_ACTION:
                    Q1 = Q1.at[hidden, a1].set(reveal_reward + float(V2[animal]))
                else:   # P1_BAIL_ACTION
                    Q1 = Q1.at[hidden, a1].set(bail_p1)

    return Q1, Q2
