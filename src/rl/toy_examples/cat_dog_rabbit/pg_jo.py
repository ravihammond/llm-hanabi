"""Retained cat/dog/rabbit pg jo example."""

import os
import numpy as np
import jax
import jax.numpy as jnp
import time
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Alice obs: cat(0), dog(1), rabbit(2)
# Alice actions per obs: sig0, sig1, sig2, show, bail  (5 each → 15 total)
# Bob obs: cat(show)=0, dog(show)=1, rabbit(show)=2, sig0=3, sig1=4, sig2=5
# Bob actions per obs: guess_cat, guess_dog, guess_rab, bail  (4 each → 24 total)
# Total: 39 action dimensions
#
# Convention "dog-signal-2": dog → sig1
#   r_mix > 0: Alice gets +r_mix when state=dog and she sends sig1
#   r_mix < 0: Alice gets  r_mix when state≠dog and she sends sig1

actions = [
    # Alice obs=cat (0-4)
    "A_cat_sig0", "A_cat_sig1", "A_cat_sig2", "A_cat_show", "A_cat_bail",
    # Alice obs=dog (5-9)
    "A_dog_sig0", "A_dog_sig1", "A_dog_sig2", "A_dog_show", "A_dog_bail",
    # Alice obs=rabbit (10-14)
    "A_rab_sig0", "A_rab_sig1", "A_rab_sig2", "A_rab_show", "A_rab_bail",
    # Bob obs=cat(show) (15-18)
    "B_catshow_cat", "B_catshow_dog", "B_catshow_rab", "B_catshow_bail",
    # Bob obs=dog(show) (19-22)
    "B_dogshow_cat", "B_dogshow_dog", "B_dogshow_rab", "B_dogshow_bail",
    # Bob obs=rabbit(show) (23-26)
    "B_rabshow_cat", "B_rabshow_dog", "B_rabshow_rab", "B_rabshow_bail",
    # Bob obs=sig0 (27-30)
    "B_sig0_cat", "B_sig0_dog", "B_sig0_rab", "B_sig0_bail",
    # Bob obs=sig1 (31-34)
    "B_sig1_cat", "B_sig1_dog", "B_sig1_rab", "B_sig1_bail",
    # Bob obs=sig2 (35-38)
    "B_sig2_cat", "B_sig2_dog", "B_sig2_rab", "B_sig2_bail",
]

action_ids = {actions[i]: i for i in range(len(actions))}

action_spaces = [
    ["A_cat_sig0", "A_cat_sig1", "A_cat_sig2", "A_cat_show", "A_cat_bail"],
    ["A_dog_sig0", "A_dog_sig1", "A_dog_sig2", "A_dog_show", "A_dog_bail"],
    ["A_rab_sig0", "A_rab_sig1", "A_rab_sig2", "A_rab_show", "A_rab_bail"],
    ["B_catshow_cat", "B_catshow_dog", "B_catshow_rab", "B_catshow_bail"],
    ["B_dogshow_cat", "B_dogshow_dog", "B_dogshow_rab", "B_dogshow_bail"],
    ["B_rabshow_cat", "B_rabshow_dog", "B_rabshow_rab", "B_rabshow_bail"],
    ["B_sig0_cat", "B_sig0_dog", "B_sig0_rab", "B_sig0_bail"],
    ["B_sig1_cat", "B_sig1_dog", "B_sig1_rab", "B_sig1_bail"],
    ["B_sig2_cat", "B_sig2_dog", "B_sig2_rab", "B_sig2_bail"],
]


def softmax(q, T=1):
    """Normalize the action logits into a probability distribution.

    Args:
        q: Action values or logits for the policy being normalized.
        T: Divisor applied to the shifted logits.

    Returns:
        Action probabilities with the same shape as the input.
    """

    # Shift the logits before exponentiating, then normalize their weights.
    q = q - jnp.max(q, axis=-1)[..., None]
    p = jnp.exp(q / T)
    return p / jnp.sum(p, axis=-1)[..., None]


def greedy(q):
    """Identify all maximizing actions along the final axis.

    Args:
        q: Action values or logits for the policy being normalized.

    Returns:
        Boolean mask marking every action tied for the maximum.
    """

    # Keep ties so the caller retains the example's original greedy-policy rule.
    return (q == jnp.max(q, axis=-1)[..., None])


def greedy_logits_from_logits(logits):
    """Sharpen each observation's logits to its maximizing actions.

    Args:
        logits: Policy logits in the example's established action ordering.

    Returns:
        Concatenated logits with value twenty at each maximizing action.
    """

    # Split by observation so each action set gets its own greedy choice.
    ids = [0, 5, 10, 15, 19, 23, 27, 31, 35, 39]
    greedy_logits = 20 * jnp.concatenate(
        [greedy(logits[..., ids[i-1]:ids[i]]) for i in range(1, 10)], axis=-1
    )
    return greedy_logits


def pi_from_logits(logits):
    """Normalize each observation's action slice independently.

    Args:
        logits: Policy logits in the example's established action ordering.

    Returns:
        Concatenated action probabilities in the original action ordering.
    """

    # Split by observation before normalizing and joining the probability slices.
    ids = [0, 5, 10, 15, 19, 23, 27, 31, 35, 39]
    pi = jnp.concatenate(
        [softmax(logits[..., ids[i-1]:ids[i]]) for i in range(1, 10)], axis=-1
    )
    return pi


def J(logits, reveal_reward, alice_bail_reward, bob_bail_reward, r_mix=0.0):
    """Compute the expected task return for the joint policy.

    Args:
        logits: Policy logits in the example's established action ordering.
        reveal_reward: Reward added when the first player reveals the animal.
        alice_bail_reward: Reward when Alice bails out.
        bob_bail_reward: Reward when Bob bails out.
        r_mix: Signed convention reward added to the task reward.

    Returns:
        Scalar expected return averaged over the hidden animals.
    """

    # Evaluate each player's policy before combining the possible episode rewards.
    p = pi_from_logits(logits)

    # Convention shaping rewards (JAX-differentiable via jnp.where)
    conv_dog    = jnp.where(r_mix > 0, r_mix, 0.0)   # reward for correct dog→sig1
    conv_notdog = jnp.where(r_mix < 0, r_mix, 0.0)   # penalty for wrong non-dog→sig1

    total = 0.0
    for state in range(3):  # 0=cat, 1=dog, 2=rabbit
        a_off = state * 5
        wrong = [j for j in range(3) if j != state]
        conv_sig1 = conv_dog if state == 1 else conv_notdog

        # Signals: sig0(0), sig1(1), sig2(2)
        for sig in range(3):
            b_off = 27 + sig * 4  # sig0→27, sig1→31, sig2→35
            q_bob = (
                10 * p[b_off + state]
                - 10 * p[b_off + wrong[0]]
                - 10 * p[b_off + wrong[1]]
                + bob_bail_reward * p[b_off + 3]
            )
            # Convention shaping applies only to sig1
            if sig == 1:
                q_bob = q_bob + conv_sig1
            total = total + p[a_off + sig] * q_bob

        # Show (reveal barrier): Bob sees true state
        b_off = 15 + state * 4  # catshow→15, dogshow→19, rabshow→23
        q_bob_show = (
            reveal_reward
            + 10 * p[b_off + state]
            - 10 * p[b_off + wrong[0]]
            - 10 * p[b_off + wrong[1]]
            + bob_bail_reward * p[b_off + 3]
        )
        total = total + p[a_off + 3] * q_bob_show

        # Bail
        total = total + p[a_off + 4] * alice_bail_reward

    return total / 3  # uniform prior P(state) = 1/3


def entropy(logits):
    """Compute the policy entropy used by this example.

    Args:
        logits: Policy logits in the example's established action ordering.

    Returns:
        Scalar entropy objective.
    """

    # Use the existing probability weighting to form the entropy objective.
    p = pi_from_logits(logits)

    total = 0.0
    for state in range(3):
        a_off = state * 5

        # Signals
        for sig in range(3):
            b_off = 27 + sig * 4
            h_alice = -p[a_off + sig] * jnp.log(p[a_off + sig] + 1e-10)
            h_bob = jax.lax.stop_gradient(p[a_off + sig]) * (
                - p[b_off + 0] * jnp.log(p[b_off + 0] + 1e-10)
                - p[b_off + 1] * jnp.log(p[b_off + 1] + 1e-10)
                - p[b_off + 2] * jnp.log(p[b_off + 2] + 1e-10)
                - p[b_off + 3] * jnp.log(p[b_off + 3] + 1e-10)
            )
            total = total + h_alice + h_bob

        # Show
        b_off = 15 + state * 4
        h_alice = -p[a_off + 3] * jnp.log(p[a_off + 3] + 1e-10)
        h_bob = jax.lax.stop_gradient(p[a_off + 3]) * (
            - p[b_off + 0] * jnp.log(p[b_off + 0] + 1e-10)
            - p[b_off + 1] * jnp.log(p[b_off + 1] + 1e-10)
            - p[b_off + 2] * jnp.log(p[b_off + 2] + 1e-10)
            - p[b_off + 3] * jnp.log(p[b_off + 3] + 1e-10)
        )
        total = total + h_alice + h_bob

        # Bail (no Bob step)
        total = total + (-p[a_off + 4] * jnp.log(p[a_off + 4] + 1e-10))

    return total / 3


def gradient_ascent_exact(rng, num_updates, batch_size, learning_rate, ent_coef,
                          random_init, anneal_learning_rate,
                          reveal_reward, alice_bail_reward, bob_bail_reward, r_mix):
    """Scan the exact return and entropy gradient updates.

    Args:
        rng: JAX random key for initialization or trajectory sampling.
        num_updates: Number of gradient-ascent updates in the scan.
        batch_size: Unused compatibility argument; exact updates do not sample a batch.
        learning_rate: Initial gradient-ascent step size.
        ent_coef: Weight of the policy entropy objective.
        random_init: Scale of the random initial policy logits.
        anneal_learning_rate: Multiplier controlling learning-rate decay per update.
        reveal_reward: Reward added when the first player reveals the animal.
        alice_bail_reward: Reward when Alice bails out.
        bob_bail_reward: Reward when Bob bails out.
        r_mix: Signed convention reward added to the task reward.

    Returns:
        Policy logits recorded after each update.
    """

    # Initialize the logits once, then carry the logits and step size through the scan.
    logits = random_init * jax.random.normal(rng, shape=(len(actions),))

    def update_step(carry, unused):
        """Advance one policy-gradient scan iteration.

        Args:
            carry: Policy logits and learning rate from the preceding update.
            unused: Unused scan input; the update reads its state from carry.

        Returns:
            Updated logits/learning-rate carry and the new logits.
        """

        # Unpack the previous state before computing this iteration's gradient.
        logits, lr = carry
        grad_fn         = jax.value_and_grad(lambda x: J(x, reveal_reward, alice_bail_reward, bob_bail_reward, r_mix))
        grad_fn_entropy = jax.value_and_grad(entropy)
        _, grad         = grad_fn(logits)
        _, grad_entropy = grad_fn_entropy(logits)
        new_logits = logits + lr * (grad + ent_coef * grad_entropy)
        new_lr = lr * (1 - anneal_learning_rate / num_updates)
        return (new_logits, new_lr), new_logits

    _, logits = jax.lax.scan(update_step, init=(logits, learning_rate), length=num_updates)
    return logits


def sample_trajectory(rng, logits, reveal_reward, alice_bail_reward, bob_bail_reward, r_mix):
    """Sample the two player decisions and their task returns.

    Args:
        rng: JAX random key for initialization or trajectory sampling.
        logits: Policy logits in the example's established action ordering.
        reveal_reward: Reward added when the first player reveals the animal.
        alice_bail_reward: Reward when Alice bails out.
        bob_bail_reward: Reward when Bob bails out.
        r_mix: Signed convention reward added to the task reward.

    Returns:
        Alice observation/action/return followed by Bob observation/action/return.
    """

    # Split keys in episode order as Alice observes and acts before Bob.
    rng, _rng = jax.random.split(rng)
    obs_alice = jax.random.randint(_rng, shape=(), minval=0, maxval=3)

    logits_alice = (
        logits[0:5]  * (obs_alice == 0)  # cat
        + logits[5:10]  * (obs_alice == 1)  # dog
        + logits[10:15] * (obs_alice == 2)  # rabbit
    )

    rng, _rng = jax.random.split(rng)
    action_alice = jax.random.categorical(_rng, logits_alice)

    # Convention "dog-signal-2" shaping
    is_sig1 = (action_alice == 1)
    is_dog  = (obs_alice == 1)
    r_conv = (
        jnp.where(r_mix > 0, r_mix, 0.0) * is_sig1 * is_dog
        + jnp.where(r_mix < 0, r_mix, 0.0) * is_sig1 * (obs_alice != 1)
    )

    r1 = reveal_reward * (action_alice == 3) + alice_bail_reward * (action_alice == 4) + r_conv

    # obs_bob:
    #   signal (action_alice < 3)  → 3 + action_alice  (sig0=3, sig1=4, sig2=5)
    #   show   (action_alice == 3) → obs_alice          (cat=0, dog=1, rabbit=2)
    #   bail   (action_alice == 4) → 6 (dummy)
    obs_bob = (
        (action_alice < 3) * (3 + action_alice)
        + (action_alice == 3) * obs_alice
        + (action_alice == 4) * 6
    )

    logits_bob = (
        logits[15:19] * (obs_bob == 0)  # cat(show)
        + logits[19:23] * (obs_bob == 1)  # dog(show)
        + logits[23:27] * (obs_bob == 2)  # rabbit(show)
        + logits[27:31] * (obs_bob == 3)  # sig0
        + logits[31:35] * (obs_bob == 4)  # sig1
        + logits[35:39] * (obs_bob == 5)  # sig2
    )

    rng, _rng = jax.random.split(rng)
    action_bob = jax.random.categorical(_rng, logits_bob)

    r2 = (action_alice != 4) * (
        10 * (action_bob == obs_alice)
        - 10 * (action_bob != obs_alice) * (action_bob < 3)
        + bob_bail_reward * (action_bob == 3)
    )

    return (obs_alice, action_alice, r1 + r2, obs_bob, action_bob, r2)


def compute_advantages(batch):
    """Compute observation baselines and action visit probabilities.

    Args:
        batch: Batched Alice/Bob observations, actions, and returns.

    Returns:
        Per-action advantages and empirical action visit probabilities.
    """

    # Accumulate action returns before subtracting each observation's baseline.
    (obs_alice, action_alice, Ra, obs_bob, action_bob, Rb) = batch

    advantages  = jnp.zeros(39)
    baseline    = jnp.zeros(39)
    visit_count = jnp.zeros(39)

    # Alice: 3 obs × 5 actions → indices [0, 15)
    for i in range(3):
        for j in range(5):
            advantages  = advantages.at[i*5 + j].set(jnp.sum(Ra * (obs_alice == i) * (action_alice == j)))
            visit_count = visit_count.at[i*5 + j].set(jnp.sum((obs_alice == i) * (action_alice == j)))
        baseline = baseline.at[i*5:i*5+5].set(
            jnp.sum(advantages[i*5:i*5+5]) / jnp.sum(visit_count[i*5:i*5+5] + 1e-10)
        )

    # Bob: 6 obs × 4 actions → indices [15, 39)
    for i in range(6):
        for j in range(4):
            advantages  = advantages.at[15 + i*4 + j].set(jnp.sum(Rb * (obs_bob == i) * (action_bob == j)))
            visit_count = visit_count.at[15 + i*4 + j].set(jnp.sum((obs_bob == i) * (action_bob == j)))
        baseline = baseline.at[15 + i*4:19 + i*4].set(
            jnp.sum(advantages[15 + i*4:19 + i*4]) / jnp.sum(visit_count[15 + i*4:19 + i*4] + 1e-10)
        )

    advantages = advantages / (visit_count + 1e-10) - baseline
    visit_prob = visit_count / len(obs_alice)

    return advantages, visit_prob


def gradient_ascent_emp(rng, num_updates, batch_size, learning_rate, ent_coef,
                        random_init, anneal_learning_rate,
                        reveal_reward, alice_bail_reward, bob_bail_reward, r_mix):
    """Scan sampled policy-gradient updates and record mean returns.

    Args:
        rng: JAX random key for initialization or trajectory sampling.
        num_updates: Number of gradient-ascent updates in the scan.
        batch_size: Number of sampled episodes per empirical policy update.
        learning_rate: Initial gradient-ascent step size.
        ent_coef: Weight of the policy entropy objective.
        random_init: Scale of the random initial policy logits.
        anneal_learning_rate: Multiplier controlling learning-rate decay per update.
        reveal_reward: Reward added when the first player reveals the animal.
        alice_bail_reward: Reward when Alice bails out.
        bob_bail_reward: Reward when Bob bails out.
        r_mix: Signed convention reward added to the task reward.

    Returns:
        Policy logits and batch mean returns recorded after each update.
    """

    # Initialize the logits once and preserve the random key in the scan state.
    logits = random_init * jax.random.normal(rng, shape=(len(actions),))

    def update_step(carry, unused):
        """Advance one policy-gradient scan iteration.

        Args:
            carry: Random key, policy logits, and learning rate from the preceding
                update.
            unused: Unused scan input; the update reads its state from carry.

        Returns:
            Updated key/logits/learning-rate carry and logits/mean-return record.
        """

        # Unpack the previous state before computing this iteration's gradient.
        rng, logits, lr = carry
        rng, _rng = jax.random.split(rng)
        _rng  = jax.random.split(_rng, batch_size)
        batch = jax.vmap(sample_trajectory, (0, None, None, None, None, None))(
            _rng, logits, reveal_reward, alice_bail_reward, bob_bail_reward, r_mix
        )

        advantages, visit_prob = compute_advantages(batch)

        def J_emp(logits):
            """Form the empirical policy objective with fixed advantage weights.

            Args:
                logits: Policy logits in the example's established action ordering.

            Returns:
                Scalar weighted log-probability objective.
            """

            # Hold the sampled advantage weights fixed while differentiating the policy.
            pi = pi_from_logits(logits)
            total_factor = visit_prob * (advantages - ent_coef * jnp.log(1e-10 + pi))
            total_factor = jax.lax.stop_gradient(total_factor)
            return jnp.sum(total_factor * jnp.log(1e-10 + pi))

        _, grad    = jax.value_and_grad(J_emp)(logits)
        new_logits = logits + lr * grad
        avg_return = np.mean(batch[2])
        new_lr     = lr * (1 - anneal_learning_rate / num_updates)
        return (rng, new_logits, new_lr), (new_logits, avg_return)

    (_, _, _), (logits, avg_return) = jax.lax.scan(
        update_step, init=(rng, logits, learning_rate), length=num_updates
    )
    return logits, avg_return


def plot_xp_matrix(logits, reveal_reward, alice_bail_reward, bob_bail_reward,
                   labels, save_path, greedy_evaluation=True):
    """Evaluate the final policies and save their cross-play score matrix.

    Args:
        logits: Policy logits with axes policy run, update, and action.
        reveal_reward: Reward added when the first player reveals the animal.
        alice_bail_reward: Reward when Alice bails out.
        bob_bail_reward: Reward when Bob bails out.
        labels: Labels grouping policy runs by entropy coefficient.
        save_path: Destination path for the cross-play figure.
        greedy_evaluation: Whether to sharpen each policy to its maximizing actions.

    Returns:
        None. The figure is saved at the caller's requested location.
    """

    # Pair the final Alice and Bob policies before drawing their expected returns.
    n = len(logits)
    k = n // len(labels)

    final_logits = logits[:, -1, :]
    final_logits = greedy_logits_from_logits(final_logits) if greedy_evaluation else final_logits

    xp_M = jnp.zeros((n, n))
    for i in range(n):  # Alice
        for j in range(n):  # Bob
            joint = final_logits[i].at[15:].set(final_logits[j][15:])
            xp_M  = xp_M.at[-i-1, j].set(J(joint, reveal_reward, alice_bail_reward, bob_bail_reward, r_mix=0.0))

    cmap = LinearSegmentedColormap.from_list("red_green", ["red", "yellow", "green"])
    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(xp_M, cmap=cmap, vmin=-10, vmax=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks((k-1)/2 + k * jnp.arange(len(labels)))
    ax.set_yticks((k-1)/2 + k * jnp.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels[::-1])
    ax.set_xlabel("Entropy Coefficient Bob")
    ax.set_ylabel("Entropy Coefficient Alice")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Figure saved to {save_path}")


def plot_policy_grid(pi, r_mix_values, ent_coefs, results_dir):
    """Save observation-specific policy curves for each reward and seed.

    Args:
        pi: Probabilities with axes reward, entropy coefficient, seed, and action.
        r_mix_values: Convention reward values indexing the policy grid.
        ent_coefs: Entropy coefficients shown on the plot axis.
        results_dir: Root directory for per-reward and per-seed policy figures.

    Returns:
        None. Figures are saved beneath results_dir.
    """

    # Group the action slices by observation before iterating over rewards and seeds.
    obs_groups = [
        (slice( 0,  5), ["Sig0","Sig1","Sig2","Show","Bail"], "Alice obs=Cat",     "alice_cat"),
        (slice( 5, 10), ["Sig0","Sig1","Sig2","Show","Bail"], "Alice obs=Dog",     "alice_dog"),
        (slice(10, 15), ["Sig0","Sig1","Sig2","Show","Bail"], "Alice obs=Rabbit",  "alice_rab"),
        (slice(15, 19), ["Cat","Dog","Rabbit","Bail"],         "Bob obs=Cat(show)", "bob_catshow"),
        (slice(19, 23), ["Cat","Dog","Rabbit","Bail"],         "Bob obs=Dog(show)", "bob_dogshow"),
        (slice(23, 27), ["Cat","Dog","Rabbit","Bail"],         "Bob obs=Rab(show)", "bob_rabshow"),
        (slice(27, 31), ["Cat","Dog","Rabbit","Bail"],         "Bob obs=Sig0",      "bob_sig0"),
        (slice(31, 35), ["Cat","Dog","Rabbit","Bail"],         "Bob obs=Sig1",      "bob_sig1"),
        (slice(35, 39), ["Cat","Dog","Rabbit","Bail"],         "Bob obs=Sig2",      "bob_sig2"),
    ]

    ent_labels = [f"{x:.1f}" for x in ent_coefs]
    n_seeds    = pi.shape[2]

    for rmix_i, r_mix in enumerate(r_mix_values):
        r_mix_str = f"{float(r_mix):+.0f}".replace("+", "p").replace("-", "m")

        for seed_i in range(n_seeds):
            sub_dir = os.path.join(results_dir, f"rmix_{r_mix_str}", f"seed_{seed_i}")
            os.makedirs(sub_dir, exist_ok=True)

            pi_slice_all = pi[rmix_i, :, seed_i, :]  # [n_ent, 39]

            for slc, action_labels, title, fname_base in obs_groups:
                pi_slice = pi_slice_all[:, slc]  # [n_ent, n_actions]

                fig, ax = plt.subplots(figsize=(6, 3.5))
                ax.plot(pi_slice)
                ax.set_ylim(0, 1)
                ax.set_xticks(range(len(ent_coefs)))
                ax.set_xticklabels(ent_labels, rotation=90, fontsize=6)
                ax.set_xlabel("ent_coef", fontsize=8)
                ax.set_ylabel("P(action)", fontsize=8)
                ax.legend(action_labels, fontsize=7)
                fig.suptitle(f"{title}   r_mix={float(r_mix):+.0f}  seed={seed_i}", fontsize=10)
                plt.tight_layout()
                plt.savefig(os.path.join(sub_dir, f"{fname_base}.png"), dpi=150, bbox_inches="tight")
                plt.close()

        print(f"Policy grids saved to {os.path.join(results_dir, f'rmix_{r_mix_str}')}/")


if __name__ == "__main__":
    rng = jax.random.PRNGKey(2)
    num_updates = int(1e5)
    batch_size  = int(1e3)
    learning_rate = 0.1
    random_init   = 0.1
    anneal_learning_rate = True

    # 3-D sweep: r_mix × ent_coef × seed
    ent_coefs    = jnp.concatenate([jnp.arange(3.0, 8.51, 0.2), jnp.array([40])])
    # r_mix_values = jnp.arange(-10.0, 0.5, 1.0)
    r_mix_values = jnp.arange(0.0, 10.5, 1.0)
    n_seeds = 2
    n_ent   = len(ent_coefs)
    n_rmix  = len(r_mix_values)

    # Flatten [n_rmix, n_ent, n_seeds] → 1-D for vmap
    all_r_mix = jnp.repeat(r_mix_values, n_ent * n_seeds)
    all_ent   = jnp.tile(jnp.repeat(ent_coefs, n_seeds), n_rmix)
    rngs = jax.random.split(rng, len(all_ent))

    vmap_axes = (0, None, None, None, 0, None, None, None, None, None, 0)

    game_configs = [
        # (reveal_reward, alice_bail_reward, bob_bail_reward)
        # (-5, 1, 0.5),
        # (-3, 1, 1.0),
        (-8, 1, 1.0),
    ]

    for reveal_reward, alice_bail_reward, bob_bail_reward in game_configs:
        game_tag    = f"rev{reveal_reward}_abail{alice_bail_reward}_bbail{bob_bail_reward}"
        results_dir = os.path.join("./results/pg_jo", game_tag)
        os.makedirs(results_dir, exist_ok=True)
        print(f"\n=== {game_tag} ===")

        # ── Exact gradient ascent ─────────────────────────────────────────────
        before = time.time()
        logits_exact = jax.vmap(gradient_ascent_exact, in_axes=vmap_axes)(
            rngs, num_updates, batch_size, learning_rate,
            all_ent, random_init, anneal_learning_rate,
            reveal_reward, alice_bail_reward, bob_bail_reward, all_r_mix,
        )
        jax.block_until_ready(logits_exact)
        print(f"Time for exact: {time.time() - before:.1f}s")
        # reshape → [n_rmix, n_ent, n_seeds, num_updates, 39]
        logits_exact = logits_exact.reshape(n_rmix, n_ent, n_seeds, num_updates, len(actions))

        # ── Empirical gradient ascent ─────────────────────────────────────────
        before = time.time()
        logits_emp_flat, _ = jax.vmap(gradient_ascent_emp, in_axes=vmap_axes)(
            rngs, num_updates, batch_size, learning_rate,
            all_ent, random_init, anneal_learning_rate,
            reveal_reward, alice_bail_reward, bob_bail_reward, all_r_mix,
        )
        jax.block_until_ready(logits_emp_flat)
        print(f"Time for emp:   {time.time() - before:.1f}s")
        # reshape → [n_rmix, n_ent, n_seeds, num_updates, 39]
        logits_emp = logits_emp_flat.reshape(n_rmix, n_ent, n_seeds, num_updates, len(actions))

        # ── Policy grids + XP matrices ────────────────────────────────────────
        labels_ent = [f"{x:.1f}" for x in ent_coefs]
        pi_emp = np.array(pi_from_logits(logits_emp[:, :, :, -1, :]))  # [n_rmix, n_ent, n_seeds, 39]

        plot_policy_grid(pi_emp, r_mix_values, ent_coefs, results_dir)

        for rmix_i, r_mix in enumerate(r_mix_values):
            r_mix_str = f"{float(r_mix):+.0f}".replace("+", "p").replace("-", "m")
            sub_dir   = os.path.join(results_dir, f"rmix_{r_mix_str}")
            os.makedirs(sub_dir, exist_ok=True)
            # flatten seeds into agent axis: [n_ent*n_seeds, num_updates, 39]
            plot_xp_matrix(
                logits_emp[rmix_i].reshape(n_ent * n_seeds, num_updates, len(actions)),
                reveal_reward, alice_bail_reward, bob_bail_reward,
                labels_ent,
                os.path.join(sub_dir, "XP_matrix_emp.png"),
            )
            plot_xp_matrix(
                logits_exact[rmix_i].reshape(n_ent * n_seeds, num_updates, len(actions)),
                reveal_reward, alice_bail_reward, bob_bail_reward,
                labels_ent,
                os.path.join(sub_dir, "XP_matrix_exact.png"),
            )

    # ── Print final policies for all r_mixes and ent_coefs ───────────────────
    # for rmix_i in range(n_rmix):
    #     print(f"\nFinal policies for r_mix={float(r_mix_values[rmix_i]):.0f}:")
    #     for i in range(n_ent):
    #         print(f"  ent_coef={float(ent_coefs[i]):.1f}:")
    #         print(f"    exact: {[float(f'{v:.3f}') for v in pi_from_logits(logits_exact[rmix_i, i, -1])]}")
    #         print(f"    emp:   {[float(f'{v:.3f}') for v in pi_from_logits(logits_emp[rmix_i, i, -1])]}")
