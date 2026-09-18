"""Retained cat/dog pg jo example."""

import os
import numpy as np
import jax
import jax.numpy as jnp
import time
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

actions = [
    "A_cat_on",
    "A_cat_off",
    "A_cat_reveal",
    "A_cat_bail",
    "A_dog_on",
    "A_dog_off",
    "A_dog_reveal",
    "A_dog_bail",
    "B_on_cat",
    "B_on_dog",
    "B_on_bail",
    "B_off_cat",
    "B_off_dog",
    "B_off_bail",
    "B_cat_cat",
    "B_cat_dog",
    "B_cat_bail",
    "B_dog_cat",
    "B_dog_dog",
    "B_dog_bail",
]

action_ids = {actions[i]: i for i in range(len(actions))}

action_spaces = [
    ["A_cat_on", "A_cat_off", "A_cat_reveal", "A_cat_bail"],
    ["A_dog_on", "A_dog_off", "A_dog_reveal", "A_dog_bail"],
    ["B_on_cat", "B_on_dog", "B_on_bail"],
    ["B_off_cat", "B_off_dog", "B_off_bail"],
    ["B_cat_cat", "B_cat_dog", "B_cat_bail"],
    ["B_dog_cat", "B_dog_dog", "B_dog_bail"],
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
    p = jnp.exp(q/T)
    return p / jnp.sum(p, axis=-1)[..., None]

def greedy(q):
    """Identify all maximizing actions along the final axis.

    Args:
        q: Action values or logits for the policy being normalized.

    Returns:
        Boolean mask marking every action tied for the maximum.
    """

    # Keep ties so the caller retains the example's original greedy-policy rule.
    p = (q == jnp.max(q, axis=-1)[..., None])
    return p

def greedy_logits_from_logits(logits):
    """Sharpen each observation's logits to its maximizing actions.

    Args:
        logits: Policy logits in the example's established action ordering.

    Returns:
        Concatenated logits with value twenty at each maximizing action.
    """

    # Split by observation so each action set gets its own greedy choice.
    ids = [0, 4, 8, 11, 14, 17, 20]
    greedy_logits = 20 * jnp.concatenate([greedy(logits[..., ids[i-1]:ids[i]]) for i in range(1, 7)], axis=-1)
    return greedy_logits

def pi_from_logits(logits):
    """Normalize each observation's action slice independently.

    Args:
        logits: Policy logits in the example's established action ordering.

    Returns:
        Concatenated action probabilities in the original action ordering.
    """

    # Split by observation before normalizing and joining the probability slices.
    ids = [0, 4, 8, 11, 14, 17, 20]
    pi = jnp.concatenate([softmax(logits[..., ids[i-1]:ids[i]]) for i in range(1, 7)], axis=-1)
    return pi

def J(logits, reveal_reward, alice_bail_reward, bob_bail_reward):
    """Compute the expected task return for the joint policy.

    Args:
        logits: Policy logits in the example's established action ordering.
        reveal_reward: Reward added when the first player reveals the animal.
        alice_bail_reward: Reward when Alice bails out.
        bob_bail_reward: Reward when Bob bails out.

    Returns:
        Scalar expected return averaged over the hidden animals.
    """

    # Evaluate each player's policy before combining the possible episode rewards.
    p = pi_from_logits(logits)

    return_cat = (
        p[action_ids["A_cat_on"]] * (
            10 * p[action_ids["B_on_cat"]]
            - 10 * p[action_ids["B_on_dog"]]
            + bob_bail_reward * p[action_ids["B_on_bail"]]
        )
        + p[action_ids["A_cat_off"]] * (
            10 * p[action_ids["B_off_cat"]]
            - 10 * p[action_ids["B_off_dog"]]
            + bob_bail_reward * p[action_ids["B_off_bail"]]
        )
        + p[action_ids["A_cat_reveal"]] * (
            + reveal_reward
            + 10 * p[action_ids["B_cat_cat"]]
            - 10 * p[action_ids["B_cat_dog"]]
            + bob_bail_reward * p[action_ids["B_cat_bail"]]
        )
        + p[action_ids["A_cat_bail"]] * (
            alice_bail_reward
        )
    )

    return_dog = (
        p[action_ids["A_dog_on"]] * (
            10 * p[action_ids["B_on_dog"]]
            - 10 * p[action_ids["B_on_cat"]]
            + bob_bail_reward * p[action_ids["B_on_bail"]]
        )
        + p[action_ids["A_dog_off"]] * (
            10 * p[action_ids["B_off_dog"]]
            - 10 * p[action_ids["B_off_cat"]]
            + bob_bail_reward * p[action_ids["B_off_bail"]]
        )
        + p[action_ids["A_dog_reveal"]] * (
            + reveal_reward
            + 10 * p[action_ids["B_dog_dog"]]
            - 10 * p[action_ids["B_dog_cat"]]
            + bob_bail_reward * p[action_ids["B_dog_bail"]]
        )
        + p[action_ids["A_dog_bail"]] * (
            alice_bail_reward
        )
    )

    return 0.5 * (return_cat + return_dog)

def entropy(logits):
    """Compute the policy entropy used by this example.

    Args:
        logits: Policy logits in the example's established action ordering.

    Returns:
        Scalar entropy objective.
    """

    # Use the existing probability weighting to form the entropy objective.
    p = pi_from_logits(logits)

    entropy_cat = (
    - p[action_ids["A_cat_on"]] * jnp.log(p[action_ids["A_cat_on"]])
    + jax.lax.stop_gradient(p[action_ids["A_cat_on"]]) * (
        - p[action_ids["B_on_cat"]] * jnp.log(p[action_ids["B_on_cat"]])
        - p[action_ids["B_on_dog"]] * jnp.log(p[action_ids["B_on_dog"]])
        - p[action_ids["B_on_bail"]] * jnp.log(p[action_ids["B_on_bail"]])
    )
    - p[action_ids["A_cat_off"]] * jnp.log(p[action_ids["A_cat_off"]])
    + jax.lax.stop_gradient(p[action_ids["A_cat_off"]]) * (
        - p[action_ids["B_off_cat"]] * jnp.log(p[action_ids["B_off_cat"]])
        - p[action_ids["B_off_dog"]] * jnp.log(p[action_ids["B_off_dog"]])
        - p[action_ids["B_off_bail"]] * jnp.log(p[action_ids["B_off_bail"]])
    )
    - p[action_ids["A_cat_reveal"]] * jnp.log(p[action_ids["A_cat_reveal"]])
    + jax.lax.stop_gradient(p[action_ids["A_cat_reveal"]]) * (
        - p[action_ids["B_cat_cat"]] * jnp.log(p[action_ids["B_cat_cat"]])
        - p[action_ids["B_cat_dog"]] * jnp.log(p[action_ids["B_cat_dog"]])
        - p[action_ids["B_cat_bail"]] * jnp.log(p[action_ids["B_cat_bail"]])
    )
    - p[action_ids["A_cat_bail"]] * jnp.log(p[action_ids["A_cat_bail"]])
    )

    entropy_dog = (
    - p[action_ids["A_dog_on"]] * jnp.log(p[action_ids["A_dog_on"]])
    + jax.lax.stop_gradient(p[action_ids["A_dog_on"]]) * (
        - p[action_ids["B_on_cat"]] * jnp.log(p[action_ids["B_on_cat"]])
        - p[action_ids["B_on_dog"]] * jnp.log(p[action_ids["B_on_dog"]])
        - p[action_ids["B_on_bail"]] * jnp.log(p[action_ids["B_on_bail"]])
    )
    - p[action_ids["A_dog_off"]] * jnp.log(p[action_ids["A_dog_off"]])
    + jax.lax.stop_gradient(p[action_ids["A_dog_off"]]) * (
        - p[action_ids["B_off_cat"]] * jnp.log(p[action_ids["B_off_cat"]])
        - p[action_ids["B_off_dog"]] * jnp.log(p[action_ids["B_off_dog"]])
        - p[action_ids["B_off_bail"]] * jnp.log(p[action_ids["B_off_bail"]])
    )
    - p[action_ids["A_dog_reveal"]] * jnp.log(p[action_ids["A_dog_reveal"]])
    + jax.lax.stop_gradient(p[action_ids["A_dog_reveal"]]) * (
        - p[action_ids["B_dog_cat"]] * jnp.log(p[action_ids["B_dog_cat"]])
        - p[action_ids["B_dog_dog"]] * jnp.log(p[action_ids["B_dog_dog"]])
        - p[action_ids["B_dog_bail"]] * jnp.log(p[action_ids["B_dog_bail"]])
    )
    - p[action_ids["A_dog_bail"]] * jnp.log(p[action_ids["A_dog_bail"]])
    )

    return 0.5 * (entropy_cat + entropy_dog)

def gradient_ascent_exact(rng, num_updates, batch_size, learning_rate, ent_coef, random_init, anneal_learning_rate, reveal_reward, alice_bail_reward, bob_bail_reward):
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
        logits, learning_rate = carry
        grad_fn = jax.value_and_grad(lambda x: J(x, reveal_reward, alice_bail_reward, bob_bail_reward), has_aux=False)
        grad_fn_entropy = jax.value_and_grad(entropy, has_aux=False)
        total_loss, grad = grad_fn(logits)
        total_loss_entropy, grad_entropy = grad_fn_entropy(logits)
        new_logits = logits + learning_rate * (grad + ent_coef * grad_entropy)
        new_learning_rate = learning_rate * (1 - anneal_learning_rate / num_updates)
        return (new_logits, new_learning_rate), new_logits

    _, logits = jax.lax.scan(update_step, init=(logits, learning_rate), length=num_updates)
    return logits

obs_space_alice = ['cat', 'dog']
action_space_alice = ['on', 'off', 'reveal', 'bail']

obs_space_bob = ['on', 'off', 'cat', 'dog', 'bail']
action_space_bob = ['cat', 'dog', 'bail']

def sample_trajectory(rng, logits, reveal_reward, alice_bail_reward, bob_bail_reward):
    """Sample the two player decisions and their task returns.

    Args:
        rng: JAX random key for initialization or trajectory sampling.
        logits: Policy logits in the example's established action ordering.
        reveal_reward: Reward added when the first player reveals the animal.
        alice_bail_reward: Reward when Alice bails out.
        bob_bail_reward: Reward when Bob bails out.

    Returns:
        Alice observation/action/return followed by Bob observation/action/return.
    """

    # Split keys in episode order as Alice observes and acts before Bob.
    rng, _rng = jax.random.split(rng)
    obs_alice = jax.random.randint(_rng, shape=(), minval=0, maxval=2)

    logits_alice = (
        logits[0:4] * (obs_alice == 0) # cat
        + logits[4:8] * (obs_alice == 1) # dog
    )

    rng, _rng = jax.random.split(rng)
    action_alice = jax.random.categorical(_rng, logits_alice)

    r1 = reveal_reward * (action_alice==2) + alice_bail_reward * (action_alice==3)

    obs_bob = (2 + obs_alice) * (action_alice==2) + action_alice * (action_alice < 2) + 4 * (action_alice==3)

    logits_bob = (
        logits[8:11] * (obs_bob==0) # on
        + logits[11:14] * (obs_bob==1) # off
        + logits[14:17] * (obs_bob==2) # cat
        + logits[17:20] * (obs_bob==3) # dog
    )

    rng, _rng = jax.random.split(rng)
    action_bob = jax.random.categorical(_rng, logits_bob)

    r2 = (action_alice != 3) * (
        10 * (action_bob==obs_alice)
        - 10 * (1-action_bob==obs_alice)
        + bob_bail_reward * (action_bob==2))

    return (obs_alice, action_alice, r1+r2, obs_bob, action_bob, r2)

def compute_advantages(batch):
    """Compute observation baselines and action visit probabilities.

    Args:
        batch: Batched Alice/Bob observations, actions, and returns.

    Returns:
        Per-action advantages and empirical action visit probabilities.
    """

    # Accumulate action returns before subtracting each observation's baseline.
    (obs_alice, action_alice, Ra, obs_bob, action_bob, Rb) = batch

    advantages = jnp.zeros(20)
    baseline = jnp.zeros(20)
    visit_count = jnp.zeros(20)
    for i in range(2):
        for j in range(4):
            advantages = advantages.at[i*4 + j].set(jnp.sum(Ra * (obs_alice==i) * (action_alice==j)))
            visit_count = visit_count.at[i*4 + j].set(jnp.sum((obs_alice==i) * (action_alice==j)))
        baseline = baseline.at[i*4:i*4+4].set(jnp.sum(advantages[i*4:i*4+4]) / jnp.sum(visit_count[i*4:i*4+4] + 1e-10))

    for i in range(4):
        for j in range(3):
            advantages = advantages.at[8 + i*3 + j].set(jnp.sum(Rb * (obs_bob==i) * (action_bob==j)))
            visit_count = visit_count.at[8 + i*3 + j].set(jnp.sum((obs_bob==i) * (action_bob==j)))
        baseline = baseline.at[8 + i*3:11 + i*3].set(jnp.sum(advantages[8 + i*3:11 + i*3]) / jnp.sum(visit_count[8 + i*3:11 + i*3] + 1e-10))

    advantages = advantages / (visit_count + 1e-10) - baseline
    visit_prob = visit_count / len(obs_alice)

    return advantages, visit_prob

def gradient_ascent_emp(rng, num_updates, batch_size, learning_rate, ent_coef, random_init, anneal_learning_rate, reveal_reward, alice_bail_reward, bob_bail_reward):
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
        rng, logits, learning_rate = carry
        rng, _rng = jax.random.split(rng)
        _rng = jax.random.split(_rng, batch_size)
        batch = jax.vmap(sample_trajectory, (0, None, None, None, None))(_rng, logits, reveal_reward, alice_bail_reward, bob_bail_reward)

        advantages, visit_prob = compute_advantages(batch)

        def J(logits):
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
            objective = jnp.sum(total_factor * jnp.log(1e-10 + pi))
            return objective

        grad_fn = jax.value_and_grad(J, has_aux=False)
        total, grad = grad_fn(logits)

        new_logits = logits + learning_rate * grad

        avg_return = np.mean(batch[2])
        new_learning_rate = learning_rate * (1 - anneal_learning_rate / num_updates)
        return (rng, new_logits, new_learning_rate), (new_logits, avg_return)

    (_, _, _), (logits, avg_return) = jax.lax.scan(update_step, init=(rng, logits, learning_rate), length=num_updates)
    return logits, avg_return

def plot_xp_matrix(logits, reveal_reward, alice_bail_reward, bob_bail_reward, labels, save_path, greedy_evaluation=True):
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
    if greedy_evaluation:
        final_greedy_logits = greedy_logits_from_logits(final_logits)
    else:
        final_greedy_logits = final_logits

    xp_M = jnp.zeros((n, n))

    for i in range(n): # i = Alice
        for j in range(n): # j = Bob
            joint_logits = final_greedy_logits[i].at[8:].set(final_greedy_logits[j][8:])
            xp_M = xp_M.at[-i-1, j].set(J(joint_logits, reveal_reward, alice_bail_reward, bob_bail_reward))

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
    plt.savefig(save_path, dpi=1000, bbox_inches="tight")
    print(f"Figure saved to {save_path}")


if __name__ == "__main__":
    # Set hyperparameters
    rng = jax.random.PRNGKey(2)
    num_updates = int(1e5)
    batch_size = int(1e3)
    learning_rate = 0.1
    random_init = 0.1
    anneal_learning_rate = True
    reveal_reward = -5
    alice_bail_reward = 1
    bob_bail_reward = 0.5

    ent_coefs = jnp.concatenate([jnp.arange(3.0, 8.51, 0.2), jnp.array([40])])
    num_seeds_per_ent = 1
    ent_coefs_multiple_seeds = jnp.repeat(ent_coefs, num_seeds_per_ent)
    rngs = jax.random.split(rng, len(ent_coefs_multiple_seeds))

    # Perform exact gradient ascent
    before_exact = time.time()
    logits_exact = jax.vmap(gradient_ascent_exact, in_axes=(0, None, None, None, 0, None, None, None, None, None))(
        rngs,
        num_updates,
        batch_size,
        learning_rate,
        ent_coefs_multiple_seeds,
        random_init,
        anneal_learning_rate,
        reveal_reward,
        alice_bail_reward,
        bob_bail_reward
    )
    jax.block_until_ready(logits_exact)
    after_exact = time.time()
    print("Time for exact", after_exact - before_exact)

    # Perform empirical gradient ascent
    before_emp = time.time()
    logits_emp, avg_return = jax.vmap(gradient_ascent_emp, in_axes=(0, None, None, None, 0, None, None, None, None, None))(
        rngs,
        num_updates,
        batch_size,
        learning_rate,
        ent_coefs_multiple_seeds,
        random_init,
        anneal_learning_rate,
        reveal_reward,
        alice_bail_reward,
        bob_bail_reward
    )
    jax.block_until_ready(logits_emp)
    after_emp = time.time()
    print("Time for emp", after_emp - before_emp)

    # Plot XP Matrices
    results_dir = "./results/pg_jo"
    os.makedirs(results_dir, exist_ok=True)
    labels = [f"{x:.1f}" for x in ent_coefs]
    plot_xp_matrix(logits_emp,   reveal_reward, alice_bail_reward, bob_bail_reward, labels, os.path.join(results_dir, "XP_matrix_emp.png"))
    plot_xp_matrix(logits_emp,   reveal_reward, alice_bail_reward, bob_bail_reward, labels, os.path.join(results_dir, "XP_matrix_emp_nongreedy.png"), greedy_evaluation=False)
    plot_xp_matrix(logits_exact, reveal_reward, alice_bail_reward, bob_bail_reward, labels, os.path.join(results_dir, "XP_matrix_exact.png"))

    # Plot policy as a function of entropy coefficient (one plot per observation)
    pi_emp = pi_from_logits(logits_emp)[:, -1]

    pi_plots = [
        (pi_emp[..., :4],   ["On", "Off", "Reveal", "Bail"], "Alice: obs=Cat",  "Pi_alice_cat.png"),
        (pi_emp[..., 4:8],  ["On", "Off", "Reveal", "Bail"], "Alice: obs=Dog",  "Pi_alice_dog.png"),
        (pi_emp[..., 8:11], ["Cat", "Dog", "Bail"],           "Bob: obs=On",     "Pi_bob_on.png"),
        (pi_emp[..., 11:14],["Cat", "Dog", "Bail"],           "Bob: obs=Off",    "Pi_bob_off.png"),
        (pi_emp[..., 14:17],["Cat", "Dog", "Bail"],           "Bob: obs=Cat",    "Pi_bob_cat.png"),
        (pi_emp[..., 17:20],["Cat", "Dog", "Bail"],           "Bob: obs=Dog",    "Pi_bob_dog.png"),
    ]

    for pi_slice, action_labels, title, fname in pi_plots:
        plt.figure()
        plt.plot(pi_slice)
        plt.ylim(0, 1)
        plt.title(title)
        plt.xlabel("Entropy Coefficient")
        plt.ylabel("Probability")
        plt.legend(action_labels)
        path = os.path.join(results_dir, fname)
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        print(f"Figure saved to {path}")

    # Print final policies for every entropy coefficient
    for i in range(len(ent_coefs)):
        print(ent_coefs[i])
        print([float(f"{num:.3f}") for num in pi_from_logits(logits_exact)[i * num_seeds_per_ent, -1]], "\n")
        print([float(f"{num:.3f}") for num in pi_from_logits(logits_emp)[i * num_seeds_per_ent, -1]], "\n")
