"""Retained cat/dog/rabbit obl jax exact example."""

import jax.numpy as jnp
import numpy as np
import os
import matplotlib.pyplot as plt

from rl.toy_examples.cat_dog_rabbit.q_learning_jax import eval_xp_matrix, Q1_SHAPE, Q2_SHAPE
from rl.toy_examples.cat_dog_rabbit.q_learning_jax_exact import compute_exact_belief, compute_exact_q
from rl.toy_examples.cat_dog_rabbit.q_learning import plot_q_values, plot_xp_matrix

O2_LABELS     = ['Cat(show)', 'Dog(show)', 'Rab(show)', 'Sig0', 'Sig1', 'Sig2', 'Dummy']
ANIMAL_LABELS = ['Cat', 'Dog', 'Rabbit']


def plot_policies(q1, q2, save_dir, filename="policies.png", title="", T=1.0):
    """Save probability heatmaps with their underlying Q values.

    Args:
        q1: First player Q table, indexed by hidden animal and action.
        q2: Second player Q table, indexed by observation and action.
        save_dir: Directory receiving the saved figure.
        filename: Filename of the saved figure within save_dir.
        title: Unused title argument retained for the plotting interface.
        T: Temperature divisor for the action logits.

    Returns:
        None. The figure is saved to the requested directory.
    """

    # Convert each table to action probabilities before drawing the two heatmaps.
    from scipy.special import softmax

    q1_obs     = ['Cat', 'Dog', 'Rabbit']
    q1_actions = ['Sig0', 'Sig1', 'Sig2', 'Show', 'Bail']
    q2_obs     = ['Cat(show)', 'Dog(show)', 'Rab(show)', 'Sig0', 'Sig1', 'Sig2']
    q2_actions = ['Guess Cat', 'Guess Dog', 'Guess Rabbit', 'Bail']

    q1_arr = np.array(q1)
    q2_arr = np.array(q2[:6])
    pi1 = softmax(q1_arr / T, axis=-1)          # [3, 5]
    pi2 = softmax(q2_arr / T, axis=-1)          # [6, 4]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"wspace": 0.15})

    for ax, pi, q, row_labels, col_labels, player, fs in [
        (axes[0], pi1, q1_arr, q1_obs,  q1_actions, "Alice (P1)", 11),
        (axes[1], pi2, q2_arr, q2_obs,  q2_actions, "Bob (P2)",    8),
    ]:
        im = ax.imshow(pi, vmin=0, vmax=1, cmap="Greens")
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_xticks(range(len(col_labels)))
        ax.set_xticklabels(col_labels, rotation=30, ha='right', fontsize=8)
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=8)
        ax.set_ylabel('Obs')
        ax.set_xlabel('Action')
        for r in range(pi.shape[0]):
            for c in range(pi.shape[1]):
                color = "white" if pi[r, c] > 0.6 else "black"
                ax.text(c, r, f"{pi[r, c]:.2f}\n({q[r, c]:.1f})",
                        ha="center", va="center", fontsize=fs, color=color)

    os.makedirs(save_dir, exist_ok=True)
    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(save_dir, filename), bbox_inches="tight", pad_inches=0.1, dpi=120)
    plt.close(fig)


def plot_belief(belief, save_dir, filename="belief.png", title=""):
    """Save an animal-belief heatmap without the unused dummy row.

    Args:
        belief: Conditional animal probabilities for each second-player observation.
        save_dir: Directory receiving the saved figure.
        filename: Filename of the saved figure within save_dir.
        title: Unused title argument retained for the plotting interface.

    Returns:
        None. The figure is saved to the requested directory.
    """

    # Drop the dummy observation before labeling the real observations and animals.
    belief = np.array(belief[:6])   # drop dummy row
    o2_labels = O2_LABELS[:6]
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(belief, vmin=0, vmax=1, cmap="YlOrRd")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks(range(len(ANIMAL_LABELS)))
    ax.set_xticklabels(ANIMAL_LABELS)
    ax.set_yticks(range(len(o2_labels)))
    ax.set_yticklabels(o2_labels)
    ax.set_xlabel("P(animal | o2)")
    for o2 in range(len(o2_labels)):
        for a in range(len(ANIMAL_LABELS)):
            ax.text(a, o2, f"{float(belief[o2, a]):.2f}",
                    ha="center", va="center", fontsize=7,
                    color="white" if float(belief[o2, a]) > 0.6 else "black")
    os.makedirs(save_dir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, filename), bbox_inches="tight", dpi=120)
    plt.close(fig)


def exact_obl(n_levels, T, bail_p1, bail_p2, bias, reveal_reward,
              r_mix=0.0, use_conv=False, signal_penalty=0.0,
              conv_aware=False):
    """Build the policy hierarchy through exact belief-response updates.

    Args:
        n_levels: Number of belief-response levels after the initial policy.
        T: Temperature divisor for the action logits.
        bail_p1: Reward when the first player bails out.
        bail_p2: Reward when the second player bails out.
        bias: Probability of replacing a dog signal with signal zero.
        reveal_reward: Reward added when the first player reveals the animal.
        r_mix: Convention reward or mapping from one-based level to reward.
        use_conv: Whether to apply the dog-signal convention reward.
        signal_penalty: Reward adjustment for signalling when the animal is dog.
        conv_aware: Convention override for the inferred belief.

    Returns:
        Stacked Q tables with shapes [n_levels + 1, 3, 5] and [n_levels + 1, 7, 4].
    """

    # Keep level zero, then append each response using its scheduled convention reward.
    Q1 = jnp.zeros(Q1_SHAPE)
    Q2 = jnp.zeros(Q2_SHAPE)

    Q1s = [Q1]
    Q2s = [Q2]

    for level in range(1, n_levels + 1):
        r = r_mix.get(level, 0.0) if isinstance(r_mix, dict) else r_mix
        Q1, Q2 = compute_exact_q(
            Q1, T, bias=bias,
            bail_p1=bail_p1, bail_p2=bail_p2,
            reveal_reward=reveal_reward,
            r_mix=r, use_conv=use_conv,
            signal_penalty=signal_penalty,
            conv_aware=conv_aware)
        Q1s.append(Q1)
        Q2s.append(Q2)

    return jnp.stack(Q1s), jnp.stack(Q2s)


if __name__ == "__main__":
    import jax.random as jr

    rng      = jr.PRNGKey(0)
    n_levels = 5
    n_seeds  = 1
    n_trials = 200
    T        = 0.5
    bias    = 0.00

    conv_aware_dog_signal_2 = False
    use_conv                = True
    # r_mix entries: float = uniform across all levels, dict = per-level schedule
    r_mix_configs = [
        # (0.0,        "rm0.0"),
        (0.5,        "rm0.5"),
        # (1.0,        "rm1.0"),
        # ({1: 0.5},   "rm0.5_l1only"),
        # ({1: 1.0},   "rm1.0_l1only"),
    ]

    game_configs = [
        # (bail_p1, bail_p2, reveal_reward, signal_penalty)
        (1.0, 1.0, -8.0, 0.0),
    ]

    for bail_p1, bail_p2, reveal_reward, signal_penalty in game_configs:
        for r_mix, r_mix_tag in r_mix_configs:
            sp_str   = f"_sp{signal_penalty:.0f}" if signal_penalty != 0.0 else ""
            game_dir = f"rev{int(reveal_reward)}_bail{bail_p1}-{bail_p2}{sp_str}"

            alg_dir  = r_mix_tag
            if conv_aware_dog_signal_2: alg_dir += "_ca"
            if use_conv:                alg_dir += "_cv"

            results_dir = os.path.join("./results/obl_exact", game_dir, alg_dir)
            os.makedirs(results_dir, exist_ok=True)
            print(f"\n=== {game_dir} / {alg_dir} ===")

            Q1s, Q2s = exact_obl(
                n_levels=n_levels, T=T,
                bail_p1=bail_p1, bail_p2=bail_p2,
                bias=bias, reveal_reward=float(reveal_reward),
                r_mix=r_mix, use_conv=use_conv,
                signal_penalty=signal_penalty,
                conv_aware=conv_aware_dog_signal_2)

            for level in range(n_levels + 1):
                level_dir = os.path.join(results_dir, f"level_{level}")
                q1_l = np.array(Q1s[level])   # [3, 5]
                q2_l = np.array(Q2s[level])   # [7, 4]

                # Tile identical exact policy n_seeds times for compatible plotting/eval
                q1_tiled = jnp.stack([jnp.array(q1_l)] * n_seeds)  # [n_seeds, 3, 5]
                q2_tiled = jnp.stack([jnp.array(q2_l)] * n_seeds)  # [n_seeds, 7, 4]
                agents = [(q1_l, q2_l[:6], np.zeros(1), np.zeros(1))] * n_seeds

                rng, k_xp = jr.split(rng)
                XPs = np.array(eval_xp_matrix(
                    k_xp,
                    q1_tiled, q2_tiled,
                    n_trials, bail_p1, bail_p2, 0.01,
                    float(reveal_reward), signal_penalty))

                belief = compute_exact_belief(
                    jnp.array(q1_l), T, bias=bias,
                    conv_aware=conv_aware_dog_signal_2)

                title = f"OBL-Exact  {game_dir}/{alg_dir}  level={level}"
                plot_q_values(agents, save_dir=level_dir,
                              filename="q_values.png",   title=title)
                plot_xp_matrix(XPs,   save_dir=level_dir,
                               filename="xp_matrix.png", title=title)
                plot_belief(belief,   save_dir=level_dir,
                            filename="belief.png",       title=title)
                plot_policies(q1_l, q2_l, save_dir=level_dir,
                              filename="policies.png",   title=title, T=T)
                print(f"  Level {level} saved to {level_dir}/")
