"""Plot the existing evaluation scores and action frequencies."""

import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

action_encoding = {
    0: "D0",
    1: "D1",
    2: "D2",
    3: "D3",
    4: "D4",
    5: "P0",
    6: "P1",
    7: "P2",
    8: "P3",
    9: "P4",
    10: "HR",
    11: "HY",
    12: "HG",
    13: "HW",
    14: "HB",
    15: "H1",
    16: "H2",
    17: "H3",
    18: "H4",
    19: "H5",
    20: "N",
}


def _score_matrix(sp_scores, xp_scores, d):
    """Place self-play and ordered cross-play scores into their matrix.

    Args:
        sp_scores: Self-play scores in model order.
        xp_scores: Ordered cross-play scores for distinct model pairs.
        d: Number of evaluated models and matrix rows.

    Returns:
        Matrix containing self-play scores on the diagonal and ordered cross-play scores
        elsewhere.
    """

    # Fill the diagonal from self-play while consuming cross-play scores in row order.
    M = np.zeros((d, d))
    off_idx = 0
    for i in range(d):
        for j in range(d):
            if i == j:
                M[i, j] = sp_scores[i]
            else:
                M[i, j] = xp_scores[off_idx]
                off_idx += 1

    return M


def plot_xp_matrix(sp_scores, xp_scores, labels=None, save_path=None):
    """Plot the existing self-play and cross-play score matrix.

    Args:
        sp_scores: Self-play scores in model order.
        xp_scores: Ordered cross-play scores for distinct model pairs.
        labels: Legacy optional labels retained by the plotting interface.
        save_path: Legacy optional output path retained by the plotting interface.

    Returns:
        Matplotlib figure containing the self-play and cross-play score matrix.
    """

    # Calculate the original summaries before drawing the matrix and its score annotations.
    d = len(sp_scores)
    assert len(xp_scores) == d * (d - 1), "xp_scores must have length d(d-1)"

    sp_mean = jnp.mean(sp_scores)
    sp_std = jnp.std(sp_scores)
    xp_mean = jnp.mean(xp_scores)
    xp_std = jnp.std(xp_scores)

    # Build the matrix
    M = _score_matrix(sp_scores, xp_scores, d)

    # Custom red→green colormap
    cmap = LinearSegmentedColormap.from_list("red_green", ["red", "yellow", "green"])

    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(M, cmap=cmap, vmin=10, vmax=25)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Score")

    # Write numbers inside the matrix
    for i in range(d):
        for j in range(d):
            ax.text(
                j,
                i,
                f"{M[i, j]:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=5,
            )

    ax.set_xticks(range(d))
    ax.set_yticks(range(d))
    labels = None
    if labels is not None:
        assert len(labels) == d, "labels must have length equal to diag"
        labels = [label.split("_seed_")[0] for label in labels]
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticklabels(labels)

    ax.set_title(
        f"Avg SP: {sp_mean:.2f} $\\pm$ {sp_std:.2f}, Avg XP: {xp_mean:.2f} $\\pm$ {xp_std:.2f}"
    )

    plt.tight_layout()

    return fig


def generate_action_plots(action_matrix, process_id):
    """Plot normalized clue-to-action frequencies.

    Args:
        action_matrix: Counts indexed by preceding and subsequent action IDs.
        process_id: Process/model identifier used in metric keys and plot titles.

    Returns:
        Matplotlib figure showing normalized clue-to-action frequencies.
    """

    # Normalize each preceding-action row before selecting the existing clue and action ranges.
    action_matrix = action_matrix / (action_matrix.sum(axis=1, keepdims=True) + 1e-10)
    hint_rows = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    play_cols = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    hint_play_action_matrix = action_matrix[jnp.array(hint_rows), :][
        :, jnp.array(play_cols)
    ]
    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(hint_play_action_matrix, cmap="viridis", vmin=0, vmax=1)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Frequency")
    ax.set_xticks(range(len(play_cols)))
    ax.set_yticks(range(len(hint_rows)))
    ax.set_xticklabels([action_encoding[i] for i in play_cols], rotation=45, ha="right")
    ax.set_yticklabels([action_encoding[i] for i in hint_rows])
    ax.set_title(f"Process {process_id}")
    plt.tight_layout()
    return fig
