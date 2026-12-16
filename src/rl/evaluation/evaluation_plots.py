"""Plot the existing evaluation scores and action frequencies."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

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


def plot_xp_matrix(matrix):
    """Plot the already measured self-play diagonal and mixed pair scores.

    Args:
        matrix: Scores indexed by focal policy and partner.

    Returns:
        The complete cross-play figure.
    """
    # Use one scale across periods so colours remain comparable as policies learn.
    size = len(matrix)
    cmap = LinearSegmentedColormap.from_list("red_green", ["red", "yellow", "green"])
    fig, ax = plt.subplots(figsize=(10, 10))
    image = ax.imshow(matrix, cmap=cmap, vmin=10, vmax=25)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Score")
    for (row, column), score in np.ndenumerate(matrix):
        ax.text(column, row, f"{score:.2f}", ha="center", va="center", fontsize=8)

    ax.set_xticks(range(size))
    ax.set_yticks(range(size))
    ax.set_ylabel("Focal policy (one seat)")
    ax.set_xlabel("Partner policy (all remaining seats)")
    fig.tight_layout()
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
    hint_play_action_matrix = action_matrix[10:20, :10]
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
