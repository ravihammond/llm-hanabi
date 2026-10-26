#!/usr/bin/env python3
"""
Plot rollout statistics for the willflame bot dataset across different min_score filters.

Usage:
    uv run python -m rl.willflame.plot_dataset_stats \
        --data /path/to/bot_games.safetensors \
        [--out  willflame_stats.png] \
        [--filters 0 15 18 20 22 24]
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from safetensors.numpy import load_file

# ── Action encoding (2-player, hand_size=5) ──────────────────────────────────
HAND_SIZE = 5
NUM_COLORS = 5
NOOP = 20

ACTION_TYPES = {
    "discard": (0, HAND_SIZE - 1),
    "play": (HAND_SIZE, 2 * HAND_SIZE - 1),
    "color": (2 * HAND_SIZE, 2 * HAND_SIZE + NUM_COLORS - 1),
    "rank": (2 * HAND_SIZE + NUM_COLORS, 2 * HAND_SIZE + 2 * NUM_COLORS - 1),
}
ACTION_COLORS = {
    "discard": "#e07b54",
    "play": "#5b8db8",
    "color": "#6abf69",
    "rank": "#b07fc4",
}


def classify_actions(actions_flat):
    """Count action types while excluding no-op padding.

    Args:
        actions_flat: One-dimensional action array.

    Returns:
        Counts by action type and the total non-no-op action count.
    """

    # Assign each recorded action to the existing discard, play, or clue category.
    mask = actions_flat != NOOP
    a = actions_flat[mask]
    counts = {}
    for name, (lo, hi) in ACTION_TYPES.items():
        counts[name] = int(np.sum((a >= lo) & (a <= hi)))
    return counts, int(mask.sum())


def load_raw(path):
    """Load score, length, and action arrays with the existing dtypes.

    Args:
        path: Dataset safetensors path.

    Returns:
        The three int32 arrays indexed by their dataset field names.
    """
    d = load_file(path)
    return {
        "scores": np.array(d["scores"], dtype=np.int32),  # (N,)
        "num_actions": np.array(d["num_actions"], dtype=np.int32),  # (N,)
        "actions": np.array(d["actions"], dtype=np.int32),  # (N, 89, 2)
    }


def filter_data(raw, min_score):
    """Select games meeting the minimum stored score.

    Args:
        raw: Dataset arrays sharing the game axis.
        min_score: Inclusive minimum score.

    Returns:
        The dataset arrays restricted to the same selected games.
    """

    # Apply the requested game filters consistently to every retained dataset array.
    mask = raw["scores"] >= min_score
    return {k: v[mask] for k, v in raw.items()}


def compute_stats(data):
    """Compute the existing score, length, and action summaries.

    Args:
        data: Filtered dataset arrays.

    Returns:
        Counts, distributions, and summary statistics for those games.
    """
    scores = data["scores"]
    num_actions = data["num_actions"]
    actions_flat = data["actions"].ravel()

    action_counts, total_actions = classify_actions(actions_flat)
    action_fracs = {k: v / total_actions for k, v in action_counts.items()}

    return {
        "n": len(scores),
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std()),
        "score_median": float(np.median(scores)),
        "score_dist": np.bincount(scores, minlength=26),  # shape (26,)
        "len_mean": float(num_actions.mean()),
        "len_std": float(num_actions.std()),
        "len_dist": num_actions,
        "action_fracs": action_fracs,
        "action_counts": action_counts,
    }


def plot(raw, filters, out_path):
    """Plot and report dataset statistics for each score filter.

    Args:
        raw: Unfiltered dataset arrays.
        filters: Score thresholds in display order.
        out_path: Destination image path.

    Returns:
        None.
    """
    # Compute each filtered population once for all panels and the summary.
    stats = {f: compute_stats(filter_data(raw, f)) for f in filters}
    n_total = stats[filters[0]]["n"]

    cmap = plt.cm.viridis
    colors = [cmap(i / max(len(filters) - 1, 1)) for i in range(len(filters))]

    fig = plt.figure(figsize=(18, 13))
    fig.suptitle(
        "Wilflame bot dataset — statistics by min_score filter", fontsize=14, y=0.98
    )
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    ax_ret = fig.add_subplot(gs[0, 0])  # retention
    ax_mean = fig.add_subplot(gs[0, 1])  # mean / std score
    ax_sdist = fig.add_subplot(gs[0, 2])  # score distribution (all filters)
    ax_len = fig.add_subplot(gs[1, :2])  # game-length distribution
    ax_atype = fig.add_subplot(gs[1, 2])  # action-type breakdown (stacked bar)
    ax_heat = fig.add_subplot(gs[2, :])  # score heatmap (count per score × filter)

    # ── 1. Retention ─────────────────────────────────────────────────────────
    _plot_retention(stats, filters, n_total, ax_ret, colors)

    # ── 2. Mean score ± std ───────────────────────────────────────────────────
    _plot_mean_scores(stats, filters, ax_mean)

    # ── 3. Score distribution (overlaid histograms) ───────────────────────────
    _plot_score_distributions(stats, filters, ax_sdist, colors)

    # ── 4. Game-length distributions (KDE-style with histogram) ──────────────
    _plot_game_lengths(stats, filters, ax_len, colors)

    # ── 5. Action-type breakdown (stacked horizontal bar) ────────────────────
    action_keys = _plot_action_types(stats, filters, ax_atype)

    # ── 6. Heatmap: score count per (score, filter) ──────────────────────────
    _plot_score_heatmap(stats, filters, ax_heat, fig)

    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {out_path}")

    # ── Print summary table ───────────────────────────────────────────────────
    _print_summary(stats, filters, n_total, action_keys)


def main():
    """Load a dataset and plot the requested score filters.

    Returns:
        None.
    """

    # Load the requested inputs and dispatch the selected command workflow.
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", required=True, help="Path to bot_games.safetensors")
    parser.add_argument(
        "--out",
        default="willflame_stats.png",
        help="Output image path (default: willflame_stats.png)",
    )
    parser.add_argument(
        "--filters",
        nargs="+",
        type=int,
        default=[0, 15, 18, 20, 22, 24],
        help="min_score filter values to compare (default: 0 15 18 20 22 24)",
    )
    args = parser.parse_args()

    print(f"Loading {args.data} …")
    raw = load_raw(args.data)
    print(f"  Total games: {len(raw['scores']):,}")
    print(f"  Score range: {raw['scores'].min()}–{raw['scores'].max()}")

    plot(raw, sorted(args.filters), args.out)


def _plot_retention(stats, filters, n_total, ax_ret, colors):
    """Plot retained-game percentages and counts.

    Args:
        stats: Summary statistics indexed by score filter.
        filters: Score thresholds in display order.
        n_total: Game count for the first displayed filter.
        ax_ret: Axes for dataset retention.
        colors: Plot colors in filter order.

    Returns:
        None.
    """

    # Compare retained game counts across the configured score thresholds.
    ns = [stats[f]["n"] for f in filters]
    pcts = [100 * n / n_total for n in ns]
    bars = ax_ret.bar([str(f) for f in filters], pcts, color=colors, edgecolor="white")
    for bar, n in zip(bars, ns):
        ax_ret.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{n:,}",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    ax_ret.set_xlabel("min_score")
    ax_ret.set_ylabel("Games retained (%)")
    ax_ret.set_title("Dataset retention")
    ax_ret.set_ylim(0, 115)


def _plot_mean_scores(stats, filters, ax_mean):
    """Plot each filter's mean score and standard deviation.

    Args:
        stats: Summary statistics indexed by score filter.
        filters: Score thresholds in display order.
        ax_mean: Axes for mean and standard deviation.

    Returns:
        None.
    """

    # Plot the mean retained score for each requested threshold.
    means = [stats[f]["score_mean"] for f in filters]
    stds = [stats[f]["score_std"] for f in filters]
    ax_mean.errorbar(
        [str(f) for f in filters],
        means,
        yerr=stds,
        fmt="o-",
        capsize=4,
        color="steelblue",
    )
    ax_mean.set_xlabel("min_score")
    ax_mean.set_ylabel("Score")
    ax_mean.set_title("Mean ± std score after filter")
    ax_mean.set_ylim(0, 26)


def _plot_score_distributions(stats, filters, ax_sdist, colors):
    """Plot normalized score distributions in filter order.

    Args:
        stats: Summary statistics indexed by score filter.
        filters: Score thresholds in display order.
        ax_sdist: Axes for score distributions.
        colors: Plot colors in filter order.

    Returns:
        None.
    """

    # Compare the score distributions after applying each score filter.
    score_vals = np.arange(26)
    for i, f in enumerate(filters):
        dist = stats[f]["score_dist"].astype(float)
        frac = dist / dist.sum()
        ax_sdist.step(
            score_vals,
            frac,
            where="mid",
            color=colors[i],
            alpha=0.85,
            label=f"≥{f}",
            linewidth=1.5,
        )
    ax_sdist.set_xlabel("Score")
    ax_sdist.set_ylabel("Fraction of games")
    ax_sdist.set_title("Score distribution")
    ax_sdist.legend(fontsize=7, ncol=2)


def _plot_game_lengths(stats, filters, ax_len, colors):
    """Plot recorded game-length distributions.

    Args:
        stats: Summary statistics indexed by score filter.
        filters: Score thresholds in display order.
        ax_len: Axes for game-length distributions.
        colors: Plot colors in filter order.

    Returns:
        None.
    """

    # Show how the retained game lengths vary across the filter choices.
    for i, f in enumerate(filters):
        lens = stats[f]["len_dist"]
        bins = np.arange(lens.min(), lens.max() + 2)
        ax_len.hist(
            lens, bins=bins, density=True, alpha=0.35, color=colors[i], label=f"≥{f}"
        )
    ax_len.set_xlabel("Game length (turns)")
    ax_len.set_ylabel("Density")
    ax_len.set_title("Game-length distribution")
    ax_len.legend(fontsize=7, ncol=3)


def _plot_action_types(stats, filters, ax_atype):
    """Plot stacked action proportions and retain their display order.

    Args:
        stats: Summary statistics indexed by score filter.
        filters: Score thresholds in display order.
        ax_atype: Axes for action proportions.

    Returns:
        Action type names in the same order used by the summary table.
    """

    # Compare action-category frequencies for each retained dataset slice.
    action_keys = list(ACTION_TYPES.keys())
    y = np.arange(len(filters))
    lefts = np.zeros(len(filters))
    for atype in action_keys:
        fracs = np.array([stats[f]["action_fracs"][atype] for f in filters])
        ax_atype.barh(
            y, fracs * 100, left=lefts, color=ACTION_COLORS[atype], label=atype
        )
        lefts += fracs * 100
    ax_atype.set_yticks(y)
    ax_atype.set_yticklabels([f"≥{f}" for f in filters], fontsize=8)
    ax_atype.set_xlabel("% of actions")
    ax_atype.set_title("Action-type breakdown")
    ax_atype.legend(loc="lower right", fontsize=7)

    return action_keys


def _plot_score_heatmap(stats, filters, ax_heat, fig):
    """Plot the normalized score heatmap and percentage annotations.

    Args:
        stats: Summary statistics indexed by score filter.
        filters: Score thresholds in display order.
        ax_heat: Axes for the score heatmap.
        fig: Figure receiving the heatmap colorbar.

    Returns:
        None.
    """
    matrix = np.stack([stats[f]["score_dist"] for f in filters], axis=0).astype(
        float
    )  # (F, 26)
    # Normalise each row to fraction so filters with fewer games are comparable
    row_sums = matrix.sum(axis=1, keepdims=True)
    matrix_frac = np.where(row_sums > 0, matrix / row_sums, 0)

    im = ax_heat.imshow(
        matrix_frac, aspect="auto", cmap="YlOrRd", vmin=0, vmax=matrix_frac.max()
    )
    fig.colorbar(im, ax=ax_heat, label="Fraction of games")
    ax_heat.set_xticks(np.arange(26))
    ax_heat.set_xticklabels(np.arange(26), fontsize=7)
    ax_heat.set_yticks(np.arange(len(filters)))
    ax_heat.set_yticklabels([f"≥{f}" for f in filters], fontsize=8)
    ax_heat.set_xlabel("Final score")
    ax_heat.set_title("Score distribution heatmap (fraction of games per filter)")

    # Annotate cells with fraction ≥ 1%
    for i in range(len(filters)):
        for j in range(26):
            v = matrix_frac[i, j]
            if v >= 0.01:
                ax_heat.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="black",
                )


def _print_summary(stats, filters, n_total, action_keys):
    """Print the existing score-filter summary table.

    Args:
        stats: Summary statistics indexed by score filter.
        filters: Score thresholds in display order.
        n_total: Game count for the first displayed filter.
        action_keys: Action types in their original display order.

    Returns:
        None.
    """

    # Print the same filtered dataset statistics used by the plots.
    header = (
        f"{'min_score':>10}  {'n_games':>8}  {'retained%':>9}  "
        f"{'mean':>6}  {'std':>5}  {'median':>6}  "
        + "  ".join(f"{a:>7}" for a in action_keys)
    )
    print("\n" + header)
    print("-" * len(header))
    for f in filters:
        s = stats[f]
        fracs = "  ".join(f"{s['action_fracs'][a]*100:6.1f}%" for a in action_keys)
        print(
            f"{f:>10}  {s['n']:>8,}  {100*s['n']/n_total:>8.1f}%  "
            f"{s['score_mean']:>6.2f}  {s['score_std']:>5.2f}  {s['score_median']:>6.1f}  "
            f"{fracs}"
        )


if __name__ == "__main__":
    main()
