"""Draw pipeline score summaries without changing result-file ownership."""

import json

import matplotlib.pyplot as plt
import numpy as np


def _load_plot_summaries(results_dir, policy_dirs):
    """Load score summaries in configured policy order.

    Args:
        results_dir: Directory containing each model's summary JSON.
        policy_dirs: Ordered model names and checkpoint directories.

    Returns:
        Model names, mean-score mappings, and complete summary mappings.
    """
    model_names = [name for name, _ in policy_dirs]
    summaries = []
    full_data = []
    for name, _ in policy_dirs:
        summary_path = results_dir / name / "summary.json"
        if summary_path.exists():
            with open(summary_path) as f:
                data = json.load(f)
            # Support both flat summary and {mean, sem, seeds} format
            summaries.append(data.get("mean", data))
            full_data.append(data)
        else:
            summaries.append({})
            full_data.append({})

    return model_names, summaries, full_data


def _draw_summary_lines(ax, avg_scores, inter_seed_scores):
    """Draw bot-average and inter-seed cross-play lines where scores exist.

    Args:
        ax: Matplotlib axes receiving the score lines.
        avg_scores: Per-model bot means, with None for missing scores.
        inter_seed_scores: Per-model inter-seed means, with None when absent.

    Returns:
        None.
    """
    # Plot avg line
    valid_avg = [(i, v) for i, v in enumerate(avg_scores) if v is not None]
    if valid_avg:
        xi, yi = zip(*valid_avg)
        ax.plot(list(xi), list(yi), marker="D", linestyle="-", linewidth=2.5, color="black", label="avg")

    # Plot inter-seed XP line
    valid_isxp = [(i, v) for i, v in enumerate(inter_seed_scores) if v is not None]
    if valid_isxp:
        xi, yi = zip(*valid_isxp)
        ax.plot(list(xi), list(yi), marker="^", linestyle="-", linewidth=2.0, color="purple", label="inter-seed XP")


def plot_results(results_dir, policy_dirs, bot_configs):
    """Plot cross-play and self-play scores across pipeline levels.

    Args:
        results_dir: Directory containing summaries and receiving scores.png.
        policy_dirs: Ordered model names and checkpoint directories.
        bot_configs: Bot configuration mapping whose key order sets plot order.

    Returns:
        None.
    """
    model_names, summaries, full_data = _load_plot_summaries(results_dir, policy_dirs)

    bot_keys = list(bot_configs.keys())
    all_keys = ["sp"] + bot_keys
    x = np.arange(len(model_names))

    # Compute avg XP score (mean over bots, excluding sp) per model
    avg_scores = []
    for s in summaries:
        bot_vals = [s[k] for k in bot_keys if s.get(k) is not None]
        avg_scores.append(float(np.mean(bot_vals)) if bot_vals else None)

    # Extract inter-seed XP scores
    inter_seed_scores = [d.get("inter_seed_xp_mean") for d in full_data]

    fig, ax = plt.subplots(figsize=(max(8, len(model_names) * 1.5), 5))
    for key in all_keys:
        scores = [s.get(key) for s in summaries]
        valid = [(i, v) for i, v in enumerate(scores) if v is not None]
        if not valid:
            continue
        xi, yi = zip(*valid)
        linestyle = "-" if key == "sp" else "--"
        marker = "o" if key == "sp" else "s"
        ax.plot(list(xi), list(yi), marker=marker, linestyle=linestyle, label=key)

    _draw_summary_lines(ax, avg_scores, inter_seed_scores)

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_title(f"Pipeline eval: {results_dir.name}")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 25)

    plot_path = results_dir / "scores.png"
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved to: {plot_path}")

