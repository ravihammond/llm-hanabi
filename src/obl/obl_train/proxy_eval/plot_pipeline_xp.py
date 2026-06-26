#!/usr/bin/env python3
"""
Plot a single heatmap of proxy-eval XP results across multiple algo result dirs.

Each algo path should be a directory produced by run_pipeline_eval.py, containing
MODEL_NAME/summary.json files (one per model/level).

Rows  = algo labels (one per --labels entry), y-tick = label name.
Cols  = sp + bot names.
Color = mean score.

Use --groups to add a second bracket on the left that groups algos by convention:
    --groups play:IPPO_MAXENT,PLAY,PLAY_L1RS

Usage:
    python plot_pipeline_xp.py path/to/results path/to/results ... \\
        [--labels OBL IPPO_MAXENT PLAY PLAY_L1RS] \\
        [--groups play:IPPO_MAXENT,PLAY,PLAY_L1RS] \\
        [--out heatmap.png] \\
        [--columns sp bc1 bc2 vae1 vae2 vae3 willflame_l1]
"""

import argparse
import json
import sys
import yaml
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

DEFAULT_COLUMNS = ["sp", "bc1", "bc2", "vae1", "vae2", "vae3", "willflame_l1"]


def _read_r_mix(model_dir: Path):
    """Read R_MIX from seed_0/eval_config.yaml if it exists, else parse from dir name."""
    import re
    cfg_path = model_dir / "seed_0" / "eval_config.yaml"
    if cfg_path.exists():
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        r_mix = cfg.get("R_MIX")
        if r_mix is not None:
            return r_mix
    # Fallback: parse R_MIX values from the directory name
    # e.g. "..._R_MIX_0.2_0.2" -> [[0, 0.2, 0], [0, 0.2, 0]]
    m = re.search(r"R_MIX_([\d._]+)$", model_dir.name)
    if m:
        vals = [float(v) for v in m.group(1).split("_") if v]
        return [[0.0, v, 0.0] for v in vals]
    return None


def _r_mix_matches(r_mix, target: float, tol: float = 1e-6) -> bool:
    """
    Return True if the 'played' reward (index 1 of each per-convention triple)
    equals target for every convention.
    e.g. [[0.0, 0.2, 0.0], [0.0, 0.2, 0.0]] matches target=0.2.
    """
    if not r_mix:
        return False
    try:
        return all(abs(float(triple[1]) - target) <= tol for triple in r_mix)
    except (IndexError, TypeError):
        return False


def load_algo_results(algo_path: Path, r_mix_filter=None, model_filter=None):
    """
    Return list of (model_name, mean_scores, sem_scores, extra) sorted by model_name.
    Each scores dict maps column name -> float (None if missing).
    extra is a dict with optional keys: inter_seed_xp_mean, bomb_out_mean, etc.
    If r_mix_filter is set (float), only include models where every R_MIX value equals it.
    If model_filter is set (str), only include models whose name contains that substring.
    """
    results = []
    for summary_path in sorted(algo_path.glob("*/summary.json")):
        model_dir = summary_path.parent
        model_name = model_dir.name
        if model_filter is not None and model_filter not in model_name:
            continue
        if r_mix_filter is not None:
            r_mix = _read_r_mix(model_dir)
            if not _r_mix_matches(r_mix, r_mix_filter):
                continue
        with open(summary_path) as f:
            data = json.load(f)
        mean_scores = data.get("mean", data)  # fall back to top-level if no "mean" key
        sem_scores  = data.get("sem", {})
        extra = {
            "inter_seed_xp_mean": data.get("inter_seed_xp_mean"),
            "inter_seed_xp_sem": data.get("inter_seed_xp_sem"),
            "bomb_out_mean": data.get("bomb_out_mean"),
            "bomb_out_sem": data.get("bomb_out_sem"),
        }
        results.append((model_name, mean_scores, sem_scores, extra))
    return results


def shorten(name: str, max_len: int = 30) -> str:
    return name if len(name) <= max_len else "…" + name[-(max_len - 1):]


def build_heatmap_data(algo_labels, algo_results, columns):
    """
    Returns:
        mean_matrix    : (n_rows, n_cols) float array, nan where missing
        sem_matrix     : (n_rows, n_cols) float array, nan where missing
        bor_matrix     : (n_rows, n_cols) float array, nan where missing — bomb-out rates
        bor_sem_matrix : (n_rows, n_cols) float array, nan where missing — bomb-out SEM
        row_labels     : list of row label strings (algo label when group has 1 model,
                         else model name)
        group_sizes    : list of row counts per algo (for drawing dividers)
        extras         : list of extra dicts per row (inter_seed_xp_mean, bomb_out_mean, etc.)
    """
    row_labels = []
    group_sizes = []
    mean_rows = []
    sem_rows  = []
    bor_rows  = []
    bor_sem_rows = []
    extras = []

    for label, results in zip(algo_labels, algo_results):
        group_sizes.append(len(results))
        for model_name, mean_scores, sem_scores, extra in results:
            row_labels.append(label if len(results) == 1 else shorten(model_name))
            mean_rows.append([mean_scores.get(col) for col in columns])
            sem_rows.append([sem_scores.get(col)  for col in columns])
            bor_dict = extra.get("bomb_out_mean", {}) if extra else {}
            bor_rows.append([bor_dict.get(col) if isinstance(bor_dict, dict) else None for col in columns])
            bor_sem_dict = extra.get("bomb_out_sem", {}) if extra else {}
            bor_sem_rows.append([bor_sem_dict.get(col) if isinstance(bor_sem_dict, dict) else None for col in columns])
            extras.append(extra)

    def _to_matrix(rows):
        return np.array(
            [[v if v is not None else np.nan for v in row] for row in rows],
            dtype=float,
        )

    return _to_matrix(mean_rows), _to_matrix(sem_rows), _to_matrix(bor_rows), _to_matrix(bor_sem_rows), row_labels, group_sizes, extras


def plot_heatmap(mean_matrix, sem_matrix, row_labels, col_labels, group_sizes, algo_labels,
                 out_path, groups=None):
    """
    groups: list of (convention_name, [algo_label, ...]) for left-side bracketing.
            Algos not in any group get their own label.
    """
    n_rows, n_cols = mean_matrix.shape

    fig_h = max(4, n_rows * 0.75 + 1.5)
    fig_w = max(6, n_cols * 1.2 + 3.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    masked = np.ma.array(mean_matrix, mask=np.isnan(mean_matrix))
    im = ax.imshow(masked, vmin=0, vmax=25, cmap="RdYlGn", aspect="auto")
    cbar = plt.colorbar(im, ax=ax, label="Score (/ 25)", fraction=0.03, pad=0.02)
    cbar.ax.tick_params(labelsize=13)
    cbar.set_label("Score (/ 25)", fontsize=14)

    # Axis ticks
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([c.upper() for c in col_labels], rotation=40, ha="center", fontsize=14)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=13)

    # Annotate cells: mean (larger) + sem in brackets (smaller) below
    for i in range(n_rows):
        for j in range(n_cols):
            if not np.isnan(mean_matrix[i, j]):
                val = mean_matrix[i, j]
                txt_color = "black" if 8 < val < 20 else "white"
                has_sem = not np.isnan(sem_matrix[i, j]) and sem_matrix[i, j] != 0.0
                mean_y = i - (0.15 if has_sem else 0.0)
                ax.text(j, mean_y, f"{val:.2f}", ha="center", va="center",
                        fontsize=15, color=txt_color)
                if has_sem:
                    ax.text(j, i + 0.22, f"({sem_matrix[i, j]:.2f})", ha="center", va="center",
                            fontsize=12, color=txt_color)

    # Build per-algo row spans as a list (supports duplicate labels)
    algo_spans = []  # list of (start, end), indexed by algo position
    r = 0
    for size in group_sizes:
        algo_spans.append((r, r + size))
        r += size

    # Build label -> [indices] mapping (ordered, for nth-occurrence matching)
    from collections import defaultdict
    label_occurrences = defaultdict(list)
    for i, label in enumerate(algo_labels):
        label_occurrences[label].append(i)

    # Resolve explicit convention groups using nth-occurrence matching:
    # each group consumes the next unused occurrence of each label it references.
    label_cursor = defaultdict(int)
    explicit_spans = []   # (name, start, end)
    grouped_indices = set()
    for conv_name, glabels in (groups or []):
        indices = []
        for l in glabels:
            occs = label_occurrences[l]
            cur  = label_cursor[l]
            if cur < len(occs):
                indices.append(occs[cur])
                label_cursor[l] += 1
        if not indices:
            continue
        starts = [algo_spans[i][0] for i in indices]
        ends   = [algo_spans[i][1] for i in indices]
        explicit_spans.append((conv_name, min(starts), max(ends)))
        grouped_indices.update(indices)

    # Convention boundaries = start of each explicit group + each ungrouped algo
    conv_boundaries = (
        {s for _, s, _ in explicit_spans if s > 0}
        | {algo_spans[i][0] for i in range(len(algo_labels))
           if i not in grouped_indices and algo_spans[i][0] > 0}
    )

    # Draw horizontal dividers between every algo group
    r = 0
    for i, size in enumerate(group_sizes):
        if i > 0:
            if r in conv_boundaries:
                ax.axhline(r - 0.5, color="black", linewidth=2.0)
            else:
                ax.axhline(r - 0.5, color="#555555", linewidth=0.8, linestyle="--")
        r += size

    # Draw bold labels only for explicit convention groups, pushed left of y-ticks
    for conv_name, start, end in explicit_spans:
        mid = (start + end) / 2 - 0.5
        ax.annotate(
            conv_name,
            xy=(-0.22, 1 - (mid + 0.5) / n_rows),
            xycoords="axes fraction",
            fontsize=12,
            fontweight="bold",
            va="center",
            ha="right",
            clip_on=False,
        )


    plt.tight_layout()
    plt.subplots_adjust(left=0.25)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved {out_path}")
    plt.close(fig)


def plot_bor_heatmap(bor_matrix, bor_sem_matrix, row_labels, col_labels, group_sizes, algo_labels,
                     out_path, groups=None):
    """Plot a bomb-out rate heatmap (same layout as score heatmap)."""
    n_rows, n_cols = bor_matrix.shape
    if np.all(np.isnan(bor_matrix)):
        print(f"  No bomb-out data available, skipping {out_path}")
        return

    fig_h = max(4, n_rows * 0.75 + 1.5)
    fig_w = max(6, n_cols * 1.2 + 3.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    masked = np.ma.array(bor_matrix, mask=np.isnan(bor_matrix))
    im = ax.imshow(masked, vmin=0, vmax=1, cmap="RdYlGn_r", aspect="auto")
    cbar = plt.colorbar(im, ax=ax, label="Bomb-out rate", fraction=0.03, pad=0.02)
    cbar.ax.tick_params(labelsize=13)
    cbar.set_label("Bomb-out rate", fontsize=14)

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([c.upper() for c in col_labels], rotation=40, ha="center", fontsize=14)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=13)

    for i in range(n_rows):
        for j in range(n_cols):
            if not np.isnan(bor_matrix[i, j]):
                val = bor_matrix[i, j]
                txt_color = "black" if 0.2 < val < 0.8 else "white"
                has_sem = not np.isnan(bor_sem_matrix[i, j]) and bor_sem_matrix[i, j] != 0.0
                mean_y = i - (0.15 if has_sem else 0.0)
                ax.text(j, mean_y, f"{val:.2f}", ha="center", va="center",
                        fontsize=15, color=txt_color)
                if has_sem:
                    ax.text(j, i + 0.22, f"({bor_sem_matrix[i, j]:.2f})", ha="center", va="center",
                            fontsize=12, color=txt_color)

    # Draw group dividers (same logic as score heatmap)
    from collections import defaultdict
    algo_spans = []
    r = 0
    for size in group_sizes:
        algo_spans.append((r, r + size))
        r += size

    label_occurrences = defaultdict(list)
    for i, label in enumerate(algo_labels):
        label_occurrences[label].append(i)

    label_cursor = defaultdict(int)
    explicit_spans = []
    grouped_indices = set()
    for conv_name, glabels in (groups or []):
        indices = []
        for l in glabels:
            occs = label_occurrences[l]
            cur = label_cursor[l]
            if cur < len(occs):
                indices.append(occs[cur])
                label_cursor[l] += 1
        if not indices:
            continue
        starts = [algo_spans[i][0] for i in indices]
        ends = [algo_spans[i][1] for i in indices]
        explicit_spans.append((conv_name, min(starts), max(ends)))
        grouped_indices.update(indices)

    conv_boundaries = (
        {s for _, s, _ in explicit_spans if s > 0}
        | {algo_spans[i][0] for i in range(len(algo_labels))
           if i not in grouped_indices and algo_spans[i][0] > 0}
    )

    r = 0
    for i, size in enumerate(group_sizes):
        if i > 0:
            if r in conv_boundaries:
                ax.axhline(r - 0.5, color="black", linewidth=2.0)
            else:
                ax.axhline(r - 0.5, color="#555555", linewidth=0.8, linestyle="--")
        r += size

    for conv_name, start, end in explicit_spans:
        mid = (start + end) / 2 - 0.5
        ax.annotate(
            conv_name,
            xy=(-0.22, 1 - (mid + 0.5) / n_rows),
            xycoords="axes fraction",
            fontsize=12,
            fontweight="bold",
            va="center",
            ha="right",
            clip_on=False,
        )

    plt.tight_layout()
    plt.subplots_adjust(left=0.25)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved {out_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("algo_paths", nargs="+", metavar="PATH",
                        help="Result directories produced by run_pipeline_eval.py (one per algo).")
    parser.add_argument("--labels", nargs="+", default=None, metavar="LABEL",
                        help="Display names for each algo path (default: directory name).")
    parser.add_argument("--columns", nargs="+", default=DEFAULT_COLUMNS, metavar="COL",
                        help=f"Columns to show (default: {' '.join(DEFAULT_COLUMNS)}).")
    parser.add_argument("--out", default="pipeline_xp.png",
                        help="Output PNG path (default: pipeline_xp.png).")
    parser.add_argument("--r-mix", nargs="+", default=None, metavar="VALUE",
                        help="Positional R_MIX filter, one per algo path. "
                             "Use _ for no filter. Only models where every R_MIX played reward "
                             "equals VALUE are included (e.g. --r-mix _ _ 0.2 _ _).")
    parser.add_argument("--model-filters", nargs="+", default=None, metavar="SUBSTR",
                        help="Positional model-name filter, one per algo path. "
                             "Use _ for no filter. Only models whose name contains SUBSTR "
                             "are included (e.g. --model-filters OBL_OBL_L4 _ OBL_BI_PLAY_OBL_L4).")
    parser.add_argument("--groups", nargs="+", default=None, metavar="NAME:LABEL1,LABEL2",
                        help="Convention groups for left-side bracketing. "
                             "Format: NAME:LABEL1,LABEL2,... "
                             "(e.g. --groups play:IPPO_MAXENT,PLAY,PLAY_L1RS). "
                             "Algos not in any group get their own label.")
    args = parser.parse_args()

    algo_paths = [Path(p) for p in args.algo_paths]

    # Validate
    for p in algo_paths:
        if not p.is_dir():
            print(f"ERROR: not a directory: {p}", file=sys.stderr)
            sys.exit(1)

    # Labels default to directory names
    labels = args.labels or [p.name for p in algo_paths]
    if len(labels) != len(algo_paths):
        print("ERROR: --labels count must match number of paths.", file=sys.stderr)
        sys.exit(1)

    # Parse positional --model-filters (one per path, _ = no filter)
    raw_mf = (args.model_filters or []) + ['_'] * len(algo_paths)
    model_filters = [v if v != '_' else None for v in raw_mf[:len(algo_paths)]]

    # Parse positional --r-mix (one per path, _ = no filter)
    raw_rm = (args.r_mix or []) + ['_'] * len(algo_paths)
    r_mix_filters = [float(v) if v != '_' else None for v in raw_rm[:len(algo_paths)]]

    # Parse --groups: [(name, [label, ...])]
    groups = []
    for entry in (args.groups or []):
        if ":" not in entry:
            print(f"ERROR: --groups entries must be NAME:LABEL1,..., got {entry!r}", file=sys.stderr)
            sys.exit(1)
        name, lbls = entry.split(":", 1)
        groups.append((name, lbls.split(",")))

    # Load results
    algo_results = [
        load_algo_results(p, r_mix_filter=r_mix_filters[i], model_filter=model_filters[i])
        for i, p in enumerate(algo_paths)
    ]

    for label, results in zip(labels, algo_results):
        if not results:
            print(f"WARNING: no results found for {label}", file=sys.stderr)

    mean_matrix, sem_matrix, bor_matrix, bor_sem_matrix, row_labels, group_sizes, extras = build_heatmap_data(labels, algo_results, args.columns)

    if mean_matrix.size == 0:
        print("ERROR: no data found.", file=sys.stderr)
        sys.exit(1)

    # Insert inter-seed XP as second column (after sp) — scores only, not bor
    has_isxp = any(e.get("inter_seed_xp_mean") is not None for e in extras)
    if has_isxp:
        isxp_mean_col = np.array([e.get("inter_seed_xp_mean") if e.get("inter_seed_xp_mean") is not None else np.nan for e in extras], dtype=float).reshape(-1, 1)
        isxp_sem_col = np.array([e.get("inter_seed_xp_sem") if e.get("inter_seed_xp_sem") is not None else np.nan for e in extras], dtype=float).reshape(-1, 1)
        # Insert after sp (index 0) if sp is the first column, else prepend
        sp_idx = args.columns.index("sp") + 1 if "sp" in args.columns else 0
        mean_matrix = np.column_stack([mean_matrix[:, :sp_idx], isxp_mean_col, mean_matrix[:, sp_idx:]])
        sem_matrix = np.column_stack([sem_matrix[:, :sp_idx], isxp_sem_col, sem_matrix[:, sp_idx:]])
        display_columns = list(args.columns[:sp_idx]) + ["isxp"] + list(args.columns[sp_idx:])
    else:
        display_columns = list(args.columns)

    # Bor columns: same as base columns (no isxp)
    bor_display_columns = list(args.columns)

    # Append "bot-avg" column: mean across bot columns only (exclude sp and isxp)
    bot_col_indices = [i for i, c in enumerate(display_columns) if c not in ("sp", "isxp")]
    if bot_col_indices:
        avg_mean = np.nanmean(mean_matrix[:, bot_col_indices], axis=1, keepdims=True)
        bot_sems = sem_matrix[:, bot_col_indices]
        n_valid = np.sum(~np.isnan(bot_sems), axis=1, keepdims=True).clip(min=1)
        avg_sem = np.sqrt(np.nansum(bot_sems**2, axis=1, keepdims=True)) / n_valid
        mean_matrix = np.column_stack([mean_matrix, avg_mean])
        sem_matrix = np.column_stack([sem_matrix, avg_sem])
        display_columns = display_columns + ["bot-avg"]

    bor_bot_col_indices = [i for i, c in enumerate(bor_display_columns) if c != "sp"]
    if bor_bot_col_indices:
        avg_bor = np.nanmean(bor_matrix[:, bor_bot_col_indices], axis=1, keepdims=True)
        bot_bor_sems = bor_sem_matrix[:, bor_bot_col_indices]
        n_valid_bor = np.sum(~np.isnan(bot_bor_sems), axis=1, keepdims=True).clip(min=1)
        avg_bor_sem = np.sqrt(np.nansum(bot_bor_sems**2, axis=1, keepdims=True)) / n_valid_bor
        bor_matrix = np.column_stack([bor_matrix, avg_bor])
        bor_sem_matrix = np.column_stack([bor_sem_matrix, avg_bor_sem])
        bor_display_columns = bor_display_columns + ["bot-avg"]

    plot_heatmap(mean_matrix, sem_matrix, row_labels, display_columns, group_sizes, labels,
                 args.out, groups=groups or None)

    # Plot bomb-out rate heatmap alongside the score heatmap
    out_path = Path(args.out)
    bor_out_path = out_path.parent / (out_path.stem + "_bor" + out_path.suffix)
    plot_bor_heatmap(bor_matrix, bor_sem_matrix, row_labels, bor_display_columns, group_sizes, labels,
                     bor_out_path, groups=groups or None)

    # Also print a text table
    has_bor = any(e.get("bomb_out_mean") is not None for e in extras)
    extra_cols = []
    if has_bor:
        extra_cols.append("bor_sp")
    header = f"{'Model':<32s}" + "".join(f"{c:>10s}" for c in display_columns + extra_cols)
    print("\n" + header)
    row_idx = 0
    for label, results in zip(labels, algo_results):
        print(f"── {label}")
        for model_name, _, _, extra in results:
            row = f"  {shorten(model_name):<30s}" + "".join(
                f"{mean_matrix[row_idx, j]:>10.3f}" if not np.isnan(mean_matrix[row_idx, j]) else f"{'—':>10s}"
                for j in range(len(display_columns))
            )
            if has_bor:
                bor_mean = extra.get("bomb_out_mean", {})
                v = bor_mean.get("sp") if isinstance(bor_mean, dict) else None
                row += f"{v:>10.4f}" if v is not None else f"{'—':>10s}"
            print(row)
            row_idx += 1


if __name__ == "__main__":
    main()
