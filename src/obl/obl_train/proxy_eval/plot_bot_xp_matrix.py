#!/usr/bin/env python3
"""
Parse bot SP/XP log files produced by `make proxy-eval-bot-sp-xp` and
save + plot the full cross-play matrix.

Usage:
    python plot_bot_xp_matrix.py [--log-dir RESULTS/bot_sp] [--out-dir RESULTS/bot_sp]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BOTS = ["bc1", "bc2", "vae1", "vae2", "vae3", "wilflame_l1"]


def parse_score(text: str):
    m = re.search(r"Cross-play result[^:]*:\s*([\d.]+)", text)
    return float(m.group(1)) if m else None


def build_matrix(log_dir: Path):
    n = len(BOTS)
    matrix = np.full((n, n), np.nan)

    for i, b1 in enumerate(BOTS):
        for j, b2 in enumerate(BOTS):
            log_file = log_dir / f"{b1}_{b2}.log"
            if not log_file.exists():
                print(f"  WARNING: missing {log_file.name}", file=sys.stderr)
                continue
            score = parse_score(log_file.read_text())
            if score is None:
                print(f"  WARNING: no score found in {log_file.name}", file=sys.stderr)
                continue
            matrix[i, j] = score

    return matrix


def save_matrix(matrix: np.ndarray, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    # JSON
    data = {
        "bots": BOTS,
        "matrix": [
            {BOTS[j]: (None if np.isnan(matrix[i, j]) else round(float(matrix[i, j]), 3))
             for j in range(len(BOTS))}
            for i in range(len(BOTS))
        ],
    }
    json_path = out_dir / "bot_xp_matrix.json"
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved {json_path}")

    # CSV
    csv_path = out_dir / "bot_xp_matrix.csv"
    with open(csv_path, "w") as f:
        f.write("," + ",".join(BOTS) + "\n")
        for i, b in enumerate(BOTS):
            row = [f"{matrix[i, j]:.3f}" if not np.isnan(matrix[i, j]) else "" for j in range(len(BOTS))]
            f.write(b + "," + ",".join(row) + "\n")
    print(f"Saved {csv_path}")


def plot_matrix(matrix: np.ndarray, out_dir: Path):
    n = len(BOTS)
    fig, ax = plt.subplots(figsize=(8, 6))

    # Mask NaNs for coloring
    masked = np.ma.array(matrix, mask=np.isnan(matrix))
    im = ax.imshow(masked, vmin=0, vmax=25, cmap="RdYlGn")
    plt.colorbar(im, ax=ax, label="Score (/ 25)")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(BOTS, rotation=45, ha="right")
    ax.set_yticklabels(BOTS)
    ax.set_title("Bot cross-play matrix")

    for i in range(n):
        for j in range(n):
            if not np.isnan(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                        fontsize=9, color="black")

    plt.tight_layout()
    plot_path = out_dir / "bot_xp_matrix.png"
    fig.savefig(plot_path, dpi=150)
    print(f"Saved {plot_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", default="results/bot_sp",
                        help="Directory containing {bot1}_{bot2}.log files")
    parser.add_argument("--out-dir", default=None,
                        help="Output directory for matrix files (default: same as --log-dir)")
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    out_dir = Path(args.out_dir) if args.out_dir else log_dir

    matrix = build_matrix(log_dir)
    save_matrix(matrix, out_dir)
    plot_matrix(matrix, out_dir)

    # Print table to stdout
    print("\nBot XP matrix:")
    header = f"{'':>12s}" + "".join(f"{b:>14s}" for b in BOTS)
    print(header)
    for i, b in enumerate(BOTS):
        row = f"{b:>12s}" + "".join(
            f"{matrix[i, j]:>14.2f}" if not np.isnan(matrix[i, j]) else f"{'—':>14s}"
            for j in range(len(BOTS))
        )
        print(row)


if __name__ == "__main__":
    main()
