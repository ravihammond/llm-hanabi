#!/usr/bin/env python3
"""
Plot KL weight vs XP score for BC vs IPPO-HDR sweep (1M and 100k).

Reads log files produced by eval_bc_vs_ippo_1M.py / eval_bc_vs_ippo_100k.py.
Each log contains a line like:
    Cross-play result over N rollouts: MEAN ± SEM

Usage:
    python plot_bc_vs_ippo_kl.py
    python plot_bc_vs_ippo_kl.py --out kl_vs_score.png
"""

import argparse
import os
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LOG_DIR_1M = "/home/shashank/src/obl/obl_train/proxy_eval/wilflame_logs/bc_vs_ippo_1M"
LOG_DIR_100K = "/home/shashank/src/obl/obl_train/proxy_eval/wilflame_logs/bc_vs_ippo_100k"

RESULT_RE = re.compile(r"Cross-play result over \d+ rollouts:\s*([\d.]+)\s*±\s*([\d.]+)")


def kl_tag_to_float(tag):
    """Convert 'kl005' -> 0.05, 'kl0025' -> 0.025, etc."""
    kl_str = tag[2:]  # strip 'kl'
    return float(kl_str[0] + "." + kl_str[1:])


def parse_log(path):
    """Return (mean, sem) from a sample_crossplay log, or None if not found."""
    try:
        text = open(path).read()
    except FileNotFoundError:
        return None
    m = RESULT_RE.search(text)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))


def load_results(log_dir):
    """
    Returns dict: kl_value -> {"bc_vs_ippo": (mean, sem), "ippo_vs_bc": (mean, sem)}
    """
    results = {}
    if not os.path.isdir(log_dir):
        print(f"WARNING: log dir not found: {log_dir}", file=sys.stderr)
        return results

    for fname in os.listdir(log_dir):
        if not fname.endswith(".log"):
            continue
        stem = fname[:-4]  # e.g. "bc_vs_kl005" or "kl005_vs_bc"

        if stem.startswith("bc_vs_"):
            tag = stem[len("bc_vs_"):]
            key = "bc_vs_ippo"
        elif stem.endswith("_vs_bc"):
            tag = stem[: -len("_vs_bc")]
            key = "ippo_vs_bc"
        else:
            continue

        try:
            kl = kl_tag_to_float(tag)
        except (ValueError, IndexError):
            continue

        result = parse_log(os.path.join(log_dir, fname))
        if result is None:
            print(f"  WARNING: no result in {fname}", file=sys.stderr)
            continue

        results.setdefault(kl, {})[key] = result

    return results


def plot(results_1m, results_100k, out_path):
    fig, ax = plt.subplots(figsize=(7, 5))

    for results, label, color in [
        (results_1m, "1M", "tab:blue"),
        (results_100k, "100k", "tab:orange"),
    ]:
        if not results:
            continue

        kls = sorted(results.keys())
        means_bc_vs, sems_bc_vs = [], []
        means_ippo_vs, sems_ippo_vs = [], []
        means_avg, sems_avg = [], []

        for kl in kls:
            d = results[kl]
            if "bc_vs_ippo" in d and "ippo_vs_bc" in d:
                m1, s1 = d["bc_vs_ippo"]
                m2, s2 = d["ippo_vs_bc"]
                means_bc_vs.append(m1);   sems_bc_vs.append(s1)
                means_ippo_vs.append(m2); sems_ippo_vs.append(s2)
                means_avg.append((m1 + m2) / 2)
                sems_avg.append(np.sqrt(s1**2 + s2**2) / 2)
            elif "bc_vs_ippo" in d:
                m1, s1 = d["bc_vs_ippo"]
                means_bc_vs.append(m1); sems_bc_vs.append(s1)
            elif "ippo_vs_bc" in d:
                m2, s2 = d["ippo_vs_bc"]
                means_ippo_vs.append(m2); sems_ippo_vs.append(s2)

        kls_arr = np.array(kls)

        if means_avg:
            ax.errorbar(kls_arr, means_avg, yerr=sems_avg,
                        label=f"{label} avg", color=color,
                        marker="o", linewidth=2, capsize=4)
        if means_bc_vs and not means_avg:
            ax.errorbar(kls_arr[:len(means_bc_vs)], means_bc_vs, yerr=sems_bc_vs,
                        label=f"{label} bc→ippo", color=color,
                        marker="^", linestyle="--", capsize=4, alpha=0.7)
        if means_ippo_vs and not means_avg:
            ax.errorbar(kls_arr[:len(means_ippo_vs)], means_ippo_vs, yerr=sems_ippo_vs,
                        label=f"{label} ippo→bc", color=color,
                        marker="v", linestyle=":", capsize=4, alpha=0.7)

    ax.set_xscale("log")
    ax.set_xlabel("KL weight (bc_policy_kl_weight)", fontsize=12)
    ax.set_ylabel("Mean XP score", fontsize=12)
    ax.set_title("BC vs IPPO-HDR cross-play by KL weight", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")

    # Also print a table
    print("\nResults table:")
    print(f"{'KL':>8}  {'1M avg':>10}  {'100k avg':>10}")
    all_kls = sorted(set(results_1m) | set(results_100k))
    for kl in all_kls:
        def avg_str(results):
            d = results.get(kl, {})
            if "bc_vs_ippo" in d and "ippo_vs_bc" in d:
                m = (d["bc_vs_ippo"][0] + d["ippo_vs_bc"][0]) / 2
                return f"{m:.3f}"
            return "  —  "
        print(f"{kl:>8.4f}  {avg_str(results_1m):>10}  {avg_str(results_100k):>10}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="kl_vs_score.png")
    parser.add_argument("--log-dir-1m", default=LOG_DIR_1M)
    parser.add_argument("--log-dir-100k", default=LOG_DIR_100K)
    return parser.parse_args()


def main():
    args = parse_args()
    results_1m = load_results(args.log_dir_1m)
    results_100k = load_results(args.log_dir_100k)

    if not results_1m and not results_100k:
        print("ERROR: no results found in either log dir.", file=sys.stderr)
        sys.exit(1)

    print(f"1M:   {len(results_1m)} KL values loaded from {args.log_dir_1m}")
    print(f"100k: {len(results_100k)} KL values loaded from {args.log_dir_100k}")

    plot(results_1m, results_100k, args.out)


if __name__ == "__main__":
    main()
