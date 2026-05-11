#!/usr/bin/env python3
"""
Evaluate the 8 pipeline-combined models vs wilflame across seeds 0-3 — fully parallel.

Requires 32 pre-started bot servers (n_models × n_seeds), passed via --bot-urls.
URLs are ordered: model0_seed0, model0_seed1, ..., model0_seed3, model1_seed0, ...

Output per model:
    LOG_DIR/<label>/seed_0.txt  ... seed_3.txt   (full eval_vs_wilflame.py output)
    LOG_DIR/<label>/aggregate.txt                 (mean ± SEM across seeds)

Usage:
    python eval_vs_wilflame_pipeline_combined_seeds.py --bot-urls ws://localhost:8810 ... (32 urls)
    python eval_vs_wilflame_pipeline_combined_seeds.py --bot-urls ws://localhost:8810 ... --dry-run
    python eval_vs_wilflame_pipeline_combined_seeds.py --bot-urls ws://localhost:8810 ... --num-games 200
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

PIPELINE_DIR = "/home/shashank/src/obl/obl_train/models/pipeline_v2"

MODELS = [
    ("OBL L4",               "OBL_OBL_L4"),
    ("IPPO",                 "IPPO_MAXENT_IPPO_MAXENT_L0"),
    ("IPPO+RS",              "IPPO_MAXENT_COMBINED_IPPO_MAXENT_L0_R_MIX_0.2_0.2_0.2_0.2_0.2_0.2"),
    ("OBL+BI+AM (L0)",       "OBL_BI_COMBINED_OBL_L4"),
    ("OBL+BI+RS (L1)",       "OBL_BI_L1RS_COMBINED_OBL_L4"),
    ("OBL+BI+RS (ALL L)",    "OBL_BI_RS_COMBINED_OBL_L4"),
    ("OBL+BI+AM (ALL L)",    "OBL_BI_RE_COMBINED_OBL_L4"),
    ("OBL+BI+AM+RS (ALL L)", "OBL_BI_RE_RS_COMBINED_OBL_L4"),
]

NUM_SEEDS = 4
NUM_GAMES = 1000
BOT_SEAT = 0
CONVENTION = "HGroup"
LEVEL = 1

LOG_DIR = "/home/shashank/src/obl/obl_train/proxy_eval/wilflame_logs/pipeline_combined_seeds"

PROXY_EVAL_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROXY_EVAL_DIR))

from run_pipeline_eval import find_policy_dirs, make_model_cfg  # noqa: E402

TOTAL_SERVERS = len(MODELS) * NUM_SEEDS  # 32


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def label_to_dirname(label: str) -> str:
    return label.replace(" ", "_").replace("+", "p").replace("(", "").replace(")", "")


def match_model(all_dirs, model_filter):
    matches = [(name, d) for name, d in all_dirs if model_filter in name]
    if not matches:
        print(f"ERROR: no model matching '{model_filter}' found in {PIPELINE_DIR}",
              file=sys.stderr)
        sys.exit(1)
    if len(matches) > 1:
        print(f"WARNING: multiple matches for '{model_filter}': {[m[0] for m in matches]}",
              file=sys.stderr)
        print(f"  Using first: {matches[0][0]}", file=sys.stderr)
    return matches[0]


def find_seed_checkpoints(checkpoint_dir: Path, num_seeds: int) -> list:
    """Return the first `num_seeds` .safetensors files sorted alphabetically (seeds 0, 1, 2, ...)."""
    candidates = sorted(checkpoint_dir.glob("*.safetensors"))
    if not candidates:
        print(f"ERROR: no .safetensors checkpoints in {checkpoint_dir}", file=sys.stderr)
        sys.exit(1)
    if len(candidates) < num_seeds:
        print(f"WARNING: only {len(candidates)} seed(s) in {checkpoint_dir}, "
              f"requested {num_seeds}", file=sys.stderr)
    return candidates[:num_seeds]


def parse_final_line(log_path: str):
    """Extract (mean, sem, bor) from the 'Final:' line. Returns None if not found."""
    try:
        with open(log_path) as f:
            content = f.read()
        m = re.search(r"Final:\s*([\d.]+)\s*±\s*([\d.]+)\s*\(bomb-out rate:\s*([\d.]+)\)", content)
        if m:
            return float(m.group(1)), float(m.group(2)), float(m.group(3))
    except Exception:
        pass
    return None


def write_aggregate(model_dir: str, seed_results: list, label: str):
    """
    seed_results: list of (mean, sem, bor) per seed, or None for failed seeds.
    Writes aggregate.txt with per-seed table and combined stats.
    """
    valid = [(i, r) for i, r in enumerate(seed_results) if r is not None]
    means = [r[0] for _, r in valid]
    bors  = [r[2] for _, r in valid]

    lines = [f"=== {label} — wilflame crossplay, seeds 0-{len(seed_results)-1} ===\n\n"]
    lines.append(f"{'Seed':<8}  {'Mean':>8}  {'SEM':>6}  {'BOR':>6}\n")
    lines.append("-" * 36 + "\n")
    for i, r in enumerate(seed_results):
        if r is None:
            lines.append(f"seed_{i:<3}   {'FAILED':>8}\n")
        else:
            lines.append(f"seed_{i:<3}   {r[0]:>8.3f}  {r[1]:>6.3f}  {r[2]:>6.4f}\n")
    lines.append("-" * 36 + "\n")

    if means:
        agg_mean = np.mean(means)
        agg_sem  = np.std(means, ddof=1) / np.sqrt(len(means)) if len(means) > 1 else 0.0
        agg_bor  = np.mean(bors)
        lines.append(f"{'Agg':<8}   {agg_mean:>8.3f}  {agg_sem:>6.3f}  {agg_bor:>6.4f}\n")
        lines.append(f"\nAggregate: {agg_mean:.3f} ± {agg_sem:.3f}  "
                     f"(bomb-out rate: {agg_bor:.4f}  n_seeds={len(means)})\n")
    else:
        lines.append("Aggregate: all seeds failed.\n")

    agg_path = os.path.join(model_dir, "aggregate.txt")
    with open(agg_path, "w") as f:
        f.writelines(lines)
    return agg_path


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_all_parallel(steps, bot_urls, args, tmp_dir):
    """
    Launch all n_models × n_seeds subprocesses simultaneously.
    bot_urls is a flat list ordered: model0_seed0, model0_seed1, ..., model7_seed3.
    """
    os.makedirs(LOG_DIR, exist_ok=True)

    procs = []   # (proc, log_f, label, seed_idx, log_path)
    url_idx = 0

    for label, checkpoint_dir, seed_files in steps:
        model_dir = os.path.join(LOG_DIR, label_to_dirname(label))
        os.makedirs(model_dir, exist_ok=True)

        for seed_idx, seed_file in enumerate(seed_files):
            bot_url = bot_urls[url_idx]
            url_idx += 1

            cfg_path = os.path.join(
                tmp_dir, f"cfg_{label_to_dirname(label)}_seed{seed_idx}.yaml"
            )
            make_model_cfg(checkpoint_dir, cfg_path, params_path=seed_file)

            log_path = os.path.join(model_dir, f"seed_{seed_idx}.txt")

            cmd = [
                sys.executable, "-u", "eval_vs_wilflame.py",
                "--policy-cfg", cfg_path,
                "--bot-url", bot_url,
                "--num-games", str(args.num_games),
                "--bot-seat", str(args.bot_seat),
                "--convention", CONVENTION,
                "--level", str(LEVEL),
            ]

            print(f"  {label:<26}  seed={seed_idx}  url={bot_url}  ckpt={seed_file.name}")
            if args.dry_run:
                print("    [dry-run] " + " ".join(cmd))
                procs.append((None, None, label, seed_idx, log_path))
                continue

            log_f = open(log_path, "w")
            log_f.write(f"# {label}  seed={seed_idx}  ckpt={seed_file}\n\n")
            log_f.flush()
            proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
            procs.append((proc, log_f, label, seed_idx, log_path))

    if args.dry_run:
        return

    print(f"\nAll {len(procs)} evals running in parallel — waiting...")

    # Collect results grouped by label
    results_by_label = {label: [None] * len(seed_files)
                        for label, _, seed_files in steps}

    failed = []
    for proc, log_f, label, seed_idx, log_path in procs:
        proc.wait()
        log_f.close()
        status = "OK" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
        result = parse_final_line(log_path) if proc.returncode == 0 else None
        if result:
            mean, sem, bor = result
            print(f"  {label:<26}  seed={seed_idx}  {status}  mean={mean:.3f} ± {sem:.3f}  bor={bor:.4f}")
        else:
            print(f"  {label:<26}  seed={seed_idx}  {status}")
            failed.append((label, seed_idx))
        results_by_label[label][seed_idx] = result

    # Write per-model aggregate files
    print()
    print(f"{'Model':<28}  {'Mean':>7}  {'±SEM':>6}  {'BOR':>6}  {'n':>2}")
    print("-" * 58)
    for label, _, seed_files in steps:
        seed_results = results_by_label[label]
        agg_path = write_aggregate(
            os.path.join(LOG_DIR, label_to_dirname(label)), seed_results, label
        )
        valid = [r for r in seed_results if r is not None]
        if valid:
            means = [r[0] for r in valid]
            bors  = [r[2] for r in valid]
            agg_mean = np.mean(means)
            agg_sem  = np.std(means, ddof=1) / np.sqrt(len(means)) if len(means) > 1 else 0.0
            agg_bor  = np.mean(bors)
            print(f"  {label:<26}  {agg_mean:>7.3f}  {agg_sem:>6.3f}  {agg_bor:>6.4f}  {len(means):>2}")
        else:
            print(f"  {label:<26}  FAILED")

    if failed:
        print(f"\nERROR: {len(failed)} eval(s) failed: {failed}", file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bot-urls", nargs="+", required=True, metavar="URL",
                        help=f"{TOTAL_SERVERS} URLs required (n_models={len(MODELS)} × "
                             f"n_seeds={NUM_SEEDS}), ordered model0_seed0 … model7_seed3. "
                             "Use the Makefile wilflame-pipeline-seeds-servers-start target.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--num-games", type=int, default=NUM_GAMES)
    parser.add_argument("--bot-seat", type=int, default=BOT_SEAT, choices=[0, 1])
    return parser.parse_args()


def main():
    args = parse_args()

    if len(args.bot_urls) != TOTAL_SERVERS:
        print(f"ERROR: --bot-urls requires exactly {TOTAL_SERVERS} URLs "
              f"({len(MODELS)} models × {NUM_SEEDS} seeds), got {len(args.bot_urls)}",
              file=sys.stderr)
        sys.exit(1)

    all_dirs = find_policy_dirs(PIPELINE_DIR)

    steps = []
    print(f"pipeline-combined seeds eval: {len(MODELS)} models × {NUM_SEEDS} seeds "
          f"= {TOTAL_SERVERS} parallel evals")
    url_idx = 0
    for label, model_filter in MODELS:
        model_name, checkpoint_dir = match_model(all_dirs, model_filter)
        seed_files = find_seed_checkpoints(checkpoint_dir, NUM_SEEDS)
        print(f"  {label:<26}  {len(seed_files)} seed(s)  ckpt_dir={checkpoint_dir.name}")
        for i, sf in enumerate(seed_files):
            print(f"    seed_{i}: {sf.name}  url={args.bot_urls[url_idx]}")
            url_idx += 1
        steps.append((label, checkpoint_dir, seed_files))
    print()

    with tempfile.TemporaryDirectory() as tmp_dir:
        run_all_parallel(steps, args.bot_urls, args, tmp_dir)

    print("\nSweep complete.")


if __name__ == "__main__":
    main()
