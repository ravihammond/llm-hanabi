#!/usr/bin/env python3
"""
Full 4x4 cross-play matrix: BC_100k, IPPO_100k, BC_1M, IPPO_1M.

All 16 ordered pairs (including self-play diagonal) are run in parallel.
Produces a heatmap PNG + CSV + JSON.

Usage:
    python eval_xp_matrix_bc_ippo.py
    python eval_xp_matrix_bc_ippo.py --dry-run
    python eval_xp_matrix_bc_ippo.py --ippo-100k-kl kl01 --ippo-1m-kl kl005
    python eval_xp_matrix_bc_ippo.py --num-rollouts 1024
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

PROXY_EVAL_DIR = Path(__file__).parent.resolve()

# ── model roots ───────────────────────────────────────────────────────────────
BC_BASE_100K = "/home/shashank/src/obl/obl_train/models/pipeline_v2/wilflame/models/100k/ah2ac2/bc/min0"
BC_BASE_1M   = "/home/shashank/src/obl/obl_train/models/pipeline_v2/wilflame/models/1M/ah2ac2/bc/min0_cleaned"
IPPO_BASE_100K = "/home/shashank/src/obl/obl_train/models/pipeline_v2/wilflame/models/100k/ah2ac2/ippo_hdr/min0"
IPPO_BASE_1M   = "/home/shashank/src/obl/obl_train/models/pipeline_v2/wilflame/models/1M/ah2ac2/ippo_hdr/min0_cleaned"

IPPO_KL = "kl005"

NUM_ROLLOUTS = 4096
LOG_DIR = "/home/shashank/src/obl/obl_train/proxy_eval/wilflame_logs/xp_matrix_bc_ippo"

NETWORK_CFG = {
    "preprocessing_features": [1024],
    "lstm_features": [512],
    "postprocessing_features": [256],
    "dropout": 0.5,
    "act_fn": "gelu",
}

CROSSPLAY_ARGS = [
    "--num_players", "2",
    "--seed", "0",
    "--use_jit", "1",
    "--eval_mode", "greedy",
]

RESULT_RE = re.compile(r"Cross-play result over \d+ rollouts:\s*([\d.]+)\s*±\s*([\d.]+)")

AGENTS = ["bc_100k", "ippo_100k", "bc_1m", "ippo_1m"]


# ── checkpoint helpers ────────────────────────────────────────────────────────

def find_bc_checkpoint(base):
    valacc = glob.glob(os.path.join(base, "*_valacc*.safetensors"))
    fallback = glob.glob(os.path.join(base, "*.safetensors"))
    candidates = valacc or fallback
    if not candidates:
        print(f"ERROR: no BC checkpoint in {base}", file=sys.stderr)
        sys.exit(1)
    return sorted(candidates)[-1]


def find_ippo_checkpoint(base, kl_tag):
    kl_dir = os.path.join(base, kl_tag)
    if not os.path.isdir(kl_dir):
        print(f"ERROR: IPPO kl dir not found: {kl_dir}", file=sys.stderr)
        sys.exit(1)
    candidates = glob.glob(os.path.join(kl_dir, "*.safetensors"))
    if not candidates:
        print(f"ERROR: no checkpoint in {kl_dir}", file=sys.stderr)
        sys.exit(1)
    return sorted(candidates)[-1]


# ── config writers ────────────────────────────────────────────────────────────

def write_bc_cfg(params_path, tmp_dir, name):
    cfg = {"type": "bc_lstm", "params_path": params_path, "network": NETWORK_CFG}
    path = os.path.join(tmp_dir, f"{name}.yaml")
    with open(path, "w") as f:
        yaml.dump(cfg, f)
    return path


def write_ippo_cfg(params_path, tmp_dir, name):
    cfg = {
        "type": "rl_bc",
        "params_path": params_path,
        "network": NETWORK_CFG,
        "VERIFIER_TYPE": "h-group",
        "CONVENTIONS": ["play"],
    }
    path = os.path.join(tmp_dir, f"{name}.yaml")
    with open(path, "w") as f:
        yaml.dump(cfg, f)
    return path


# ── run + parse ───────────────────────────────────────────────────────────────

def run_all_parallel(cfgs, args):
    os.makedirs(LOG_DIR, exist_ok=True)
    procs = []

    for i, a1 in enumerate(AGENTS):
        for j, a2 in enumerate(AGENTS):
            label = f"{a1}_vs_{a2}"
            log_path = os.path.join(LOG_DIR, f"{label}.log")
            cmd = [
                sys.executable, "-u",
                str(PROXY_EVAL_DIR / "sample_crossplay.py"),
                *CROSSPLAY_ARGS,
                "--num_rollouts", str(args.num_rollouts),
                "--pol1_cfg", cfgs[a1],
                "--pol2_cfg", cfgs[a2],
            ]
            print(f"  {label}")
            if args.dry_run:
                print("    [dry-run] " + " ".join(cmd))
                continue
            log_f = open(log_path, "w")
            proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT,
                                    cwd=str(PROXY_EVAL_DIR))
            procs.append((proc, log_f, label, log_path))

    if args.dry_run:
        return

    print(f"\nAll {len(procs)} runs in parallel — waiting...")
    failed = []
    for proc, log_f, label, log_path in procs:
        proc.wait()
        log_f.close()
        status = "OK" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
        print(f"  {label:<30s}  {status}")
        if proc.returncode != 0:
            failed.append(label)
        try:
            for line in open(log_path).readlines()[-3:]:
                print(f"    {line}", end="")
        except Exception:
            pass

    if failed:
        print(f"\nERROR: {len(failed)} run(s) failed: {failed}", file=sys.stderr)
        sys.exit(1)


def parse_log(path):
    try:
        text = open(path).read()
    except FileNotFoundError:
        return None
    m = RESULT_RE.search(text)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))


def build_matrix():
    n = len(AGENTS)
    matrix = np.full((n, n), np.nan)
    sems   = np.full((n, n), np.nan)

    for i, a1 in enumerate(AGENTS):
        for j, a2 in enumerate(AGENTS):
            log_path = os.path.join(LOG_DIR, f"{a1}_vs_{a2}.log")
            result = parse_log(log_path)
            if result is None:
                print(f"  WARNING: no result in {a1}_vs_{a2}.log", file=sys.stderr)
            else:
                matrix[i, j], sems[i, j] = result

    return matrix, sems


# ── output ────────────────────────────────────────────────────────────────────

def save_outputs(matrix, sems, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(AGENTS)
    row_means = np.nanmean(matrix, axis=1)

    # JSON
    data = {
        "agents": AGENTS,
        "matrix": [
            {
                **{AGENTS[j]: (None if np.isnan(matrix[i, j]) else round(float(matrix[i, j]), 3))
                   for j in range(n)},
                "avg": None if np.isnan(row_means[i]) else round(float(row_means[i]), 3),
            }
            for i in range(n)
        ],
    }
    json_path = out_dir / "xp_matrix.json"
    json_path.write_text(json.dumps(data, indent=2))
    print(f"Saved {json_path}")

    # CSV
    csv_path = out_dir / "xp_matrix.csv"
    with open(csv_path, "w") as f:
        f.write("," + ",".join(AGENTS) + ",avg\n")
        for i, a in enumerate(AGENTS):
            row = [f"{matrix[i,j]:.3f}" if not np.isnan(matrix[i,j]) else "" for j in range(n)]
            avg = f"{row_means[i]:.3f}" if not np.isnan(row_means[i]) else ""
            f.write(a + "," + ",".join(row) + "," + avg + "\n")
    print(f"Saved {csv_path}")

    return row_means


def plot_matrix(matrix, row_means, out_dir):
    out_dir = Path(out_dir)
    n = len(AGENTS)

    fig, ax = plt.subplots(figsize=(9, 6))
    masked = np.ma.array(matrix, mask=np.isnan(matrix))
    im = ax.imshow(masked, vmin=0, vmax=25, cmap="RdYlGn")
    plt.colorbar(im, ax=ax, label="Score (/ 25)").ax.tick_params(labelsize=11)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(AGENTS, rotation=45, ha="right", fontsize=12)
    ax.set_yticklabels(AGENTS, fontsize=12)
    ax.set_xlabel("Partner (player 2)", fontsize=11)
    ax.set_ylabel("Agent (player 1)", fontsize=11)
    ax.set_title("BC vs IPPO-HDR cross-play matrix (100k / 1M)", fontsize=13)

    for i in range(n):
        for j in range(n):
            v = matrix[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=11)

    plt.tight_layout()
    png_path = out_dir / "xp_matrix.png"
    fig.savefig(png_path, dpi=150)
    print(f"Saved {png_path}")
    plt.close(fig)


def print_table(matrix, row_means):
    n = len(AGENTS)
    header = f"{'':>12s}" + "".join(f"{a:>12s}" for a in AGENTS) + f"{'avg':>12s}"
    print("\n" + header)
    for i, a in enumerate(AGENTS):
        row = "".join(
            f"{matrix[i,j]:>12.2f}" if not np.isnan(matrix[i,j]) else f"{'—':>12s}"
            for j in range(n)
        )
        avg = f"{row_means[i]:>12.2f}" if not np.isnan(row_means[i]) else f"{'—':>12s}"
        print(f"{a:>12s}{row}{avg}")


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--num-rollouts", type=int, default=NUM_ROLLOUTS)
    p.add_argument("--log-dir", default=LOG_DIR)
    p.add_argument("--plot-only", action="store_true",
                   help="Skip eval runs; just (re-)plot from existing logs")
    return p.parse_args()


def main():
    args = parse_args()
    global LOG_DIR
    LOG_DIR = args.log_dir

    bc_100k_ckpt   = find_bc_checkpoint(BC_BASE_100K)
    bc_1m_ckpt     = find_bc_checkpoint(BC_BASE_1M)
    ippo_100k_ckpt = find_ippo_checkpoint(IPPO_BASE_100K, IPPO_KL)
    ippo_1m_ckpt   = find_ippo_checkpoint(IPPO_BASE_1M,   IPPO_KL)

    print("Checkpoints:")
    for name, ckpt in [
        ("bc_100k",   bc_100k_ckpt),
        ("ippo_100k", ippo_100k_ckpt),
        ("bc_1m",     bc_1m_ckpt),
        ("ippo_1m",   ippo_1m_ckpt),
    ]:
        print(f"  {name:<12s}  {Path(ckpt).name}")
    print(f"\n{len(AGENTS)**2} ordered pairs ({len(AGENTS)}x{len(AGENTS)}) → {LOG_DIR}\n")

    if not args.plot_only:
        with tempfile.TemporaryDirectory() as tmp:
            cfgs = {
                "bc_100k":   write_bc_cfg(bc_100k_ckpt,   tmp, "bc_100k"),
                "ippo_100k": write_ippo_cfg(ippo_100k_ckpt, tmp, "ippo_100k"),
                "bc_1m":     write_bc_cfg(bc_1m_ckpt,     tmp, "bc_1m"),
                "ippo_1m":   write_ippo_cfg(ippo_1m_ckpt,  tmp, "ippo_1m"),
            }
            run_all_parallel(cfgs, args)

    if args.dry_run:
        print("\nDone (dry-run).")
        return

    matrix, sems = build_matrix()
    row_means = save_outputs(matrix, sems, LOG_DIR)
    plot_matrix(matrix, row_means, LOG_DIR)
    print_table(matrix, row_means)
    print("\nDone.")


if __name__ == "__main__":
    main()
