#!/usr/bin/env python3
"""
Cross-play the 1M BC model against each 1M IPPO-HDR KL-sweep model (both seat orderings).

Runs sample_crossplay.py for bc_vs_kl* and kl*_vs_bc in parallel.

Usage:
    python eval_bc_vs_ippo_1M.py
    python eval_bc_vs_ippo_1M.py --dry-run
    python eval_bc_vs_ippo_1M.py --num-rollouts 1024
"""

import argparse
import glob
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

PROXY_EVAL_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROXY_EVAL_DIR))
from plot_bc_vs_ippo_kl import load_results, plot  # noqa: E402

IPPO_HDR_BASE = "/home/shashank/src/obl/obl_train/models/pipeline_v2/wilflame/models/1M/ah2ac2/ippo_hdr/min0_cleaned"
BC_CFG = "/home/shashank/src/obl/obl_train/proxy_eval/eval_configs/wilflame_bc.yaml"

NUM_ROLLOUTS = 4096
LOG_DIR = "/home/shashank/src/obl/obl_train/proxy_eval/wilflame_logs/bc_vs_ippo_1M"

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


def find_kl_dirs(base):
    dirs = sorted(glob.glob(os.path.join(base, "kl*")))
    if not dirs:
        print(f"ERROR: no kl* dirs found in {base}", file=sys.stderr)
        sys.exit(1)
    return dirs


def find_checkpoint(model_dir):
    candidates = glob.glob(os.path.join(model_dir, "*.safetensors"))
    if not candidates:
        print(f"ERROR: no checkpoint in {model_dir}", file=sys.stderr)
        sys.exit(1)
    return sorted(candidates)[-1]


def write_ippo_cfg(params_path, tmp_dir, tag):
    cfg = {
        "type": "rl_bc",
        "params_path": params_path,
        "network": NETWORK_CFG,
        "VERIFIER_TYPE": "h-group",
        "CONVENTIONS": ["play"],
    }
    path = os.path.join(tmp_dir, f"ippo_cfg_{tag}.yaml")
    with open(path, "w") as f:
        yaml.dump(cfg, f)
    return path


def run_all_parallel(kl_dirs, args, tmp_dir):
    os.makedirs(LOG_DIR, exist_ok=True)

    procs = []
    for kl_dir in kl_dirs:
        tag = Path(kl_dir).name
        checkpoint = find_checkpoint(kl_dir)
        ippo_cfg = write_ippo_cfg(checkpoint, tmp_dir, tag)

        for label, pol1, pol2 in [
            (f"bc_vs_{tag}", BC_CFG, ippo_cfg),
            (f"{tag}_vs_bc", ippo_cfg, BC_CFG),
        ]:
            log_path = os.path.join(LOG_DIR, f"{label}.log")
            cmd = [
                sys.executable, "-u", "sample_crossplay.py",
                *CROSSPLAY_ARGS,
                "--num_rollouts", str(args.num_rollouts),
                "--pol1_cfg", pol1,
                "--pol2_cfg", pol2,
            ]
            print(f"  {label:<25s}  ckpt={Path(checkpoint).name}")
            if args.dry_run:
                print("    [dry-run] " + " ".join(cmd))
                continue

            log_f = open(log_path, "w")
            proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
            procs.append((proc, log_f, label, log_path))

    if args.dry_run:
        return

    print(f"\nAll {len(procs)} runs in parallel — waiting...")
    failed = []
    for proc, log_f, label, log_path in procs:
        proc.wait()
        log_f.close()
        status = "OK" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
        print(f"  {label:<25s}  {status}")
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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--num-rollouts", type=int, default=NUM_ROLLOUTS)
    return parser.parse_args()


def main():
    args = parse_args()
    kl_dirs = find_kl_dirs(IPPO_HDR_BASE)
    print(f"BC vs 1M IPPO-HDR sweep: {len(kl_dirs)} models x 2 orderings = {len(kl_dirs)*2} runs")
    for d in kl_dirs:
        print(f"  {Path(d).name}")
    print()

    with tempfile.TemporaryDirectory() as tmp_dir:
        run_all_parallel(kl_dirs, args, tmp_dir)

    if not args.dry_run:
        out = os.path.join(LOG_DIR, "kl_vs_score.png")
        plot(load_results(LOG_DIR), {}, out)

    print("\nDone.")


if __name__ == "__main__":
    main()
