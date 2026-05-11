#!/usr/bin/env python3
"""
Evaluate all 100k IPPO-HDR KL-sweep models against the wilflame bot in parallel.

Each model is assigned its own pre-started bot server URL (passed via --bot-urls),
so evals never share global bot state.

Usage:
    python eval_vs_wilflame_100k_sweep.py --bot-urls ws://localhost:8790 ws://localhost:8791 ...
    python eval_vs_wilflame_100k_sweep.py --bot-urls ws://localhost:8790 ... --dry-run
    python eval_vs_wilflame_100k_sweep.py --bot-urls ws://localhost:8790 ... --num-games 500
"""

import argparse
import glob
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Configure here
# ---------------------------------------------------------------------------

IPPO_HDR_BASE = "/home/shashank/src/obl/obl_train/models/pipeline_v2/wilflame/models/100k/ah2ac2/ippo_hdr/min0"

# Eval settings
NUM_GAMES = 1000
BOT_SEAT = 0
CONVENTION = "HGroup"
LEVEL = 1

LOG_DIR = "/home/shashank/src/obl/obl_train/proxy_eval/wilflame_logs/100k_sweep"

# Network architecture shared by all models
NETWORK_CFG = {
    "preprocessing_features": [1024],
    "lstm_features": [512],
    "postprocessing_features": [256],
    "dropout": 0.5,
    "act_fn": "gelu",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_kl_dirs(base: str) -> list[str]:
    """Return sorted list of kl* subdirectories that contain a checkpoint."""
    pattern = os.path.join(base, "kl*")
    dirs = sorted(glob.glob(pattern))
    if not dirs:
        print(f"ERROR: no kl* dirs found in {base}", file=sys.stderr)
        sys.exit(1)
    return dirs


def find_checkpoint(model_dir: str) -> str:
    """Return the best .safetensors checkpoint in model_dir (latest by name)."""
    candidates = glob.glob(os.path.join(model_dir, "*.safetensors"))
    if not candidates:
        print(f"ERROR: no .safetensors checkpoint found in {model_dir}", file=sys.stderr)
        sys.exit(1)
    return sorted(candidates)[-1]


def write_eval_cfg(params_path: str, tmp_dir: str, tag: str) -> str:
    """Write a temporary eval config yaml and return its path."""
    cfg = {
        "type": "rl_bc",
        "params_path": params_path,
        "network": NETWORK_CFG,
        "VERIFIER_TYPE": "h-group",
        "CONVENTIONS": ["play"],
    }
    cfg_path = os.path.join(tmp_dir, f"eval_cfg_{tag}.yaml")
    with open(cfg_path, "w") as f:
        yaml.dump(cfg, f)
    return cfg_path


def run_all_parallel(kl_dirs: list[str], bot_urls: list[str], args, tmp_dir: str):
    os.makedirs(LOG_DIR, exist_ok=True)

    procs = []
    for kl_dir, bot_url in zip(kl_dirs, bot_urls):
        tag = Path(kl_dir).name  # e.g. kl005
        checkpoint = find_checkpoint(kl_dir)
        cfg_path = write_eval_cfg(checkpoint, tmp_dir, tag)
        log_path = os.path.join(LOG_DIR, f"eval_{tag}.log")

        cmd = [
            sys.executable, "-u", "eval_vs_wilflame.py",
            "--policy-cfg", cfg_path,
            "--bot-url", bot_url,
            "--num-games", str(args.num_games),
            "--bot-seat", str(args.bot_seat),
            "--convention", CONVENTION,
            "--level", str(LEVEL),
        ]

        print(f"  {tag:<10s}  ckpt={Path(checkpoint).name}  log={log_path}")
        if args.dry_run:
            print("    [dry-run] " + " ".join(cmd))
            continue

        log_f = open(log_path, "w")
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((proc, log_f, tag, log_path))

    if args.dry_run:
        return

    print(f"\nAll {len(procs)} evals running in parallel — waiting for completion...")
    failed = []
    for proc, log_f, tag, log_path in procs:
        proc.wait()
        log_f.close()
        status = "OK" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
        print(f"  {tag:<10s}  {status}")
        if proc.returncode != 0:
            failed.append(tag)
        # Print final result line from log
        try:
            lines = open(log_path).readlines()
            for line in lines[-3:]:
                print(f"    {line}", end="")
        except Exception:
            pass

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
                        help="One WebSocket URL per model. Use the Makefile "
                             "wilflame-100k-sweep-servers-start target to start them.")
    parser.add_argument("--dry-run", action="store_true", help="Print steps without running")
    parser.add_argument("--num-games", type=int, default=NUM_GAMES)
    parser.add_argument("--bot-seat", type=int, default=BOT_SEAT, choices=[0, 1])
    return parser.parse_args()


def main():
    args = parse_args()

    kl_dirs = find_kl_dirs(IPPO_HDR_BASE)
    if len(args.bot_urls) < len(kl_dirs):
        print(f"ERROR: need {len(kl_dirs)} bot URLs (one per model), got {len(args.bot_urls)}",
              file=sys.stderr)
        sys.exit(1)
    bot_urls = args.bot_urls[:len(kl_dirs)]

    print(f"100k IPPO-HDR wilflame sweep: {len(kl_dirs)} models")
    for d, url in zip(kl_dirs, bot_urls):
        print(f"  {Path(d).name}  url={url}")
    print()

    with tempfile.TemporaryDirectory() as tmp_dir:
        run_all_parallel(kl_dirs, bot_urls, args, tmp_dir)

    print("\nSweep complete.")


if __name__ == "__main__":
    main()
