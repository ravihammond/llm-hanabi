#!/usr/bin/env python3
"""
Evaluate IPPO-HDR KL-sweep models against the wilflame bot sequentially.

For each (bc_dir, kl_weight) combination, finds the checkpoint, writes a
temporary eval config, and calls eval_vs_wilflame.py.

Usage:
    python eval_vs_wilflame_kl_sweep.py
    python eval_vs_wilflame_kl_sweep.py --dry-run

BC dirs and KL weights are configured below — mirror what you ran in
ippo_hdr_kl_sweep.py.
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
# Configure to match ippo_hdr_kl_sweep.py
# ---------------------------------------------------------------------------

BC_BASE = "/home/shashank/src/obl/obl_train/models/pipeline_v2/wilflame/models/ah2ac2/bc"

BC_DIRS = [
    f"{BC_BASE}/min0",
    # f"{BC_BASE}/min15",
    # f"{BC_BASE}/min20",
    # f"{BC_BASE}/min23",
    # f"{BC_BASE}/min25",
]

KL_WEIGHTS = [
    0.01,
    # 0.025,
    # 0.15,
    # 0.2,
    # 0.25,
    # 0.5,
    # 0.75,
    # 1.0,
]

# Eval settings
BOT_URL = "ws://localhost:8765"
NUM_GAMES = 200
BOT_SEAT = 0
CONVENTION = "HGroup"
LEVEL = 1

LOG_DIR = "/home/shashank/src/obl/obl_train/proxy_eval/wilflame_logs/kl_sweep"

# Network architecture shared by all IPPO-HDR / BC models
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

def ippo_hdr_dir(bc_dir: str, kl: float) -> str:
    """Return the ippo_hdr checkpoint directory for a given bc_dir + kl."""
    min_tag = Path(bc_dir).name                          # e.g. min25
    kl_tag = "kl" + str(kl).replace(".", "")             # e.g. kl05
    ippo_hdr_base = bc_dir.replace("/bc/", "/ippo_hdr/")
    return os.path.join(ippo_hdr_base, kl_tag)


def find_checkpoint(model_dir: str) -> str:
    """Return the best .safetensors checkpoint in model_dir."""
    candidates = glob.glob(os.path.join(model_dir, "*.safetensors"))
    if not candidates:
        print(f"ERROR: no .safetensors checkpoint found in {model_dir}", file=sys.stderr)
        sys.exit(1)
    return sorted(candidates)[-1]  # pick latest by name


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


def build_cmd(model_dir: str, kl: float, min_tag: str, tmp_dir: str) -> tuple[list[str], str, str]:
    """Return (cmd, tag, log_path) for a given model."""
    checkpoint = find_checkpoint(model_dir)
    tag = f"{min_tag}_kl{kl}"
    cfg_path = write_eval_cfg(checkpoint, tmp_dir, tag)
    log_path = os.path.join(LOG_DIR, f"eval_{tag}.log")
    cmd = [
        sys.executable, "-u", "eval_vs_wilflame.py",
        "--policy-cfg", cfg_path,
        "--bot-url", BOT_URL,
        "--num-games", str(NUM_GAMES),
        "--bot-seat", str(BOT_SEAT),
        "--convention", CONVENTION,
        "--level", str(LEVEL),
    ]
    return cmd, tag, log_path, checkpoint


def run_all_parallel(steps: list, dry_run: bool, tmp_dir: str):
    os.makedirs(LOG_DIR, exist_ok=True)

    procs = []
    for model_dir, kl, min_tag in steps:
        cmd, tag, log_path, checkpoint = build_cmd(model_dir, kl, min_tag, tmp_dir)
        print(f"  {tag:<20s}  ckpt={Path(checkpoint).name}  log={log_path}")
        if dry_run:
            print("    [dry-run] " + " ".join(cmd))
            continue
        log_f = open(log_path, "w")
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((proc, log_f, tag, log_path))

    if dry_run:
        return

    print(f"\nAll {len(procs)} evals running — waiting for completion...")
    failed = []
    for proc, log_f, tag, log_path in procs:
        proc.wait()
        log_f.close()
        status = "OK" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
        print(f"  {tag:<20s}  {status}")
        if proc.returncode != 0:
            failed.append(tag)
        # Print last few lines of log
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
    parser.add_argument("--dry-run", action="store_true", help="Print steps without running")
    return parser.parse_args()


def main():
    args = parse_args()

    steps = []
    for bc_dir in BC_DIRS:
        min_tag = Path(bc_dir).name
        for kl in KL_WEIGHTS:
            model_dir = ippo_hdr_dir(bc_dir, kl)
            steps.append((model_dir, kl, min_tag))

    print(f"IPPO-HDR wilflame eval sweep: {len(steps)} parallel runs")
    for model_dir, kl, min_tag in steps:
        print(f"  {min_tag}  kl={kl}  ->  {model_dir}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        run_all_parallel(steps, args.dry_run, tmp_dir)

    print("\nSweep complete.")


if __name__ == "__main__":
    main()
