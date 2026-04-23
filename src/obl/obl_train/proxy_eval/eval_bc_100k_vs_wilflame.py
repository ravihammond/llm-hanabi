#!/usr/bin/env python3
"""
Evaluate the 100k BC model against the wilflame JS bot.

Auto-discovers the best checkpoint in the 100k BC directory.

Usage:
    python eval_bc_100k_vs_wilflame.py
    python eval_bc_100k_vs_wilflame.py --num-games 200 --bot-seat 1
"""

import argparse
import glob
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

BC_BASE = "/home/shashank/src/obl/obl_train/models/pipeline_v2/wilflame/models/100k/ah2ac2/bc/min0"
BOT_URL = "ws://localhost:8765"

NETWORK_CFG = {
    "preprocessing_features": [1024],
    "lstm_features": [512],
    "postprocessing_features": [256],
    "dropout": 0.5,
    "act_fn": "gelu",
}


def find_bc_checkpoint(bc_base):
    valacc = glob.glob(os.path.join(bc_base, "*_valacc*.safetensors"))
    fallback = glob.glob(os.path.join(bc_base, "*.safetensors"))
    candidates = valacc or fallback
    if not candidates:
        print(f"ERROR: no checkpoint found in {bc_base}", file=sys.stderr)
        sys.exit(1)
    ckpt = sorted(candidates)[-1]
    print(f"Using checkpoint: {Path(ckpt).name}")
    return ckpt


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bot-url", default=BOT_URL)
    parser.add_argument("--num-games", type=int, default=100)
    parser.add_argument("--bot-seat", type=int, default=0, choices=[0, 1])
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    ckpt = find_bc_checkpoint(BC_BASE)

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.dump({"type": "bc_lstm", "params_path": ckpt, "network": NETWORK_CFG}, f)
        cfg_path = f.name

    try:
        cmd = [
            sys.executable, "-u", "eval_vs_wilflame.py",
            "--policy-cfg", cfg_path,
            "--bot-url", args.bot_url,
            "--num-games", str(args.num_games),
            "--bot-seat", str(args.bot_seat),
        ]
        if args.verbose:
            cmd.append("--verbose")
        subprocess.run(cmd, check=True)
    finally:
        os.unlink(cfg_path)


if __name__ == "__main__":
    main()
