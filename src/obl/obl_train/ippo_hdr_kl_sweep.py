#!/usr/bin/env python3
"""
IPPO-HDR KL-weight sweep over a set of BC checkpoints.

Runs ippo_hdr_ah2ac2.py sequentially for each (bc_dir, kl_weight) combination,
using subprocess — the same pattern as pipeline_train.py.

Usage:
    python ippo_hdr_kl_sweep.py --gpu 0
    python ippo_hdr_kl_sweep.py --gpu 0 --dry-run

BC dirs and KL weights are configured in the BC_DIRS and KL_WEIGHTS lists below.
Comment out entries you don't want to run.
"""

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Configure your sweep here
# ---------------------------------------------------------------------------

BC_BASE = "/home/shashank/src/obl/obl_train/models/pipeline_v2/wilflame/models/1M/ah2ac2/bc"

BC_DIRS = [
    f"{BC_BASE}/min0_cleaned",
    # f"{BC_BASE}/min15",
    # f"{BC_BASE}/min20",
    # f"{BC_BASE}/min23",
    # f"{BC_BASE}/min25",
]

KL_WEIGHTS = [
    0.5,
    # 0.75,
    # 1.0,
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_checkpoint(bc_dir: str) -> tuple[str, str]:
    """Return (weights_path, config_path) for the best checkpoint in bc_dir.

    Prefers *_valacc* over *_score* checkpoints.
    """
    valacc = glob.glob(os.path.join(bc_dir, "*_valacc*.safetensors"))
    fallback = glob.glob(os.path.join(bc_dir, "*.safetensors"))
    candidates = valacc or fallback
    if not candidates:
        print(f"ERROR: no .safetensors checkpoint found in {bc_dir}", file=sys.stderr)
        sys.exit(1)
    weights = sorted(candidates)[0]
    config = weights.replace(".safetensors", ".yaml")
    if not os.path.isfile(config):
        print(f"ERROR: matching .yaml not found for {weights}", file=sys.stderr)
        sys.exit(1)
    return weights, config


def save_path_for(bc_dir: str, kl: float) -> str:
    """Derive save path:  .../ah2ac2/bc/minX  ->  .../ah2ac2/ippo_hdr/minX/klXX/"""
    min_tag = Path(bc_dir).name                          # e.g. min15
    kl_tag = "kl" + str(kl).replace(".", "")             # e.g. kl05
    ippo_hdr_base = bc_dir.replace("/bc/", "/ippo_hdr/") # .../ippo_hdr/minX
    return os.path.join(ippo_hdr_base, kl_tag, "")


def run_step(weights: str, config: str, kl: float, save_path: str, gpu: str | None, dry_run: bool):
    min_tag = Path(weights).parent.name   # e.g. min0
    wandb_name = f"ippo_hdr_ah2ac2_{min_tag}_kl{kl}"

    overrides = [
        f"network.weights_checkpoint_path={weights}",
        f"network.config_checkpoint_path={config}",
        f"bc_policy_kl_weight={kl}",
        f"save_path={save_path}",
        f"save_last_policy={save_path}",
        f"wandb_name={wandb_name}",
    ]

    cmd = [sys.executable, "-u", "ippo_hdr_ah2ac2.py"] + overrides
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu

    print(f"\n{'='*60}")
    print(f"  BC:    {Path(weights).parent.name}  ({Path(weights).name})")
    print(f"  KL:    {kl}")
    print(f"  Save:  {save_path}")
    print(f"  WandB: {wandb_name}")
    if gpu is not None:
        print(f"  GPU:   {gpu}")
    print(f"{'='*60}")

    if dry_run:
        print("  [dry-run] " + " ".join(cmd))
        return

    os.makedirs(save_path, exist_ok=True)
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        print(f"\nERROR: step failed (exit {result.returncode}). Aborting.", file=sys.stderr)
        sys.exit(result.returncode)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES (e.g. '0' or '0,1')")
    parser.add_argument("--dry-run", action="store_true", help="Print steps without running")
    return parser.parse_args()


def main():
    args = parse_args()

    steps = []
    for bc_dir in BC_DIRS:
        weights, config = find_checkpoint(bc_dir)
        for kl in KL_WEIGHTS:
            steps.append((weights, config, kl, save_path_for(bc_dir, kl)))

    print(f"IPPO-HDR KL sweep: {len(steps)} runs")
    for weights, config, kl, save in steps:
        print(f"  {Path(weights).parent.name}  kl={kl}  ->  {save}")

    for weights, config, kl, save in steps:
        run_step(weights, config, kl, save, args.gpu, args.dry_run)

    print("\nSweep complete.")


if __name__ == "__main__":
    main()
