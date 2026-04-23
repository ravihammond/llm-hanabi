#!/usr/bin/env python3
"""
Cross-play the 100k BC model against each 100k IPPO-HDR KL-sweep model (both seat orderings).

Usage:
    python eval_bc_vs_ippo_100k.py
    python eval_bc_vs_ippo_100k.py --dry-run
    python eval_bc_vs_ippo_100k.py --num-rollouts 1024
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

IPPO_HDR_BASE = "/home/shashank/src/obl/obl_train/models/pipeline_v2/wilflame/models/100k/ah2ac2/ippo_hdr/min0"
BC_BASE = "/home/shashank/src/obl/obl_train/models/pipeline_v2/wilflame/models/100k/ah2ac2/bc/min0"

NUM_ROLLOUTS = 4096
LOG_DIR = "/home/shashank/src/obl/obl_train/proxy_eval/wilflame_logs/bc_vs_ippo_100k"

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


def find_bc_checkpoint(bc_base):
    # Prefer valacc checkpoint (best val accuracy), fall back to any safetensors
    valacc = glob.glob(os.path.join(bc_base, "*_valacc*.safetensors"))
    fallback = glob.glob(os.path.join(bc_base, "*.safetensors"))
    candidates = valacc or fallback
    if not candidates:
        print(f"ERROR: no BC checkpoint in {bc_base}", file=sys.stderr)
        sys.exit(1)
    return sorted(candidates)[-1]


def write_bc_cfg(params_path, tmp_dir):
    cfg = {
        "type": "bc_lstm",
        "params_path": params_path,
        "network": NETWORK_CFG,
    }
    path = os.path.join(tmp_dir, "bc_cfg.yaml")
    with open(path, "w") as f:
        yaml.dump(cfg, f)
    return path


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


def run_all_parallel(bc_cfg, kl_dirs, args, tmp_dir):
    os.makedirs(LOG_DIR, exist_ok=True)

    procs = []
    for kl_dir in kl_dirs:
        tag = Path(kl_dir).name
        checkpoint = find_checkpoint(kl_dir)
        ippo_cfg = write_ippo_cfg(checkpoint, tmp_dir, tag)

        for label, pol1, pol2 in [
            (f"bc_vs_{tag}", bc_cfg, ippo_cfg),
            (f"{tag}_vs_bc", ippo_cfg, bc_cfg),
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

    bc_ckpt = find_bc_checkpoint(BC_BASE)
    kl_dirs = find_kl_dirs(IPPO_HDR_BASE)
    print(f"BC vs 100k IPPO-HDR sweep: {len(kl_dirs)} models x 2 orderings = {len(kl_dirs)*2} runs")
    print(f"BC checkpoint: {Path(bc_ckpt).name}")
    for d in kl_dirs:
        print(f"  {Path(d).name}")
    print()

    with tempfile.TemporaryDirectory() as tmp_dir:
        bc_cfg = write_bc_cfg(bc_ckpt, tmp_dir)
        run_all_parallel(bc_cfg, kl_dirs, args, tmp_dir)

    if not args.dry_run:
        out = os.path.join(LOG_DIR, "kl_vs_score.png")
        plot({}, load_results(LOG_DIR), out)

    print("\nDone.")


if __name__ == "__main__":
    main()
