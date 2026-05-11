#!/usr/bin/env python3
"""
Evaluate the 8 models from plot-pipeline-xp-combined against the wilflame bot in parallel.

Each model is assigned its own pre-started bot server URL (passed via --bot-urls),
so evals never share global bot state.

Usage:
    python eval_vs_wilflame_pipeline_combined.py --bot-urls ws://localhost:8770 ws://localhost:8771 ...
    python eval_vs_wilflame_pipeline_combined.py --bot-urls ws://localhost:8770 ... --dry-run
    python eval_vs_wilflame_pipeline_combined.py --bot-urls ws://localhost:8770 ... --num-games 500
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Mirror the model filters from plot-pipeline-xp-combined in the Makefile.
# ---------------------------------------------------------------------------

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

# Eval settings
NUM_GAMES = 1000
BOT_SEAT = 0
CONVENTION = "HGroup"
LEVEL = 1

LOG_DIR = "/home/shashank/src/obl/obl_train/proxy_eval/wilflame_logs/pipeline_combined"

# ---------------------------------------------------------------------------
# Reuse run_pipeline_eval helpers
# ---------------------------------------------------------------------------

PROXY_EVAL_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROXY_EVAL_DIR))

from run_pipeline_eval import find_policy_dirs, make_model_cfg  # noqa: E402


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


def find_checkpoint(checkpoint_dir: Path) -> Path:
    candidates = sorted(checkpoint_dir.glob("*.safetensors"))
    if not candidates:
        print(f"ERROR: no .safetensors checkpoint found in {checkpoint_dir}",
              file=sys.stderr)
        sys.exit(1)
    return candidates[-1]


# ---------------------------------------------------------------------------
# Main parallel runner
# ---------------------------------------------------------------------------

def run_all_parallel(steps, bot_urls, args, tmp_dir):
    os.makedirs(LOG_DIR, exist_ok=True)

    procs = []
    for (label, model_filter, checkpoint_dir), bot_url in zip(steps, bot_urls):
        checkpoint = find_checkpoint(checkpoint_dir)
        cfg_path = os.path.join(tmp_dir, f"eval_{model_filter}.yaml")
        make_model_cfg(checkpoint_dir, cfg_path, params_path=checkpoint)

        log_path = os.path.join(LOG_DIR, f"eval_{model_filter}.log")

        cmd = [
            sys.executable, "-u", "eval_vs_wilflame.py",
            "--policy-cfg", cfg_path,
            "--bot-url", bot_url,
            "--num-games", str(args.num_games),
            "--bot-seat", str(args.bot_seat),
            "--convention", CONVENTION,
            "--level", str(LEVEL),
        ]

        print(f"  {label:<24s}  url={bot_url}  ckpt={checkpoint.name}  log={log_path}")
        if args.dry_run:
            print("    [dry-run] " + " ".join(cmd))
            continue

        log_f = open(log_path, "w")
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((proc, log_f, label, log_path))

    if args.dry_run:
        return

    print(f"\nAll {len(procs)} evals running in parallel — waiting for completion...")
    failed = []
    for proc, log_f, label, log_path in procs:
        proc.wait()
        log_f.close()
        status = "OK" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
        print(f"  {label:<24s}  {status}")
        if proc.returncode != 0:
            failed.append(label)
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
                        help=f"One WebSocket URL per model ({len(MODELS)} required). "
                             "Use the Makefile wilflame-pipeline-servers-start target to start them.")
    parser.add_argument("--dry-run", action="store_true", help="Print steps without running")
    parser.add_argument("--num-games", type=int, default=NUM_GAMES)
    parser.add_argument("--bot-seat", type=int, default=BOT_SEAT, choices=[0, 1])
    return parser.parse_args()


def main():
    args = parse_args()

    if len(args.bot_urls) != len(MODELS):
        print(f"ERROR: --bot-urls requires exactly {len(MODELS)} URLs "
              f"(one per model), got {len(args.bot_urls)}",
              file=sys.stderr)
        sys.exit(1)

    all_dirs = find_policy_dirs(PIPELINE_DIR)

    steps = []
    print(f"pipeline-combined wilflame sweep: {len(MODELS)} models")
    for (label, model_filter), bot_url in zip(MODELS, args.bot_urls):
        model_name, checkpoint_dir = match_model(all_dirs, model_filter)
        print(f"  {label:<24s}  {model_name}  →  {bot_url}")
        steps.append((label, model_filter, checkpoint_dir))
    print()

    with tempfile.TemporaryDirectory() as tmp_dir:
        run_all_parallel(steps, args.bot_urls, args, tmp_dir)

    print("\nSweep complete.")


if __name__ == "__main__":
    main()
