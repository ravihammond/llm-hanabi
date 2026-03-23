#!/usr/bin/env python3
"""
Run proxy eval (all bots) for every OBL/IPPO model in a pipeline run directory.

Skips BM (belief-model) directories. For each OBL/IPPO checkpoint directory,
runs sample_crossplay.py against every bot config and writes results under:

    <results_root>/<pipeline_folder_name>/<MODEL_NAME>/<bot_name>.txt
    <results_root>/<pipeline_folder_name>/<MODEL_NAME>/summary.json

Usage (from proxy_eval/):
    python run_pipeline_eval.py /path/to/pipeline_models/my_run \
        [--results-root results/gru] [--num-rollouts 4096] [--gpu 0] [--dry-run]
"""

import os
import re
import sys
import json
import argparse
import subprocess
import tempfile
import yaml
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

PROXY_EVAL_DIR = Path(__file__).parent.resolve()

BOT_CONFIGS = {
    "bc1":         "eval_configs/bc1.yaml",
    "bc2":         "eval_configs/bc2.yaml",
    "vae1":        "eval_configs/vae1.yaml",
    "vae2":        "eval_configs/vae2.yaml",
    "vae3":        "eval_configs/vae3.yaml",
    "wilflame_l1": "eval_configs/wilflame_l1.yaml",
}


def find_policy_dirs(pipeline_dir):
    """
    Walk pipeline_dir and return [(model_name, checkpoint_dir)] for
    OBL and IPPO policy models (BM belief-model dirs are excluded).

    Expected structure:
        pipeline_dir / LABEL_LN / subdir / *.safetensors + pipeline_config.yaml
    """
    found = []
    pipeline_dir = Path(pipeline_dir).resolve()

    for dirpath in sorted(pipeline_dir.rglob("*")):
        if not dirpath.is_dir():
            continue
        if not list(dirpath.glob("*.safetensors")):
            continue
        if not (dirpath / "pipeline_config.yaml").exists():
            continue

        rel = dirpath.relative_to(pipeline_dir)
        parts = rel.parts
        if not parts:
            continue

        label = parts[0]  # e.g. CONV_OBL_L1, CONV_BM_L0, IPPO_MAXENT_L0

        # Skip belief-model directories
        if "BM" in label:
            continue
        # Only OBL or IPPO policy directories
        if not ("OBL" in label or "IPPO" in label):
            continue

        # Use relative path as unique model name (e.g. CONV_OBL_L1_BC)
        model_name = "_".join(parts)
        found.append((model_name, dirpath))

    return found


def make_model_cfg(checkpoint_dir, tmp_path, params_path=None):
    """
    Write a temp eval config:
    - Architecture from config.yaml (runtime config saved by save_model_checkpoint),
      falling back to pipeline_config.yaml if not present.
    - Convention settings (VERIFIER_TYPE, CONVENTIONS) from eval_configs/conv.yaml
    - ACTOR_CRITIC_FOLDER overridden to the current model directory
    - Optionally, params_path set to a specific seed checkpoint file
    """
    # Prefer config.yaml (post-runtime-transform) over pipeline_config.yaml (pre-transform).
    runtime_cfg_path = checkpoint_dir / "config.yaml"
    pipeline_cfg_path = checkpoint_dir / "pipeline_config.yaml"
    cfg_path = runtime_cfg_path if runtime_cfg_path.exists() else pipeline_cfg_path
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    # Override convention params from conv.yaml
    with open(PROXY_EVAL_DIR / "eval_configs/conv.yaml") as f:
        conv_cfg = yaml.safe_load(f)
    cfg.update(conv_cfg)

    cfg["type"] = "rl_conv"
    cfg["EVAL_POLICY"] = True
    cfg["EVAL_BELIEF_MODEL"] = False
    # Mirror train.py runtime logic: OBL=True always implies PUBLIC_RNN=True + FF streams.
    # pipeline_config.yaml may have OBL=True but PUBLIC_RNN=False (frozen before runtime).
    # config.yaml will already have these set correctly, but apply anyway as a safety net.
    if cfg.get("OBL"):
        cfg["PUBLIC_RNN"] = True
        cfg["ACTOR_FF_STREAM"] = True
        cfg["CRITIC_FF_STREAM"] = True

    if params_path is not None:
        # Use the specific seed file; clear ACTOR_CRITIC_FOLDER so sample_crossplay.py
        # doesn't ignore params_path and fall back to loading from the folder.
        cfg["params_path"] = str(params_path)
        cfg["ACTOR_CRITIC_FOLDER"] = False
    else:
        cfg["ACTOR_CRITIC_FOLDER"] = str(checkpoint_dir)

    with open(tmp_path, "w") as f:
        yaml.dump(cfg, f)
    return tmp_path


def _run_crossplay(pol1_cfg, pol2_cfg, num_rollouts, gpu, dry_run):
    """Run sample_crossplay.py; return captured output string."""
    conv_cfg = str(PROXY_EVAL_DIR / "eval_configs/conv.yaml")
    cmd = [
        sys.executable, str(PROXY_EVAL_DIR / "sample_crossplay.py"),
        "--num_players",  "2",
        "--num_rollouts", str(num_rollouts),
        "--seed",         "0",
        "--use_jit",      "1",
        "--eval_mode",    "greedy",
        "--convention_metrics",
        "--convention_cfg", conv_cfg,
        "--pol1_cfg",     pol1_cfg,
        "--pol2_cfg",     pol2_cfg,
    ]
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu

    if dry_run:
        print(f"    [dry-run] {' '.join(cmd)}")
        return "DRY_RUN"

    result = subprocess.run(
        cmd, capture_output=True, text=True, env=env, cwd=PROXY_EVAL_DIR
    )
    return result.stdout + (("\n--- stderr ---\n" + result.stderr) if result.stderr.strip() else "")


def run_eval(model_cfg, bot_cfg_rel, num_rollouts, gpu, dry_run):
    return _run_crossplay(model_cfg, str(PROXY_EVAL_DIR / bot_cfg_rel), num_rollouts, gpu, dry_run)


def run_sp_eval(model_cfg, num_rollouts, gpu, dry_run):
    return _run_crossplay(model_cfg, model_cfg, num_rollouts, gpu, dry_run)


def parse_score(output):
    m = re.search(r"Cross-play result[^:]*:\s*([\d.]+)", output)
    return float(m.group(1)) if m else None


def _run_evals(model_cfg, results_dir, num_rollouts, gpu, dry_run, resume, label="", only_bots=None):
    """Run sp + all bot evals for one model config. Returns summary dict.

    If only_bots is set (list of bot names), only those bots are run;
    all others are skipped unconditionally (existing results are preserved in summary).
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Copy the eval config for debugging.
    import shutil
    shutil.copy(model_cfg, results_dir / "eval_config.yaml")

    summary = {}

    sp_file = results_dir / "sp.txt"
    skip_sp = only_bots is not None  # sp is not a bot — skip if --only-bots is set
    if skip_sp and sp_file.exists():
        sp_output = sp_file.read_text()
        sp_score = parse_score(sp_output)
        print(f"  {label} vs self ... SKIP (score = {sp_score:.3f})" if sp_score is not None else f"  {label} vs self ... SKIP")
    elif resume and sp_file.exists():
        sp_output = sp_file.read_text()
        sp_score = parse_score(sp_output)
        print(f"  {label} vs self ... SKIP (score = {sp_score:.3f})" if sp_score is not None else f"  {label} vs self ... SKIP")
    else:
        print(f"  {label} vs self ...", end=" ", flush=True)
        sp_output = run_sp_eval(model_cfg, num_rollouts, gpu, dry_run)
        sp_file.write_text(sp_output)
        sp_score = parse_score(sp_output)
        print(f"score = {sp_score:.3f}" if sp_score is not None else "done")
    summary["sp"] = sp_score

    for bot_name, bot_cfg in BOT_CONFIGS.items():
        out_file = results_dir / f"{bot_name}.txt"
        if only_bots is not None and bot_name not in only_bots:
            # Load existing result for summary, but don't re-run.
            if out_file.exists():
                score = parse_score(out_file.read_text())
                print(f"  {label} vs {bot_name} ... SKIP (score = {score:.3f})" if score is not None else f"  {label} vs {bot_name} ... SKIP")
            else:
                score = None
                print(f"  {label} vs {bot_name} ... SKIP (no result)")
            summary[bot_name] = score
            continue
        if resume and out_file.exists():
            output = out_file.read_text()
            score = parse_score(output)
            print(f"  {label} vs {bot_name} ... SKIP (score = {score:.3f})" if score is not None else f"  {label} vs {bot_name} ... SKIP")
        else:
            print(f"  {label} vs {bot_name} ...", end=" ", flush=True)
            output = run_eval(model_cfg, bot_cfg, num_rollouts, gpu, dry_run)
            out_file.write_text(output)
            score = parse_score(output)
            print(f"score = {score:.3f}" if score is not None else "done")
        summary[bot_name] = score

    with open(results_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def _aggregate_summaries(summaries):
    """Compute mean and SEM across a list of per-seed summary dicts."""
    keys = list(summaries[0].keys())
    mean, sem = {}, {}
    for key in keys:
        vals = [s[key] for s in summaries if s.get(key) is not None]
        if vals:
            mean[key] = float(np.mean(vals))
            sem[key] = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
    return {"mean": mean, "sem": sem}


def plot_results(results_dir, policy_dirs):
    """Plot cross-play and self-play scores across pipeline levels."""
    model_names = [name for name, _ in policy_dirs]
    summaries = []
    for name, _ in policy_dirs:
        summary_path = results_dir / name / "summary.json"
        if summary_path.exists():
            with open(summary_path) as f:
                data = json.load(f)
            # Support both flat summary and {mean, sem, seeds} format
            summaries.append(data.get("mean", data))
        else:
            summaries.append({})

    all_keys = ["sp"] + list(BOT_CONFIGS.keys())
    x = np.arange(len(model_names))

    fig, ax = plt.subplots(figsize=(max(8, len(model_names) * 1.5), 5))
    for key in all_keys:
        scores = [s.get(key) for s in summaries]
        valid = [(i, v) for i, v in enumerate(scores) if v is not None]
        if not valid:
            continue
        xi, yi = zip(*valid)
        linestyle = "-" if key == "sp" else "--"
        marker = "o" if key == "sp" else "s"
        ax.plot(list(xi), list(yi), marker=marker, linestyle=linestyle, label=key)

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_title(f"Pipeline eval: {results_dir.name}")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 25)

    plot_path = results_dir / "scores.png"
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved to: {plot_path}")



def _eval_pipeline_run(pipeline_dir, results_dir, num_rollouts, gpu, dry_run, resume, only_bots=None):
    """Eval all OBL/IPPO models in a single pipeline run directory."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    policy_dirs = find_policy_dirs(pipeline_dir)
    if not policy_dirs:
        print(f"  No OBL/IPPO models found in {pipeline_dir}, skipping.")
        return

    print(f"\nFound {len(policy_dirs)} model(s) in {pipeline_dir.name}:")
    for name, path in policy_dirs:
        print(f"  {name:40s}  {path}")

    for model_name, checkpoint_dir in policy_dirs:
        print(f"\n{'='*60}")
        print(f"Model: {model_name}")
        model_results = results_dir / model_name

        seed_files = sorted(checkpoint_dir.glob("*.safetensors"))
        seed_summaries = []
        with tempfile.TemporaryDirectory() as tmp_dir:
            for i, seed_file in enumerate(seed_files):
                seed_label = f"seed_{i}"
                print(f"\n  [{seed_label}] {seed_file.name}")
                model_cfg = make_model_cfg(
                    checkpoint_dir,
                    os.path.join(tmp_dir, f"model_cfg_{i}.yaml"),
                    params_path=seed_file,
                )
                seed_summary = _run_evals(
                    model_cfg, model_results / seed_label,
                    num_rollouts, gpu, dry_run, resume, label=seed_label,
                    only_bots=only_bots,
                )
                seed_summaries.append(seed_summary)

        aggregate = _aggregate_summaries(seed_summaries)
        full_summary = {
            "seeds": seed_summaries,
            "mean": aggregate["mean"],
            "sem": aggregate["sem"],
        }
        with open(model_results / "summary.json", "w") as f:
            json.dump(full_summary, f, indent=2)
        n = len(seed_summaries)
        print(f"\n  {n} seed(s) — mean: {aggregate['mean']}  sem: {aggregate['sem']}")

    plot_results(results_dir, policy_dirs)


DEFAULT_CFG = PROXY_EVAL_DIR / "eval_configs/pipeline_eval_config.yaml"


def eval_single_model(checkpoint_dir, num_rollouts, gpu, dry_run, resume=False, only_bots=None):
    """
    Evaluate a single checkpoint directory, one eval per seed checkpoint.
    Results are saved to:
      <checkpoint_dir>/proxy_eval/seed_N/  (per-seed)
      <checkpoint_dir>/proxy_eval/summary.json  (per-seed + mean + SEM)
    """
    checkpoint_dir = Path(checkpoint_dir).resolve()
    results_dir = checkpoint_dir / "proxy_eval"
    results_dir.mkdir(parents=True, exist_ok=True)

    seed_files = sorted(checkpoint_dir.glob("*.safetensors"))
    if not seed_files:
        print(f"  No .safetensors files found in {checkpoint_dir}, skipping.")
        return {}

    seed_summaries = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for i, seed_file in enumerate(seed_files):
            seed_label = f"seed_{i}"
            print(f"\n  [{seed_label}] {seed_file.name}")
            model_cfg = make_model_cfg(
                checkpoint_dir,
                os.path.join(tmp_dir, f"model_cfg_{i}.yaml"),
                params_path=seed_file,
            )
            seed_summary = _run_evals(
                model_cfg, results_dir / seed_label,
                num_rollouts, gpu, dry_run, resume, label=seed_label,
                only_bots=only_bots,
            )
            seed_summaries.append(seed_summary)

    aggregate = _aggregate_summaries(seed_summaries)
    full_summary = {
        "seeds": seed_summaries,
        "mean": aggregate["mean"],
        "sem": aggregate["sem"],
    }
    with open(results_dir / "summary.json", "w") as f:
        json.dump(full_summary, f, indent=2)

    n = len(seed_summaries)
    print(f"\n  {n} seed(s) — mean: {aggregate['mean']}  sem: {aggregate['sem']}")
    print(f"  Results at: {results_dir}")
    return full_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_CFG),
                        help=f"Path to pipeline eval config YAML (default: {DEFAULT_CFG})")
    # Single-model mode: evaluate one checkpoint dir directly
    parser.add_argument("--single-model-dir", default=None,
                        help="Evaluate a single checkpoint directory; results saved to <dir>/proxy_eval/")
    # CLI overrides (all optional — take precedence over config file)
    parser.add_argument("--pipeline-dir", default=None)
    parser.add_argument("--results-root", default=None)
    parser.add_argument("--num-rollouts", type=int, default=None)
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--dry-run", action="store_true", default=None)
    parser.add_argument("--resume", action="store_true", default=None)
    parser.add_argument("--only-bots", nargs="+", default=None, metavar="BOT",
                        help="Only run evals against these bots (e.g. --only-bots wilflame_l1). "
                             "All others are skipped unconditionally (existing results preserved).")
    args = parser.parse_args()

    # Single-model shortcut
    if args.single_model_dir:
        num_rollouts = args.num_rollouts or 4096
        gpu          = args.gpu or None
        dry_run      = args.dry_run or False
        resume       = args.resume or False
        print(f"\n{'='*60}")
        print(f"Proxy eval: {args.single_model_dir}")
        eval_single_model(args.single_model_dir, num_rollouts, gpu, dry_run, resume,
                          only_bots=args.only_bots)
        return

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # CLI args override config file values
    pipeline_dir  = Path(args.pipeline_dir  or cfg["pipeline_dir"]).resolve()
    results_root  = args.results_root        or cfg.get("results_root", "results/gru")
    num_rollouts  = args.num_rollouts        or cfg.get("num_rollouts", 4096)
    gpu           = args.gpu                 or cfg.get("gpu") or None
    dry_run       = args.dry_run             or cfg.get("dry_run", False)
    resume        = args.resume              or cfg.get("resume", False)
    only_bots     = args.only_bots  # None means run all

    print(f"Pipeline:     {pipeline_dir}")

    # Auto-detect: if no models found at this level, treat each subdir as a pipeline run.
    policy_dirs = find_policy_dirs(pipeline_dir)
    if not policy_dirs:
        # Collection mode: results_root / <run_name>
        results_dir = Path(results_root)
        run_dirs = sorted(d for d in pipeline_dir.iterdir() if d.is_dir())
        if not run_dirs:
            print("No OBL/IPPO models found. Check the pipeline directory.")
            sys.exit(1)
        print(f"No models found directly — treating {len(run_dirs)} subdirectory/ies as pipeline runs.")
        print(f"Results root: {results_dir}")
        for run_dir in run_dirs:
            _eval_pipeline_run(run_dir, results_dir / run_dir.name, num_rollouts, gpu, dry_run, resume,
                               only_bots=only_bots)
        print(f"\nDone. Results at: {results_dir}")
        return

    # Single-run mode: results_root / <pipeline_dir.name>
    results_dir = Path(results_root) / pipeline_dir.name
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results root: {results_dir}")
    _eval_pipeline_run(pipeline_dir, results_dir, num_rollouts, gpu, dry_run, resume,
                       only_bots=only_bots)
    print(f"\nDone. Results at: {results_dir}")


if __name__ == "__main__":
    main()
