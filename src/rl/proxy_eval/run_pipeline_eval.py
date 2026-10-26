#!/usr/bin/env python3
"""
Run proxy eval (all bots) for every OBL/IPPO model in a pipeline run directory.

Skips BM (belief-model) directories. For each OBL/IPPO checkpoint directory,
runs rl.proxy_eval.sample_crossplay against every bot config and writes results under:

    <results_root>/<pipeline_folder_name>/<MODEL_NAME>/<bot_name>.txt
    <results_root>/<pipeline_folder_name>/<MODEL_NAME>/summary.json

Usage (from the repository root):
    uv run python -m rl.proxy_eval.run_pipeline_eval /path/to/pipeline_models/my_run \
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
import numpy as np
from pathlib import Path

PROXY_EVAL_DIR = Path(__file__).parent.resolve()

BOT_CONFIGS = {
    "bc1":         "eval_configs/bc1.yaml",
    "bc2":         "eval_configs/bc2.yaml",
    "vae1":        "eval_configs/vae1.yaml",
    "vae2":        "eval_configs/vae2.yaml",
    "vae3":        "eval_configs/vae3.yaml",
    "willflame_l1": "eval_configs/willflame_l1.yaml",
}


def find_policy_dirs(pipeline_dir, ignore_algos=None):
    """Find policy checkpoint directories while excluding belief models.

    Args:
        pipeline_dir: Caller-selected pipeline run or collection directory.
        ignore_algos: Optional path tokens identifying algorithms to skip.

    Returns:
        Sorted model-name and checkpoint-directory pairs.
    """
    found = []
    pipeline_dir = Path(pipeline_dir).resolve()
    ignore_algos = ignore_algos or []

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
        if any("BM" in part for part in parts):
            continue
        # Only OBL or IPPO policy directories
        if not ("OBL" in label or "IPPO" in label):
            continue
        # Skip directories matching any ignored algo token
        if any(token in part for token in ignore_algos for part in parts):
            continue

        # Use relative path as unique model name (e.g. CONV_OBL_L1_BC)
        model_name = "_".join(parts)
        found.append((model_name, dirpath))

    return found


def make_model_cfg(checkpoint_dir, tmp_path, params_path=None):
    """Write a temporary proxy config for a checkpoint directory or seed.

    Args:
        checkpoint_dir: Directory containing checkpoint files and saved configuration.
        tmp_path: Caller-selected path for the temporary YAML file.
        params_path: Optional path selecting one seed checkpoint.

    Returns:
        Path of the written evaluation configuration.
    """
    if __package__:
        from .pipeline_config import load_model_config
    else:
        from pipeline_config import load_model_config
    cfg = load_model_config(checkpoint_dir, PROXY_EVAL_DIR)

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
        # Select this seed explicitly and disable the checkpoint-folder fallback.
        cfg["params_path"] = str(params_path)
        cfg["ACTOR_CRITIC_FOLDER"] = False
    else:
        cfg["ACTOR_CRITIC_FOLDER"] = str(checkpoint_dir)

    with open(tmp_path, "w") as f:
        yaml.dump(cfg, f)
    return tmp_path


def _crossplay_command(pol1_cfg, pol2_cfg, num_rollouts):
    """Build the current two-player cross-play command.

    Args:
        pol1_cfg: First policy configuration path, preserved as supplied.
        pol2_cfg: Second policy configuration path, preserved as supplied.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.

    Returns:
        Argument vector preserving config paths and evaluation defaults.
    """
    conv_cfg = str(PROXY_EVAL_DIR / "eval_configs/conv.yaml")
    # The launch prefix remains separate from caller-provided config arguments.
    entrypoint = ["-m", "rl.proxy_eval.sample_crossplay"]
    cmd = [
        sys.executable, *entrypoint,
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
    return cmd


def _run_crossplay(pol1_cfg, pol2_cfg, num_rollouts, gpu, dry_run):
    """Run cross-play and combine its captured stdout and stderr.

    Args:
        pol1_cfg: First policy configuration path, preserved as supplied.
        pol2_cfg: Second policy configuration path, preserved as supplied.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.
        gpu: CUDA device selection, or None to inherit the environment.
        dry_run: Whether to print commands without launching them.

    Returns:
        Captured output, or ``DRY_RUN`` without launching a process.
    """

    # Build the evaluation command, preserve its environment, and capture the existing output.
    cmd = _crossplay_command(pol1_cfg, pol2_cfg, num_rollouts)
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
    """Evaluate a model against a package-owned bot configuration.

    Args:
        model_cfg: Path of the temporary model evaluation configuration.
        bot_cfg_rel: Bot config path relative to the proxy resource directory.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.
        gpu: CUDA device selection, or None to inherit the environment.
        dry_run: Whether to print commands without launching them.

    Returns:
        Captured cross-play output.
    """

    # Resolve the selected bot configuration beside the package resources before cross-play.
    return _run_crossplay(model_cfg, str(PROXY_EVAL_DIR / bot_cfg_rel), num_rollouts, gpu, dry_run)


def run_sp_eval(model_cfg, num_rollouts, gpu, dry_run):
    """Evaluate a model against itself.

    Args:
        model_cfg: Path of the temporary model evaluation configuration.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.
        gpu: CUDA device selection, or None to inherit the environment.
        dry_run: Whether to print commands without launching them.

    Returns:
        Captured self-play output.
    """

    # Use the same policy configuration on both seats for self-play.
    return _run_crossplay(model_cfg, model_cfg, num_rollouts, gpu, dry_run)


def parse_score(output):
    """Read the cross-play score from process output.

    Args:
        output: Captured cross-play process output.

    Returns:
        Parsed score, or None when absent.
    """

    # Read the reported score using the existing output pattern and fallback.
    m = re.search(r"Cross-play result[^:]*:\s*([\d.]+)", output)
    return float(m.group(1)) if m else None


def parse_bomb_out_rate(output):
    """Read the bomb-out rate from process output.

    Args:
        output: Captured cross-play process output.

    Returns:
        Parsed rate, or None when absent.
    """

    # Read the reported bomb-out rate without changing the missing-value behavior.
    m = re.search(r"Bomb-out rate:\s*([\d.]+)", output)
    return float(m.group(1)) if m else None


def _parse_both(output):
    """Read the score and bomb-out rate from the same output.

    Args:
        output: Captured cross-play process output.

    Returns:
        Score and bomb-out rate, each optional.
    """

    # Extract score and bomb-out rate from the same captured evaluation output.
    return parse_score(output), parse_bomb_out_rate(output)

def _fmt_score(score, bor=None):
    """Format available metrics for progress reporting.

    Args:
        score: Optional cross-play score.
        bor: Optional bomb-out rate.

    Returns:
        Formatted metrics, or ``done`` when neither is present.
    """

    # Preserve the existing missing-score label and numeric precision.
    parts = []
    if score is not None:
        parts.append(f"score = {score:.3f}")
    if bor is not None:
        parts.append(f"bor = {bor:.4f}")
    return ", ".join(parts) if parts else "done"


def _eval_self(model_cfg, results_dir, num_rollouts, gpu, dry_run, resume, label, only_bots, cached_scores, cached_bor):
    """Reuse or evaluate self-play according to the existing cache rules.

    Args:
        model_cfg: Path of the temporary model evaluation configuration.
        results_dir: Destination directory for evaluation artifacts.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.
        gpu: CUDA device selection, or None to inherit the environment.
        dry_run: Whether to print commands without launching them.
        resume: Whether existing results or checkpoints can be reused.
        label: Seed label used in progress messages.
        only_bots: Optional bot names restricting evaluation selection.
        cached_scores: Previously recorded score dictionary.
        cached_bor: Previously recorded bomb-out dictionary.

    Returns:
        Self-play score and bomb-out rate.
    """
    sp_file = results_dir / "sp.txt"
    skip_sp = only_bots is not None  # sp is not a bot — skip if --only-bots is set
    if skip_sp and "sp" in cached_scores:
        sp_score, sp_bor = cached_scores.get("sp"), cached_bor.get("sp")
        print(f"  {label} vs self ... SKIP ({_fmt_score(sp_score, sp_bor)})" if sp_score is not None else f"  {label} vs self ... SKIP")
    elif resume and "sp" in cached_scores:
        sp_score, sp_bor = cached_scores.get("sp"), cached_bor.get("sp")
        print(f"  {label} vs self ... SKIP ({_fmt_score(sp_score, sp_bor)})" if sp_score is not None else f"  {label} vs self ... SKIP")
    elif skip_sp and sp_file.exists():
        sp_output = sp_file.read_text()
        sp_score, sp_bor = _parse_both(sp_output)
        print(f"  {label} vs self ... SKIP ({_fmt_score(sp_score, sp_bor)})" if sp_score is not None else f"  {label} vs self ... SKIP")
    elif resume and sp_file.exists():
        sp_output = sp_file.read_text()
        sp_score, sp_bor = _parse_both(sp_output)
        print(f"  {label} vs self ... SKIP ({_fmt_score(sp_score, sp_bor)})" if sp_score is not None else f"  {label} vs self ... SKIP")
    else:
        print(f"  {label} vs self ...", end=" ", flush=True)
        sp_output = run_sp_eval(model_cfg, num_rollouts, gpu, dry_run)
        sp_file.write_text(sp_output)
        sp_score, sp_bor = _parse_both(sp_output)
        print(_fmt_score(sp_score, sp_bor))
    return sp_score, sp_bor


def _eval_bot(bot_name, bot_cfg, model_cfg, results_dir, num_rollouts, gpu, dry_run, resume, label, only_bots, force_bots, cached_scores, cached_bor):
    """Reuse, skip, or evaluate one bot according to selection and cache rules.

    Args:
        bot_name: Bot name used in artifacts and progress messages.
        bot_cfg: Bot YAML path relative to the proxy resource directory.
        model_cfg: Path of the temporary model evaluation configuration.
        results_dir: Destination directory for evaluation artifacts.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.
        gpu: CUDA device selection, or None to inherit the environment.
        dry_run: Whether to print commands without launching them.
        resume: Whether existing results or checkpoints can be reused.
        label: Seed label used in progress messages.
        only_bots: Optional bot names restricting evaluation selection.
        force_bots: Optional bot names that bypass resume caches.
        cached_scores: Previously recorded score dictionary.
        cached_bor: Previously recorded bomb-out dictionary.

    Returns:
        Bot score and bomb-out rate, each optional.
    """
    out_file = results_dir / f"{bot_name}.txt"
    if only_bots is not None and bot_name not in only_bots:
        # Load existing result for summary, but don't re-run.
        if bot_name in cached_scores:
            score, bor = cached_scores.get(bot_name), cached_bor.get(bot_name)
            print(f"  {label} vs {bot_name} ... SKIP ({_fmt_score(score, bor)})" if score is not None else f"  {label} vs {bot_name} ... SKIP")
        elif out_file.exists():
            txt = out_file.read_text()
            score, bor = _parse_both(txt)
            print(f"  {label} vs {bot_name} ... SKIP ({_fmt_score(score, bor)})" if score is not None else f"  {label} vs {bot_name} ... SKIP")
        else:
            score, bor = None, None
            print(f"  {label} vs {bot_name} ... SKIP (no result)")
        return score, bor
    if resume and (force_bots is None or bot_name not in force_bots):
        if bot_name in cached_scores:
            score, bor = cached_scores.get(bot_name), cached_bor.get(bot_name)
            print(f"  {label} vs {bot_name} ... SKIP ({_fmt_score(score, bor)})" if score is not None else f"  {label} vs {bot_name} ... SKIP")
            return score, bor
        if out_file.exists():
            output = out_file.read_text()
            score, bor = _parse_both(output)
            print(f"  {label} vs {bot_name} ... SKIP ({_fmt_score(score, bor)})" if score is not None else f"  {label} vs {bot_name} ... SKIP")
            return score, bor
    print(f"  {label} vs {bot_name} ...", end=" ", flush=True)
    output = run_eval(model_cfg, bot_cfg, num_rollouts, gpu, dry_run)
    out_file.write_text(output)
    score, bor = _parse_both(output)
    print(_fmt_score(score, bor))
    return score, bor


def _run_evals(model_cfg, results_dir, num_rollouts, gpu, dry_run, resume, label="", only_bots=None, force_bots=None):
    """Evaluate one seed against itself and the selected bots.

    Args:
        model_cfg: Path of the temporary model evaluation configuration.
        results_dir: Destination directory for evaluation artifacts.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.
        gpu: CUDA device selection, or None to inherit the environment.
        dry_run: Whether to print commands without launching them.
        resume: Whether existing results or checkpoints can be reused.
        label: Seed label used in progress messages.
        only_bots: Optional bot names restricting evaluation selection.
        force_bots: Optional bot names that bypass resume caches.

    Returns:
        Score and bomb-out dictionaries, including retained cached results.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # --- Resume from summary.json if it exists ---
    summary_file = results_dir / "summary.json"
    if resume and summary_file.exists():
        with open(summary_file) as f:
            existing = json.load(f)
        cached_scores = existing.get("scores", existing)
        cached_bor = existing.get("bomb_out", {})
        # Check if we need to re-run any forced bots
        need_rerun = False
        if force_bots:
            for bot_name in force_bots:
                if bot_name in BOT_CONFIGS:
                    need_rerun = True
                    break
        if not need_rerun:
            fmt_parts = [f"{k}={v:.3f}" for k, v in cached_scores.items() if v is not None]
            print(f"  {label} ... SKIP (resume) — {', '.join(fmt_parts) if fmt_parts else 'summary exists'}")
            return cached_scores, cached_bor

    # Copy the eval config for debugging.
    import shutil
    shutil.copy(model_cfg, results_dir / "eval_config.yaml")

    # Load cached results if resuming with force_bots
    cached_scores = {}
    cached_bor = {}
    if resume and summary_file.exists():
        with open(summary_file) as f:
            existing = json.load(f)
        cached_scores = existing.get("scores", existing)
        cached_bor = existing.get("bomb_out", {})

    summary = {}
    bomb_out = {}

    summary["sp"], bomb_out["sp"] = _eval_self(
        model_cfg, results_dir, num_rollouts, gpu, dry_run, resume, label,
        only_bots, cached_scores, cached_bor,
    )

    for bot_name, bot_cfg in BOT_CONFIGS.items():
        summary[bot_name], bomb_out[bot_name] = _eval_bot(
            bot_name, bot_cfg, model_cfg, results_dir, num_rollouts, gpu, dry_run,
            resume, label, only_bots, force_bots, cached_scores, cached_bor,
        )

    with open(results_dir / "summary.json", "w") as f:
        json.dump({"scores": summary, "bomb_out": bomb_out}, f, indent=2)
    return summary, bomb_out


def _aggregate_dicts(dicts):
    """Compute arithmetic mean and sample SEM for each available metric.

    Args:
        dicts: Per-seed dictionaries of optional numeric metrics.

    Returns:
        Mean and SEM dictionaries.
    """
    if not dicts:
        return {"mean": {}, "sem": {}}
    # The first seed defines metric keys; omit missing values from each aggregate.
    keys = list(dicts[0].keys())
    mean, sem = {}, {}
    for key in keys:
        vals = [s[key] for s in dicts if s.get(key) is not None]
        if vals:
            mean[key] = float(np.mean(vals))
            sem[key] = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
    return {"mean": mean, "sem": sem}


def _aggregate_summaries(summaries):
    """Aggregate per-seed score dictionaries.

    Args:
        summaries: Per-seed score dictionaries.

    Returns:
        Mean and SEM dictionaries.
    """

    # Combine the collected model summaries using the established aggregation helper.
    return _aggregate_dicts(summaries)


def plot_results(results_dir, policy_dirs):
    """Render the pipeline score chart with the configured bot order.

    Args:
        results_dir: Destination directory for evaluation artifacts.
        policy_dirs: Ordered model-name and checkpoint-directory pairs.

    Returns:
        None.
    """

    # Pass the collected evaluation results to the existing plotting owner.
    if __package__:
        from .pipeline_plot import plot_results as render_results
    else:
        from pipeline_plot import plot_results as render_results
    return render_results(results_dir, policy_dirs, BOT_CONFIGS)


def _run_batched_evals(checkpoint_dir, model_results, seed_files, num_rollouts, gpu, resume):
    """Delegate batched evaluation while retaining the public builder seam.

    Args:
        checkpoint_dir: Directory containing checkpoint files and saved configuration.
        model_results: Destination reserved for model artifacts.
        seed_files: Ordered seed checkpoint paths.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.
        gpu: CUDA device selection, or None to inherit the environment.
        resume: Whether existing results or checkpoints can be reused.

    Returns:
        Per-seed scores, bomb-out rates, and inter-seed mean, SEM, and rate.
    """

    # Delegate all seeds and bot settings to the shared batched evaluator.
    if __package__:
        from .pipeline_batched import run_batched_evals
    else:
        from pipeline_batched import run_batched_evals
    return run_batched_evals(
        checkpoint_dir, model_results, seed_files, num_rollouts, gpu, resume,
        PROXY_EVAL_DIR, BOT_CONFIGS, _build_bot_agent,
    )


def _build_bot_agent(bot_cfg, env, action_dim):
    """Build a proxy bot from its checkpoint, architecture, and latent config.

    Args:
        bot_cfg: Parsed bot configuration mapping.
        env: Evaluation environment.
        action_dim: Number of available policy actions.

    Returns:
        Configured bot agent.
    """
    from rl.proxy_eval.sample_crossplay import (
        Agent as BotAgent, ActorLstm, ActorLstmPolicyOut,
        load_actor_vars_for_rl, actor_uses_policy_out, infer_z_required_for_rl_vae,
    )
    import jax.numpy as jnp
    from flax.core import freeze

    # Resolve actor architecture from the bot config before loading its latent.
    ptype = bot_cfg.get("type", "rl_bc")
    params_path = bot_cfg.get("params_path") or bot_cfg.get("params")
    net = bot_cfg.get("network", bot_cfg)
    pre = net.get("preprocessing_features", [1024])
    lstm = net.get("lstm_features", [512])
    post = net.get("postprocessing_features", [256])
    act_fn_name = net.get("act_fn", "gelu")
    dropout = float(net.get("dropout", 0.0))

    actor_vars = load_actor_vars_for_rl(params_path)
    actor_params = actor_vars["params"]

    if __package__:
        from .policy_builders import build_actor_module
    else:
        from policy_builders import build_actor_module
    actor_mod = build_actor_module(actor_params, pre, lstm, post, action_dim, dropout, act_fn_name)

    if ptype == "rl_bc":
        z = jnp.zeros((0,), dtype=jnp.float32)
    elif ptype == "rl_vae":
        if "sampled_z" in bot_cfg:
            z = jnp.array(bot_cfg["sampled_z"], dtype=jnp.float32)
        else:
            z = infer_z_required_for_rl_vae(
                z_npy=bot_cfg.get("z_npy"),
                yaml_with_z=bot_cfg.get("yaml_with_z"),
            )
    else:
        raise ValueError(f"Unknown bot policy type: {ptype}")

    return BotAgent(actor_mod, actor_vars, z, num_agents=env.num_agents, action_dim=action_dim)


def _subprocess_inter_seed(seed_cfgs, results_dir, num_rollouts, gpu, dry_run, resume):
    """Evaluate every ordered pair of distinct seed checkpoints.

    Args:
        seed_cfgs: Ordered temporary seed configuration paths.
        results_dir: Destination directory for evaluation artifacts.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.
        gpu: CUDA device selection, or None to inherit the environment.
        dry_run: Whether to print commands without launching them.
        resume: Whether existing results or checkpoints can be reused.

    Returns:
        Inter-seed score mean, sample SEM, and mean bomb-out rate.
    """
    # Ordered pairs retain the historical aggregation and output-file order.
    n_seeds = len(seed_cfgs)
    print(f"\n  Inter-seed XP ({n_seeds} seeds, {n_seeds*(n_seeds-1)} pairs):")
    xp_scores = []
    xp_bors = []
    for i in range(n_seeds):
        for j in range(n_seeds):
            if i == j:
                continue
            pair_label = f"seed_{i}_vs_seed_{j}"
            out_file = results_dir / f"inter_seed_xp/{pair_label}.txt"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            if resume and out_file.exists():
                output = out_file.read_text()
                score, bor = parse_score(output), parse_bomb_out_rate(output)
                print(f"    {pair_label} ... SKIP (score = {score:.3f})" if score is not None else f"    {pair_label} ... SKIP")
            else:
                print(f"    {pair_label} ...", end=" ", flush=True)
                output = _run_crossplay(seed_cfgs[i], seed_cfgs[j], num_rollouts, gpu, dry_run)
                out_file.write_text(output)
                score, bor = parse_score(output), parse_bomb_out_rate(output)
                print(f"score = {score:.3f}" if score is not None else "done")
            if score is not None:
                xp_scores.append(score)
            if bor is not None:
                xp_bors.append(bor)
    inter_seed_xp_mean = float(np.mean(xp_scores)) if xp_scores else None
    inter_seed_xp_sem = float(np.std(xp_scores, ddof=1) / np.sqrt(len(xp_scores))) if len(xp_scores) > 1 else 0.0
    inter_seed_bor_mean = float(np.mean(xp_bors)) if xp_bors else None
    return inter_seed_xp_mean, inter_seed_xp_sem, inter_seed_bor_mean


def _subprocess_seed_evals(checkpoint_dir, results_dir, seed_files, num_rollouts, gpu, dry_run, resume, only_bots, force_bots, report_inter_seed=False):
    """Evaluate seed checkpoints and their ordered cross-play pairs.

    Args:
        checkpoint_dir: Directory containing checkpoint files and saved configuration.
        results_dir: Destination directory for evaluation artifacts.
        seed_files: Ordered seed checkpoint paths.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.
        gpu: CUDA device selection, or None to inherit the environment.
        dry_run: Whether to print commands without launching them.
        resume: Whether existing results or checkpoints can be reused.
        only_bots: Optional bot names restricting evaluation selection.
        force_bots: Optional bot names that bypass resume caches.
        report_inter_seed: Whether to print the single-model intermediate summary.

    Returns:
        Per-seed scores, bomb-out rates, and inter-seed mean, SEM, and rate.
    """
    # Keep the temporary configs alive through both seed and cross-seed runs.
    seed_summaries = []
    seed_bomb_outs = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        seed_cfgs = []
        for i, seed_file in enumerate(seed_files):
            seed_cfgs.append(make_model_cfg(
                checkpoint_dir,
                os.path.join(tmp_dir, f"model_cfg_{i}.yaml"),
                params_path=seed_file,
            ))

        for i, seed_file in enumerate(seed_files):
            seed_label = f"seed_{i}"
            print(f"\n  [{seed_label}] {seed_file.name}")
            seed_summary, seed_bor = _run_evals(
                seed_cfgs[i], results_dir / seed_label,
                num_rollouts, gpu, dry_run, resume, label=seed_label,
                only_bots=only_bots, force_bots=force_bots,
            )
            seed_summaries.append(seed_summary)
            seed_bomb_outs.append(seed_bor)

        n_seeds = len(seed_files)
        if n_seeds > 1:
            inter_seed_xp_mean, inter_seed_xp_sem, inter_seed_bor_mean = _subprocess_inter_seed(
                seed_cfgs, results_dir, num_rollouts, gpu, dry_run, resume,
            )
            if report_inter_seed:
                print(f"    inter-seed XP: {inter_seed_xp_mean:.3f} ± {inter_seed_xp_sem:.3f}" if inter_seed_xp_mean is not None else "    inter-seed XP: N/A")
        else:
            inter_seed_xp_mean = None
            inter_seed_xp_sem = None
            inter_seed_bor_mean = None

    return seed_summaries, seed_bomb_outs, inter_seed_xp_mean, inter_seed_xp_sem, inter_seed_bor_mean


def _write_model_summary(results_dir, seed_summaries, seed_bomb_outs, inter_seed_xp_mean, inter_seed_xp_sem, inter_seed_bor_mean):
    """Write and report aggregated seed metrics for one model.

    Args:
        results_dir: Destination directory for evaluation artifacts.
        seed_summaries: Mutable per-seed score dictionaries.
        seed_bomb_outs: Mutable per-seed bomb-out dictionaries.
        inter_seed_xp_mean: Optional mean score across ordered seed pairs.
        inter_seed_xp_sem: Optional sample SEM across ordered seed pairs.
        inter_seed_bor_mean: Optional mean bomb-out rate across ordered seed pairs.

    Returns:
        Written model summary dictionary.
    """
    # Both command modes serialize exactly the same arithmetic aggregates.
    score_agg = _aggregate_summaries(seed_summaries)
    bor_agg = _aggregate_dicts(seed_bomb_outs)
    full_summary = {
        "seeds": seed_summaries,
        "mean": score_agg["mean"],
        "sem": score_agg["sem"],
        "bomb_out_mean": bor_agg["mean"],
        "bomb_out_sem": bor_agg["sem"],
        "inter_seed_xp_mean": inter_seed_xp_mean,
        "inter_seed_xp_sem": inter_seed_xp_sem,
        "inter_seed_bor_mean": inter_seed_bor_mean,
    }
    with open(results_dir / "summary.json", "w") as f:
        json.dump(full_summary, f, indent=2)

    n = len(seed_summaries)
    print(f"\n  {n} seed(s) — mean: {score_agg['mean']}  sem: {score_agg['sem']}")
    if inter_seed_xp_mean is not None:
        print(f"  inter-seed XP: {inter_seed_xp_mean:.3f} ± {inter_seed_xp_sem:.3f}")
    print(f"  bomb-out (mean): {bor_agg['mean']}")
    return full_summary


def _resume_model_summary(summary_file):
    """Load a completed model summary and report its resume status.

    Args:
        summary_file: Existing model-level summary JSON path.

    Returns:
        Previously written model summary.
    """

    # Read an existing model summary only when the resume rules allow it.
    with open(summary_file) as f:
        existing = json.load(f)
    mean_scores = existing.get("mean", {})
    fmt_parts = [f"{k}={v:.3f}" for k, v in mean_scores.items() if v is not None]
    isxp = existing.get("inter_seed_xp_mean")
    if isxp is not None:
        fmt_parts.append(f"inter_seed_xp={isxp:.3f}")
    print(f"  SKIP (resume) — {', '.join(fmt_parts) if fmt_parts else 'summary exists'}")
    return existing


def _eval_pipeline_run(pipeline_dir, results_dir, num_rollouts, gpu, dry_run, resume, only_bots=None, force_bots=None, ignore_algos=None, use_vmap=True):
    """Evaluate selected policy directories from one pipeline run.

    Args:
        pipeline_dir: Caller-selected pipeline run or collection directory.
        results_dir: Destination directory for evaluation artifacts.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.
        gpu: CUDA device selection, or None to inherit the environment.
        dry_run: Whether to print commands without launching them.
        resume: Whether existing results or checkpoints can be reused.
        only_bots: Optional bot names restricting evaluation selection.
        force_bots: Optional bot names that bypass resume caches.
        ignore_algos: Optional path tokens identifying algorithms to skip.
        use_vmap: Whether to evaluate seeds together in process.

    Returns:
        None.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    policy_dirs = find_policy_dirs(pipeline_dir, ignore_algos=ignore_algos)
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

        # --- Resume: skip if summary.json already exists ---
        summary_file = model_results / "summary.json"
        if resume and summary_file.exists():
            _resume_model_summary(summary_file)
            continue

        seed_files = sorted(checkpoint_dir.glob("*.safetensors"))
        model_results.mkdir(parents=True, exist_ok=True)

        # --- Vmapped path: all seeds + bots + inter-seed XP in one pass ---
        if use_vmap and not dry_run:
            seed_summaries, seed_bomb_outs, inter_seed_xp_mean, inter_seed_xp_sem, inter_seed_bor_mean = \
                _run_batched_evals(checkpoint_dir, model_results, seed_files, num_rollouts, gpu, resume)
        else:
            seed_summaries, seed_bomb_outs, inter_seed_xp_mean, inter_seed_xp_sem, inter_seed_bor_mean = _subprocess_seed_evals(
                checkpoint_dir, model_results, seed_files, num_rollouts, gpu, dry_run, resume,
                only_bots, force_bots,
            )

        _write_model_summary(
            model_results, seed_summaries, seed_bomb_outs,
            inter_seed_xp_mean, inter_seed_xp_sem, inter_seed_bor_mean,
        )

    plot_results(results_dir, policy_dirs)


DEFAULT_CFG = PROXY_EVAL_DIR / "eval_configs/pipeline_eval_config.yaml"


def eval_single_model(checkpoint_dir, num_rollouts, gpu, dry_run, resume=False, only_bots=None, force_bots=None):
    """Evaluate seed checkpoints and save results beneath the model directory.

    Args:
        checkpoint_dir: Directory containing checkpoint files and saved configuration.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.
        gpu: CUDA device selection, or None to inherit the environment.
        dry_run: Whether to print commands without launching them.
        resume: Whether existing results or checkpoints can be reused.
        only_bots: Optional bot names restricting evaluation selection.
        force_bots: Optional bot names that bypass resume caches.

    Returns:
        Full summary, cached mean on resume, or an empty dict without checkpoints.
    """
    checkpoint_dir = Path(checkpoint_dir).resolve()
    results_dir = checkpoint_dir / "proxy_eval"
    results_dir.mkdir(parents=True, exist_ok=True)

    # --- Resume: skip if summary.json already exists ---
    summary_file = results_dir / "summary.json"
    if resume and summary_file.exists():
        existing = _resume_model_summary(summary_file)
        return existing.get("mean", {})

    seed_files = sorted(checkpoint_dir.glob("*.safetensors"))
    if not seed_files:
        print(f"  No .safetensors files found in {checkpoint_dir}, skipping.")
        return {}

    seed_summaries, seed_bomb_outs, inter_seed_xp_mean, inter_seed_xp_sem, inter_seed_bor_mean = _subprocess_seed_evals(
        checkpoint_dir, results_dir, seed_files, num_rollouts, gpu, dry_run, resume,
        only_bots, force_bots, report_inter_seed=True,
    )

    full_summary = _write_model_summary(
        results_dir, seed_summaries, seed_bomb_outs,
        inter_seed_xp_mean, inter_seed_xp_sem, inter_seed_bor_mean,
    )
    print(f"  Results at: {results_dir}")
    return full_summary


def _parse_args():
    """Parse pipeline-evaluation command arguments.

    Returns:
        Parsed command-line namespace.
    """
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
                        help="Only run evals against these bots (e.g. --only-bots willflame_l1). "
                             "All others are skipped unconditionally (existing results preserved).")
    parser.add_argument("--force-bots", nargs="+", default=None, metavar="BOT",
                        help="Always re-run evals against these bots, even if --resume is set "
                             "(e.g. --force-bots willflame_l1).")
    parser.add_argument("--ignore-algos", nargs="+", default=None, metavar="TOKEN",
                        help="Skip model directories whose path contains any of these tokens "
                             "(e.g. --ignore-algos IPPO).")
    parser.add_argument("--no-vmap", action="store_true", default=False,
                        help="Disable vmapped evaluation; fall back to subprocess-per-eval mode.")
    return parser.parse_args()


def _evaluate_runs(pipeline_dir, results_root, num_rollouts, gpu, dry_run, resume, only_bots, force_bots, ignore_algos, use_vmap):
    """Select single-run or collection mode and evaluate each run.

    Args:
        pipeline_dir: Caller-selected pipeline run or collection directory.
        results_root: Caller-selected root for all evaluation artifacts.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.
        gpu: CUDA device selection, or None to inherit the environment.
        dry_run: Whether to print commands without launching them.
        resume: Whether existing results or checkpoints can be reused.
        only_bots: Optional bot names restricting evaluation selection.
        force_bots: Optional bot names that bypass resume caches.
        ignore_algos: Optional path tokens identifying algorithms to skip.
        use_vmap: Whether to evaluate seeds together in process.

    Returns:
        None. Exits with status one for an empty collection.
    """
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
                               only_bots=only_bots, force_bots=force_bots, ignore_algos=ignore_algos,
                               use_vmap=use_vmap)
        print(f"\nDone. Results at: {results_dir}")
        return

    # Single-run mode: results_root / <pipeline_dir.name>
    results_dir = Path(results_root) / pipeline_dir.name
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results root: {results_dir}")
    _eval_pipeline_run(pipeline_dir, results_dir, num_rollouts, gpu, dry_run, resume,
                       only_bots=only_bots, force_bots=force_bots, ignore_algos=ignore_algos,
                       use_vmap=use_vmap)
    print(f"\nDone. Results at: {results_dir}")


def main():
    """Run the command using its selected configuration and CLI overrides.

    Returns:
        None.
    """
    args = _parse_args()

    # Single-model shortcut
    if args.single_model_dir:
        num_rollouts = args.num_rollouts or 4096
        gpu          = args.gpu or None
        dry_run      = args.dry_run or False
        resume       = args.resume or False
        print(f"\n{'='*60}")
        print(f"Proxy eval: {args.single_model_dir}")
        eval_single_model(args.single_model_dir, num_rollouts, gpu, dry_run, resume,
                          only_bots=args.only_bots, force_bots=args.force_bots)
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
    only_bots     = args.only_bots   # None means run all
    force_bots    = args.force_bots  # None means no forced re-runs
    ignore_algos  = args.ignore_algos  # None means skip nothing
    use_vmap      = not args.no_vmap

    print(f"Pipeline:     {pipeline_dir}")
    if use_vmap:
        print("Mode:         vmapped (use --no-vmap to disable)")

    _evaluate_runs(
        pipeline_dir, results_root, num_rollouts, gpu, dry_run, resume,
        only_bots, force_bots, ignore_algos, use_vmap,
    )


if __name__ == "__main__":
    main()
