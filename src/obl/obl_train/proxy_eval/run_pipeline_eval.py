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
    "willflame_l1": "eval_configs/willflame_l1.yaml",
}


def find_policy_dirs(pipeline_dir, ignore_algos=None):
    """
    Walk pipeline_dir and return [(model_name, checkpoint_dir)] for
    OBL and IPPO policy models (BM belief-model dirs are excluded).

    Expected structure:
        pipeline_dir / LABEL_LN / subdir / *.safetensors + pipeline_config.yaml

    ignore_algos: list of strings — skip any directory whose path contains one of these tokens.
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


def parse_bomb_out_rate(output):
    m = re.search(r"Bomb-out rate:\s*([\d.]+)", output)
    return float(m.group(1)) if m else None


def _run_evals(model_cfg, results_dir, num_rollouts, gpu, dry_run, resume, label="", only_bots=None, force_bots=None):
    """Run sp + all bot evals for one model config. Returns summary dict.

    If only_bots is set (list of bot names), only those bots are run;
    all others are skipped unconditionally (existing results are preserved in summary).
    force_bots: list of bot names to always re-run, even if --resume is set.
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

    def _parse_both(output):
        return parse_score(output), parse_bomb_out_rate(output)

    def _fmt_score(score, bor=None):
        parts = []
        if score is not None:
            parts.append(f"score = {score:.3f}")
        if bor is not None:
            parts.append(f"bor = {bor:.4f}")
        return ", ".join(parts) if parts else "done"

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
    summary["sp"] = sp_score
    bomb_out["sp"] = sp_bor

    for bot_name, bot_cfg in BOT_CONFIGS.items():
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
            summary[bot_name] = score
            bomb_out[bot_name] = bor
            continue
        if resume and (force_bots is None or bot_name not in force_bots):
            if bot_name in cached_scores:
                score, bor = cached_scores.get(bot_name), cached_bor.get(bot_name)
                print(f"  {label} vs {bot_name} ... SKIP ({_fmt_score(score, bor)})" if score is not None else f"  {label} vs {bot_name} ... SKIP")
                summary[bot_name] = score
                bomb_out[bot_name] = bor
                continue
            if out_file.exists():
                output = out_file.read_text()
                score, bor = _parse_both(output)
                print(f"  {label} vs {bot_name} ... SKIP ({_fmt_score(score, bor)})" if score is not None else f"  {label} vs {bot_name} ... SKIP")
                summary[bot_name] = score
                bomb_out[bot_name] = bor
                continue
        print(f"  {label} vs {bot_name} ...", end=" ", flush=True)
        output = run_eval(model_cfg, bot_cfg, num_rollouts, gpu, dry_run)
        out_file.write_text(output)
        score, bor = _parse_both(output)
        print(_fmt_score(score, bor))
        summary[bot_name] = score
        bomb_out[bot_name] = bor

    with open(results_dir / "summary.json", "w") as f:
        json.dump({"scores": summary, "bomb_out": bomb_out}, f, indent=2)
    return summary, bomb_out


def _aggregate_dicts(dicts):
    """Compute mean and SEM across a list of dicts with numeric values."""
    if not dicts:
        return {"mean": {}, "sem": {}}
    keys = list(dicts[0].keys())
    mean, sem = {}, {}
    for key in keys:
        vals = [s[key] for s in dicts if s.get(key) is not None]
        if vals:
            mean[key] = float(np.mean(vals))
            sem[key] = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
    return {"mean": mean, "sem": sem}


def _aggregate_summaries(summaries):
    """Compute mean and SEM across a list of per-seed summary dicts."""
    return _aggregate_dicts(summaries)


def plot_results(results_dir, policy_dirs):
    """Plot cross-play and self-play scores across pipeline levels."""
    model_names = [name for name, _ in policy_dirs]
    summaries = []
    full_data = []
    for name, _ in policy_dirs:
        summary_path = results_dir / name / "summary.json"
        if summary_path.exists():
            with open(summary_path) as f:
                data = json.load(f)
            # Support both flat summary and {mean, sem, seeds} format
            summaries.append(data.get("mean", data))
            full_data.append(data)
        else:
            summaries.append({})
            full_data.append({})

    bot_keys = list(BOT_CONFIGS.keys())
    all_keys = ["sp"] + bot_keys
    x = np.arange(len(model_names))

    # Compute avg XP score (mean over bots, excluding sp) per model
    avg_scores = []
    for s in summaries:
        bot_vals = [s[k] for k in bot_keys if s.get(k) is not None]
        avg_scores.append(float(np.mean(bot_vals)) if bot_vals else None)

    # Extract inter-seed XP scores
    inter_seed_scores = [d.get("inter_seed_xp_mean") for d in full_data]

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

    # Plot avg line
    valid_avg = [(i, v) for i, v in enumerate(avg_scores) if v is not None]
    if valid_avg:
        xi, yi = zip(*valid_avg)
        ax.plot(list(xi), list(yi), marker="D", linestyle="-", linewidth=2.5, color="black", label="avg")

    # Plot inter-seed XP line
    valid_isxp = [(i, v) for i, v in enumerate(inter_seed_scores) if v is not None]
    if valid_isxp:
        xi, yi = zip(*valid_isxp)
        ax.plot(list(xi), list(yi), marker="^", linestyle="-", linewidth=2.0, color="purple", label="inter-seed XP")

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



def _run_batched_evals(checkpoint_dir, model_results, seed_files, num_rollouts, gpu, resume):
    """
    Run all per-seed bot evals + inter-seed XP via vmapped JAX evaluation.
    Falls back to subprocess mode on import/init failure.

    Returns: (seed_summaries, seed_bomb_outs, inter_seed_xp_mean, inter_seed_xp_sem, inter_seed_bor_mean)
    """
    import sys as _sys
    _sys.path.insert(0, str(PROXY_EVAL_DIR))

    from sample_crossplay import (
        RLConvPolicy, Agent as BotAgent,
        evaluate_seeds_vs_bot, evaluate_inter_seed_xp,
        evaluate_joint_policies_batched,
        play_game_parameterized, unwrap_state,
        maybe_wrap_env_with_conventions, load_yaml_dict_resolved, ensure_train_code_on_path,
    )
    from jaxmarl.wrappers.baselines import LogWrapper
    ensure_train_code_on_path()
    from safetensors.flax import load_file as st_load_flax
    from flax.traverse_util import unflatten_dict
    import jax
    import jax.numpy as jnp
    import jaxmarl

    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu

    # ---- Load model config and build skeleton ----
    runtime_cfg_path = checkpoint_dir / "config.yaml"
    pipeline_cfg_path = checkpoint_dir / "pipeline_config.yaml"
    cfg_path = runtime_cfg_path if runtime_cfg_path.exists() else pipeline_cfg_path
    with open(cfg_path) as f:
        model_cfg = yaml.safe_load(f)

    with open(PROXY_EVAL_DIR / "eval_configs/conv.yaml") as f:
        conv_cfg = yaml.safe_load(f)
    model_cfg.update(conv_cfg)
    model_cfg["type"] = "rl_conv"
    model_cfg["EVAL_POLICY"] = True
    model_cfg["EVAL_BELIEF_MODEL"] = False
    model_cfg["GREEDY_EVAL"] = True
    if model_cfg.get("OBL"):
        model_cfg["PUBLIC_RNN"] = True
        model_cfg["ACTOR_FF_STREAM"] = True
        model_cfg["CRITIC_FF_STREAM"] = True

    # Build env
    env_kwargs = model_cfg.get("ENV_KWARGS", {})
    base_env = jaxmarl.make(model_cfg.get("ENV_NAME", "hanabi"), **env_kwargs)

    # Wrap with conventions (null out R_MIX — we only need metrics, not reward shaping)
    model_cfg["R_MIX"] = None
    base_env, has_conv_wrapper, convention_strs = maybe_wrap_env_with_conventions(base_env, model_cfg)
    num_verifiers = len(convention_strs) if convention_strs else 0
    env = LogWrapper(base_env)

    # Build model skeleton (one RLConvPolicy, params will be swapped)
    # Use first seed file just to construct the skeleton
    model_cfg["params_path"] = str(seed_files[0])
    model_cfg["ACTOR_CRITIC_FOLDER"] = False
    pol1_skeleton = RLConvPolicy(
        config_yaml_path=None, env=base_env, eval_mode="greedy",
        params_path=str(seed_files[0]), config_dict=model_cfg,
    )

    # Load all seed params
    seed_params_list = []
    for sf in seed_files:
        flat = st_load_flax(str(sf))
        params = unflatten_dict(flat, sep=",")
        seed_params_list.append(params)
    print(f"  Loaded {len(seed_params_list)} seed params for vmapped eval")

    # ---- Self-play ----
    print("  Running self-play (vmapped over seeds)...")
    rng = jax.random.PRNGKey(0)
    rng, _rng = jax.random.split(rng)
    sp_joint_params = [(sp, sp) for sp in seed_params_list]
    sp_scores, sp_bors = evaluate_joint_policies_batched(
        _rng, sp_joint_params, pol1_skeleton, pol1_skeleton, env,
        "greedy", num_verifiers, num_rollouts,
    )
    sp_scores = [float(sp_scores[i]) for i in range(len(seed_files))]
    sp_bors = [float(sp_bors[i]) for i in range(len(seed_files))]
    for i, (sc, bor) in enumerate(zip(sp_scores, sp_bors)):
        print(f"    seed_{i} vs self: score = {sc:.3f}, bor = {bor:.4f}")

    # ---- Bot evals ----
    seed_summaries = [{"sp": sc} for sc in sp_scores]
    seed_bomb_outs = [{"sp": bor} for bor in sp_bors]

    for bot_name, bot_cfg_rel in BOT_CONFIGS.items():
        bot_cfg_path = PROXY_EVAL_DIR / bot_cfg_rel
        bot_cfg = load_yaml_dict_resolved(str(bot_cfg_path))
        bot_type = bot_cfg.get("type", "rl_bc")

        # Build the bot agent
        from sample_crossplay import get_agents
        # Create a minimal args namespace for the bot
        class _BotArgs:
            pass
        bot_args = _BotArgs()
        bot_args.num_players = base_env.num_agents
        bot_args.eval_mode = "greedy"
        bot_args.use_jit = 1
        bot_args.preprocessing_features = [1024]
        bot_args.lstm_features = [512]
        bot_args.postprocessing_features = [256]
        bot_args.act_fn = "gelu"
        bot_args.dropout = 0.0
        bot_args.action_dim = int(base_env.action_space(base_env.agents[0]).n)
        # Set pol2 config for bot
        bot_args.pol2_cfg = bot_cfg_path
        bot_args.pol1_cfg = None
        bot_args.pol2_preprocessing_features = None
        bot_args.pol2_lstm_features = None
        bot_args.pol2_postprocessing_features = None
        bot_args.pol2_act_fn = None
        # We only need the bot agent (pol2)
        bot_args.pol1_type = "rl_conv"
        bot_args.pol1_params = str(seed_files[0])
        bot_args.pol1_config_yaml = None

        # Build bot agent directly from config
        bot_agent = _build_bot_agent(bot_cfg, base_env, bot_args.action_dim)

        print(f"  Running {bot_name} evals (vmapped over {len(seed_files)} seeds)...")
        rng, _rng = jax.random.split(rng)
        scores, bors = evaluate_seeds_vs_bot(
            _rng, seed_params_list, bot_agent, pol1_skeleton, env,
            "greedy", num_verifiers, num_rollouts,
        )
        for i in range(len(seed_files)):
            sc, bor = float(scores[i]), float(bors[i])
            seed_summaries[i][bot_name] = sc
            seed_bomb_outs[i][bot_name] = bor
            print(f"    seed_{i} vs {bot_name}: score = {sc:.3f}, bor = {bor:.4f}")

    # ---- Inter-seed XP ----
    inter_seed_xp_mean = None
    inter_seed_xp_sem = None
    inter_seed_bor_mean = None
    n_seeds = len(seed_files)
    if n_seeds > 1:
        print(f"  Running inter-seed XP ({n_seeds} seeds, {n_seeds*(n_seeds-1)} pairs, vmapped)...")
        rng, _rng = jax.random.split(rng)
        xp_scores, xp_bors, pairs = evaluate_inter_seed_xp(
            _rng, seed_params_list, pol1_skeleton, env,
            "greedy", num_verifiers, num_rollouts,
        )
        xp_scores_list = [float(xp_scores[i]) for i in range(len(pairs))]
        xp_bors_list = [float(xp_bors[i]) for i in range(len(pairs))]
        inter_seed_xp_mean = float(np.mean(xp_scores_list))
        inter_seed_xp_sem = float(np.std(xp_scores_list, ddof=1) / np.sqrt(len(xp_scores_list))) if len(xp_scores_list) > 1 else 0.0
        inter_seed_bor_mean = float(np.mean(xp_bors_list))
        for (i, j), sc in zip(pairs, xp_scores_list):
            print(f"    seed_{i} vs seed_{j}: score = {sc:.3f}")
        print(f"    inter-seed XP: {inter_seed_xp_mean:.3f} ± {inter_seed_xp_sem:.3f}")

    return seed_summaries, seed_bomb_outs, inter_seed_xp_mean, inter_seed_xp_sem, inter_seed_bor_mean


def _build_bot_agent(bot_cfg, env, action_dim):
    """Build a bot Agent from a bot config yaml dict."""
    import sys as _sys
    _sys.path.insert(0, str(PROXY_EVAL_DIR))
    from sample_crossplay import (
        Agent as BotAgent, ActorLstm, ActorLstmPolicyOut,
        load_actor_vars_for_rl, actor_uses_policy_out, infer_z_required_for_rl_vae,
    )
    import jax.numpy as jnp
    from flax.core import freeze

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

    if actor_uses_policy_out(actor_params):
        actor_mod = ActorLstmPolicyOut(
            preprocessing_features=pre, lstm_features=lstm,
            postprocessing_features=post, action_dim=action_dim,
            dropout_rate=dropout, activation_fn_name=act_fn_name,
        )
    else:
        actor_mod = ActorLstm(
            preprocessing_features=pre, lstm_features=lstm,
            postprocessing_features=post, action_dim=action_dim,
            dropout_rate=dropout, activation_fn_name=act_fn_name,
        )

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


def _eval_pipeline_run(pipeline_dir, results_dir, num_rollouts, gpu, dry_run, resume, only_bots=None, force_bots=None, ignore_algos=None, use_vmap=True):
    """Eval all OBL/IPPO models in a single pipeline run directory."""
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
            with open(summary_file) as f:
                existing = json.load(f)
            mean_scores = existing.get("mean", {})
            fmt_parts = [f"{k}={v:.3f}" for k, v in mean_scores.items() if v is not None]
            isxp = existing.get("inter_seed_xp_mean")
            if isxp is not None:
                fmt_parts.append(f"inter_seed_xp={isxp:.3f}")
            print(f"  SKIP (resume) — {', '.join(fmt_parts) if fmt_parts else 'summary exists'}")
            continue

        seed_files = sorted(checkpoint_dir.glob("*.safetensors"))
        model_results.mkdir(parents=True, exist_ok=True)

        # --- Vmapped path: all seeds + bots + inter-seed XP in one pass ---
        if use_vmap and not dry_run:
            seed_summaries, seed_bomb_outs, inter_seed_xp_mean, inter_seed_xp_sem, inter_seed_bor_mean = \
                _run_batched_evals(checkpoint_dir, model_results, seed_files, num_rollouts, gpu, resume)
        else:
            # --- Subprocess fallback ---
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
                        seed_cfgs[i], model_results / seed_label,
                        num_rollouts, gpu, dry_run, resume, label=seed_label,
                        only_bots=only_bots, force_bots=force_bots,
                    )
                    seed_summaries.append(seed_summary)
                    seed_bomb_outs.append(seed_bor)

                n_seeds = len(seed_files)
                if n_seeds > 1:
                    print(f"\n  Inter-seed XP ({n_seeds} seeds, {n_seeds*(n_seeds-1)} pairs):")
                    xp_scores = []
                    xp_bors = []
                    for i in range(n_seeds):
                        for j in range(n_seeds):
                            if i == j:
                                continue
                            pair_label = f"seed_{i}_vs_seed_{j}"
                            out_file = model_results / f"inter_seed_xp/{pair_label}.txt"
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
                else:
                    inter_seed_xp_mean = None
                    inter_seed_xp_sem = None
                    inter_seed_bor_mean = None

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
        with open(model_results / "summary.json", "w") as f:
            json.dump(full_summary, f, indent=2)
        n = len(seed_summaries)
        print(f"\n  {n} seed(s) — mean: {score_agg['mean']}  sem: {score_agg['sem']}")
        if inter_seed_xp_mean is not None:
            print(f"  inter-seed XP: {inter_seed_xp_mean:.3f} ± {inter_seed_xp_sem:.3f}")
        print(f"  bomb-out (mean): {bor_agg['mean']}")

    plot_results(results_dir, policy_dirs)


DEFAULT_CFG = PROXY_EVAL_DIR / "eval_configs/pipeline_eval_config.yaml"


def eval_single_model(checkpoint_dir, num_rollouts, gpu, dry_run, resume=False, only_bots=None, force_bots=None):
    """
    Evaluate a single checkpoint directory, one eval per seed checkpoint.
    Results are saved to:
      <checkpoint_dir>/proxy_eval/seed_N/  (per-seed)
      <checkpoint_dir>/proxy_eval/summary.json  (per-seed + mean + SEM)
    """
    checkpoint_dir = Path(checkpoint_dir).resolve()
    results_dir = checkpoint_dir / "proxy_eval"
    results_dir.mkdir(parents=True, exist_ok=True)

    # --- Resume: skip if summary.json already exists ---
    summary_file = results_dir / "summary.json"
    if resume and summary_file.exists():
        with open(summary_file) as f:
            existing = json.load(f)
        mean_scores = existing.get("mean", {})
        fmt_parts = [f"{k}={v:.3f}" for k, v in mean_scores.items() if v is not None]
        isxp = existing.get("inter_seed_xp_mean")
        if isxp is not None:
            fmt_parts.append(f"inter_seed_xp={isxp:.3f}")
        print(f"  SKIP (resume) — {', '.join(fmt_parts) if fmt_parts else 'summary exists'}")
        return existing.get("mean", {})

    seed_files = sorted(checkpoint_dir.glob("*.safetensors"))
    if not seed_files:
        print(f"  No .safetensors files found in {checkpoint_dir}, skipping.")
        return {}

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

        # Inter-seed cross-play
        n_seeds = len(seed_files)
        if n_seeds > 1:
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
            print(f"    inter-seed XP: {inter_seed_xp_mean:.3f} ± {inter_seed_xp_sem:.3f}" if inter_seed_xp_mean is not None else "    inter-seed XP: N/A")
        else:
            inter_seed_xp_mean = None
            inter_seed_xp_sem = None
            inter_seed_bor_mean = None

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


if __name__ == "__main__":
    main()
